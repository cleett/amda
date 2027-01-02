//! External LLVM/LLD/llvm-objdump discovery and AMDGPU object/disassembly invocation.

use crate::error::CompileError;
use amda_elf::IsaTarget;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);
static EXTERNAL_LLVM_ENV_LOCK: RwLock<()> = RwLock::new(());

/// Acquires a shared read lock around `AMDA_DISABLE_EXTERNAL_LLVM` environment reads
/// so parallel tests cannot race with [`DisableExternalLlvmGuard`].
pub fn read_external_llvm_env_lock() -> RwLockReadGuard<'static, ()> {
    EXTERNAL_LLVM_ENV_LOCK
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// RAII test guard that exclusively holds `EXTERNAL_LLVM_ENV_LOCK`, sets
/// `AMDA_DISABLE_EXTERNAL_LLVM=1`, and restores the previous environment value on drop.
pub struct DisableExternalLlvmGuard {
    _lock: RwLockWriteGuard<'static, ()>,
    prev_disable: Option<std::ffi::OsString>,
}

impl DisableExternalLlvmGuard {
    /// Enters an isolated scope with `AMDA_DISABLE_EXTERNAL_LLVM=1`.
    pub fn new() -> Self {
        let lock = EXTERNAL_LLVM_ENV_LOCK
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prev_disable = env::var_os("AMDA_DISABLE_EXTERNAL_LLVM");
        env::set_var("AMDA_DISABLE_EXTERNAL_LLVM", "1");
        Self {
            _lock: lock,
            prev_disable,
        }
    }
}

impl Default for DisableExternalLlvmGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DisableExternalLlvmGuard {
    fn drop(&mut self) {
        match self.prev_disable.take() {
            Some(v) => env::set_var("AMDA_DISABLE_EXTERNAL_LLVM", v),
            None => env::remove_var("AMDA_DISABLE_EXTERNAL_LLVM"),
        }
    }
}

/// Discovered external LLVM binary paths (`clang++`, `opt`, `llc`, `ld.lld`, `llvm-link`, `llvm-objdump`, `llvm-mc`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlvmToolchain {
    pub clang_cxx: Option<PathBuf>,
    pub opt: Option<PathBuf>,
    pub llc: Option<PathBuf>,
    pub lld: Option<PathBuf>,
    pub llvm_link: Option<PathBuf>,
    pub objdump: Option<PathBuf>,
    pub llvm_mc: Option<PathBuf>,
}

impl LlvmToolchain {
    /// Probes `AMDA_CLANG`, `AMDA_OPT`, `AMDA_LLC`, `AMDA_LLD`, `AMDA_LLVM_OBJDUMP`, `AMDA_LLVM_MC`,
    /// `AMDA_SIDECAR_DIR`, `<prefix>/sidecar/bin`, `PATH`, and system LLVM directories.
    /// Returns an empty toolchain when `AMDA_DISABLE_EXTERNAL_LLVM=1` is set.
    pub fn discover() -> Self {
        if env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1") {
            return Self::default();
        }
        let llc = find_tool(
            "AMDA_LLC",
            &[
                "llc", "llc-23", "llc-22", "llc-21", "llc-20", "llc-19", "llc-18", "llc-17",
            ],
        );
        let clang_cxx = find_clang_tool(llc.as_deref());
        let opt = find_opt_tool(llc.as_deref());
        Self {
            clang_cxx,
            opt,
            llc,
            lld: find_tool(
                "AMDA_LLD",
                &[
                    "ld.lld",
                    "ld.lld-23",
                    "ld.lld-22",
                    "ld.lld-21",
                    "ld.lld-20",
                    "ld.lld-19",
                    "ld.lld-18",
                    "ld.lld-17",
                ],
            ),
            llvm_link: find_tool(
                "AMDA_LLVM_LINK",
                &[
                    "llvm-link",
                    "llvm-link-23",
                    "llvm-link-22",
                    "llvm-link-21",
                    "llvm-link-20",
                    "llvm-link-19",
                    "llvm-link-18",
                    "llvm-link-17",
                ],
            ),
            objdump: find_tool(
                "AMDA_LLVM_OBJDUMP",
                &[
                    "llvm-objdump",
                    "llvm-objdump-23",
                    "llvm-objdump-22",
                    "llvm-objdump-21",
                    "llvm-objdump-20",
                    "llvm-objdump-19",
                    "llvm-objdump-18",
                    "llvm-objdump-17",
                ],
            ),
            llvm_mc: find_tool(
                "AMDA_LLVM_MC",
                &[
                    "llvm-mc",
                    "llvm-mc-23",
                    "llvm-mc-22",
                    "llvm-mc-21",
                    "llvm-mc-20",
                    "llvm-mc-19",
                    "llvm-mc-18",
                    "llvm-mc-17",
                ],
            ),
        }
    }

    /// Returns `true` when both `llc` and `ld.lld` are available to produce native ELF HSACOs.
    pub fn has_codegen_tools(&self) -> bool {
        self.llc.is_some() && self.lld.is_some()
    }

    /// Returns `true` when `clang++`, `llc`, and `ld.lld` are available for `.cu` -> AMDGPU compilation.
    pub fn has_clang_cu_frontend(&self) -> bool {
        self.clang_cxx.is_some() && self.llc.is_some() && self.lld.is_some()
    }

    /// Returns `true` when both `llvm-mc` and `ld.lld` are available to assemble `.s` microkernels.
    pub fn has_asm_tools(&self) -> bool {
        self.llvm_mc.is_some() && self.lld.is_some()
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self, CompileError> {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("amda_{prefix}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&dir)
            .map_err(|e| CompileError::CacheIo(format!("create temp dir: {e}")))?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Assembles AMDGPU assembly (`asm_src`) to an ELF64 relocatable object (`out_obj`) via `llvm-mc`.
pub fn assemble_amdgpu_asm_to_obj(
    asm_src: &str,
    target: IsaTarget,
    out_obj: &Path,
) -> Result<(), CompileError> {
    let tools = LlvmToolchain::discover();
    let llvm_mc = tools.llvm_mc.ok_or_else(|| {
        CompileError::LoweringError("llvm-mc not found in AMDA_LLVM_MC or PATH".to_owned())
    })?;
    assemble_amdgpu_asm_with_tool(&llvm_mc, asm_src, target, out_obj)
}

fn assemble_amdgpu_asm_with_tool(
    llvm_mc: &Path,
    asm_src: &str,
    target: IsaTarget,
    out_obj: &Path,
) -> Result<(), CompileError> {
    let tmp = TempDirGuard::create("llvmmc")?;
    let asm_path = tmp.path().join("kernel.s");
    fs::write(&asm_path, asm_src)
        .map_err(|e| CompileError::CacheIo(format!("write temp AMDGPU asm: {e}")))?;

    let mcpu = format!("-mcpu={}", target.as_str());
    let mut cmd = Command::new(llvm_mc);
    cmd.args(["-triple=amdgcn-amd-amdhsa", &mcpu, "-filetype=obj"]);
    if target.is_gfx12_family() {
        cmd.arg("-mattr=+real-true16");
    }
    let out = cmd
        .arg(&asm_path)
        .arg("-o")
        .arg(out_obj)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute llvm-mc: {e}")))?;
    if !out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "llvm-mc failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(())
}

fn llvm_opt_flags(ir_len: usize) -> (&'static str, &'static str) {
    if ir_len > 32 * 1024 * 1024 {
        ("-O1", "-O1")
    } else if ir_len > 24 * 1024 * 1024 {
        ("-O2", "-O2")
    } else if ir_len > 16 * 1024 * 1024 {
        ("-O2", "-O3")
    } else {
        ("-O3", "-O3")
    }
}

/// Compiles `llvm_ir` together with zero or more `(tag, asm_src)` `.s` microkernels into one
/// linked AMDGPU HSACO ELF64 shared object via `opt` + `llc` + `llvm-mc` + `ld.lld`.
pub fn compile_llvm_ir_and_asm_to_hsaco(
    llvm_ir: &str,
    asm_sources: &[(&str, &str)],
    target: IsaTarget,
) -> Result<Vec<u8>, CompileError> {
    if asm_sources.is_empty() {
        return compile_llvm_ir_to_hsaco(llvm_ir, target);
    }
    let tools = LlvmToolchain::discover();
    let llc = tools.llc.ok_or_else(|| {
        CompileError::LoweringError("llc not found in AMDA_LLC or PATH".to_owned())
    })?;
    let lld = tools.lld.ok_or_else(|| {
        CompileError::LoweringError("ld.lld not found in AMDA_LLD or PATH".to_owned())
    })?;
    let llvm_mc = tools.llvm_mc.ok_or_else(|| {
        CompileError::LoweringError("llvm-mc not found in AMDA_LLVM_MC or PATH".to_owned())
    })?;

    let tmp = TempDirGuard::create("llclink")?;
    let ll_path = tmp.path().join("kernel.ll");
    let opt_bc_path = tmp.path().join("kernel.opt.bc");
    let ir_obj_path = tmp.path().join("kernel_ir.o");
    let hsaco_path = tmp.path().join("kernel.hsaco");

    fs::write(&ll_path, for_llvm(&llc, tools.opt.as_deref(), llvm_ir).as_ref())
        .map_err(|e| CompileError::CacheIo(format!("write temp LLVM IR: {e}")))?;

    let (opt_flag, llc_flag) = llvm_opt_flags(llvm_ir.len());
    let mcpu = format!("-mcpu={}", target.as_str());
    let llc_input = if let Some(opt) = tools.opt {
        let opt_out = Command::new(&opt)
            .args(["-mtriple=amdgcn-amd-amdhsa", &mcpu, opt_flag])
            .arg(&ll_path)
            .arg("-o")
            .arg(&opt_bc_path)
            .output()
            .map_err(|e| CompileError::LoweringError(format!("failed to execute opt: {e}")))?;
        if !opt_out.status.success() {
            return Err(CompileError::LoweringError(format!(
                "opt failed ({}): {}",
                opt_out.status,
                String::from_utf8_lossy(&opt_out.stderr)
            )));
        }
        opt_bc_path
    } else {
        ll_path
    };

    let llc_out = Command::new(&llc)
        .args(["-march=amdgcn", &mcpu, "-filetype=obj", llc_flag])
        .arg(&llc_input)
        .arg("-o")
        .arg(&ir_obj_path)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute llc: {e}")))?;
    if !llc_out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "llc failed ({}): {}",
            llc_out.status,
            String::from_utf8_lossy(&llc_out.stderr)
        )));
    }

    let mut link_objs = Vec::with_capacity(1 + asm_sources.len());
    link_objs.push(ir_obj_path);
    for (idx, (tag, asm_src)) in asm_sources.iter().enumerate() {
        let sanitized: String = tag
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        let obj_path = tmp.path().join(format!("{idx}_{sanitized}.o"));
        assemble_amdgpu_asm_with_tool(&llvm_mc, asm_src, target, &obj_path)?;
        link_objs.push(obj_path);
    }

    let mut lld_cmd = Command::new(&lld);
    lld_cmd.arg("-shared");
    for obj in &link_objs {
        lld_cmd.arg(obj);
    }
    lld_cmd.arg("-o").arg(&hsaco_path);
    let lld_out = lld_cmd
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute ld.lld: {e}")))?;
    if !lld_out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "ld.lld failed ({}): {}",
            lld_out.status,
            String::from_utf8_lossy(&lld_out.stderr)
        )));
    }

    fs::read(&hsaco_path)
        .map_err(|e| CompileError::CacheIo(format!("read linked HSACO: {e}")))
}

/// Assembles one or more `(tag, asm_src)` AMDGPU `.s` microkernels and links them into a single
/// HSACO ELF64 shared object via `llvm-mc` + `ld.lld` (no `opt`/`llc` required).
pub fn compile_asm_to_hsaco(
    asm_sources: &[(&str, &str)],
    target: IsaTarget,
) -> Result<Vec<u8>, CompileError> {
    if asm_sources.is_empty() {
        return Err(CompileError::LoweringError(
            "compile_asm_to_hsaco requires at least one assembly source".to_owned(),
        ));
    }
    let tools = LlvmToolchain::discover();
    let llvm_mc = tools.llvm_mc.ok_or_else(|| {
        CompileError::LoweringError("llvm-mc not found in AMDA_LLVM_MC or PATH".to_owned())
    })?;
    let lld = tools.lld.ok_or_else(|| {
        CompileError::LoweringError("ld.lld not found in AMDA_LLD or PATH".to_owned())
    })?;

    let tmp = TempDirGuard::create("asmlink")?;
    let hsaco_path = tmp.path().join("kernel.hsaco");
    let mut link_objs = Vec::with_capacity(asm_sources.len());
    for (idx, (tag, asm_src)) in asm_sources.iter().enumerate() {
        let sanitized: String = tag
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let obj_path = tmp.path().join(format!("{idx}_{sanitized}.o"));
        assemble_amdgpu_asm_with_tool(&llvm_mc, asm_src, target, &obj_path)?;
        link_objs.push(obj_path);
    }

    let mut lld_cmd = Command::new(&lld);
    lld_cmd.arg("-shared");
    for obj in &link_objs {
        lld_cmd.arg(obj);
    }
    lld_cmd.arg("-o").arg(&hsaco_path);
    let lld_out = lld_cmd
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute ld.lld: {e}")))?;
    if !lld_out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "ld.lld failed ({}): {}",
            lld_out.status,
            String::from_utf8_lossy(&lld_out.stderr)
        )));
    }

    fs::read(&hsaco_path).map_err(|e| CompileError::CacheIo(format!("read linked HSACO: {e}")))
}

/// Compiles `llvm_ir` to an AMDGPU HSACO ELF64 shared object via `llc` + `ld.lld`.
pub fn compile_llvm_ir_to_hsaco(llvm_ir: &str, target: IsaTarget) -> Result<Vec<u8>, CompileError> {
    let (opt_flag, llc_flag) = llvm_opt_flags(llvm_ir.len());
    compile_llvm_ir_to_hsaco_with_opt(llvm_ir, target, opt_flag, llc_flag)
}

fn should_run_cdna_mfma_asm_sched(llvm_ir: &str, target: IsaTarget, has_llvm_mc: bool) -> bool {
    has_llvm_mc
        && target.is_cdna()
        && llvm_ir.contains("@llvm.amdgcn.mfma.")
        && std::env::var("AMDA_DISABLE_ASM_SCHED").as_deref() != Ok("1")
}

/// Compiles `llvm_ir` to an AMDGPU HSACO ELF64 shared object with explicit `opt` / `llc` levels.
pub fn compile_llvm_ir_to_hsaco_with_opt(
    llvm_ir: &str,
    target: IsaTarget,
    opt_flag: &str,
    llc_flag: &str,
) -> Result<Vec<u8>, CompileError> {
    let tools = LlvmToolchain::discover();
    let llc = tools.llc.ok_or_else(|| {
        CompileError::LoweringError("llc not found in AMDA_LLC or PATH".to_owned())
    })?;
    let lld = tools.lld.ok_or_else(|| {
        CompileError::LoweringError("ld.lld not found in AMDA_LLD or PATH".to_owned())
    })?;

    let tmp = TempDirGuard::create("llc")?;
    let ll_path = tmp.path().join("kernel.ll");
    let opt_bc_path = tmp.path().join("kernel.opt.bc");
    let asm_path = tmp.path().join("kernel.s");
    let obj_path = tmp.path().join("kernel.o");
    let hsaco_path = tmp.path().join("kernel.hsaco");

    fs::write(&ll_path, for_llvm(&llc, tools.opt.as_deref(), llvm_ir).as_ref())
        .map_err(|e| CompileError::CacheIo(format!("write temp LLVM IR: {e}")))?;

    let mcpu = format!("-mcpu={}", target.as_str());
    let llc_input = if let Some(opt) = tools.opt {
        let opt_out = Command::new(&opt)
            .args(["-mtriple=amdgcn-amd-amdhsa", &mcpu, opt_flag])
            .arg(&ll_path)
            .arg("-o")
            .arg(&opt_bc_path)
            .output()
            .map_err(|e| CompileError::LoweringError(format!("failed to execute opt: {e}")))?;
        if !opt_out.status.success() {
            return Err(CompileError::LoweringError(format!(
                "opt failed ({}): {}",
                opt_out.status,
                String::from_utf8_lossy(&opt_out.stderr)
            )));
        }
        opt_bc_path
    } else {
        ll_path
    };

    let mut assembled_with_sched = false;
    if let Some(llvm_mc) = tools.llvm_mc.as_deref() {
        if should_run_cdna_mfma_asm_sched(llvm_ir, target, true) {
            if let Ok(asm_out) = Command::new(&llc)
                .args(["-march=amdgcn", &mcpu, "-filetype=asm", llc_flag])
                .arg(&llc_input)
                .arg("-o")
                .arg(&asm_path)
                .output()
            {
                if asm_out.status.success() {
                    if let Ok(asm_text) = fs::read_to_string(&asm_path) {
                        let (opt_asm, _) = crate::amda_sched::optimize_cdna_mfma_asm(&asm_text);
                        if assemble_amdgpu_asm_with_tool(llvm_mc, &opt_asm, target, &obj_path)
                            .is_ok()
                        {
                            assembled_with_sched = true;
                        }
                    }
                }
            }
        }
    }

    if !assembled_with_sched {
        let llc_out = Command::new(&llc)
            .args(["-march=amdgcn", &mcpu, "-filetype=obj", llc_flag])
            .arg(&llc_input)
            .arg("-o")
            .arg(&obj_path)
            .output()
            .map_err(|e| CompileError::LoweringError(format!("failed to execute llc: {e}")))?;
        if !llc_out.status.success() {
            return Err(CompileError::LoweringError(format!(
                "llc failed ({}): {}",
                llc_out.status,
                String::from_utf8_lossy(&llc_out.stderr)
            )));
        }
    }

    let lld_out = Command::new(&lld)
        .args(["-shared"])
        .arg(&obj_path)
        .arg("-o")
        .arg(&hsaco_path)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute ld.lld: {e}")))?;
    if !lld_out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "ld.lld failed ({}): {}",
            lld_out.status,
            String::from_utf8_lossy(&lld_out.stderr)
        )));
    }

    fs::read(&hsaco_path)
        .map_err(|e| CompileError::CacheIo(format!("read linked HSACO: {e}")))
}

/// Disassembles an HSACO binary with `llvm-objdump` if installed on the host.
/// Returns `Ok(None)` when `llvm-objdump` is not present, or when it cannot decode an HSACO
/// linked by a newer LLVM major version.
pub fn disassemble_hsaco_with_objdump(
    hsaco: &[u8],
    target: IsaTarget,
) -> Result<Option<String>, CompileError> {
    let tools = LlvmToolchain::discover();
    let Some(objdump) = tools.objdump else {
        return Ok(None);
    };

    let tmp = TempDirGuard::create("objdump")?;
    let hsaco_path = tmp.path().join("kernel.hsaco");
    fs::write(&hsaco_path, hsaco)
        .map_err(|e| CompileError::CacheIo(format!("write temp HSACO: {e}")))?;

    let text = run_objdump(&objdump, &hsaco_path, target, &[])?;
    if disassembly_is_valid(&text) {
        return Ok(Some(text));
    }
    let mut failure = text;
    if target.is_gfx11_family() || target.is_gfx12_family() {
        if let Ok(true16_text) =
            run_objdump(&objdump, &hsaco_path, target, &["--mattr=+real-true16"])
        {
            if disassembly_is_valid(&true16_text) {
                return Ok(Some(true16_text));
            }
            failure = true16_text;
        }
    }
    if let (Some(tool), Some(producer)) = (
        objdump_llvm_major(&objdump),
        newest_llvm_major(&String::from_utf8_lossy(hsaco), &["LLD ", "clang version "]),
    ) {
        // An older decoder can reject valid newer encodings, e.g. LLVM 23's src2 = 0x80.
        if tool < producer {
            return Ok(None);
        }
    }
    Err(CompileError::LoweringError(format_objdump_failure(
        target, &failure,
    )))
}

/// Kernel attribute that makes the hardware flush f32 subnormals, in the
/// spelling understood up to LLVM 22. See [`for_llvm`].
pub(crate) const FLUSH_F32_DENORMALS_ATTR: &str =
    "\"denormal-fp-math-f32\"=\"preserve-sign,preserve-sign\" ";
const FLUSH_F32_DENORMALS_FPENV: &str = "denormal_fpenv(float: preservesign) ";
const LDS_MMRA_ANNOTATION: &str = ", !mmra !{!\"amdgpu-synchronize-as\", !\"local\"}";

/// Strips `!mmra` metadata annotations from `llvm_ir` for older LLVM toolchains (`<= 18.x`)
/// whose `LLParser` / `Verifier` does not support Memory Model Relaxation Annotations.
pub(crate) fn strip_unsupported_mmra(llvm_ir: &str) -> String {
    llvm_ir.replace(LDS_MMRA_ANNOTATION, "")
}

/// Adapts textual LLVM IR to the installed `opt` / `llc` release:
/// - LLVM 23+ replaced `"denormal-fp-math-f32"` with `denormal_fpenv`.
/// - LLVM <= 18 toolchains that reject `!mmra` metadata drop `, !mmra !{...}` cleanly.
fn for_llvm<'a>(llc: &Path, opt: Option<&Path>, llvm_ir: &'a str) -> Cow<'a, str> {
    let mut out = Cow::Borrowed(llvm_ir);
    if out.contains(FLUSH_F32_DENORMALS_ATTR)
        && llc_has_denormal_fpenv(llc)
        && opt.is_none_or(opt_has_denormal_fpenv)
    {
        out = Cow::Owned(out.replace(FLUSH_F32_DENORMALS_ATTR, FLUSH_F32_DENORMALS_FPENV));
    }
    if out.contains(LDS_MMRA_ANNOTATION)
        && (!llc_has_mmra(llc) || opt.is_some_and(|o| !opt_has_mmra(o)))
    {
        out = Cow::Owned(strip_unsupported_mmra(&out));
    }
    out
}

fn probe_llvm_ir_parser(tool: &Path, args: &[&str], probe: &str) -> bool {
    (|| {
        let mut child = Command::new(tool)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let _ = child.stdin.take()?.write_all(probe.as_bytes());
        Some(child.wait().ok()?.success())
    })()
    .unwrap_or(false)
}

fn llc_has_denormal_fpenv(llc: &Path) -> bool {
    static KNOWN: Mutex<BTreeMap<PathBuf, bool>> = Mutex::new(BTreeMap::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&has) = known.get(llc) {
        return has;
    }
    let probe = format!("define void @f() {FLUSH_F32_DENORMALS_FPENV}{{\n ret void\n}}\n");
    let has = probe_llvm_ir_parser(
        llc,
        &["-march=amdgcn", "-filetype=null", "-o", "-", "-"],
        &probe,
    );
    known.insert(llc.to_path_buf(), has);
    has
}

fn opt_has_denormal_fpenv(opt: &Path) -> bool {
    static KNOWN: Mutex<BTreeMap<PathBuf, bool>> = Mutex::new(BTreeMap::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&has) = known.get(opt) {
        return has;
    }
    let probe = format!("define void @f() {FLUSH_F32_DENORMALS_FPENV}{{\n ret void\n}}\n");
    let has = probe_llvm_ir_parser(
        opt,
        &["-passes=verify", "-disable-output", "-"],
        &probe,
    );
    known.insert(opt.to_path_buf(), has);
    has
}

fn llc_has_mmra(llc: &Path) -> bool {
    static KNOWN: Mutex<BTreeMap<PathBuf, bool>> = Mutex::new(BTreeMap::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&has) = known.get(llc) {
        return has;
    }
    let probe = format!(
        "define void @f() {{\n  fence syncscope(\"workgroup\") release{LDS_MMRA_ANNOTATION}\n  ret void\n}}\n"
    );
    let has = probe_llvm_ir_parser(
        llc,
        &["-march=amdgcn", "-filetype=null", "-o", "-", "-"],
        &probe,
    );
    known.insert(llc.to_path_buf(), has);
    has
}

fn opt_has_mmra(opt: &Path) -> bool {
    static KNOWN: Mutex<BTreeMap<PathBuf, bool>> = Mutex::new(BTreeMap::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&has) = known.get(opt) {
        return has;
    }
    let probe = format!(
        "define void @f() {{\n  fence syncscope(\"workgroup\") release{LDS_MMRA_ANNOTATION}\n  ret void\n}}\n"
    );
    let has = probe_llvm_ir_parser(
        opt,
        &["-passes=verify", "-disable-output", "-"],
        &probe,
    );
    known.insert(opt.to_path_buf(), has);
    has
}

fn objdump_llvm_major(objdump: &Path) -> Option<u32> {
    let out = Command::new(objdump).arg("--version").output().ok()?;
    newest_llvm_major(&String::from_utf8_lossy(&out.stdout), &["LLVM version "])
}

fn newest_llvm_major(text: &str, markers: &[&str]) -> Option<u32> {
    markers
        .iter()
        .flat_map(|marker| {
            text.match_indices(marker)
                .map(move |(i, _)| i + marker.len())
        })
        .filter_map(|start| {
            let digits = &text[start..];
            let end = digits
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(digits.len());
            digits[..end].parse().ok()
        })
        .max()
}

fn run_objdump(
    objdump: &Path,
    hsaco_path: &Path,
    target: IsaTarget,
    extra_args: &[&str],
) -> Result<String, CompileError> {
    let mcpu = format!("--mcpu={}", target.as_str());
    let out = Command::new(objdump)
        .args(["-d", "--triple=amdgcn-amd-amdhsa", &mcpu])
        .args(extra_args)
        .arg(hsaco_path)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute llvm-objdump: {e}")))?;
    if !out.status.success() {
        return Err(CompileError::LoweringError(format!(
            "llvm-objdump failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn disassembly_is_valid(text: &str) -> bool {
    text.contains("Disassembly of section .text:")
        && !text.contains("<invalid>")
        && !text.contains("invalid instruction")
        && !text.contains(".long 0x")
        && !text.contains("v_illegal")
}

fn format_objdump_failure(target: IsaTarget, text: &str) -> String {
    let mut interesting: Vec<&str> = text
        .lines()
        .filter(|line| {
            line.contains("<invalid>")
                || line.contains("invalid instruction")
                || line.contains(".long 0x")
                || line.contains("v_illegal")
        })
        .take(8)
        .collect();
    if !text.contains("Disassembly of section .text:") && interesting.is_empty() {
        interesting = text.lines().take(8).collect();
    }
    if interesting.is_empty() {
        format!(
            "llvm-objdump reported invalid or undecodable machine instruction on {target}:\n{text}"
        )
    } else {
        format!(
            "llvm-objdump reported invalid or undecodable machine instruction on {target} (missing_text={}):\n{}",
            !text.contains("Disassembly of section .text:"),
            interesting.join("\n")
        )
    }
}

fn find_clang_tool(llc: Option<&std::path::Path>) -> Option<PathBuf> {
    if let Some(p) = env::var_os("AMDA_CLANG").filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(llc_path) = llc {
        if let Some(fname) = llc_path.file_name().and_then(|s| s.to_str()) {
            if let Some(suffix) = fname.strip_prefix("llc") {
                let sibling_versioned = llc_path.with_file_name(format!("clang++{suffix}"));
                if sibling_versioned.is_file() {
                    return Some(sibling_versioned);
                }
            }
        }
        let sibling_clang = llc_path.with_file_name("clang++");
        if sibling_clang.is_file() {
            return Some(sibling_clang);
        }
    }
    find_tool(
        "AMDA_CLANG",
        &[
            "clang++-23",
            "clang++-22",
            "clang++-21",
            "clang++-20",
            "clang++-19",
            "clang++-18",
            "clang++-17",
            "clang++",
        ],
    )
}

fn find_opt_tool(llc: Option<&std::path::Path>) -> Option<PathBuf> {
    if let Some(p) = env::var_os("AMDA_OPT").filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(llc_path) = llc {
        if let Some(fname) = llc_path.file_name().and_then(|s| s.to_str()) {
            if let Some(suffix) = fname.strip_prefix("llc") {
                let sibling_versioned = llc_path.with_file_name(format!("opt{suffix}"));
                if sibling_versioned.is_file() {
                    return Some(sibling_versioned);
                }
            }
        }
        let sibling_opt = llc_path.with_file_name("opt");
        if sibling_opt.is_file() {
            return Some(sibling_opt);
        }
    }
    find_tool(
        "AMDA_OPT",
        &[
            "opt", "opt-23", "opt-22", "opt-21", "opt-20", "opt-19", "opt-18", "opt-17",
        ],
    )
}

fn find_tool(env_var: &str, candidates: &[&str]) -> Option<PathBuf> {
    if let Some(p) = env::var_os(env_var).filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let mut dirs = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !dirs.iter().any(|d| d == &p) {
            dirs.push(p);
        }
    };

    // 1. Optional Tier 1 LLVM Sidecar (`AMDA_SIDECAR_DIR` or `<prefix>/{sidecar,llvm}/bin`)
    if let Some(sidecar) = env::var_os("AMDA_SIDECAR_DIR").filter(|v| !v.is_empty()) {
        let sp = PathBuf::from(sidecar);
        push_unique(sp.join("bin"));
        push_unique(sp);
    }
    for prefix in discover_amda_install_prefixes() {
        push_unique(prefix.join("sidecar").join("bin"));
        push_unique(prefix.join("llvm").join("bin"));
        push_unique(prefix.join("bin"));
    }

    let sidecar_only = env::var("AMDA_DISABLE_SYSTEM_LLVM").as_deref() == Ok("1");

    // 2. User `PATH`
    if !sidecar_only {
        if let Some(path_env) = env::var_os("PATH") {
            for p in env::split_paths(&path_env) {
                push_unique(p);
            }
        }

        // 3. System / distro / Homebrew LLVM locations
        for fixed in [
            "/opt/rocm/llvm/bin",
            "/usr/lib/llvm-23/bin",
            "/usr/lib/llvm-22/bin",
            "/usr/lib/llvm-21/bin",
            "/usr/lib/llvm-20/bin",
            "/usr/lib/llvm-19/bin",
            "/usr/lib/llvm-18/bin",
            "/usr/lib/llvm-17/bin",
            "/opt/homebrew/opt/llvm/bin",
            "/opt/homebrew/opt/lld/bin",
            "/usr/local/opt/llvm/bin",
            "/usr/local/opt/lld/bin",
        ] {
            push_unique(PathBuf::from(fixed));
        }
    }

    for dir in dirs {
        for name in candidates {
            let full = dir.join(name);
            if full.is_file() {
                return Some(full);
            }
        }
    }

    // 4. Pure-Rust toolchain fallback for `ld.lld`: rustup ships an ELF-capable `gcc-ld/ld.lld`
    if env_var == "AMDA_LLD" {
        if let Some(rustup_lld) = find_rustup_lld() {
            return Some(rustup_lld);
        }
    }
    None
}

/// Discovers AMDA distribution prefixes (`<prefix>`) from both `current_exe()` and `/proc/self/maps`
/// (when loaded via `LD_LIBRARY_PATH` / `dlopen` as `libcuda.so.1` or `libcudart.so.12`).
pub fn discover_amda_install_prefixes() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut add_prefix = |p: PathBuf| {
        if !out.iter().any(|existing| existing == &p) {
            out.push(p);
        }
    };

    if let Ok(exe) = env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            add_prefix(bin_dir.to_path_buf());
            if let Some(parent) = bin_dir.parent() {
                add_prefix(parent.to_path_buf());
            }
        }
    }

    if let Ok(maps) = fs::read_to_string("/proc/self/maps") {
        for line in maps.lines() {
            let Some(pos) = line.find('/') else {
                continue;
            };
            let mapped = line[pos..].trim();
            if !(mapped.contains("libamda_")
                || mapped.contains("libcuda.so")
                || mapped.contains("libcudart.so")
                || mapped.contains("libcublas"))
            {
                continue;
            }
            let pb = PathBuf::from(mapped);
            if let Some(lib_dir) = pb.parent() {
                add_prefix(lib_dir.to_path_buf());
                if let Some(parent) = lib_dir.parent() {
                    add_prefix(parent.to_path_buf());
                }
            }
        }
    }
    out
}

fn find_rustup_lld() -> Option<PathBuf> {
    let home = env::var_os("RUSTUP_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".rustup")))?;
    let toolchains = fs::read_dir(home.join("toolchains")).ok()?;
    let mut tc_paths: Vec<PathBuf> = toolchains.flatten().map(|e| e.path()).collect();
    tc_paths.sort();
    // Prefer `stable-*` toolchains first.
    tc_paths.sort_by_key(|p| {
        let is_stable = p
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.starts_with("stable"));
        !is_stable
    });
    for tc in tc_paths {
        let rustlib = tc.join("lib").join("rustlib");
        let Ok(hosts) = fs::read_dir(&rustlib) else {
            continue;
        };
        for host in hosts.flatten() {
            let cand = host.path().join("bin").join("gcc-ld").join("ld.lld");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn objdump_validation_and_failure_summary_handle_true16_and_missing_text() {
        assert!(disassembly_is_valid(
            "Disassembly of section .text:\n0000000000000000 <k>:\n\ts_endpgm\n"
        ));
        assert!(!disassembly_is_valid("no text section header\n\ts_endpgm\n"));
        assert!(!disassembly_is_valid(
            "Disassembly of section .text:\n\t<invalid>\n"
        ));
        assert!(!disassembly_is_valid(
            "Disassembly of section .text:\n\t.long 0x12345678\n"
        ));
        assert!(!disassembly_is_valid(
            "Disassembly of section .text:\n\tv_illegal\n"
        ));

        let missing_msg = format_objdump_failure(IsaTarget::Gfx1100, "empty output\n");
        assert!(missing_msg.contains("gfx1100"));
        assert!(missing_msg.contains("missing_text=true"));

        let invalid_msg = format_objdump_failure(
            IsaTarget::Gfx1201,
            "Disassembly of section .text:\n\t.long 0xdeadbeef\n\tv_illegal\n",
        );
        assert!(invalid_msg.contains("gfx1201"));
        assert!(invalid_msg.contains("missing_text=false"));
        assert!(invalid_msg.contains(".long 0xdeadbeef"));
        assert!(invalid_msg.contains("v_illegal"));
    }

    #[test]
    fn llvm_major_parsing_picks_newest_producer_and_objdump_version() {
        let comment = "\0AMD clang version 22.0.0git (https://github.com/ROCm/llvm-project)\0\
                       Linker: LLD 23.1.8 (https://github.com/llvm/llvm-project 8bd1f7f)\0";
        assert_eq!(
            newest_llvm_major(comment, &["LLD ", "clang version "]),
            Some(23)
        );
        assert_eq!(
            newest_llvm_major(
                "LLVM (http://llvm.org/):\n  LLVM version 22.0.0git\n",
                &["LLVM version "]
            ),
            Some(22)
        );
        assert_eq!(newest_llvm_major("LLD ", &["LLD "]), None);
        assert_eq!(newest_llvm_major("no producer", &["LLD "]), None);
    }

    #[test]
    fn links_llvm_ir_and_amdgpu_asm_into_single_hsaco() {
        let _env_lock = read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1")
            || !tc.has_codegen_tools()
            || !tc.has_asm_tools()
        {
            return;
        }
        let ir = "\
target triple = \"amdgcn-amd-amdhsa\"
define amdgpu_kernel void @ir_noop(ptr addrspace(1) %out) {
  store float 1.0, ptr addrspace(1) %out, align 4
  ret void
}
";
        let asm = "\
.amdgcn_target \"amdgcn-amd-amdhsa--gfx942\"
.text
.globl asm_noop
.p2align 8
.type asm_noop,@function
asm_noop:
  s_endpgm
.Lfunc_end0:
  .size asm_noop, .Lfunc_end0-asm_noop

.rodata
.p2align 6
.amdhsa_kernel asm_noop
  .amdhsa_group_segment_fixed_size 0
  .amdhsa_private_segment_fixed_size 0
  .amdhsa_kernarg_size 8
  .amdhsa_user_sgpr_count 2
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 1
  .amdhsa_system_sgpr_workgroup_id_z 1
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_next_free_vgpr 8
  .amdhsa_accum_offset 8
  .amdhsa_next_free_sgpr 16
  .amdhsa_reserve_vcc 1
  .amdhsa_ieee_mode 1
  .amdhsa_dx10_clamp 1
.end_amdhsa_kernel
";
        let raw_hsaco = compile_llvm_ir_and_asm_to_hsaco(ir, &[("asm_noop", asm)], IsaTarget::Gfx942)
            .expect("compile_llvm_ir_and_asm_to_hsaco must succeed");
        let metas = vec![
            amda_elf::KernelMetadata {
                name: "ir_noop".to_owned(),
                symbol: "ir_noop.kd".to_owned(),
                kernarg_segment_size: 8,
                group_segment_fixed_size: 0,
                private_segment_fixed_size: 0,
                wavefront_size: 64,
                max_flat_workgroup_size: 256,
                args: vec![amda_elf::KernelArgMetadata {
                    name: "out".to_owned(),
                    offset: 0,
                    size: 8,
                    value_kind: amda_elf::ValueKind::GlobalBuffer,
                }],
            },
            amda_elf::KernelMetadata {
                name: "asm_noop".to_owned(),
                symbol: "asm_noop.kd".to_owned(),
                kernarg_segment_size: 8,
                group_segment_fixed_size: 0,
                private_segment_fixed_size: 0,
                wavefront_size: 64,
                max_flat_workgroup_size: 256,
                args: vec![amda_elf::KernelArgMetadata {
                    name: "out".to_owned(),
                    offset: 0,
                    size: 8,
                    value_kind: amda_elf::ValueKind::GlobalBuffer,
                }],
            },
        ];
        let hsaco = amda_elf::append_amda_sections_to_hsaco(&raw_hsaco, &metas, None)
            .expect("append_amda_sections_to_hsaco must succeed");
        let parsed = amda_elf::parse_hsaco(&hsaco).expect("HSACO must parse");
        assert_eq!(parsed.isa, IsaTarget::Gfx942);
        assert!(parsed.kernels.iter().any(|k| k.name == "ir_noop"));
        assert!(parsed.kernels.iter().any(|k| k.name == "asm_noop"));
        assert_eq!(parsed.kernel_descriptors.len(), 2);
        for k in &parsed.kernels {
            assert_eq!(k.private_segment_fixed_size, 0);
        }
        let dis = disassemble_hsaco_with_objdump(&hsaco, IsaTarget::Gfx942)
            .expect("objdump must succeed");
        assert!(dis.is_some());
    }

    #[test]
    fn strip_unsupported_mmra_preserves_valid_workgroup_fence_ir() {
        let ir = "\
target triple = \"amdgcn-amd-amdhsa\"
@lds_buf = internal unnamed_addr addrspace(3) global [64 x float] undef, align 16
declare void @llvm.amdgcn.s.barrier()
define amdgpu_kernel void @mmra_test(ptr addrspace(1) %out) {
  store float 2.5, ptr addrspace(3) @lds_buf, align 4
  fence syncscope(\"workgroup\") release, !mmra !{!\"amdgpu-synchronize-as\", !\"local\"}
  call void @llvm.amdgcn.s.barrier()
  fence syncscope(\"workgroup\") acquire, !mmra !{!\"amdgpu-synchronize-as\", !\"local\"}
  %v = load float, ptr addrspace(3) @lds_buf, align 4
  store float %v, ptr addrspace(1) %out, align 4
  ret void
}
";
        let stripped = strip_unsupported_mmra(ir);
        assert!(!stripped.contains("!mmra"));
        assert!(stripped.contains("fence syncscope(\"workgroup\") release\n"));
        assert!(stripped.contains("fence syncscope(\"workgroup\") acquire\n"));

        let _env_lock = read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1")
            || !tc.has_codegen_tools()
        {
            return;
        }
        let hsaco = compile_llvm_ir_to_hsaco(&stripped, IsaTarget::Gfx1101)
            .expect("stripped workgroup fence IR must compile cleanly on gfx1101");
        assert!(!hsaco.is_empty());
    }

    #[test]
    fn llvm_opt_flags_scales_down_for_mega_kernels() {
        assert_eq!(llvm_opt_flags(1024 * 1024), ("-O3", "-O3"));
        assert_eq!(llvm_opt_flags(20 * 1024 * 1024), ("-O2", "-O3"));
        assert_eq!(llvm_opt_flags(28 * 1024 * 1024), ("-O2", "-O2"));
        assert_eq!(llvm_opt_flags(40 * 1024 * 1024), ("-O1", "-O1"));
    }
}
