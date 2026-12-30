//! Pure-Rust NVVM-IR -> AMDGPU COv5 `.hsaco` and UTF-8 PTX compiler for Numba-CUDA
//! (`numba.cuda` & `numba-cuda 0.30+`).
//!
//! Handles `llvmlite` LLVM 14/15 typed-pointer NVVM IR (`float*`, `i8 addrspace(3)*`,
//! `{...}*`, `void (...)*`, `.p0i8` intrinsic suffixes) on modern LLVM 18-22 `opt`/`llc`/`ld.lld`:
//! - Normalizes typed pointers to opaque `ptr` / `ptr addrspace(N)` (preserving address space).
//! - Rewrites `alloca` to `addrspace(5)` + `addrspacecast ... to ptr` for AMDGPU `-A5`.
//! - Promotes `!nvvm.annotations` kernels to `amdgpu_kernel` with flat work-group attributes.
//! - Lowers NVVM special-register, barrier, membar, shuffle, vote, atomic, and math intrinsics.
//! - Emits self-contained zero-`libm` pure-IR implementations for common `@__nv_*` libdevice ops.
//! - Rejects inline PTX (`asm`) and unknown `@__nv_*` symbols cleanly so callers fall back to PTX.

use crate::cache::{
    acquire_single_flight_lock, is_plausible_elf64_hsaco, sha256, to_hex, write_bytes_atomic,
};
use crate::error::CompileError;
use crate::llvm_toolchain::LlvmToolchain;
use amda_elf::{parse_hsaco, IsaTarget};
use std::collections::{BTreeSet, HashSet};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NVVM_TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

const AMDGPU_COV5_DATALAYOUT: &str = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9";
const NVPTX64_DATALAYOUT: &str =
    "e-i64:64-i128:128-v16:16-v32:32-n16:32:64";

struct NvvmTempDir(PathBuf);

impl NvvmTempDir {
    fn create(prefix: &str) -> Result<Self, CompileError> {
        let id = NVVM_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("amda_{prefix}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&dir)
            .map_err(|e| CompileError::CacheIo(format!("create temp dir: {e}")))?;
        Ok(Self(dir))
    }
}

impl Drop for NvvmTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn nvvm_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = env::var_os("AMDA_CACHE_DIR").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(dir).join("nvvm"));
    }
    if let Some(xdg) = env::var_os("XDG_CACHE_HOME").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(xdg).join("amda/nvvm"));
    }
    env::var_os("HOME")
        .filter(|s| !s.is_empty())
        .map(|h| PathBuf::from(h).join(".cache/amda/nvvm"))
}

/// Returns `true` when `ir` contains inline assembly (`call ... asm ...`) outside comments.
pub fn nvvm_ir_has_inline_asm(ir: &str) -> bool {
    for line in ir.lines() {
        let code = strip_ir_comment(line);
        if (code.contains("call ") || code.contains("invoke ")) && contains_word(code, "asm") {
            return true;
        }
    }
    false
}

fn strip_ir_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b';' {
            return &line[..i];
        }
    }
    line
}

fn contains_word(haystack: &str, word: &str) -> bool {
    let mut rest = haystack;
    while let Some(pos) = rest.find(word) {
        let before_ok = rest[..pos]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'));
        let after = &rest[pos + word.len()..];
        let after_ok = after
            .chars()
            .next()
            .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'));
        if before_ok && after_ok {
            return true;
        }
        rest = &rest[pos + word.len()..];
    }
    false
}

fn is_type_atom_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'%')
}

fn parse_trailing_addrspace(bytes: &[u8], star_pos: usize) -> (Option<u32>, usize) {
    // Walk backwards over ASCII whitespace before `*` checking for `addrspace(N)`.
    let mut end = star_pos;
    while end > 0 && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    if end == 0 || bytes[end - 1] != b')' {
        return (None, end);
    }
    let Some(open_rel) = bytes[..end].iter().rposition(|&b| b == b'(') else {
        return (None, end);
    };
    let num_slice = std::str::from_utf8(&bytes[open_rel + 1..end - 1]).unwrap_or("");
    let Ok(as_num) = num_slice.trim().parse::<u32>() else {
        return (None, end);
    };
    let mut kw_end = open_rel;
    while kw_end > 0 && bytes[kw_end - 1].is_ascii_whitespace() {
        kw_end -= 1;
    }
    let kw = b"addrspace";
    if kw_end >= kw.len() && &bytes[kw_end - kw.len()..kw_end] == kw {
        let mut type_end = kw_end - kw.len();
        while type_end > 0 && bytes[type_end - 1].is_ascii_whitespace() {
            type_end -= 1;
        }
        let before_kw = if kw_end > kw.len() {
            bytes[kw_end - kw.len() - 1]
        } else {
            b' '
        };
        if !before_kw.is_ascii_alphanumeric() && before_kw != b'_' {
            return (Some(as_num), type_end);
        }
    }
    (None, end)
}

fn find_pointee_type_start(bytes: &[u8], type_end: usize) -> Option<usize> {
    if type_end == 0 {
        return None;
    }
    let last = bytes[type_end - 1];
    if matches!(last, b')' | b'}' | b']' | b'>') {
        let (open_ch, close_ch) = match last {
            b')' => (b'(', b')'),
            b'}' => (b'{', b'}'),
            b']' => (b'[', b']'),
            b'>' => (b'<', b'>'),
            _ => unreachable!(),
        };
        let mut depth = 0i32;
        let mut idx = type_end;
        while idx > 0 {
            idx -= 1;
            if bytes[idx] == close_ch {
                depth += 1;
            } else if bytes[idx] == open_ch {
                depth -= 1;
                if depth == 0 {
                    // For `<...>` or `{...}` check if preceded by `%struct.Foo`? No, LLVM uses either.
                    // Handle packed struct `<{ ... }>*`.
                    if open_ch == b'{' && idx > 0 && bytes[idx - 1] == b'<' {
                        return Some(idx - 1);
                    }
                    // For function pointer `ret (args...)*`, walk backwards over the return type too.
                    if open_ch == b'(' {
                        let mut ret_end = idx;
                        while ret_end > 0 && bytes[ret_end - 1].is_ascii_whitespace() {
                            ret_end -= 1;
                        }
                        if ret_end > 0 {
                            let (ret_as, inner_end) = if bytes[ret_end - 1] == b'*' {
                                (None, ret_end)
                            } else {
                                parse_trailing_addrspace(bytes, ret_end)
                            };
                            let _ = ret_as;
                            let mut r = inner_end;
                            while r > 0 && bytes[r - 1] == b'*' {
                                r -= 1;
                            }
                            if r > 0 && is_type_atom_byte(bytes[r - 1]) {
                                if let Some(ret_start) = find_pointee_type_start(bytes, r) {
                                    // Guard against treating `call void (args)*` keyword as return type.
                                    let tok = &bytes[ret_start..r];
                                    if !matches!(
                                        tok,
                                        b"call"
                                            | b"invoke"
                                            | b"bitcast"
                                            | b"inttoptr"
                                            | b"ptrtoint"
                                            | b"addrspacecast"
                                            | b"to"
                                    ) {
                                        return Some(ret_start);
                                    }
                                }
                            } else if r > 0 && matches!(bytes[r - 1], b'}' | b']' | b'>' | b')') {
                                if let Some(ret_start) = find_pointee_type_start(bytes, r) {
                                    return Some(ret_start);
                                }
                            }
                        }
                    }
                    return Some(idx);
                }
            }
        }
        return None;
    }

    if is_type_atom_byte(last) {
        let mut idx = type_end;
        while idx > 0 && is_type_atom_byte(bytes[idx - 1]) {
            idx -= 1;
        }
        // Handle quoted identifier types like `%"my.struct"*`.
        if idx > 0 && bytes[idx - 1] == b'"' {
            let mut q = idx - 1;
            while q > 0 && bytes[q - 1] != b'"' {
                q -= 1;
            }
            if q >= 2 && bytes[q - 2] == b'%' {
                return Some(q - 2);
            }
        }
        return Some(idx);
    }

    None
}

fn replace_typed_pointers_in_code(code: &str) -> String {
    let mut s = code.to_owned();
    // Repeatedly collapse the innermost typed pointer `<T> [addrspace(N)]*` until fixed point.
    // This handles multi-level pointers (`float**`), pointers inside structs/arrays/signatures,
    // and `addrspace(3)` pointers cleanly while leaving strings and comments untouched.
    for _ in 0..32 {
        let bytes = s.as_bytes();
        let mut out = String::with_capacity(s.len());
        let mut in_str = false;
        let mut escaped = false;
        let mut changed = false;
        let mut i = 0usize;

        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                out.push(b as char);
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            if b == b'"' {
                in_str = true;
                out.push('"');
                i += 1;
                continue;
            }
            if b == b';' {
                out.push_str(&s[i..]);
                break;
            }
            if b == b'*' {
                let out_bytes = out.as_bytes();
                let (as_num, type_end) = parse_trailing_addrspace(out_bytes, out_bytes.len());
                if let Some(start) = find_pointee_type_start(out_bytes, type_end) {
                    let repl = match as_num {
                        Some(0) | None => "ptr".to_owned(),
                        Some(n) => format!("ptr addrspace({n})"),
                    };
                    // Avoid infinite loop if token already became `ptr` with trailing `*` (e.g. `ptr*`).
                    out.truncate(start);
                    out.push_str(&repl);
                    changed = true;
                    i += 1;
                    continue;
                }
            }
            out.push(b as char);
            i += 1;
        }
        s = out;
        if !changed {
            break;
        }
    }
    s
}

fn normalize_opaque_intrinsic_suffixes(code: &str) -> String {
    let mut s = code.to_owned();
    for (old, new) in [
        (".p0i8", ".p0"),
        (".p1i8", ".p1"),
        (".p2i8", ".p2"),
        (".p3i8", ".p3"),
        (".p4i8", ".p4"),
        (".p5i8", ".p5"),
        (".p0i16", ".p0"),
        (".p0i32", ".p0"),
        (".p0i64", ".p0"),
        (".p1i32", ".p1"),
        (".p3i32", ".p3"),
        (".p5i32", ".p5"),
    ] {
        if s.contains(old) {
            s = s.replace(old, new);
        }
    }
    s
}

/// Converts LLVM 14/15 typed-pointer NVVM IR (as emitted by `llvmlite`) into opaque-pointer
/// LLVM 18-22 IR while keeping address spaces (`addrspace(1|3|4|5)`) intact.
pub fn normalize_typed_pointers_to_opaque(ir: &str) -> String {
    let mut out = String::with_capacity(ir.len());
    for line in ir.lines() {
        let code = strip_ir_comment(line);
        let comment = &line[code.len()..];
        let trimmed = code.trim_start();
        // Skip metadata string lines where `*` might appear inside debug info? Still safe because
        // `replace_typed_pointers_in_code` ignores quoted strings.
        let mut norm = replace_typed_pointers_in_code(code);
        norm = normalize_opaque_intrinsic_suffixes(&norm);
        // Normalize `load`/`store` legacy metadata syntax if any `ptr addrspace(N)` lost space.
        if trimmed.starts_with("attributes #") {
            // Strip legacy LLVM 7-15 attributes rejected by LLVM 18-22 if present.
            for legacy in ["\"no-frame-pointer-elim\"", "\"unsafe-fp-math\""] {
                if let Some(pos) = norm.find(legacy) {
                    // Leave valid key-value attributes untouched; only known syntax breaks stripped.
                    let _ = pos;
                }
            }
        }
        out.push_str(&norm);
        out.push_str(comment);
        out.push('\n');
    }
    out
}

fn brace_delta_ignoring_comments_and_strings(line: &str) -> i32 {
    let mut delta = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for ch in line.chars() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            ';' => break,
            '"' => in_str = true,
            '{' => delta += 1,
            '}' => delta -= 1,
            _ => {}
        }
    }
    delta
}

/// Joins one or more NVVM IR modules cleanly, dropping duplicate `target datalayout`,
/// `target triple`, `declare` lines, and duplicate `define` function blocks by name.
pub fn join_nvvm_ir_modules(modules: &[&str]) -> String {
    let mut out = String::new();
    let mut seen_decls = HashSet::new();
    let mut seen_defs = HashSet::new();
    let mut saw_layout = false;
    let mut saw_triple = false;
    let mut skip_brace_depth: i32 = 0;
    let mut skipping_def = false;
    for m in modules {
        for line in m.lines() {
            if skipping_def {
                skip_brace_depth += brace_delta_ignoring_comments_and_strings(line);
                if skip_brace_depth <= 0 {
                    skipping_def = false;
                    skip_brace_depth = 0;
                }
                continue;
            }
            let trimmed = line.trim();
            if trimmed.starts_with("target datalayout") {
                if saw_layout {
                    continue;
                }
                saw_layout = true;
            } else if trimmed.starts_with("target triple") {
                if saw_triple {
                    continue;
                }
                saw_triple = true;
            } else if trimmed.starts_with("declare ") && !seen_decls.insert(trimmed.to_owned()) {
                continue;
            } else if trimmed.starts_with("define ") {
                if let Some(fn_name) = extract_defined_func_name(trimmed) {
                    if !seen_defs.insert(fn_name) {
                        let d = brace_delta_ignoring_comments_and_strings(line);
                        if d > 0 {
                            skipping_def = true;
                            skip_brace_depth = d;
                        }
                        continue;
                    }
                }
            }
            out.push_str(line);
            out.push('\n');
        }
        skipping_def = false;
        skip_brace_depth = 0;
    }
    out
}

fn replace_target_header(ir: &str, datalayout: &str, triple: &str) -> String {
    let mut out = String::with_capacity(ir.len() + 128);
    out.push_str(&format!("target datalayout = \"{datalayout}\"\n"));
    out.push_str(&format!("target triple = \"{triple}\"\n"));
    for line in ir.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("target datalayout") || trimmed.starts_with("target triple") {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn link_nvvm_ir_modules(
    modules: &[&str],
    unified_datalayout: &str,
    unified_triple: &str,
) -> Result<String, CompileError> {
    if modules.len() <= 1 {
        let joined = join_nvvm_ir_modules(modules);
        return Ok(normalize_typed_pointers_to_opaque(&joined));
    }
    let tools = LlvmToolchain::discover();
    let Some(llvm_link) = tools.llvm_link else {
        let joined = join_nvvm_ir_modules(modules);
        return Ok(normalize_typed_pointers_to_opaque(&joined));
    };

    let tmp = NvvmTempDir::create("nvvm_link")?;
    let mut cmd = Command::new(&llvm_link);
    cmd.arg("-S");
    for (idx, m) in modules.iter().enumerate() {
        let opaque = normalize_typed_pointers_to_opaque(m);
        let unified = replace_target_header(&opaque, unified_datalayout, unified_triple);
        let path = tmp.0.join(format!("mod_{idx}.ll"));
        fs::write(&path, unified.as_bytes())
            .map_err(|e| CompileError::CacheIo(format!("write NVVM link input {idx}: {e}")))?;
        cmd.arg(&path);
    }
    let linked_path = tmp.0.join("linked.ll");
    cmd.arg("-o").arg(&linked_path);
    let res = cmd
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute llvm-link: {e}")))?;
    if !res.status.success() {
        return Err(CompileError::LoweringError(format!(
            "llvm-link failed on NVVM IR modules ({}):\n{}",
            res.status,
            String::from_utf8_lossy(&res.stderr)
        )));
    }
    fs::read_to_string(&linked_path)
        .map_err(|e| CompileError::CacheIo(format!("read linked NVVM IR: {e}")))
}

fn parse_nvvm_kernel_names(ir: &str) -> BTreeSet<String> {
    let mut kernel_md_ids = HashSet::new();
    let mut kernels = BTreeSet::new();
    // Pass 1: collect `!N = !{... @kernel_name, !"kernel", i32 1}` definitions.
    let mut md_defs = std::collections::HashMap::new();
    for line in ir.lines() {
        let trimmed = strip_ir_comment(line).trim();
        if let Some(rest) = trimmed.strip_prefix('!') {
            if let Some((lhs, rhs)) = rest.split_once('=') {
                let lhs_t = lhs.trim();
                let rhs_t = rhs.trim();
                if lhs_t == "nvvm.annotations" {
                    // Extract `!123` references inside `!{!0, !1, ...}`.
                    let mut scan = rhs_t;
                    while let Some(pos) = scan.find('!') {
                        let tail = &scan[pos + 1..];
                        let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
                        if !digits.is_empty() {
                            kernel_md_ids.insert(digits);
                            scan = &tail[tail.find(|c: char| !c.is_ascii_digit()).unwrap_or(tail.len())..];
                        } else {
                            scan = tail;
                        }
                    }
                } else if lhs_t.chars().all(|c| c.is_ascii_digit()) && !lhs_t.is_empty() {
                    md_defs.insert(lhs_t.to_owned(), rhs_t.to_owned());
                }
            }
        }
    }
    for id in kernel_md_ids {
        if let Some(def) = md_defs.get(&id) {
            if def.contains("!\"kernel\"") && def.contains("i32 1") {
                if let Some(at_pos) = def.find('@') {
                    let after = &def[at_pos + 1..];
                    let name: String = if let Some(q) = after.strip_prefix('"') {
                        q.chars().take_while(|&c| c != '"').collect()
                    } else {
                        after
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$'))
                            .collect()
                    };
                    if !name.is_empty() {
                        kernels.insert(name);
                    }
                }
            }
        }
    }
    kernels
}

fn extract_defined_func_name(trimmed: &str) -> Option<String> {
    if !trimmed.starts_with("define ") {
        return None;
    }
    let at_pos = trimmed.find('@')?;
    let after = &trimmed[at_pos + 1..];
    let name: String = if let Some(q) = after.strip_prefix('"') {
        q.chars().take_while(|&c| c != '"').collect()
    } else {
        after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$'))
            .collect()
    };
    (!name.is_empty()).then_some(name)
}

fn extract_declared_symbol_name(trimmed: &str) -> Option<String> {
    if !trimmed.starts_with("declare ") {
        return None;
    }
    let at_pos = trimmed.find('@')?;
    let after = &trimmed[at_pos + 1..];
    let name: String = if let Some(q) = after.strip_prefix('"') {
        q.chars().take_while(|&c| c != '"').collect()
    } else {
        after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$'))
            .collect()
    };
    (!name.is_empty()).then_some(name)
}

fn rewrite_alloca_to_as5(line: &str) -> String {
    let code = strip_ir_comment(line);
    let comment = &line[code.len()..];
    let trimmed = code.trim();
    if !trimmed.contains("= alloca ") || trimmed.contains("addrspace(") {
        return line.to_owned();
    }
    let Some((lhs_raw, rhs_raw)) = code.split_once('=') else {
        return line.to_owned();
    };
    let lhs = lhs_raw.trim();
    if !lhs.starts_with('%') {
        return line.to_owned();
    }
    let indent_len = code.len() - code.trim_start().len();
    let indent = &code[..indent_len];
    let rhs = rhs_raw.trim();
    // In LLVM IR syntax `addrspace(5)` follows `, align N` and precedes any trailing metadata `, !tag`.
    let new_rhs = if let Some(md_pos) = rhs.find(", !") {
        format!("{}, addrspace(5){}", &rhs[..md_pos], &rhs[md_pos..])
    } else {
        format!("{rhs}, addrspace(5)")
    };
    let as5_lhs = if let Some(inner) = lhs.strip_prefix("%\"").and_then(|s| s.strip_suffix('"')) {
        format!("%\"{inner}.amda_as5\"")
    } else {
        format!("{lhs}.amda_as5")
    };
    format!(
        "{indent}{as5_lhs} = {new_rhs}{comment}\n{indent}{lhs} = addrspacecast ptr addrspace(5) {as5_lhs} to ptr\n"
    )
}

fn nvvm_intrinsic_body(name: &str, target: IsaTarget) -> Option<(&'static str, String)> {
    let wave_size = target.native_wave_size();
    let body = match name {
        "llvm.nvvm.read.ptx.sreg.tid.x" => (
            "__amda_nvvm_tid_x",
            "define internal i32 @__amda_nvvm_tid_x() alwaysinline {\n  %r = call i32 @llvm.amdgcn.workitem.id.x()\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.tid.y" => (
            "__amda_nvvm_tid_y",
            "define internal i32 @__amda_nvvm_tid_y() alwaysinline {\n  %r = call i32 @llvm.amdgcn.workitem.id.y()\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.tid.z" => (
            "__amda_nvvm_tid_z",
            "define internal i32 @__amda_nvvm_tid_z() alwaysinline {\n  %r = call i32 @llvm.amdgcn.workitem.id.z()\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.ctaid.x" => (
            "__amda_nvvm_ctaid_x",
            "define internal i32 @__amda_nvvm_ctaid_x() alwaysinline {\n  %r = call i32 @llvm.amdgcn.workgroup.id.x()\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.ctaid.y" => (
            "__amda_nvvm_ctaid_y",
            "define internal i32 @__amda_nvvm_ctaid_y() alwaysinline {\n  %r = call i32 @llvm.amdgcn.workgroup.id.y()\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.ctaid.z" => (
            "__amda_nvvm_ctaid_z",
            "define internal i32 @__amda_nvvm_ctaid_z() alwaysinline {\n  %r = call i32 @llvm.amdgcn.workgroup.id.z()\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.ntid.x" => (
            "__amda_nvvm_ntid_x",
            "define internal i32 @__amda_nvvm_ntid_x() alwaysinline {\n  %dp = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()\n  %p = getelementptr inbounds i8, ptr addrspace(4) %dp, i64 4\n  %v = load i16, ptr addrspace(4) %p, align 2\n  %r = zext i16 %v to i32\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.ntid.y" => (
            "__amda_nvvm_ntid_y",
            "define internal i32 @__amda_nvvm_ntid_y() alwaysinline {\n  %dp = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()\n  %p = getelementptr inbounds i8, ptr addrspace(4) %dp, i64 6\n  %v = load i16, ptr addrspace(4) %p, align 2\n  %r = zext i16 %v to i32\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.ntid.z" => (
            "__amda_nvvm_ntid_z",
            "define internal i32 @__amda_nvvm_ntid_z() alwaysinline {\n  %dp = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()\n  %p = getelementptr inbounds i8, ptr addrspace(4) %dp, i64 8\n  %v = load i16, ptr addrspace(4) %p, align 2\n  %r = zext i16 %v to i32\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.nctaid.x" => (
            "__amda_nvvm_nctaid_x",
            "define internal i32 @__amda_nvvm_nctaid_x() alwaysinline {\n  %dp = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()\n  %bp = getelementptr inbounds i8, ptr addrspace(4) %dp, i64 4\n  %bv = load i16, ptr addrspace(4) %bp, align 2\n  %b = zext i16 %bv to i32\n  %gp = getelementptr inbounds i8, ptr addrspace(4) %dp, i64 12\n  %g = load i32, ptr addrspace(4) %gp, align 4\n  %r = udiv i32 %g, %b\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.nctaid.y" => (
            "__amda_nvvm_nctaid_y",
            "define internal i32 @__amda_nvvm_nctaid_y() alwaysinline {\n  %dp = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()\n  %bp = getelementptr inbounds i8, ptr addrspace(4) %dp, i64 6\n  %bv = load i16, ptr addrspace(4) %bp, align 2\n  %b = zext i16 %bv to i32\n  %gp = getelementptr inbounds i8, ptr addrspace(4) %dp, i64 16\n  %g = load i32, ptr addrspace(4) %gp, align 4\n  %r = udiv i32 %g, %b\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.nctaid.z" => (
            "__amda_nvvm_nctaid_z",
            "define internal i32 @__amda_nvvm_nctaid_z() alwaysinline {\n  %dp = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()\n  %bp = getelementptr inbounds i8, ptr addrspace(4) %dp, i64 8\n  %bv = load i16, ptr addrspace(4) %bp, align 2\n  %b = zext i16 %bv to i32\n  %gp = getelementptr inbounds i8, ptr addrspace(4) %dp, i64 20\n  %g = load i32, ptr addrspace(4) %gp, align 4\n  %r = udiv i32 %g, %b\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.read.ptx.sreg.warpsize" => (
            "__amda_nvvm_warpsize",
            format!("define internal i32 @__amda_nvvm_warpsize() alwaysinline {{\n  ret i32 {wave_size}\n}}\n"),
        ),
        "llvm.nvvm.read.ptx.sreg.laneid" => {
            if wave_size == 32 {
                (
                    "__amda_nvvm_laneid",
                    "define internal i32 @__amda_nvvm_laneid() alwaysinline {\n  %lo = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)\n  ret i32 %lo\n}\n".to_owned(),
                )
            } else {
                (
                    "__amda_nvvm_laneid",
                    "define internal i32 @__amda_nvvm_laneid() alwaysinline {\n  %lo = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)\n  %hi = call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 %lo)\n  ret i32 %hi\n}\n".to_owned(),
                )
            }
        }
        "llvm.nvvm.barrier0" => (
            "__amda_nvvm_barrier0",
            "define internal void @__amda_nvvm_barrier0() alwaysinline {\n  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  fence syncscope(\"workgroup\") acquire\n  ret void\n}\n".to_owned(),
        ),
        "llvm.nvvm.bar.sync" => (
            "__amda_nvvm_bar_sync",
            "define internal void @__amda_nvvm_bar_sync(i32 %id) alwaysinline {\n  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  fence syncscope(\"workgroup\") acquire\n  ret void\n}\n".to_owned(),
        ),
        "llvm.nvvm.bar.warp.sync" => (
            "__amda_nvvm_bar_warp_sync",
            "define internal void @__amda_nvvm_bar_warp_sync(i32 %mask) alwaysinline {\n  fence syncscope(\"wavefront\") seq_cst\n  ret void\n}\n".to_owned(),
        ),
        "llvm.nvvm.membar.cta" => (
            "__amda_nvvm_membar_cta",
            "define internal void @__amda_nvvm_membar_cta() alwaysinline {\n  fence syncscope(\"workgroup\") seq_cst\n  ret void\n}\n".to_owned(),
        ),
        "llvm.nvvm.membar.gl" => (
            "__amda_nvvm_membar_gl",
            "define internal void @__amda_nvvm_membar_gl() alwaysinline {\n  fence syncscope(\"agent\") seq_cst\n  ret void\n}\n".to_owned(),
        ),
        "llvm.nvvm.membar.sys" => (
            "__amda_nvvm_membar_sys",
            "define internal void @__amda_nvvm_membar_sys() alwaysinline {\n  fence seq_cst\n  ret void\n}\n".to_owned(),
        ),
        "llvm.nvvm.shfl.sync.i32" => (
            "__amda_nvvm_shfl_sync_i32",
            "define internal { i32, i1 } @__amda_nvvm_shfl_sync_i32(i32 %mask, i32 %mode, i32 %val, i32 %index, i32 %clamp) alwaysinline {\n  %is_idx = icmp eq i32 %mode, 0\n  %is_up = icmp eq i32 %mode, 1\n  %is_down = icmp eq i32 %mode, 2\n  %lid = call i32 @__amda_nvvm_laneid()\n  %max_lane = and i32 %clamp, 63\n  %seg_shift = lshr i32 %clamp, 8\n  %seg_mask = and i32 %seg_shift, 63\n  %is_w32 = icmp eq i32 %max_lane, 31\n  %half_base = and i32 %lid, 32\n  %sub_base = select i1 %is_w32, i32 %half_base, i32 0\n  %idx_seg = and i32 %lid, %seg_mask\n  %idx_lane = and i32 %index, %max_lane\n  %idx_raw = or i32 %idx_seg, %idx_lane\n  %idx_dst = or i32 %idx_raw, %sub_base\n  %in_seg = and i32 %lid, %max_lane\n  %up_ok = icmp uge i32 %in_seg, %index\n  %up_cand = sub i32 %lid, %index\n  %up_dst = select i1 %up_ok, i32 %up_cand, i32 %lid\n  %dn_sum = add i32 %in_seg, %index\n  %dn_ok = icmp ule i32 %dn_sum, %max_lane\n  %dn_cand = add i32 %lid, %index\n  %dn_dst = select i1 %dn_ok, i32 %dn_cand, i32 %lid\n  %bf_dst = xor i32 %lid, %index\n  %d0 = select i1 %is_idx, i32 %idx_dst, i32 %bf_dst\n  %d1 = select i1 %is_up, i32 %up_dst, i32 %d0\n  %dst = select i1 %is_down, i32 %dn_dst, i32 %d1\n  %addr = shl i32 %dst, 2\n  %r = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %val)\n  %p0 = select i1 %is_up, i1 %up_ok, i1 true\n  %pred = select i1 %is_down, i1 %dn_ok, i1 %p0\n  %s0 = insertvalue { i32, i1 } undef, i32 %r, 0\n  %s1 = insertvalue { i32, i1 } %s0, i1 %pred, 1\n  ret { i32, i1 } %s1\n}\n".to_owned(),
        ),
        "llvm.nvvm.shfl.sync.idx.i32" => (
            "__amda_nvvm_shfl_idx_i32",
            "define internal i32 @__amda_nvvm_shfl_idx_i32(i32 %mask, i32 %val, i32 %src, i32 %c) alwaysinline {\n  %clamp = and i32 %c, 63\n  %seg_shift = lshr i32 %c, 8\n  %seg_mask = and i32 %seg_shift, 63\n  %lid = call i32 @__amda_nvvm_laneid()\n  %seg_and = and i32 %lid, %seg_mask\n  %in_seg = and i32 %src, %clamp\n  %dst = or i32 %seg_and, %in_seg\n  %addr = shl i32 %dst, 2\n  %r = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %val)\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.shfl.sync.idx.f32" => (
            "__amda_nvvm_shfl_idx_f32",
            "define internal float @__amda_nvvm_shfl_idx_f32(i32 %mask, float %val, i32 %src, i32 %c) alwaysinline {\n  %iv = bitcast float %val to i32\n  %ir = call i32 @__amda_nvvm_shfl_idx_i32(i32 %mask, i32 %iv, i32 %src, i32 %c)\n  %r = bitcast i32 %ir to float\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.shfl.sync.down.i32" => (
            "__amda_nvvm_shfl_down_i32",
            "define internal i32 @__amda_nvvm_shfl_down_i32(i32 %mask, i32 %val, i32 %delta, i32 %c) alwaysinline {\n  %max_lane = and i32 %c, 63\n  %lid = call i32 @__amda_nvvm_laneid()\n  %cand = add i32 %lid, %delta\n  %seg_shift = lshr i32 %c, 8\n  %seg_mask = and i32 %seg_shift, 63\n  %in_seg = and i32 %lid, %max_lane\n  %sum = add i32 %in_seg, %delta\n  %ok = icmp ule i32 %sum, %max_lane\n  %dst = select i1 %ok, i32 %cand, i32 %lid\n  %addr = shl i32 %dst, 2\n  %r = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %val)\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.shfl.sync.down.f32" => (
            "__amda_nvvm_shfl_down_f32",
            "define internal float @__amda_nvvm_shfl_down_f32(i32 %mask, float %val, i32 %delta, i32 %c) alwaysinline {\n  %iv = bitcast float %val to i32\n  %ir = call i32 @__amda_nvvm_shfl_down_i32(i32 %mask, i32 %iv, i32 %delta, i32 %c)\n  %r = bitcast i32 %ir to float\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.shfl.sync.up.i32" => (
            "__amda_nvvm_shfl_up_i32",
            "define internal i32 @__amda_nvvm_shfl_up_i32(i32 %mask, i32 %val, i32 %delta, i32 %c) alwaysinline {\n  %lid = call i32 @__amda_nvvm_laneid()\n  %ok = icmp uge i32 %lid, %delta\n  %cand = sub i32 %lid, %delta\n  %dst = select i1 %ok, i32 %cand, i32 %lid\n  %addr = shl i32 %dst, 2\n  %r = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %val)\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.shfl.sync.up.f32" => (
            "__amda_nvvm_shfl_up_f32",
            "define internal float @__amda_nvvm_shfl_up_f32(i32 %mask, float %val, i32 %delta, i32 %c) alwaysinline {\n  %iv = bitcast float %val to i32\n  %ir = call i32 @__amda_nvvm_shfl_up_i32(i32 %mask, i32 %iv, i32 %delta, i32 %c)\n  %r = bitcast i32 %ir to float\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.shfl.sync.bfly.i32" => (
            "__amda_nvvm_shfl_bfly_i32",
            "define internal i32 @__amda_nvvm_shfl_bfly_i32(i32 %mask, i32 %val, i32 %lmask, i32 %c) alwaysinline {\n  %lid = call i32 @__amda_nvvm_laneid()\n  %dst = xor i32 %lid, %lmask\n  %addr = shl i32 %dst, 2\n  %r = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %val)\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.shfl.sync.bfly.f32" => (
            "__amda_nvvm_shfl_bfly_f32",
            "define internal float @__amda_nvvm_shfl_bfly_f32(i32 %mask, float %val, i32 %lmask, i32 %c) alwaysinline {\n  %iv = bitcast float %val to i32\n  %ir = call i32 @__amda_nvvm_shfl_bfly_i32(i32 %mask, i32 %iv, i32 %lmask, i32 %c)\n  %r = bitcast i32 %ir to float\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.vote.all.sync" => (
            "__amda_nvvm_vote_all",
            if wave_size == 32 {
                "define internal i1 @__amda_nvvm_vote_all(i32 %mask, i1 %pred) alwaysinline {\n  %act = call i32 @llvm.amdgcn.ballot.i32(i1 true)\n  %b = call i32 @llvm.amdgcn.ballot.i32(i1 %pred)\n  %am = and i32 %act, %mask\n  %bm = and i32 %b, %am\n  %r = icmp eq i32 %bm, %am\n  ret i1 %r\n}\n".to_owned()
            } else {
                "define internal i1 @__amda_nvvm_vote_all(i32 %mask, i1 %pred) alwaysinline {\n  %act = call i64 @llvm.amdgcn.ballot.i64(i1 true)\n  %b = call i64 @llvm.amdgcn.ballot.i64(i1 %pred)\n  %m64 = zext i32 %mask to i64\n  %am = and i64 %act, %m64\n  %bm = and i64 %b, %am\n  %r = icmp eq i64 %bm, %am\n  ret i1 %r\n}\n".to_owned()
            },
        ),
        "llvm.nvvm.vote.any.sync" => (
            "__amda_nvvm_vote_any",
            if wave_size == 32 {
                "define internal i1 @__amda_nvvm_vote_any(i32 %mask, i1 %pred) alwaysinline {\n  %b = call i32 @llvm.amdgcn.ballot.i32(i1 %pred)\n  %bm = and i32 %b, %mask\n  %r = icmp ne i32 %bm, 0\n  ret i1 %r\n}\n".to_owned()
            } else {
                "define internal i1 @__amda_nvvm_vote_any(i32 %mask, i1 %pred) alwaysinline {\n  %b = call i64 @llvm.amdgcn.ballot.i64(i1 %pred)\n  %m64 = zext i32 %mask to i64\n  %bm = and i64 %b, %m64\n  %r = icmp ne i64 %bm, 0\n  ret i1 %r\n}\n".to_owned()
            },
        ),
        "llvm.nvvm.vote.ballot.sync" => (
            "__amda_nvvm_vote_ballot",
            if wave_size == 32 {
                "define internal i32 @__amda_nvvm_vote_ballot(i32 %mask, i1 %pred) alwaysinline {\n  %b = call i32 @llvm.amdgcn.ballot.i32(i1 %pred)\n  %bm = and i32 %b, %mask\n  ret i32 %bm\n}\n".to_owned()
            } else {
                "define internal i32 @__amda_nvvm_vote_ballot(i32 %mask, i1 %pred) alwaysinline {\n  %b = call i64 @llvm.amdgcn.ballot.i64(i1 %pred)\n  %b32 = trunc i64 %b to i32\n  %bm = and i32 %b32, %mask\n  ret i32 %bm\n}\n".to_owned()
            },
        ),
        "llvm.nvvm.atomic.load.add.f32.p0" | "llvm.nvvm.atomic.load.add.f32.p1" | "llvm.nvvm.atomic.load.add.f32.p3" => {
            let (sym, pty) = if name.ends_with(".p1") {
                ("__amda_nvvm_fadd_p1", "ptr addrspace(1)")
            } else if name.ends_with(".p3") {
                ("__amda_nvvm_fadd_p3", "ptr addrspace(3)")
            } else {
                ("__amda_nvvm_fadd_p0", "ptr")
            };
            (
                sym,
                format!("define internal float @{sym}({pty} %p, float %v) alwaysinline {{\n  %r = atomicrmw fadd {pty} %p, float %v seq_cst\n  ret float %r\n}}\n"),
            )
        }
        "llvm.nvvm.atomic.load.add.f64.p0" | "llvm.nvvm.atomic.load.add.f64.p1" => {
            let (sym, pty) = if name.ends_with(".p1") {
                ("__amda_nvvm_fadd64_p1", "ptr addrspace(1)")
            } else {
                ("__amda_nvvm_fadd64_p0", "ptr")
            };
            (
                sym,
                format!("define internal double @{sym}({pty} %p, double %v) alwaysinline {{\n  %r = atomicrmw fadd {pty} %p, double %v seq_cst\n  ret double %r\n}}\n"),
            )
        }
        "llvm.nvvm.fma.rn.f32" => (
            "__amda_nvvm_fma_f32",
            "define internal float @__amda_nvvm_fma_f32(float %a, float %b, float %c) alwaysinline {\n  %r = call float @llvm.fma.f32(float %a, float %b, float %c)\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.fma.rn.f64" => (
            "__amda_nvvm_fma_f64",
            "define internal double @__amda_nvvm_fma_f64(double %a, double %b, double %c) alwaysinline {\n  %r = call double @llvm.fma.f64(double %a, double %b, double %c)\n  ret double %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.sqrt.rn.f32" | "llvm.nvvm.sqrt.approx.f32" => (
            "__amda_nvvm_sqrt_f32",
            "define internal float @__amda_nvvm_sqrt_f32(float %x) alwaysinline {\n  %r = call float @llvm.sqrt.f32(float %x)\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.sqrt.rn.f64" => (
            "__amda_nvvm_sqrt_f64",
            "define internal double @__amda_nvvm_sqrt_f64(double %x) alwaysinline {\n  %r = call double @llvm.sqrt.f64(double %x)\n  ret double %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.rcp.rn.f32" | "llvm.nvvm.rcp.approx.f32" => (
            "__amda_nvvm_rcp_f32",
            "define internal float @__amda_nvvm_rcp_f32(float %x) alwaysinline {\n  %r = fdiv float 1.0, %x\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.rcp.rn.f64" => (
            "__amda_nvvm_rcp_f64",
            "define internal double @__amda_nvvm_rcp_f64(double %x) alwaysinline {\n  %r = fdiv double 1.0, %x\n  ret double %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.fabs.f" | "llvm.nvvm.fabs.ftz.f" => (
            "__amda_nvvm_fabs_f32",
            "define internal float @__amda_nvvm_fabs_f32(float %x) alwaysinline {\n  %r = call float @llvm.fabs.f32(float %x)\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.fabs.d" => (
            "__amda_nvvm_fabs_f64",
            "define internal double @__amda_nvvm_fabs_f64(double %x) alwaysinline {\n  %r = call double @llvm.fabs.f64(double %x)\n  ret double %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.fmax.f" | "llvm.nvvm.fmax.ftz.f" => (
            "__amda_nvvm_fmax_f32",
            "define internal float @__amda_nvvm_fmax_f32(float %a, float %b) alwaysinline {\n  %r = call float @llvm.maxnum.f32(float %a, float %b)\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.fmax.d" => (
            "__amda_nvvm_fmax_f64",
            "define internal double @__amda_nvvm_fmax_f64(double %a, double %b) alwaysinline {\n  %r = call double @llvm.maxnum.f64(double %a, double %b)\n  ret double %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.fmin.f" | "llvm.nvvm.fmin.ftz.f" => (
            "__amda_nvvm_fmin_f32",
            "define internal float @__amda_nvvm_fmin_f32(float %a, float %b) alwaysinline {\n  %r = call float @llvm.minnum.f32(float %a, float %b)\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.fmin.d" => (
            "__amda_nvvm_fmin_f64",
            "define internal double @__amda_nvvm_fmin_f64(double %a, double %b) alwaysinline {\n  %r = call double @llvm.minnum.f64(double %a, double %b)\n  ret double %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.mulhi.i" => (
            "__amda_nvvm_mulhi_i",
            "define internal i32 @__amda_nvvm_mulhi_i(i32 %a, i32 %b) alwaysinline {\n  %ae = sext i32 %a to i64\n  %be = sext i32 %b to i64\n  %p = mul i64 %ae, %be\n  %s = ashr i64 %p, 32\n  %r = trunc i64 %s to i32\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.mulhi.ui" => (
            "__amda_nvvm_mulhi_ui",
            "define internal i32 @__amda_nvvm_mulhi_ui(i32 %a, i32 %b) alwaysinline {\n  %ae = zext i32 %a to i64\n  %be = zext i32 %b to i64\n  %p = mul i64 %ae, %be\n  %s = lshr i64 %p, 32\n  %r = trunc i64 %s to i32\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.mulhi.ll" => (
            "__amda_nvvm_mulhi_ll",
            "define internal i64 @__amda_nvvm_mulhi_ll(i64 %a, i64 %b) alwaysinline {\n  %ae = sext i64 %a to i128\n  %be = sext i64 %b to i128\n  %p = mul i128 %ae, %be\n  %s = ashr i128 %p, 64\n  %r = trunc i128 %s to i64\n  ret i64 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.mulhi.ull" => (
            "__amda_nvvm_mulhi_ull",
            "define internal i64 @__amda_nvvm_mulhi_ull(i64 %a, i64 %b) alwaysinline {\n  %ae = zext i64 %a to i128\n  %be = zext i64 %b to i128\n  %p = mul i128 %ae, %be\n  %s = lshr i128 %p, 64\n  %r = trunc i128 %s to i64\n  ret i64 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.brev32" => (
            "__amda_nvvm_brev32",
            "define internal i32 @__amda_nvvm_brev32(i32 %x) alwaysinline {\n  %r = call i32 @llvm.bitreverse.i32(i32 %x)\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.brev64" => (
            "__amda_nvvm_brev64",
            "define internal i64 @__amda_nvvm_brev64(i64 %x) alwaysinline {\n  %r = call i64 @llvm.bitreverse.i64(i64 %x)\n  ret i64 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.clz.i" => (
            "__amda_nvvm_clz_i",
            "define internal i32 @__amda_nvvm_clz_i(i32 %x) alwaysinline {\n  %r = call i32 @llvm.ctlz.i32(i32 %x, i1 false)\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.clz.ll" => (
            "__amda_nvvm_clz_ll",
            "define internal i32 @__amda_nvvm_clz_ll(i64 %x) alwaysinline {\n  %c = call i64 @llvm.ctlz.i64(i64 %x, i1 false)\n  %r = trunc i64 %c to i32\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.popc.i" => (
            "__amda_nvvm_popc_i",
            "define internal i32 @__amda_nvvm_popc_i(i32 %x) alwaysinline {\n  %r = call i32 @llvm.ctpop.i32(i32 %x)\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.popc.ll" => (
            "__amda_nvvm_popc_ll",
            "define internal i32 @__amda_nvvm_popc_ll(i64 %x) alwaysinline {\n  %c = call i64 @llvm.ctpop.i64(i64 %x)\n  %r = trunc i64 %c to i32\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.sad.i" => (
            "__amda_nvvm_sad_i",
            "define internal i32 @__amda_nvvm_sad_i(i32 %a, i32 %b, i32 %c) alwaysinline {\n  %d = sub i32 %a, %b\n  %neg = sub i32 0, %d\n  %lt = icmp slt i32 %d, 0\n  %abs = select i1 %lt, i32 %neg, i32 %d\n  %r = add i32 %abs, %c\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.d2i.rz" => (
            "__amda_nvvm_d2i_rz",
            "define internal i32 @__amda_nvvm_d2i_rz(double %x) alwaysinline {\n  %r = fptosi double %x to i32\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.f2i.rz" => (
            "__amda_nvvm_f2i_rz",
            "define internal i32 @__amda_nvvm_f2i_rz(float %x) alwaysinline {\n  %r = fptosi float %x to i32\n  ret i32 %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.i2f.rn" => (
            "__amda_nvvm_i2f_rn",
            "define internal float @__amda_nvvm_i2f_rn(i32 %x) alwaysinline {\n  %r = sitofp i32 %x to float\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.ui2f.rn" => (
            "__amda_nvvm_ui2f_rn",
            "define internal float @__amda_nvvm_ui2f_rn(i32 %x) alwaysinline {\n  %r = uitofp i32 %x to float\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.d2f.rn" => (
            "__amda_nvvm_d2f_rn",
            "define internal float @__amda_nvvm_d2f_rn(double %x) alwaysinline {\n  %r = fptrunc double %x to float\n  ret float %r\n}\n".to_owned(),
        ),
        "llvm.nvvm.f2d" => (
            "__amda_nvvm_f2d",
            "define internal double @__amda_nvvm_f2d(float %x) alwaysinline {\n  %r = fpext float %x to double\n  ret double %r\n}\n".to_owned(),
        ),
        _ => return None,
    };
    Some(body)
}

/// Self-contained pure-LLVM-IR helper functions (ZERO external `libm` calls on AMDGPU or NVPTX).
fn emit_libdevice_body(name: &str) -> Option<String> {
    let s = match name {
        // ---- FP32 math ----
        "__nv_sinf" | "__nv_fast_sinf" => {
            "define internal float @__nv_sinf(float %x) alwaysinline {\n  %r = call float @llvm.sin.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_cosf" | "__nv_fast_cosf" => {
            "define internal float @__nv_cosf(float %x) alwaysinline {\n  %r = call float @llvm.cos.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_tanf" | "__nv_fast_tanf" => {
            "define internal float @__nv_tanf(float %x) alwaysinline {\n  %s = call float @llvm.sin.f32(float %x)\n  %c = call float @llvm.cos.f32(float %x)\n  %r = fdiv float %s, %c\n  ret float %r\n}\n"
        }
        "__nv_exp2f" => {
            "define internal float @__nv_exp2f(float %x) alwaysinline {\n  %r = call float @llvm.exp2.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_expf" | "__nv_fast_expf" => {
            "define internal float @__nv_expf(float %x) alwaysinline {\n  %t = fmul float %x, 0x3FF7154760000000\n  %r = call float @llvm.exp2.f32(float %t)\n  ret float %r\n}\n"
        }
        "__nv_exp10f" | "__nv_fast_exp10f" => {
            "define internal float @__nv_exp10f(float %x) alwaysinline {\n  %t = fmul float %x, 0x400A934F00000000\n  %r = call float @llvm.exp2.f32(float %t)\n  ret float %r\n}\n"
        }
        "__nv_expm1f" => {
            "define internal float @__nv_expm1f(float %x) alwaysinline {\n  %e = call float @__amda_ld_expf(float %x)\n  %r = fsub float %e, 1.0\n  ret float %r\n}\n"
        }
        "__nv_log2f" | "__nv_fast_log2f" => {
            "define internal float @__nv_log2f(float %x) alwaysinline {\n  %r = call float @llvm.log2.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_logf" | "__nv_fast_logf" => {
            "define internal float @__nv_logf(float %x) alwaysinline {\n  %l = call float @llvm.log2.f32(float %x)\n  %r = fmul float %l, 0x3FE62E4300000000\n  ret float %r\n}\n"
        }
        "__nv_log10f" | "__nv_fast_log10f" => {
            "define internal float @__nv_log10f(float %x) alwaysinline {\n  %l = call float @llvm.log2.f32(float %x)\n  %r = fmul float %l, 0x3FD3441360000000\n  ret float %r\n}\n"
        }
        "__nv_log1pf" => {
            "define internal float @__nv_log1pf(float %x) alwaysinline {\n  %u = fadd float 1.0, %x\n  %l = call float @llvm.log2.f32(float %u)\n  %r = fmul float %l, 0x3FE62E4300000000\n  ret float %r\n}\n"
        }
        "__nv_sqrtf" | "__nv_fsqrt_rn" => {
            "define internal float @__nv_sqrtf(float %x) alwaysinline {\n  %r = call float @llvm.sqrt.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_rsqrtf" => {
            "define internal float @__nv_rsqrtf(float %x) alwaysinline {\n  %s = call float @llvm.sqrt.f32(float %x)\n  %r = fdiv float 1.0, %s\n  ret float %r\n}\n"
        }
        "__nv_powf" | "__nv_fast_powf" => {
            "define internal float @__nv_powf(float %a, float %b) alwaysinline {\n  %b0 = fcmp oeq float %b, 0.0\n  br i1 %b0, label %ret1, label %chk0\nret1:\n  ret float 1.0\nchk0:\n  %a0 = fcmp oeq float %a, 0.0\n  br i1 %a0, label %ret0, label %comp\nret0:\n  %bp = fcmp ogt float %b, 0.0\n  %z = select i1 %bp, float 0.0, float 0x7FF0000000000000\n  ret float %z\ncomp:\n  %aa = call float @llvm.fabs.f32(float %a)\n  %la = call float @llvm.log2.f32(float %aa)\n  %p = fmul float %b, %la\n  %mag = call float @llvm.exp2.f32(float %p)\n  %an = fcmp olt float %a, 0.0\n  br i1 %an, label %signchk, label %done\nsignchk:\n  %rb = call float @llvm.rint.f32(float %b)\n  %isint = fcmp oeq float %rb, %b\n  %ib = fptosi float %rb to i64\n  %odd = and i64 %ib, 1\n  %isodd = icmp ne i64 %odd, 0\n  %negate = and i1 %isint, %isodd\n  %nm = fneg float %mag\n  %sr = select i1 %negate, float %nm, float %mag\n  ret float %sr\ndone:\n  ret float %mag\n}\n"
        }
        "__nv_powif" => {
            "define internal float @__nv_powif(float %a, i32 %n) alwaysinline {\n  %bf = sitofp i32 %n to float\n  %r = call float @__amda_ld_powf(float %a, float %bf)\n  ret float %r\n}\n"
        }
        "__nv_fabsf" => {
            "define internal float @__nv_fabsf(float %x) alwaysinline {\n  %r = call float @llvm.fabs.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_fminf" => {
            "define internal float @__nv_fminf(float %a, float %b) alwaysinline {\n  %r = call float @llvm.minnum.f32(float %a, float %b)\n  ret float %r\n}\n"
        }
        "__nv_fmaxf" => {
            "define internal float @__nv_fmaxf(float %a, float %b) alwaysinline {\n  %r = call float @llvm.maxnum.f32(float %a, float %b)\n  ret float %r\n}\n"
        }
        "__nv_fmaf" => {
            "define internal float @__nv_fmaf(float %a, float %b, float %c) alwaysinline {\n  %r = call float @llvm.fma.f32(float %a, float %b, float %c)\n  ret float %r\n}\n"
        }
        "__nv_floorf" => {
            "define internal float @__nv_floorf(float %x) alwaysinline {\n  %r = call float @llvm.floor.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_ceilf" => {
            "define internal float @__nv_ceilf(float %x) alwaysinline {\n  %r = call float @llvm.ceil.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_truncf" => {
            "define internal float @__nv_truncf(float %x) alwaysinline {\n  %r = call float @llvm.trunc.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_roundf" => {
            "define internal float @__nv_roundf(float %x) alwaysinline {\n  %r = call float @llvm.round.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_rintf" | "__nv_nearbyintf" => {
            "define internal float @__nv_rintf(float %x) alwaysinline {\n  %r = call float @llvm.rint.f32(float %x)\n  ret float %r\n}\n"
        }
        "__nv_copysignf" => {
            "define internal float @__nv_copysignf(float %x, float %y) alwaysinline {\n  %r = call float @llvm.copysign.f32(float %x, float %y)\n  ret float %r\n}\n"
        }
        "__nv_fmodf" => {
            "define internal float @__nv_fmodf(float %x, float %y) alwaysinline {\n  %q = fdiv float %x, %y\n  %t = call float @llvm.trunc.f32(float %q)\n  %p = fmul float %t, %y\n  %r = fsub float %x, %p\n  ret float %r\n}\n"
        }
        "__nv_fdividef" | "__nv_fast_fdividef" => {
            "define internal float @__nv_fdividef(float %a, float %b) alwaysinline {\n  %r = fdiv float %a, %b\n  ret float %r\n}\n"
        }
        "__nv_saturatef" => {
            "define internal float @__nv_saturatef(float %x) alwaysinline {\n  %a = call float @llvm.maxnum.f32(float %x, float 0.0)\n  %r = call float @llvm.minnum.f32(float %a, float 1.0)\n  ret float %r\n}\n"
        }
        "__nv_sinhf" => {
            "define internal float @__nv_sinhf(float %x) alwaysinline {\n  %ep = call float @__amda_ld_expf(float %x)\n  %nx = fneg float %x\n  %em = call float @__amda_ld_expf(float %nx)\n  %d = fsub float %ep, %em\n  %r = fmul float %d, 0.5\n  ret float %r\n}\n"
        }
        "__nv_coshf" => {
            "define internal float @__nv_coshf(float %x) alwaysinline {\n  %ep = call float @__amda_ld_expf(float %x)\n  %nx = fneg float %x\n  %em = call float @__amda_ld_expf(float %nx)\n  %s = fadd float %ep, %em\n  %r = fmul float %s, 0.5\n  ret float %r\n}\n"
        }
        "__nv_tanhf" => {
            "define internal float @__nv_tanhf(float %x) alwaysinline {\n  %hi = call float @llvm.minnum.f32(float %x, float 20.0)\n  %cx = call float @llvm.maxnum.f32(float %hi, float -20.0)\n  %tx = fmul float %cx, 2.0\n  %e2 = call float @__amda_ld_expf(float %tx)\n  %num = fsub float %e2, 1.0\n  %den = fadd float %e2, 1.0\n  %r = fdiv float %num, %den\n  ret float %r\n}\n"
        }
        "__nv_hypotf" => {
            "define internal float @__nv_hypotf(float %x, float %y) alwaysinline {\n  %x2 = fmul float %x, %x\n  %y2 = fmul float %y, %y\n  %s = fadd float %x2, %y2\n  %r = call float @llvm.sqrt.f32(float %s)\n  ret float %r\n}\n"
        }
        "__nv_cbrtf" => {
            "define internal float @__nv_cbrtf(float %x) alwaysinline {\n  %ax = call float @llvm.fabs.f32(float %x)\n  %z = fcmp oeq float %ax, 0.0\n  br i1 %z, label %rz, label %rc\nrz:\n  ret float %x\nrc:\n  %l = call float @llvm.log2.f32(float %ax)\n  %t = fmul float %l, 0x3FD5555560000000\n  %m = call float @llvm.exp2.f32(float %t)\n  %r = call float @llvm.copysign.f32(float %m, float %x)\n  ret float %r\n}\n"
        }
        "__nv_atanf" => {
            "define internal float @__nv_atanf(float %x) alwaysinline {\n  %xd = fpext float %x to double\n  %rd = call double @__amda_ld_atan(double %xd)\n  %r = fptrunc double %rd to float\n  ret float %r\n}\n"
        }
        "__nv_atan2f" => {
            "define internal float @__nv_atan2f(float %y, float %x) alwaysinline {\n  %yd = fpext float %y to double\n  %xd = fpext float %x to double\n  %rd = call double @__amda_ld_atan2(double %yd, double %xd)\n  %r = fptrunc double %rd to float\n  ret float %r\n}\n"
        }
        "__nv_asinf" => {
            "define internal float @__nv_asinf(float %x) alwaysinline {\n  %x2 = fmul float %x, %x\n  %d = fsub float 1.0, %x2\n  %s = call float @llvm.sqrt.f32(float %d)\n  %yd = fpext float %x to double\n  %xd = fpext float %s to double\n  %rd = call double @__amda_ld_atan2(double %yd, double %xd)\n  %r = fptrunc double %rd to float\n  ret float %r\n}\n"
        }
        "__nv_acosf" => {
            "define internal float @__nv_acosf(float %x) alwaysinline {\n  %x2 = fmul float %x, %x\n  %d = fsub float 1.0, %x2\n  %s = call float @llvm.sqrt.f32(float %d)\n  %yd = fpext float %s to double\n  %xd = fpext float %x to double\n  %rd = call double @__amda_ld_atan2(double %yd, double %xd)\n  %r = fptrunc double %rd to float\n  ret float %r\n}\n"
        }
        "__nv_erff" => {
            "define internal float @__nv_erff(float %x) alwaysinline {\n  %xd = fpext float %x to double\n  %rd = call double @__amda_ld_erf(double %xd)\n  %r = fptrunc double %rd to float\n  ret float %r\n}\n"
        }
        "__nv_erfcf" => {
            "define internal float @__nv_erfcf(float %x) alwaysinline {\n  %xd = fpext float %x to double\n  %e = call double @__amda_ld_erf(double %xd)\n  %rd = fsub double 1.0, %e\n  %r = fptrunc double %rd to float\n  ret float %r\n}\n"
        }
        "__nv_asinhf" => {
            "define internal float @__nv_asinhf(float %x) alwaysinline {\n  %x2 = fmul float %x, %x\n  %s = call float @llvm.sqrt.f32(float %x2)\n  %x2p = fadd float %x2, 1.0\n  %sq = call float @llvm.sqrt.f32(float %x2p)\n  %arg = fadd float %s, %sq\n  %l = call float @llvm.log2.f32(float %arg)\n  %m = fmul float %l, 0x3FE62E4300000000\n  %r = call float @llvm.copysign.f32(float %m, float %x)\n  ret float %r\n}\n"
        }
        "__nv_acoshf" => {
            "define internal float @__nv_acoshf(float %x) alwaysinline {\n  %x2 = fmul float %x, %x\n  %d = fsub float %x2, 1.0\n  %sq = call float @llvm.sqrt.f32(float %d)\n  %arg = fadd float %x, %sq\n  %l = call float @llvm.log2.f32(float %arg)\n  %r = fmul float %l, 0x3FE62E4300000000\n  ret float %r\n}\n"
        }
        "__nv_atanhf" => {
            "define internal float @__nv_atanhf(float %x) alwaysinline {\n  %num = fadd float 1.0, %x\n  %den = fsub float 1.0, %x\n  %q = fdiv float %num, %den\n  %l = call float @llvm.log2.f32(float %q)\n  %r = fmul float %l, 0x3FD62E4300000000\n  ret float %r\n}\n"
        }
        "__nv_finitef" => {
            "define internal i32 @__nv_finitef(float %x) alwaysinline {\n  %b = bitcast float %x to i32\n  %e = and i32 %b, 2139095040\n  %ok = icmp ne i32 %e, 2139095040\n  %r = zext i1 %ok to i32\n  ret i32 %r\n}\n"
        }
        "__nv_isinff" => {
            "define internal i32 @__nv_isinff(float %x) alwaysinline {\n  %b = bitcast float %x to i32\n  %a = and i32 %b, 2147483647\n  %ok = icmp eq i32 %a, 2139095040\n  %r = zext i1 %ok to i32\n  ret i32 %r\n}\n"
        }
        "__nv_isnanf" => {
            "define internal i32 @__nv_isnanf(float %x) alwaysinline {\n  %ok = fcmp uno float %x, %x\n  %r = zext i1 %ok to i32\n  ret i32 %r\n}\n"
        }
        "__nv_signbitf" => {
            "define internal i32 @__nv_signbitf(float %x) alwaysinline {\n  %b = bitcast float %x to i32\n  %r = lshr i32 %b, 31\n  ret i32 %r\n}\n"
        }
        "__nv_ldexpf" => {
            "define internal float @__nv_ldexpf(float %x, i32 %e) alwaysinline {\n  %xd = fpext float %x to double\n  %rd = call double @__amda_ld_ldexp(double %xd, i32 %e)\n  %r = fptrunc double %rd to float\n  ret float %r\n}\n"
        }
        // ---- FP64 math (pure IR — NEVER emits @llvm.{exp,log,sin,cos,pow}.f64!) ----
        "__nv_fabs" => {
            "define internal double @__nv_fabs(double %x) alwaysinline {\n  %r = call double @llvm.fabs.f64(double %x)\n  ret double %r\n}\n"
        }
        "__nv_fmin" => {
            "define internal double @__nv_fmin(double %a, double %b) alwaysinline {\n  %r = call double @llvm.minnum.f64(double %a, double %b)\n  ret double %r\n}\n"
        }
        "__nv_fmax" => {
            "define internal double @__nv_fmax(double %a, double %b) alwaysinline {\n  %r = call double @llvm.maxnum.f64(double %a, double %b)\n  ret double %r\n}\n"
        }
        "__nv_fma" => {
            "define internal double @__nv_fma(double %a, double %b, double %c) alwaysinline {\n  %r = call double @llvm.fma.f64(double %a, double %b, double %c)\n  ret double %r\n}\n"
        }
        "__nv_sqrt" | "__nv_dsqrt_rn" => {
            "define internal double @__nv_sqrt(double %x) alwaysinline {\n  %r = call double @llvm.sqrt.f64(double %x)\n  ret double %r\n}\n"
        }
        "__nv_rsqrt" => {
            "define internal double @__nv_rsqrt(double %x) alwaysinline {\n  %s = call double @llvm.sqrt.f64(double %x)\n  %r = fdiv double 1.0, %s\n  ret double %r\n}\n"
        }
        "__nv_floor" => {
            "define internal double @__nv_floor(double %x) alwaysinline {\n  %r = call double @llvm.floor.f64(double %x)\n  ret double %r\n}\n"
        }
        "__nv_ceil" => {
            "define internal double @__nv_ceil(double %x) alwaysinline {\n  %r = call double @llvm.ceil.f64(double %x)\n  ret double %r\n}\n"
        }
        "__nv_trunc" => {
            "define internal double @__nv_trunc(double %x) alwaysinline {\n  %r = call double @llvm.trunc.f64(double %x)\n  ret double %r\n}\n"
        }
        "__nv_round" => {
            "define internal double @__nv_round(double %x) alwaysinline {\n  %r = call double @llvm.round.f64(double %x)\n  ret double %r\n}\n"
        }
        "__nv_rint" | "__nv_nearbyint" => {
            "define internal double @__nv_rint(double %x) alwaysinline {\n  %r = call double @llvm.rint.f64(double %x)\n  ret double %r\n}\n"
        }
        "__nv_copysign" => {
            "define internal double @__nv_copysign(double %x, double %y) alwaysinline {\n  %r = call double @llvm.copysign.f64(double %x, double %y)\n  ret double %r\n}\n"
        }
        "__nv_fmod" => {
            "define internal double @__nv_fmod(double %x, double %y) alwaysinline {\n  %q = fdiv double %x, %y\n  %t = call double @llvm.trunc.f64(double %q)\n  %p = fmul double %t, %y\n  %r = fsub double %x, %p\n  ret double %r\n}\n"
        }
        "__nv_sin" => {
            "define internal double @__nv_sin(double %x) alwaysinline {\n  %r = call double @__amda_ld_sin(double %x)\n  ret double %r\n}\n"
        }
        "__nv_cos" => {
            "define internal double @__nv_cos(double %x) alwaysinline {\n  %r = call double @__amda_ld_cos(double %x)\n  ret double %r\n}\n"
        }
        "__nv_tan" => {
            "define internal double @__nv_tan(double %x) alwaysinline {\n  %s = call double @__amda_ld_sin(double %x)\n  %c = call double @__amda_ld_cos(double %x)\n  %r = fdiv double %s, %c\n  ret double %r\n}\n"
        }
        "__nv_exp" => {
            "define internal double @__nv_exp(double %x) alwaysinline {\n  %r = call double @__amda_ld_exp(double %x)\n  ret double %r\n}\n"
        }
        "__nv_exp2" => {
            "define internal double @__nv_exp2(double %x) alwaysinline {\n  %t = fmul double %x, 0x3FE62E42FEFA39EF\n  %r = call double @__amda_ld_exp(double %t)\n  ret double %r\n}\n"
        }
        "__nv_expm1" => {
            "define internal double @__nv_expm1(double %x) alwaysinline {\n  %e = call double @__amda_ld_exp(double %x)\n  %r = fsub double %e, 1.0\n  ret double %r\n}\n"
        }
        "__nv_log" => {
            "define internal double @__nv_log(double %x) alwaysinline {\n  %r = call double @__amda_ld_log(double %x)\n  ret double %r\n}\n"
        }
        "__nv_log2" => {
            "define internal double @__nv_log2(double %x) alwaysinline {\n  %l = call double @__amda_ld_log(double %x)\n  %r = fmul double %l, 0x3FF71547652B82FE\n  ret double %r\n}\n"
        }
        "__nv_log10" => {
            "define internal double @__nv_log10(double %x) alwaysinline {\n  %l = call double @__amda_ld_log(double %x)\n  %r = fmul double %l, 0x3FDBCB7B1526E50E\n  ret double %r\n}\n"
        }
        "__nv_log1p" => {
            "define internal double @__nv_log1p(double %x) alwaysinline {\n  %u = fadd double 1.0, %x\n  %r = call double @__amda_ld_log(double %u)\n  ret double %r\n}\n"
        }
        "__nv_pow" => {
            "define internal double @__nv_pow(double %a, double %b) alwaysinline {\n  %r = call double @__amda_ld_pow(double %a, double %b)\n  ret double %r\n}\n"
        }
        "__nv_powi" => {
            "define internal double @__nv_powi(double %a, i32 %n) alwaysinline {\n  %bf = sitofp i32 %n to double\n  %r = call double @__amda_ld_pow(double %a, double %bf)\n  ret double %r\n}\n"
        }
        "__nv_sinh" => {
            "define internal double @__nv_sinh(double %x) alwaysinline {\n  %ep = call double @__amda_ld_exp(double %x)\n  %nx = fneg double %x\n  %em = call double @__amda_ld_exp(double %nx)\n  %d = fsub double %ep, %em\n  %r = fmul double %d, 0.5\n  ret double %r\n}\n"
        }
        "__nv_cosh" => {
            "define internal double @__nv_cosh(double %x) alwaysinline {\n  %ep = call double @__amda_ld_exp(double %x)\n  %nx = fneg double %x\n  %em = call double @__amda_ld_exp(double %nx)\n  %s = fadd double %ep, %em\n  %r = fmul double %s, 0.5\n  ret double %r\n}\n"
        }
        "__nv_tanh" => {
            "define internal double @__nv_tanh(double %x) alwaysinline {\n  %hi = call double @llvm.minnum.f64(double %x, double 20.0)\n  %cx = call double @llvm.maxnum.f64(double %hi, double -20.0)\n  %tx = fmul double %cx, 2.0\n  %e2 = call double @__amda_ld_exp(double %tx)\n  %num = fsub double %e2, 1.0\n  %den = fadd double %e2, 1.0\n  %r = fdiv double %num, %den\n  ret double %r\n}\n"
        }
        "__nv_atan" => {
            "define internal double @__nv_atan(double %x) alwaysinline {\n  %r = call double @__amda_ld_atan(double %x)\n  ret double %r\n}\n"
        }
        "__nv_atan2" => {
            "define internal double @__nv_atan2(double %y, double %x) alwaysinline {\n  %r = call double @__amda_ld_atan2(double %y, double %x)\n  ret double %r\n}\n"
        }
        "__nv_erf" => {
            "define internal double @__nv_erf(double %x) alwaysinline {\n  %r = call double @__amda_ld_erf(double %x)\n  ret double %r\n}\n"
        }
        "__nv_erfc" => {
            "define internal double @__nv_erfc(double %x) alwaysinline {\n  %e = call double @__amda_ld_erf(double %x)\n  %r = fsub double 1.0, %e\n  ret double %r\n}\n"
        }
        "__nv_ldexp" => {
            "define internal double @__nv_ldexp(double %x, i32 %e) alwaysinline {\n  %r = call double @__amda_ld_ldexp(double %x, i32 %e)\n  ret double %r\n}\n"
        }
        "__nv_isfinited" => {
            "define internal i32 @__nv_isfinited(double %x) alwaysinline {\n  %b = bitcast double %x to i64\n  %e = and i64 %b, 9218868437227405312\n  %ok = icmp ne i64 %e, 9218868437227405312\n  %r = zext i1 %ok to i32\n  ret i32 %r\n}\n"
        }
        "__nv_isinfd" => {
            "define internal i32 @__nv_isinfd(double %x) alwaysinline {\n  %b = bitcast double %x to i64\n  %a = and i64 %b, 9223372036854775807\n  %ok = icmp eq i64 %a, 9218868437227405312\n  %r = zext i1 %ok to i32\n  ret i32 %r\n}\n"
        }
        "__nv_isnand" => {
            "define internal i32 @__nv_isnand(double %x) alwaysinline {\n  %ok = fcmp uno double %x, %x\n  %r = zext i1 %ok to i32\n  ret i32 %r\n}\n"
        }
        "__nv_signbitd" => {
            "define internal i32 @__nv_signbitd(double %x) alwaysinline {\n  %b = bitcast double %x to i64\n  %s = lshr i64 %b, 63\n  %r = trunc i64 %s to i32\n  ret i32 %r\n}\n"
        }
        // ---- Integer / bit / reinterpret ops ----
        "__nv_abs" => {
            "define internal i32 @__nv_abs(i32 %x) alwaysinline {\n  %n = sub i32 0, %x\n  %c = icmp slt i32 %x, 0\n  %r = select i1 %c, i32 %n, i32 %x\n  ret i32 %r\n}\n"
        }
        "__nv_llabs" => {
            "define internal i64 @__nv_llabs(i64 %x) alwaysinline {\n  %n = sub i64 0, %x\n  %c = icmp slt i64 %x, 0\n  %r = select i1 %c, i64 %n, i64 %x\n  ret i64 %r\n}\n"
        }
        "__nv_min" => {
            "define internal i32 @__nv_min(i32 %a, i32 %b) alwaysinline {\n  %c = icmp slt i32 %a, %b\n  %r = select i1 %c, i32 %a, i32 %b\n  ret i32 %r\n}\n"
        }
        "__nv_max" => {
            "define internal i32 @__nv_max(i32 %a, i32 %b) alwaysinline {\n  %c = icmp sgt i32 %a, %b\n  %r = select i1 %c, i32 %a, i32 %b\n  ret i32 %r\n}\n"
        }
        "__nv_umin" => {
            "define internal i32 @__nv_umin(i32 %a, i32 %b) alwaysinline {\n  %c = icmp ult i32 %a, %b\n  %r = select i1 %c, i32 %a, i32 %b\n  ret i32 %r\n}\n"
        }
        "__nv_umax" => {
            "define internal i32 @__nv_umax(i32 %a, i32 %b) alwaysinline {\n  %c = icmp ugt i32 %a, %b\n  %r = select i1 %c, i32 %a, i32 %b\n  ret i32 %r\n}\n"
        }
        "__nv_llmin" => {
            "define internal i64 @__nv_llmin(i64 %a, i64 %b) alwaysinline {\n  %c = icmp slt i64 %a, %b\n  %r = select i1 %c, i64 %a, i64 %b\n  ret i64 %r\n}\n"
        }
        "__nv_llmax" => {
            "define internal i64 @__nv_llmax(i64 %a, i64 %b) alwaysinline {\n  %c = icmp sgt i64 %a, %b\n  %r = select i1 %c, i64 %a, i64 %b\n  ret i64 %r\n}\n"
        }
        "__nv_ullmin" => {
            "define internal i64 @__nv_ullmin(i64 %a, i64 %b) alwaysinline {\n  %c = icmp ult i64 %a, %b\n  %r = select i1 %c, i64 %a, i64 %b\n  ret i64 %r\n}\n"
        }
        "__nv_ullmax" => {
            "define internal i64 @__nv_ullmax(i64 %a, i64 %b) alwaysinline {\n  %c = icmp ugt i64 %a, %b\n  %r = select i1 %c, i64 %a, i64 %b\n  ret i64 %r\n}\n"
        }
        "__nv_clz" => {
            "define internal i32 @__nv_clz(i32 %x) alwaysinline {\n  %r = call i32 @llvm.ctlz.i32(i32 %x, i1 false)\n  ret i32 %r\n}\n"
        }
        "__nv_clzll" => {
            "define internal i32 @__nv_clzll(i64 %x) alwaysinline {\n  %c = call i64 @llvm.ctlz.i64(i64 %x, i1 false)\n  %r = trunc i64 %c to i32\n  ret i32 %r\n}\n"
        }
        "__nv_ffs" => {
            "define internal i32 @__nv_ffs(i32 %x) alwaysinline {\n  %z = icmp eq i32 %x, 0\n  %c = call i32 @llvm.cttz.i32(i32 %x, i1 false)\n  %p = add i32 %c, 1\n  %r = select i1 %z, i32 0, i32 %p\n  ret i32 %r\n}\n"
        }
        "__nv_ffsll" => {
            "define internal i32 @__nv_ffsll(i64 %x) alwaysinline {\n  %z = icmp eq i64 %x, 0\n  %c = call i64 @llvm.cttz.i64(i64 %x, i1 false)\n  %c32 = trunc i64 %c to i32\n  %p = add i32 %c32, 1\n  %r = select i1 %z, i32 0, i32 %p\n  ret i32 %r\n}\n"
        }
        "__nv_popc" => {
            "define internal i32 @__nv_popc(i32 %x) alwaysinline {\n  %r = call i32 @llvm.ctpop.i32(i32 %x)\n  ret i32 %r\n}\n"
        }
        "__nv_popcll" => {
            "define internal i32 @__nv_popcll(i64 %x) alwaysinline {\n  %c = call i64 @llvm.ctpop.i64(i64 %x)\n  %r = trunc i64 %c to i32\n  ret i32 %r\n}\n"
        }
        "__nv_brev" => {
            "define internal i32 @__nv_brev(i32 %x) alwaysinline {\n  %r = call i32 @llvm.bitreverse.i32(i32 %x)\n  ret i32 %r\n}\n"
        }
        "__nv_brevll" => {
            "define internal i64 @__nv_brevll(i64 %x) alwaysinline {\n  %r = call i64 @llvm.bitreverse.i64(i64 %x)\n  ret i64 %r\n}\n"
        }
        "__nv_mulhi" => {
            "define internal i32 @__nv_mulhi(i32 %a, i32 %b) alwaysinline {\n  %ae = sext i32 %a to i64\n  %be = sext i32 %b to i64\n  %p = mul i64 %ae, %be\n  %s = ashr i64 %p, 32\n  %r = trunc i64 %s to i32\n  ret i32 %r\n}\n"
        }
        "__nv_umulhi" => {
            "define internal i32 @__nv_umulhi(i32 %a, i32 %b) alwaysinline {\n  %ae = zext i32 %a to i64\n  %be = zext i32 %b to i64\n  %p = mul i64 %ae, %be\n  %s = lshr i64 %p, 32\n  %r = trunc i64 %s to i32\n  ret i32 %r\n}\n"
        }
        "__nv_mul64hi" => {
            "define internal i64 @__nv_mul64hi(i64 %a, i64 %b) alwaysinline {\n  %ae = sext i64 %a to i128\n  %be = sext i64 %b to i128\n  %p = mul i128 %ae, %be\n  %s = ashr i128 %p, 64\n  %r = trunc i128 %s to i64\n  ret i64 %r\n}\n"
        }
        "__nv_umul64hi" => {
            "define internal i64 @__nv_umul64hi(i64 %a, i64 %b) alwaysinline {\n  %ae = zext i64 %a to i128\n  %be = zext i64 %b to i128\n  %p = mul i128 %ae, %be\n  %s = lshr i128 %p, 64\n  %r = trunc i128 %s to i64\n  ret i64 %r\n}\n"
        }
        "__nv_mul24" | "__nv_umul24" => {
            "define internal i32 @__nv_mul24(i32 %a, i32 %b) alwaysinline {\n  %r = mul i32 %a, %b\n  ret i32 %r\n}\n"
        }
        "__nv_sad" => {
            "define internal i32 @__nv_sad(i32 %a, i32 %b, i32 %c) alwaysinline {\n  %d = sub i32 %a, %b\n  %n = sub i32 0, %d\n  %lt = icmp slt i32 %d, 0\n  %abs = select i1 %lt, i32 %n, i32 %d\n  %r = add i32 %abs, %c\n  ret i32 %r\n}\n"
        }
        "__nv_usad" => {
            "define internal i32 @__nv_usad(i32 %a, i32 %b, i32 %c) alwaysinline {\n  %lt = icmp ult i32 %a, %b\n  %d1 = sub i32 %a, %b\n  %d2 = sub i32 %b, %a\n  %abs = select i1 %lt, i32 %d2, i32 %d1\n  %r = add i32 %abs, %c\n  ret i32 %r\n}\n"
        }
        "__nv_float_as_int" | "__nv_float_as_uint" => {
            "define internal i32 @__nv_float_as_int(float %x) alwaysinline {\n  %r = bitcast float %x to i32\n  ret i32 %r\n}\n"
        }
        "__nv_int_as_float" | "__nv_uint_as_float" => {
            "define internal float @__nv_int_as_float(i32 %x) alwaysinline {\n  %r = bitcast i32 %x to float\n  ret float %r\n}\n"
        }
        "__nv_double_as_longlong" => {
            "define internal i64 @__nv_double_as_longlong(double %x) alwaysinline {\n  %r = bitcast double %x to i64\n  ret i64 %r\n}\n"
        }
        "__nv_longlong_as_double" => {
            "define internal double @__nv_longlong_as_double(i64 %x) alwaysinline {\n  %r = bitcast i64 %x to double\n  ret double %r\n}\n"
        }
        _ => return None,
    };
    let out = if let Some(rest) = s.strip_prefix("define internal ") {
        // Rename definition head to match the exact requested alias (e.g. `__nv_fast_sinf`).
        if let Some(at_pos) = rest.find('@') {
            if let Some(lp) = rest[at_pos..].find('(') {
                format!(
                    "define internal {}@{}{}",
                    &rest[..at_pos],
                    name,
                    &rest[at_pos + lp..]
                )
            } else {
                s.to_owned()
            }
        } else {
            s.to_owned()
        }
    } else {
        s.to_owned()
    };
    Some(out)
}

const PURE_IR_MATH_HELPERS: &str = r#"
define internal float @__amda_ld_expf(float %x) alwaysinline {
  %t = fmul float %x, 0x3FF7154760000000
  %r = call float @llvm.exp2.f32(float %t)
  ret float %r
}

define internal float @__amda_ld_powf(float %a, float %b) alwaysinline {
  %b0 = fcmp oeq float %b, 0.0
  br i1 %b0, label %ret1, label %chk0
ret1:
  ret float 1.0
chk0:
  %a0 = fcmp oeq float %a, 0.0
  br i1 %a0, label %ret0, label %comp
ret0:
  %bp = fcmp ogt float %b, 0.0
  %z = select i1 %bp, float 0.0, float 0x7FF0000000000000
  ret float %z
comp:
  %aa = call float @llvm.fabs.f32(float %a)
  %la = call float @llvm.log2.f32(float %aa)
  %p = fmul float %b, %la
  %mag = call float @llvm.exp2.f32(float %p)
  ret float %mag
}

define internal double @__amda_ld_ldexp(double %x, i32 %exp_in) {
entry:
  %z = fcmp oeq double %x, 0.0
  br i1 %z, label %done, label %loop_hi
loop_hi:
  %xv = phi double [ %x, %entry ], [ %xv2, %loop_hi_step ]
  %ev = phi i32 [ %exp_in, %entry ], [ %ev2, %loop_hi_step ]
  %gt = icmp sgt i32 %ev, 1023
  br i1 %gt, label %loop_hi_step, label %loop_lo
loop_hi_step:
  %xv2 = fmul double %xv, 0x7FE0000000000000
  %ev2 = sub i32 %ev, 1023
  br label %loop_hi
loop_lo:
  %xl = phi double [ %xv, %loop_hi ], [ %xl2, %loop_lo_step ]
  %el = phi i32 [ %ev, %loop_hi ], [ %el2, %loop_lo_step ]
  %lt = icmp slt i32 %el, -1022
  br i1 %lt, label %loop_lo_step, label %scale_blk
loop_lo_step:
  %xl2 = fmul double %xl, 0x0010000000000000
  %el2 = add i32 %el, 1022
  br label %loop_lo
scale_blk:
  %eb = add i32 %el, 1023
  %eb64 = sext i32 %eb to i64
  %bits = shl i64 %eb64, 52
  %sc = bitcast i64 %bits to double
  %res = fmul double %xl, %sc
  ret double %res
done:
  ret double %x
}

define internal double @__amda_ld_sin_poly(double %r) alwaysinline {
  %r2 = fmul double %r, %r
  %p0 = call double @llvm.fma.f64(double 0xBD6AE7F3E733B81F, double %r2, double 0x3DE6124613A86D09)
  %p1 = call double @llvm.fma.f64(double %p0, double %r2, double 0xBE5AE64567F544E4)
  %p2 = call double @llvm.fma.f64(double %p1, double %r2, double 0x3EC71DE3A556C734)
  %p3 = call double @llvm.fma.f64(double %p2, double %r2, double 0xBF2A01A01A01A01A)
  %p4 = call double @llvm.fma.f64(double %p3, double %r2, double 0x3F81111111111111)
  %p5 = call double @llvm.fma.f64(double %p4, double %r2, double 0xBFC5555555555555)
  %r3 = fmul double %r, %r2
  %out = call double @llvm.fma.f64(double %r3, double %p5, double %r)
  ret double %out
}

define internal double @__amda_ld_cos_poly(double %r) alwaysinline {
  %r2 = fmul double %r, %r
  %p0 = call double @llvm.fma.f64(double 0x3D2AE7F3E733B81F, double %r2, double 0xBDA93974A8C07C9D)
  %p1 = call double @llvm.fma.f64(double %p0, double %r2, double 0x3E21EED8EFF8D898)
  %p2 = call double @llvm.fma.f64(double %p1, double %r2, double 0xBE927E4FB7789F5C)
  %p3 = call double @llvm.fma.f64(double %p2, double %r2, double 0x3EFA01A01A01A01A)
  %p4 = call double @llvm.fma.f64(double %p3, double %r2, double 0xBF56C16C16C16C17)
  %p5 = call double @llvm.fma.f64(double %p4, double %r2, double 0x3FA5555555555555)
  %p6 = call double @llvm.fma.f64(double %p5, double %r2, double -0.5)
  %out = call double @llvm.fma.f64(double %r2, double %p6, double 1.0)
  ret double %out
}

define internal double @__amda_ld_sin(double %x) {
entry:
  %xs = fmul double %x, 0x3FE45F306DC9C883
  %q = call double @llvm.rint.f64(double %xs)
  %nq = fneg double %q
  %r1 = call double @llvm.fma.f64(double %nq, double 0x3FF921FB54442D18, double %x)
  %r = call double @llvm.fma.f64(double %nq, double 0x3C91A62633145C07, double %r1)
  %qi = fptosi double %q to i64
  %m = and i64 %qi, 3
  switch i64 %m, label %q3 [
    i64 0, label %q0
    i64 1, label %q1
    i64 2, label %q2
  ]
q0:
  %s0 = call double @__amda_ld_sin_poly(double %r)
  ret double %s0
q1:
  %c1 = call double @__amda_ld_cos_poly(double %r)
  ret double %c1
q2:
  %s2 = call double @__amda_ld_sin_poly(double %r)
  %ns2 = fneg double %s2
  ret double %ns2
q3:
  %c3 = call double @__amda_ld_cos_poly(double %r)
  %nc3 = fneg double %c3
  ret double %nc3
}

define internal double @__amda_ld_cos(double %x) {
entry:
  %xs = fmul double %x, 0x3FE45F306DC9C883
  %q = call double @llvm.rint.f64(double %xs)
  %nq = fneg double %q
  %r1 = call double @llvm.fma.f64(double %nq, double 0x3FF921FB54442D18, double %x)
  %r = call double @llvm.fma.f64(double %nq, double 0x3C91A62633145C07, double %r1)
  %qi = fptosi double %q to i64
  %m = and i64 %qi, 3
  switch i64 %m, label %q3 [
    i64 0, label %q0
    i64 1, label %q1
    i64 2, label %q2
  ]
q0:
  %c0 = call double @__amda_ld_cos_poly(double %r)
  ret double %c0
q1:
  %s1 = call double @__amda_ld_sin_poly(double %r)
  %ns1 = fneg double %s1
  ret double %ns1
q2:
  %c2 = call double @__amda_ld_cos_poly(double %r)
  %nc2 = fneg double %c2
  ret double %nc2
q3:
  %s3 = call double @__amda_ld_sin_poly(double %r)
  ret double %s3
}

define internal double @__amda_ld_exp(double %x) {
entry:
  %hi = fcmp ogt double %x, 709.782712893384
  br i1 %hi, label %ret_inf, label %chk_lo
ret_inf:
  ret double 0x7FF0000000000000
chk_lo:
  %lo = fcmp olt double %x, -745.1332191019412
  br i1 %lo, label %ret_zero, label %comp
ret_zero:
  ret double 0.0
comp:
  %t = fmul double %x, 0x3FF71547652B82FE
  %kd = call double @llvm.rint.f64(double %t)
  %k = fptosi double %kd to i32
  %nkd = fneg double %kd
  %r1 = call double @llvm.fma.f64(double %nkd, double 0x3FE62E42FEFA39EF, double %x)
  %r = call double @llvm.fma.f64(double %nkd, double 0x3C7ABC9E3B39803F, double %r1)
  %p1 = call double @llvm.fma.f64(double 0x3DE6124613A86D09, double %r, double 0x3E21EED8EFF8D898)
  %p2 = call double @llvm.fma.f64(double %p1, double %r, double 0x3E5AE64567F544E4)
  %p3 = call double @llvm.fma.f64(double %p2, double %r, double 0x3E927E4FB7789F5C)
  %p4 = call double @llvm.fma.f64(double %p3, double %r, double 0x3EC71DE3A556C734)
  %p5 = call double @llvm.fma.f64(double %p4, double %r, double 0x3EFA01A01A01A01A)
  %p6 = call double @llvm.fma.f64(double %p5, double %r, double 0x3F2A01A01A01A01A)
  %p7 = call double @llvm.fma.f64(double %p6, double %r, double 0x3F56C16C16C16C17)
  %p8 = call double @llvm.fma.f64(double %p7, double %r, double 0x3F81111111111111)
  %p9 = call double @llvm.fma.f64(double %p8, double %r, double 0x3FA5555555555555)
  %p10 = call double @llvm.fma.f64(double %p9, double %r, double 0x3FC5555555555555)
  %p11 = call double @llvm.fma.f64(double %p10, double %r, double 0.5)
  %r2 = fmul double %r, %r
  %lin = fadd double 1.0, %r
  %ex = call double @llvm.fma.f64(double %r2, double %p11, double %lin)
  %out = call double @__amda_ld_ldexp(double %ex, i32 %k)
  ret double %out
}

define internal double @__amda_ld_log(double %x) {
entry:
  %z = fcmp oeq double %x, 0.0
  br i1 %z, label %ret_ninf, label %chk_neg
ret_ninf:
  ret double 0xFFF0000000000000
chk_neg:
  %neg = fcmp olt double %x, 0.0
  br i1 %neg, label %ret_nan, label %comp
ret_nan:
  ret double 0x7FF8000000000000
comp:
  %bits0 = bitcast double %x to i64
  %es0 = lshr i64 %bits0, 52
  %em0 = and i64 %es0, 2047
  %e0 = sub i64 %em0, 1023
  %issub = icmp eq i64 %e0, -1023
  %xadj = select i1 %issub, double 4503599627370496.0, double 1.0
  %xnorm = fmul double %x, %xadj
  %bits = bitcast double %xnorm to i64
  %es = lshr i64 %bits, 52
  %em = and i64 %es, 2047
  %e1 = sub i64 %em, 1023
  %sub_off = select i1 %issub, i64 52, i64 0
  %e2 = sub i64 %e1, %sub_off
  %mant = and i64 %bits, 4503599627370495
  %mbits = or i64 %mant, 4607182418800017408
  %m0 = bitcast i64 %mbits to double
  %big = fcmp ogt double %m0, 0x3FF6A09E667F3BCD
  %m = select i1 %big, double 0.5, double 1.0
  %mval = fmul double %m0, %m
  %eadd = select i1 %big, i64 1, i64 0
  %efin = add i64 %e2, %eadd
  %num = fsub double %mval, 1.0
  %den = fadd double %mval, 1.0
  %t = fdiv double %num, %den
  %t2 = fmul double %t, %t
  %p1 = call double @llvm.fma.f64(double 0x3FB1111111111111, double %t2, double 0x3FB3B13B13B13B14)
  %p2 = call double @llvm.fma.f64(double %p1, double %t2, double 0x3FB745D1745D1746)
  %p3 = call double @llvm.fma.f64(double %p2, double %t2, double 0x3FBC71C71C71C71C)
  %p4 = call double @llvm.fma.f64(double %p3, double %t2, double 0x3FC2492492492492)
  %p5 = call double @llvm.fma.f64(double %p4, double %t2, double 0x3FC999999999999A)
  %p6 = call double @llvm.fma.f64(double %p5, double %t2, double 0x3FD5555555555555)
  %p7 = call double @llvm.fma.f64(double %p6, double %t2, double 1.0)
  %twot = fmul double 2.0, %t
  %ef = sitofp i64 %efin to double
  %tp = fmul double %twot, %p7
  %lo_term = call double @llvm.fma.f64(double %ef, double 0x3C7ABC9E3B39803F, double %tp)
  %out = call double @llvm.fma.f64(double %ef, double 0x3FE62E42FEFA39EF, double %lo_term)
  ret double %out
}

define internal double @__amda_ld_pow(double %a, double %b) {
entry:
  %b0 = fcmp oeq double %b, 0.0
  br i1 %b0, label %ret1, label %chk0
ret1:
  ret double 1.0
chk0:
  %a0 = fcmp oeq double %a, 0.0
  br i1 %a0, label %ret0, label %comp
ret0:
  %bp = fcmp ogt double %b, 0.0
  %z = select i1 %bp, double 0.0, double 0x7FF0000000000000
  ret double %z
comp:
  %aa = call double @llvm.fabs.f64(double %a)
  %la = call double @__amda_ld_log(double %aa)
  %p = fmul double %b, %la
  %mag = call double @__amda_ld_exp(double %p)
  %an = fcmp olt double %a, 0.0
  br i1 %an, label %signchk, label %done
signchk:
  %rb = call double @llvm.rint.f64(double %b)
  %isint = fcmp oeq double %rb, %b
  %ib = fptosi double %rb to i64
  %odd = and i64 %ib, 1
  %isodd = icmp ne i64 %odd, 0
  %negate = and i1 %isint, %isodd
  %nm = fneg double %mag
  %sr = select i1 %negate, double %nm, double %mag
  ret double %sr
done:
  ret double %mag
}

define internal double @__amda_ld_atan(double %x_in) {
entry:
  %ax = call double @llvm.fabs.f64(double %x_in)
  %gt1 = fcmp ogt double %ax, 1.0
  %inv = fdiv double 1.0, %ax
  %z = select i1 %gt1, double %inv, double %ax
  %gt_mid = fcmp ogt double %z, 0.41421356237309503
  %tm_num = fsub double %z, 1.0
  %tm_den = fadd double %z, 1.0
  %tm = fdiv double %tm_num, %tm_den
  %u = select i1 %gt_mid, double %tm, double %z
  %u2 = fmul double %u, %u
  %q1 = call double @llvm.fma.f64(double 0x3FA47AE147AE147B, double %u2, double 0xBFA642C8590B2164)
  %q2 = call double @llvm.fma.f64(double %q1, double %u2, double 0x3FA8618618618618)
  %q3 = call double @llvm.fma.f64(double %q2, double %u2, double 0xBFAAF286BCA1AF28)
  %q4 = call double @llvm.fma.f64(double %q3, double %u2, double 0x3FAE1E1E1E1E1E1E)
  %q5 = call double @llvm.fma.f64(double %q4, double %u2, double 0xBFB1111111111111)
  %q6 = call double @llvm.fma.f64(double %q5, double %u2, double 0x3FB3B13B13B13B14)
  %q7 = call double @llvm.fma.f64(double %q6, double %u2, double 0xBFB745D1745D1746)
  %q8 = call double @llvm.fma.f64(double %q7, double %u2, double 0x3FBC71C71C71C71C)
  %q9 = call double @llvm.fma.f64(double %q8, double %u2, double 0xBFC2492492492492)
  %q10 = call double @llvm.fma.f64(double %q9, double %u2, double 0x3FC999999999999A)
  %q11 = call double @llvm.fma.f64(double %q10, double %u2, double 0xBFD5555555555555)
  %u3 = fmul double %u, %u2
  %base = call double @llvm.fma.f64(double %u3, double %q11, double %u)
  %mid_adj = fadd double %base, 0x3FE921FB54442D18
  %a0 = select i1 %gt_mid, double %mid_adj, double %base
  %hi_adj = fsub double 0x3FF921FB54442D18, %a0
  %mag = select i1 %gt1, double %hi_adj, double %a0
  %res = call double @llvm.copysign.f64(double %mag, double %x_in)
  ret double %res
}

define internal double @__amda_ld_atan2(double %y, double %x) {
entry:
  %xp = fcmp ogt double %x, 0.0
  br i1 %xp, label %b_xp, label %chk_xn
b_xp:
  %q1 = fdiv double %y, %x
  %r1 = call double @__amda_ld_atan(double %q1)
  ret double %r1
chk_xn:
  %xn = fcmp olt double %x, 0.0
  br i1 %xn, label %b_xn, label %b_x0
b_xn:
  %q2 = fdiv double %y, %x
  %a2 = call double @__amda_ld_atan(double %q2)
  %yge = fcmp oge double %y, 0.0
  %pi_s = select i1 %yge, double 0x400921FB54442D18, double 0xC00921FB54442D18
  %r2 = fadd double %a2, %pi_s
  ret double %r2
b_x0:
  %yp = fcmp ogt double %y, 0.0
  %yn = fcmp olt double %y, 0.0
  %rn = select i1 %yn, double 0xBFF921FB54442D18, double 0.0
  %r3 = select i1 %yp, double 0x3FF921FB54442D18, double %rn
  ret double %r3
}

define internal double @__amda_ld_erf(double %x_in) {
entry:
  %ax = call double @llvm.fabs.f64(double %x_in)
  %is_small = fcmp ole double %ax, 1.25
  br i1 %is_small, label %small, label %large
small:
  %x2 = fmul double %ax, %ax
  %s1 = call double @llvm.fma.f64(double 0x3C5377C2110F2083, double %x2, double 0xBC97271CBE5863EC)
  %s2 = call double @llvm.fma.f64(double %s1, double %x2, double 0x3CDA173A167FBA4D)
  %s3 = call double @llvm.fma.f64(double %s2, double %x2, double 0xBD1BC6250FB14231)
  %s4 = call double @llvm.fma.f64(double %s3, double %x2, double 0x3D5BD577E658D020)
  %s5 = call double @llvm.fma.f64(double %s4, double %x2, double 0xBD9A289EE7E40F74)
  %s6 = call double @llvm.fma.f64(double %s5, double %x2, double 0x3DD6F448E13E85E1)
  %s7 = call double @llvm.fma.f64(double %s6, double %x2, double 0xBE12B67310AA9F3A)
  %s8 = call double @llvm.fma.f64(double %s7, double %x2, double 0x3E4C2E3054870B38)
  %s9 = call double @llvm.fma.f64(double %s8, double %x2, double 0xBE83777C55568CCD)
  %s10 = call double @llvm.fma.f64(double %s9, double %x2, double 0x3EB87A00187A0018)
  %s11 = call double @llvm.fma.f64(double %s10, double %x2, double 0xBEEBBD779334EF0B)
  %s12 = call double @llvm.fma.f64(double %s11, double %x2, double 0x3F1C01C01C01C01C)
  %s13 = call double @llvm.fma.f64(double %s12, double %x2, double 0xBF48D3018D3018D3)
  %s14 = call double @llvm.fma.f64(double %s13, double %x2, double 0x3F72F684BDA12F68)
  %s15 = call double @llvm.fma.f64(double %s14, double %x2, double 0xBF98618618618618)
  %s16 = call double @llvm.fma.f64(double %s15, double %x2, double 0x3FB999999999999A)
  %s17 = call double @llvm.fma.f64(double %s16, double %x2, double 0xBFD5555555555555)
  %s18 = call double @llvm.fma.f64(double %s17, double %x2, double 0x3FF0000000000000)
  %scaled = fmul double %ax, 0x3FF20DD750429B6D
  %smag = fmul double %scaled, %s18
  %sres = call double @llvm.copysign.f64(double %smag, double %x_in)
  ret double %sres
large:
  %d1 = call double @llvm.fma.f64(double 0.3275911, double %ax, double 1.0)
  %t = fdiv double 1.0, %d1
  %p1 = call double @llvm.fma.f64(double 1.061405429, double %t, double -1.453152027)
  %p2 = call double @llvm.fma.f64(double %p1, double %t, double 1.421413741)
  %p3 = call double @llvm.fma.f64(double %p2, double %t, double -0.284496736)
  %p4 = call double @llvm.fma.f64(double %p3, double %t, double 0.254829592)
  %pt = fmul double %p4, %t
  %nx2 = fmul double %ax, %ax
  %negx2 = fneg double %nx2
  %ex = call double @__amda_ld_exp(double %negx2)
  %prod = fmul double %pt, %ex
  %mag = fsub double 1.0, %prod
  %res = call double @llvm.copysign.f64(double %mag, double %x_in)
  ret double %res
}
"#;

const AMDGPU_INTRINSIC_DECLS: &str = r#"
declare i32 @llvm.amdgcn.workitem.id.x() #amda_rn
declare i32 @llvm.amdgcn.workitem.id.y() #amda_rn
declare i32 @llvm.amdgcn.workitem.id.z() #amda_rn
declare i32 @llvm.amdgcn.workgroup.id.x() #amda_rn
declare i32 @llvm.amdgcn.workgroup.id.y() #amda_rn
declare i32 @llvm.amdgcn.workgroup.id.z() #amda_rn
declare ptr addrspace(4) @llvm.amdgcn.dispatch.ptr() #amda_rn
declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32) #amda_rn
declare i32 @llvm.amdgcn.mbcnt.hi(i32, i32) #amda_rn
declare void @llvm.amdgcn.s.barrier()
declare i32 @llvm.amdgcn.ds.bpermute(i32, i32)
declare i32 @llvm.amdgcn.ballot.i32(i1)
declare i64 @llvm.amdgcn.ballot.i64(i1)
"#;

const COMMON_MATH_INTRINSIC_DECLS: &str = r#"
declare float @llvm.fma.f32(float, float, float)
declare double @llvm.fma.f64(double, double, double)
declare float @llvm.sqrt.f32(float)
declare double @llvm.sqrt.f64(double)
declare float @llvm.fabs.f32(float)
declare double @llvm.fabs.f64(double)
declare float @llvm.minnum.f32(float, float)
declare double @llvm.minnum.f64(double, double)
declare float @llvm.maxnum.f32(float, float)
declare double @llvm.maxnum.f64(double, double)
declare float @llvm.floor.f32(float)
declare double @llvm.floor.f64(double)
declare float @llvm.ceil.f32(float)
declare double @llvm.ceil.f64(double)
declare float @llvm.trunc.f32(float)
declare double @llvm.trunc.f64(double)
declare float @llvm.round.f32(float)
declare double @llvm.round.f64(double)
declare float @llvm.rint.f32(float)
declare double @llvm.rint.f64(double)
declare float @llvm.copysign.f32(float, float)
declare double @llvm.copysign.f64(double, double)
declare float @llvm.sin.f32(float)
declare float @llvm.cos.f32(float)
declare float @llvm.exp2.f32(float)
declare float @llvm.log2.f32(float)
declare i32 @llvm.ctlz.i32(i32, i1)
declare i64 @llvm.ctlz.i64(i64, i1)
declare i32 @llvm.cttz.i32(i32, i1)
declare i64 @llvm.cttz.i64(i64, i1)
declare i32 @llvm.ctpop.i32(i32)
declare i64 @llvm.ctpop.i64(i64)
declare i32 @llvm.bitreverse.i32(i32)
declare i64 @llvm.bitreverse.i64(i64)
"#;

fn next_free_attr_group_id(ir: &str) -> u32 {
    let mut max_id = 0u32;
    for line in ir.lines() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("attributes #") {
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if let Ok(n) = digits.parse::<u32>() {
                max_id = max_id.max(n + 1);
            }
        }
    }
    max_id.max(100)
}

fn replace_all_intrinsic_refs(ir: &str, renames: &[(String, String)]) -> String {
    let mut out = ir.to_owned();
    for (old_name, new_name) in renames {
        let quoted_needle = format!("@\"{old_name}\"");
        let repl = format!("@{new_name}");
        if out.contains(&quoted_needle) {
            out = out.replace(&quoted_needle, &repl);
        }
        let needle = format!("@{old_name}");
        if old_name != new_name && out.contains(&needle) {
            out = out.replace(&needle, &repl);
        }
    }
    out
}

fn strip_nvvm_metadata(ir: &str) -> String {
    let mut out = String::with_capacity(ir.len());
    for line in ir.lines() {
        let t = line.trim_start();
        if t.starts_with("!nvvm.annotations") || t.starts_with("!nvvmir.version") {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn append_missing_intrinsic_decls(body: &mut String, decls: &str, rn_attr_id: Option<u32>) {
    for line in decls.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(name) = extract_declared_symbol_name(t) {
            let marker = format!("@{name}(");
            let declare_marker = "declare ";
            let already_declared = body
                .lines()
                .any(|l| l.trim_start().starts_with(declare_marker) && l.contains(&marker));
            if !already_declared {
                if let Some(id) = rn_attr_id {
                    body.push_str(&t.replace("#amda_rn", &format!("#{id}")));
                } else {
                    body.push_str(t);
                }
                body.push('\n');
            }
        }
    }
}

/// Rewrites normalized NVVM IR into self-contained AMDGPU COv5 LLVM IR targeting `target`.
pub fn rewrite_nvvm_ir_to_amdgpu(nvvm_ir: &str, target: IsaTarget) -> Result<String, CompileError> {
    if nvvm_ir_has_inline_asm(nvvm_ir) {
        return Err(CompileError::LoweringError(
            "NVVM IR contains inline PTX assembly; fallback to PTX required".to_owned(),
        ));
    }

    let opaque = normalize_typed_pointers_to_opaque(nvvm_ir);
    let kernels = parse_nvvm_kernel_names(&opaque);
    let kern_attr_id = next_free_attr_group_id(&opaque);
    let rn_attr_id = kern_attr_id + 1;

    let mut renames: Vec<(String, String)> = Vec::new();
    let mut emitted_nvvm_bodies = Vec::new();
    let mut seen_nvvm_syms = HashSet::new();
    let mut emitted_libdev_bodies = Vec::new();
    let mut seen_libdev_syms = HashSet::new();
    let mut unsupported_libdev = Vec::new();

    let mut out = String::with_capacity(opaque.len() + 8192);
    out.push_str(&format!("target datalayout = \"{AMDGPU_COV5_DATALAYOUT}\"\n"));
    out.push_str("target triple = \"amdgcn-amd-amdhsa\"\n");

    let mut in_define = false;
    for line in opaque.lines() {
        let code = strip_ir_comment(line);
        let trimmed = code.trim();
        if trimmed.starts_with("target datalayout") || trimmed.starts_with("target triple") {
            continue;
        }
        if trimmed.starts_with("!nvvm.annotations") || trimmed.starts_with("!nvvmir.version") {
            continue;
        }
        if trimmed.starts_with("declare ") {
            if let Some(sym) = extract_declared_symbol_name(trimmed) {
                if sym.starts_with("llvm.nvvm.") {
                    if let Some((new_sym, body)) = nvvm_intrinsic_body(&sym, target) {
                        renames.push((sym, new_sym.to_owned()));
                        if seen_nvvm_syms.insert(new_sym.to_owned()) {
                            emitted_nvvm_bodies.push(body);
                        }
                        continue;
                    }
                    return Err(CompileError::LoweringError(format!(
                        "unsupported NVVM intrinsic '@{sym}'; fallback to PTX required"
                    )));
                }
                if sym.starts_with("__nv_") {
                    if let Some(body) = emit_libdevice_body(&sym) {
                        renames.push((sym.clone(), sym.clone()));
                        if seen_libdev_syms.insert(sym) {
                            emitted_libdev_bodies.push(body);
                        }
                        continue;
                    }
                    unsupported_libdev.push(sym);
                    continue;
                }
            }
        }
        if trimmed.starts_with("define ") {
            in_define = true;
            if let Some(fn_name) = extract_defined_func_name(trimmed) {
                let is_ptx_kernel = trimmed.contains("ptx_kernel");
                if (kernels.contains(&fn_name) || is_ptx_kernel)
                    && !trimmed.contains("amdgpu_kernel")
                {
                    let mut rewritten = if is_ptx_kernel {
                        line.replacen("ptx_kernel", "amdgpu_kernel", 1)
                    } else {
                        line.replacen("define ", "define amdgpu_kernel ", 1)
                    };
                    if let Some(brace_pos) = rewritten.rfind('{') {
                        rewritten = format!(
                            "{} #{kern_attr_id} {}",
                            rewritten[..brace_pos].trim_end(),
                            &rewritten[brace_pos..]
                        );
                    }
                    out.push_str(&rewritten);
                    out.push('\n');
                    continue;
                }
                if trimmed.contains("ptx_device ") {
                    out.push_str(&line.replacen("ptx_device ", "", 1));
                    out.push('\n');
                    continue;
                }
            }
        }
        if in_define {
            if trimmed == "}" {
                in_define = false;
            }
            if trimmed.contains("= alloca ") {
                out.push_str(&rewrite_alloca_to_as5(line));
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }

    if !unsupported_libdev.is_empty() {
        return Err(CompileError::LoweringError(format!(
            "unsupported libdevice symbol(s) {:?}; fallback to PTX required",
            unsupported_libdev
        )));
    }

    // Apply `@llvm.nvvm.*` -> `@__amda_nvvm_*` renames across the body (longest name first so
    // prefix names like `tid.x` never clobber longer symbols).
    renames.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    let mut final_ir = replace_all_intrinsic_refs(&out, &renames);

    // Emit any transitive `@__amda_nvvm_*` helpers referenced by `shfl.sync.*.f32` / `shfl.sync.*.i32`.
    for dep_nvvm in [
        "llvm.nvvm.shfl.sync.idx.i32",
        "llvm.nvvm.shfl.sync.down.i32",
        "llvm.nvvm.shfl.sync.up.i32",
        "llvm.nvvm.shfl.sync.bfly.i32",
        "llvm.nvvm.read.ptx.sreg.laneid",
    ] {
        if let Some((dep_sym, dep_body)) = nvvm_intrinsic_body(dep_nvvm, target) {
            if !seen_nvvm_syms.contains(dep_sym) {
                let needle = format!("@{dep_sym}(");
                if emitted_nvvm_bodies.iter().any(|b| b.contains(&needle)) {
                    seen_nvvm_syms.insert(dep_sym.to_owned());
                    emitted_nvvm_bodies.push(dep_body);
                }
            }
        }
    }

    for body in emitted_nvvm_bodies {
        final_ir.push('\n');
        final_ir.push_str(&body);
    }
    let need_math_helpers = !emitted_libdev_bodies.is_empty();
    for body in emitted_libdev_bodies {
        final_ir.push('\n');
        final_ir.push_str(&body);
    }
    if need_math_helpers {
        final_ir.push('\n');
        final_ir.push_str(PURE_IR_MATH_HELPERS);
    }
    final_ir.push('\n');
    append_missing_intrinsic_decls(&mut final_ir, AMDGPU_INTRINSIC_DECLS, Some(rn_attr_id));
    append_missing_intrinsic_decls(&mut final_ir, COMMON_MATH_INTRINSIC_DECLS, None);
    final_ir.push_str(&format!(
        "\nattributes #{kern_attr_id} = {{ \"amdgpu-flat-work-group-size\"=\"1,1024\" \"uniform-work-group-size\"=\"true\" }}\n\
         attributes #{rn_attr_id} = {{ nounwind readnone speculatable willreturn }}\n"
    ));
    Ok(final_ir)
}

/// Compiles one or more NVVM IR modules directly into a verified AMDGPU COv5 `.hsaco` binary
/// via `opt` (when available) + `llc` + `ld.lld -shared`, with SHA-256 single-flight disk caching.
pub fn compile_nvvm_ir_to_hsaco(
    ir_modules: &[&str],
    target: IsaTarget,
    opt_level: u8,
) -> Result<Vec<u8>, CompileError> {
    if ir_modules.is_empty() {
        return Err(CompileError::LoweringError(
            "no NVVM IR modules provided".to_owned(),
        ));
    }
    let merged = join_nvvm_ir_modules(ir_modules);
    let clamped_opt = opt_level.min(3);

    let mut hash_in = Vec::with_capacity(merged.len() + 64);
    hash_in.extend_from_slice(b"amda-nvvm-hsaco-v1\0");
    hash_in.extend_from_slice(target.as_str().as_bytes());
    hash_in.push(0);
    hash_in.push(clamped_opt);
    hash_in.push(0);
    hash_in.extend_from_slice(merged.as_bytes());
    let key = to_hex(&sha256(&hash_in));
    let cache_fname = format!("{key}.{}.hsaco", target.as_str());
    let cdir = nvvm_cache_dir();

    if let Some(dir) = &cdir {
        if let Ok(bin) = fs::read(dir.join(&cache_fname)) {
            if is_plausible_elf64_hsaco(&bin) && parse_hsaco(&bin).is_ok_and(|img| img.isa == target)
            {
                return Ok(bin);
            }
        }
    }

    let _lock = cdir
        .as_deref()
        .and_then(|dir| acquire_single_flight_lock(dir, &key));
    if let Some(dir) = &cdir {
        if let Ok(bin) = fs::read(dir.join(&cache_fname)) {
            if is_plausible_elf64_hsaco(&bin) && parse_hsaco(&bin).is_ok_and(|img| img.isa == target)
            {
                return Ok(bin);
            }
        }
    }

    let amdgpu_ir = {
        let linked = link_nvvm_ir_modules(ir_modules, NVPTX64_DATALAYOUT, "nvptx64-nvidia-cuda")?;
        rewrite_nvvm_ir_to_amdgpu(&linked, target)?
    };
    let tools = LlvmToolchain::discover();
    let llc = tools.llc.ok_or_else(|| {
        CompileError::LoweringError("llc not found (required for NVVM-IR -> HSACO)".to_owned())
    })?;
    let lld = tools.lld.ok_or_else(|| {
        CompileError::LoweringError("ld.lld not found (required for NVVM-IR -> HSACO)".to_owned())
    })?;

    let tmp = NvvmTempDir::create("nvvm_hsaco")?;
    let ll_path = tmp.0.join("module.ll");
    let opt_bc_path = tmp.0.join("module.opt.bc");
    let obj_path = tmp.0.join("module.o");
    let hsaco_path = tmp.0.join("module.hsaco");
    fs::write(&ll_path, amdgpu_ir.as_bytes())
        .map_err(|e| CompileError::CacheIo(format!("write NVVM->AMDGPU IR: {e}")))?;

    let llc_input = if let Some(opt_bin) = &tools.opt {
        let passes = format!("-passes=default<O{clamped_opt}>");
        let opt_res = Command::new(opt_bin)
            .arg(&passes)
            .arg(&ll_path)
            .arg("-o")
            .arg(&opt_bc_path)
            .output()
            .map_err(|e| CompileError::LoweringError(format!("failed to execute opt: {e}")))?;
        if !opt_res.status.success() {
            return Err(CompileError::LoweringError(format!(
                "LLVM opt failed on lowered NVVM IR ({}):\n{}",
                opt_res.status,
                String::from_utf8_lossy(&opt_res.stderr)
            )));
        }
        &opt_bc_path
    } else {
        &ll_path
    };

    let mcpu = format!("-mcpu={}", target.as_str());
    let opt_flag = format!("-O{clamped_opt}");
    let llc_res = Command::new(&llc)
        .args([
            "-mtriple=amdgcn-amd-amdhsa",
            &mcpu,
            "--amdhsa-code-object-version=5",
            &opt_flag,
            "-filetype=obj",
        ])
        .arg(llc_input)
        .arg("-o")
        .arg(&obj_path)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute llc: {e}")))?;
    if !llc_res.status.success() {
        return Err(CompileError::LoweringError(format!(
            "LLVM llc failed for {} ({}):\n{}",
            target,
            llc_res.status,
            String::from_utf8_lossy(&llc_res.stderr)
        )));
    }

    let lld_res = Command::new(&lld)
        .arg("-shared")
        .arg(&obj_path)
        .arg("-o")
        .arg(&hsaco_path)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute ld.lld: {e}")))?;
    if !lld_res.status.success() {
        return Err(CompileError::LoweringError(format!(
            "ld.lld -shared failed ({}):\n{}",
            lld_res.status,
            String::from_utf8_lossy(&lld_res.stderr)
        )));
    }

    let hsaco = fs::read(&hsaco_path)
        .map_err(|e| CompileError::CacheIo(format!("read emitted HSACO: {e}")))?;
    let parsed = parse_hsaco(&hsaco)
        .map_err(|e| CompileError::LoweringError(format!("invalid emitted HSACO: {e}")))?;
    if parsed.isa != target {
        return Err(CompileError::LoweringError(format!(
            "emitted HSACO ISA mismatch: expected {target}, got {}",
            parsed.isa
        )));
    }

    if let Some(dir) = &cdir {
        let _ = write_bytes_atomic(dir, &cache_fname, &hsaco);
    }
    Ok(hsaco)
}

/// Compiles one or more NVVM IR modules into UTF-8 PTX text via `llc -mtriple=nvptx64-nvidia-cuda`
/// (used by clean-room `libnvvm.so.4` so `numba`'s `get_asm_strs()` / `inspect_asm()` work).
pub fn compile_nvvm_ir_to_ptx(
    ir_modules: &[&str],
    sm_arch: &str,
    opt_level: u8,
) -> Result<String, CompileError> {
    if ir_modules.is_empty() {
        return Err(CompileError::LoweringError(
            "no NVVM IR modules provided".to_owned(),
        ));
    }
    let opaque = link_nvvm_ir_modules(ir_modules, NVPTX64_DATALAYOUT, "nvptx64-nvidia-cuda")?;
    let kernels = parse_nvvm_kernel_names(&opaque);

    let mut out = String::with_capacity(opaque.len() + 4096);
    out.push_str(&format!("target datalayout = \"{NVPTX64_DATALAYOUT}\"\n"));
    out.push_str("target triple = \"nvptx64-nvidia-cuda\"\n");

    let mut stripped = strip_nvvm_metadata(&opaque);
    // Keep `!nvvm.annotations` entries for NVPTX kernel promotion via `ptx_kernel` calling conv
    // (modern LLVM 18-22 `llc -mtriple=nvptx64-nvidia-cuda` accepts `ptx_kernel` directly!).
    // Leave `declare ... @__nv_*` declarations intact rather than expanding AMDGPU math
    // intrinsics (`@llvm.sin.f32`, etc.), which crash LLVM 18 NVPTX ISel with SIGABRT.
    let mut body = String::with_capacity(stripped.len() + 4096);
    for line in stripped.lines() {
        let code = strip_ir_comment(line);
        let trimmed = code.trim();
        if trimmed.starts_with("target datalayout") || trimmed.starts_with("target triple") {
            continue;
        }
        if trimmed.starts_with("define ") {
            if let Some(fn_name) = extract_defined_func_name(trimmed) {
                if kernels.contains(&fn_name) && !trimmed.contains("ptx_kernel") {
                    body.push_str(&line.replacen("define ", "define ptx_kernel ", 1));
                    body.push('\n');
                    continue;
                }
            }
        }
        body.push_str(line);
        body.push('\n');
    }
    stripped.clear();
    out.push_str(&body);
    out.push('\n');

    let tools = LlvmToolchain::discover();
    let llc = tools.llc.ok_or_else(|| {
        CompileError::LoweringError("llc not found (required for NVVM-IR -> PTX)".to_owned())
    })?;
    let tmp = NvvmTempDir::create("nvvm_ptx")?;
    let ll_path = tmp.0.join("module.ll");
    let ptx_path = tmp.0.join("module.ptx");
    fs::write(&ll_path, out.as_bytes())
        .map_err(|e| CompileError::CacheIo(format!("write NVVM->PTX IR: {e}")))?;

    let mcpu = format!("-mcpu={sm_arch}");
    let opt_flag = format!("-O{}", opt_level.min(3));
    let res = Command::new(&llc)
        .args([
            "-mtriple=nvptx64-nvidia-cuda",
            &mcpu,
            "-mattr=+ptx78",
            &opt_flag,
        ])
        .arg(&ll_path)
        .arg("-o")
        .arg(&ptx_path)
        .output()
        .map_err(|e| CompileError::LoweringError(format!("failed to execute llc (nvptx64): {e}")))?;
    if !res.status.success() {
        return Err(CompileError::LoweringError(format!(
            "LLVM llc (nvptx64) failed ({}):\n{}",
            res.status,
            String::from_utf8_lossy(&res.stderr)
        )));
    }
    fs::read_to_string(&ptx_path)
        .map_err(|e| CompileError::CacheIo(format!("read emitted PTX: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_llvmlite_typed_pointers_and_preserves_addrspaces() {
        let ir = r#"
@smem = external addrspace(3) global [0 x i8], align 16
define void @k(float* %a, i8 addrspace(3)* %b, double** %pp, { i64, float* }* %st) {
  %p = getelementptr inbounds [0 x i8], [0 x i8] addrspace(3)* @smem, i64 0, i64 0
  %v = load float, float* %a, align 4
  store float %v, float* %a, align 4
  ret void
}
declare void @llvm.memset.p0i8.i64(i8* nocapture writeonly, i8, i64, i1 immarg)
"#;
        let norm = normalize_typed_pointers_to_opaque(ir);
        assert!(norm.contains("define void @k(ptr %a, ptr addrspace(3) %b, ptr %pp, ptr %st)"));
        assert!(norm.contains("getelementptr inbounds [0 x i8], ptr addrspace(3) @smem"));
        assert!(norm.contains("load float, ptr %a"));
        assert!(norm.contains("declare void @llvm.memset.p0.i64(ptr nocapture writeonly"));
    }

    #[test]
    fn inline_ptx_is_rejected_cleanly_for_ptx_fallback() {
        let ir = r#"
define void @asm_k(i32* %out) {
  %v = call i32 asm "mov.u32 $0, %laneid;", "=r"()
  store i32 %v, i32* %out
  ret void
}
!nvvm.annotations = !{!0}
!0 = !{void (i32*)* @asm_k, !"kernel", i32 1}
"#;
        assert!(nvvm_ir_has_inline_asm(ir));
        let err = rewrite_nvvm_ir_to_amdgpu(ir, IsaTarget::Gfx942).unwrap_err();
        assert!(err.to_string().contains("inline PTX"));
    }

    #[test]
    fn compiles_numba_style_nvvm_ir_vecadd_shared_and_libdevice_to_cov5_hsaco_and_ptx() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if !tc.has_codegen_tools() {
            return;
        }

        // 1. 1D vecadd with alloca (AS 5 legalization) and tid/ntid/ctaid
        let vecadd_ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()

define void @numba_vecadd(float* %a, float* %b, float* %out, i64 %n) {
entry:
  %tmp = alloca float, align 4
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %ntid = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %ctaid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %mul = mul i32 %ctaid, %ntid
  %idx32 = add i32 %mul, %tid
  %idx = zext i32 %idx32 to i64
  %in_bounds = icmp slt i64 %idx, %n
  br i1 %in_bounds, label %body, label %exit
body:
  %pa = getelementptr inbounds float, float* %a, i64 %idx
  %pb = getelementptr inbounds float, float* %b, i64 %idx
  %va = load float, float* %pa, align 4
  %vb = load float, float* %pb, align 4
  %sum = fadd float %va, %vb
  store float %sum, float* %tmp, align 4
  %tv = load float, float* %tmp, align 4
  %po = getelementptr inbounds float, float* %out, i64 %idx
  store float %tv, float* %po, align 4
  br label %exit
exit:
  ret void
}

!nvvm.annotations = !{!0}
!0 = !{void (float*, float*, float*, i64)* @numba_vecadd, !"kernel", i32 1}
!nvvmir.version = !{!1}
!1 = !{i32 2, i32 0, i32 3, i32 2}
"#;
        let hsaco = compile_nvvm_ir_to_hsaco(&[vecadd_ir], IsaTarget::Gfx942, 3)
            .expect("compile vecadd NVVM IR -> COv5 HSACO");
        let img = parse_hsaco(&hsaco).expect("parse vecadd HSACO");
        assert_eq!(img.isa, IsaTarget::Gfx942);
        assert!(img.kernels.iter().any(|k| k.name == "numba_vecadd"));

        // 2. Shared memory (static + dynamic), barrier0, and warp shuffle down
        let shmem_ir = r#"
target triple = "nvptx64-nvidia-cuda"
@static_smem = internal addrspace(3) global [64 x float] undef, align 4
@dyn_smem = external addrspace(3) global [0 x i8], align 16

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.laneid()
declare void @llvm.nvvm.barrier0()
declare float @llvm.nvvm.shfl.sync.down.f32(i32, float, i32, i32)

define void @numba_shmem_reduce(float* %inp, float* %out) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %lane = call i32 @llvm.nvvm.read.ptx.sreg.laneid()
  %idx = zext i32 %tid to i64
  %pi = getelementptr inbounds float, float* %inp, i64 %idx
  %v = load float, float* %pi, align 4
  %ps = getelementptr inbounds [64 x float], [64 x float] addrspace(3)* @static_smem, i64 0, i64 %idx
  store float %v, float addrspace(3)* %ps, align 4
  %pd = getelementptr inbounds [0 x i8], [0 x i8] addrspace(3)* @dyn_smem, i64 0, i64 0
  store i8 1, i8 addrspace(3)* %pd, align 1
  call void @llvm.nvvm.barrier0()
  %s = load float, float addrspace(3)* %ps, align 4
  %sh = call float @llvm.nvvm.shfl.sync.down.f32(i32 -1, float %s, i32 1, i32 31)
  %sum = fadd float %s, %sh
  %po = getelementptr inbounds float, float* %out, i64 %idx
  %lf = uitofp i32 %lane to float
  %tot = fadd float %sum, %lf
  store float %tot, float* %po, align 4
  ret void
}

!nvvm.annotations = !{!0}
!0 = !{void (float*, float*)* @numba_shmem_reduce, !"kernel", i32 1}
"#;
        let sh_hsaco = compile_nvvm_ir_to_hsaco(&[shmem_ir], IsaTarget::Gfx942, 3)
            .expect("compile shmem NVVM IR -> COv5 HSACO");
        let sh_img = parse_hsaco(&sh_hsaco).expect("parse shmem HSACO");
        let sk = sh_img
            .kernels
            .iter()
            .find(|k| k.name == "numba_shmem_reduce")
            .expect("shmem kernel present");
        assert!(sk.group_segment_fixed_size >= 256, "expected LDS >= 256 B");

        // 3. Libdevice math kernel linking with ZERO external libm symbols via `ld.lld -shared`
        let math_ir = r#"
target triple = "nvptx64-nvidia-cuda"
declare float @__nv_sinf(float)
declare float @__nv_cosf(float)
declare float @__nv_expf(float)
declare float @__nv_logf(float)
declare float @__nv_powf(float, float)
declare float @__nv_sqrtf(float)
declare float @__nv_tanhf(float)
declare float @__nv_erff(float)
declare float @__nv_atan2f(float, float)
declare double @__nv_sin(double)
declare double @__nv_exp(double)
declare double @__nv_log(double)
declare double @__nv_pow(double, double)
declare i32 @__nv_clz(i32)
declare i32 @__nv_popc(i32)

define void @numba_libdevice_math(float* %xf, double* %xd, float* %of, double* %od, i32* %oi) {
entry:
  %a = load float, float* %xf, align 4
  %s1 = call float @__nv_sinf(float %a)
  %s2 = call float @__nv_cosf(float %a)
  %s3 = call float @__nv_expf(float %a)
  %s4 = call float @__nv_logf(float %a)
  %s5 = call float @__nv_powf(float %a, float 2.5)
  %s6 = call float @__nv_sqrtf(float %a)
  %s7 = call float @__nv_tanhf(float %a)
  %s8 = call float @__nv_erff(float %a)
  %s9 = call float @__nv_atan2f(float %a, float 1.0)
  %t1 = fadd float %s1, %s2
  %t2 = fadd float %s3, %s4
  %t3 = fadd float %s5, %s6
  %t4 = fadd float %s7, %s8
  %t5 = fadd float %t1, %t2
  %t6 = fadd float %t3, %t4
  %t7 = fadd float %t5, %t6
  %tf = fadd float %t7, %s9
  store float %tf, float* %of, align 4

  %d = load double, double* %xd, align 8
  %d1 = call double @__nv_sin(double %d)
  %d2 = call double @__nv_exp(double %d)
  %d3 = call double @__nv_log(double %d)
  %d4 = call double @__nv_pow(double %d, double 1.5)
  %da = fadd double %d1, %d2
  %db = fadd double %d3, %d4
  %df = fadd double %da, %db
  store double %df, double* %od, align 8

  %c = call i32 @__nv_clz(i32 42)
  %p = call i32 @__nv_popc(i32 42)
  %cp = add i32 %c, %p
  store i32 %cp, i32* %oi, align 4
  ret void
}

!nvvm.annotations = !{!0}
!0 = !{void (float*, double*, float*, double*, i32*)* @numba_libdevice_math, !"kernel", i32 1}
"#;
        let math_hsaco = compile_nvvm_ir_to_hsaco(&[math_ir], IsaTarget::Gfx942, 3)
            .expect("compile libdevice math NVVM IR -> COv5 HSACO (zero libm)");
        let math_img = parse_hsaco(&math_hsaco).expect("parse libdevice math HSACO");
        assert!(math_img
            .kernels
            .iter()
            .any(|k| k.name == "numba_libdevice_math"));

        // 4. UTF-8 PTX output for `libnvvm.so.4` / `inspect_asm()`
        let ptx = compile_nvvm_ir_to_ptx(&[vecadd_ir], "sm_80", 3)
            .expect("compile NVVM IR -> UTF-8 PTX");
        assert!(
            ptx.contains(".visible .entry numba_vecadd"),
            "unexpected PTX:\n{ptx}"
        );
    }

    #[test]
    fn merges_duplicate_linkonce_odr_defs_and_metadata_across_modules() {
        let m1 = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define linkonce_odr i32 @dup_helper(i32 %x) #0 {
entry:
  %y = add i32 %x, 1
  ret i32 %y
}

define void @multi_k(i32* %out, i32 %x) #0 {
entry:
  %v = call i32 @dup_helper(i32 %x)
  store i32 %v, i32* %out, align 4
  ret void
}

attributes #0 = { nounwind }
!nvvm.annotations = !{!0}
!0 = !{void (i32*, i32)* @multi_k, !"kernel", i32 1}
"#;
        let m2 = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define linkonce_odr i32 @dup_helper(i32 %x) #0 {
entry:
  %y = add i32 %x, 1
  ret i32 %y
}

attributes #0 = { nounwind }
!nvvm.annotations = !{!0}
!0 = !{i32 (i32)* @dup_helper, !"maxntidx", i32 256}
"#;
        let joined = join_nvvm_ir_modules(&[m1, m2]);
        assert_eq!(joined.matches("define linkonce_odr i32 @dup_helper").count(), 1);
        assert_eq!(joined.matches("define void @multi_k").count(), 1);

        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if !tc.has_codegen_tools() {
            return;
        }
        let ptx = compile_nvvm_ir_to_ptx(&[m1, m2], "sm_80", 2)
            .expect("multi-module NVVM IR -> PTX");
        assert!(ptx.contains(".visible .entry multi_k"), "unexpected PTX:\n{ptx}");
        let hsaco = compile_nvvm_ir_to_hsaco(&[m1, m2], IsaTarget::Gfx942, 2)
            .expect("multi-module NVVM IR -> COv5 HSACO");
        let img = parse_hsaco(&hsaco).expect("parse multi-module HSACO");
        assert!(img.kernels.iter().any(|k| k.name == "multi_k"));
    }

    #[test]
    fn handles_quoted_alloca_generic_shfl_sync_and_extern_libdevice_in_ptx() {
        let rewritten = rewrite_alloca_to_as5("  %\"$phi62.0\" = alloca i64, align 8\n");
        assert!(
            rewritten.contains("%\"$phi62.0.amda_as5\" = alloca i64, align 8, addrspace(5)"),
            "unexpected quoted alloca rewrite:\n{rewritten}"
        );
        assert!(
            rewritten.contains("addrspacecast ptr addrspace(5) %\"$phi62.0.amda_as5\" to ptr"),
            "unexpected quoted addrspacecast:\n{rewritten}"
        );

        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if !tc.has_codegen_tools() {
            return;
        }
        let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare { i32, i1 } @llvm.nvvm.shfl.sync.i32(i32, i32, i32, i32, i32)
declare float @__nv_sinf(float)

define void @numba_shfl_math(i32* %oi, float* %of, float %x) {
entry:
  %"$phi62.0" = alloca i64, align 8
  store i64 7, i64* %"$phi62.0", align 8
  %s = call { i32, i1 } @llvm.nvvm.shfl.sync.i32(i32 -1, i32 2, i32 42, i32 1, i32 31)
  %v = extractvalue { i32, i1 } %s, 0
  store i32 %v, i32* %oi, align 4
  %f = call float @__nv_sinf(float %x)
  store float %f, float* %of, align 4
  ret void
}

!nvvm.annotations = !{!0}
!0 = !{void (i32*, float*, float)* @numba_shfl_math, !"kernel", i32 1}
"#;
        let hsaco = compile_nvvm_ir_to_hsaco(&[ir], IsaTarget::Gfx942, 2)
            .expect("quoted alloca + shfl.sync.i32 + __nv_sinf -> COv5 HSACO");
        let img = parse_hsaco(&hsaco).expect("parse shfl+math HSACO");
        assert!(img.kernels.iter().any(|k| k.name == "numba_shfl_math"));

        // PTX path keeps __nv_sinf extern decl (no LLVM 18 NVPTX fsin SIGABRT).
        let math_only = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare float @__nv_sinf(float)

define void @math_ptx_k(float* %of, float %x) {
entry:
  %f = call float @__nv_sinf(float %x)
  store float %f, float* %of, align 4
  ret void
}

!nvvm.annotations = !{!0}
!0 = !{void (float*, float)* @math_ptx_k, !"kernel", i32 1}
"#;
        let ptx = compile_nvvm_ir_to_ptx(&[math_only], "sm_80", 2)
            .expect("extern __nv_sinf PTX compile should not crash llc");
        assert!(ptx.contains("math_ptx_k"), "unexpected PTX:\n{ptx}");
    }

    #[test]
    fn rewrites_quoted_nvvm_intrinsics_and_libdevice_in_single_module() {
        let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

declare i32 @"llvm.nvvm.read.ptx.sreg.tid.x"()
declare i32 @"llvm.nvvm.read.ptx.sreg.ntid.x"()
declare i32 @"llvm.nvvm.read.ptx.sreg.ctaid.x"()
declare { i32, i1 } @"llvm.nvvm.shfl.sync.i32"(i32, i32, i32, i32, i32)
declare float @"__nv_sinf"(float)

define void @quoted_oot_k(i32* %oi, float* %of, float %x) {
entry:
  %tid = call i32 @"llvm.nvvm.read.ptx.sreg.tid.x"()
  %ntid = call i32 @"llvm.nvvm.read.ptx.sreg.ntid.x"()
  %ctaid = call i32 @"llvm.nvvm.read.ptx.sreg.ctaid.x"()
  %mul = mul i32 %ctaid, %ntid
  %idx = add i32 %mul, %tid
  %s = call { i32, i1 } @"llvm.nvvm.shfl.sync.i32"(i32 -1, i32 2, i32 %idx, i32 1, i32 31)
  %v = extractvalue { i32, i1 } %s, 0
  store i32 %v, i32* %oi, align 4
  %f = call float @"__nv_sinf"(float %x)
  store float %f, float* %of, align 4
  ret void
}

!nvvm.annotations = !{!0}
!0 = !{void (i32*, float*, float)* @quoted_oot_k, !"kernel", i32 1}
"#;
        let rewritten = rewrite_nvvm_ir_to_amdgpu(ir, IsaTarget::Gfx942)
            .expect("rewrite quoted NVVM intrinsics");
        assert!(
            !rewritten.contains("llvm.nvvm."),
            "unrewritten llvm.nvvm. reference remained:\n{rewritten}"
        );
        assert!(
            !rewritten.contains("@\"__nv_sinf\""),
            "quoted libdevice call remained:\n{rewritten}"
        );

        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if !tc.has_codegen_tools() {
            return;
        }
        let hsaco = compile_nvvm_ir_to_hsaco(&[ir], IsaTarget::Gfx942, 3)
            .expect("compile single-module quoted NVVM IR -> COv5 HSACO");
        let img = parse_hsaco(&hsaco).expect("parse quoted OOT HSACO");
        assert_eq!(img.isa, IsaTarget::Gfx942);
        assert!(img.kernels.iter().any(|k| k.name == "quoted_oot_k"));
    }
}
