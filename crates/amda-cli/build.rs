use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            println!("cargo:rerun-if-changed={}", p.display());
            collect_rs_files(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            println!("cargo:rerun-if-changed={}", p.display());
            out.push(p);
        }
    }
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn strip_line_comments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for line in s.lines() {
        let clean = line.split("//").next().unwrap_or("");
        out.push_str(clean);
        out.push('\n');
    }
    out
}

fn extract_extern_c_fns(src: &str, syms: &mut BTreeSet<String>) {
    for needle in ["pub extern \"C\" fn ", "pub unsafe extern \"C\" fn "] {
        let mut rest = src;
        while let Some(pos) = rest.find(needle) {
            rest = &rest[pos + needle.len()..];
            let trimmed = rest.trim_start();
            if trimmed.starts_with('$') {
                continue;
            }
            let name: String = trimmed.chars().take_while(|&c| is_ident_continue(c)).collect();
            if !name.is_empty() && name.chars().next().is_some_and(is_ident_start) {
                syms.insert(name);
            }
        }
    }
}

fn extract_ident_list_macro(src: &str, macro_prefix: &str, after_semicolon: bool, syms: &mut BTreeSet<String>) {
    let mut rest = src;
    while let Some(pos) = rest.find(macro_prefix) {
        rest = &rest[pos + macro_prefix.len()..];
        let Some(end) = rest.find(");") else {
            break;
        };
        let raw_block = &rest[..end];
        rest = &rest[end + 2..];
        let clean = strip_line_comments(raw_block);
        let body = if after_semicolon {
            match clean.split_once(';') {
                Some((_, tail)) => tail,
                None => continue,
            }
        } else {
            clean.as_str()
        };
        for tok in body.split(|c: char| !is_ident_continue(c)) {
            if !tok.is_empty() && tok.chars().next().is_some_and(is_ident_start) {
                syms.insert(tok.to_owned());
            }
        }
    }
}

fn extract_leading_arg_macros(src: &str, macro_name: &str, arg_count: usize, syms: &mut BTreeSet<String>) {
    let needle = format!("{macro_name}!(");
    let mut rest = src;
    while let Some(pos) = rest.find(&needle) {
        let before = rest[..pos].chars().next_back();
        if before.is_some_and(is_ident_continue) {
            rest = &rest[pos + needle.len()..];
            continue;
        }
        rest = &rest[pos + needle.len()..];
        let Some(end) = rest.find(");") else {
            break;
        };
        let block = strip_line_comments(&rest[..end]);
        rest = &rest[end + 2..];
        for part in block.split(',').take(arg_count) {
            let tok = part.trim();
            if !tok.is_empty()
                && tok.chars().next().is_some_and(is_ident_start)
                && tok.chars().all(is_ident_continue)
            {
                syms.insert(tok.to_owned());
            }
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let crates_root = manifest_dir.parent().unwrap_or(&manifest_dir);

    let shim_crates = [
        "amda-cuda",
        "amda-cublas",
        "amda-nccl",
        "amda-nvml",
        "amda-nvrtc",
        "amda-compat",
    ];

    let mut syms = BTreeSet::new();
    for crate_name in shim_crates {
        let src_dir = crates_root.join(crate_name).join("src");
        println!("cargo:rerun-if-changed={}", src_dir.display());
        let mut rs_files = Vec::new();
        collect_rs_files(&src_dir, &mut rs_files);
        for file in rs_files {
            let Ok(src) = fs::read_to_string(&file) else {
                continue;
            };
            extract_extern_c_fns(&src, &mut syms);
            extract_ident_list_macro(&src, "cublas_not_supported!(", false, &mut syms);
            extract_ident_list_macro(&src, "cudnn_not_supported!(", false, &mut syms);
            extract_ident_list_macro(&src, "compat_status_stubs!(", true, &mut syms);
            extract_leading_arg_macros(&src, "bnb_dequant_c_alias", 1, &mut syms);
            extract_leading_arg_macros(&src, "bnb_dequant_i64_c_alias", 1, &mut syms);
            extract_leading_arg_macros(&src, "bnb_quant_c_alias", 2, &mut syms);
            extract_leading_arg_macros(&src, "bnb_adam8bit_c_alias", 2, &mut syms);
            extract_leading_arg_macros(&src, "bnb_adam32bit_c_alias", 1, &mut syms);
            extract_leading_arg_macros(&src, "bnb_gemm_4bit_naive_c_alias", 1, &mut syms);
            extract_leading_arg_macros(&src, "bnb_gemm_4bit_c_alias", 1, &mut syms);
            extract_leading_arg_macros(&src, "fixed", 4, &mut syms);
            for single in ["many", "xt", "exec_pair", "exec_real"] {
                extract_leading_arg_macros(&src, single, 1, &mut syms);
            }
        }
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let dest = out_dir.join("builtin_amda_exports.rs");
    let mut out = String::with_capacity(syms.len() * 36 + 128);
    out.push_str("pub const BUILTIN_AMDA_EXPORTS: &[&str] = &[\n");
    for sym in &syms {
        out.push_str("    \"");
        out.push_str(sym);
        out.push_str("\",\n");
    }
    out.push_str("];\n");
    fs::write(dest, out).expect("write builtin_amda_exports.rs");
}
