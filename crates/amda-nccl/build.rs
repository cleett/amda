use std::env;
use std::fs;
use std::path::PathBuf;

fn extract_extern_c_fns(src: &str) -> Vec<String> {
    let needle = "pub extern \"C\" fn ";
    let mut out = Vec::new();
    let mut rest = src;
    while let Some(pos) = rest.find(needle) {
        rest = &rest[pos + needle.len()..];
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if name.starts_with("nccl") || name.starts_with("pnccl") {
            out.push(name);
        }
    }
    out.sort();
    out.dedup();
    out
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/lib.rs");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let symver_rs = out_dir.join("symver.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        let manifest_dir =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let lib_src =
            fs::read_to_string(manifest_dir.join("src/lib.rs")).expect("read src/lib.rs");
        let syms = extract_extern_c_fns(&lib_src);

        let mut asm_lines = String::from("core::arch::global_asm!(\n");
        for sym in &syms {
            asm_lines.push_str(&format!(
                "    \".symver {sym}, {sym}@@libnccl.so.2, remove\",\n"
            ));
        }
        asm_lines.push_str(");\n");
        fs::write(&symver_rs, asm_lines).expect("write symver.rs");

        let script_path = out_dir.join("amda_nccl.ver");
        fs::write(&script_path, "libnccl.so.2 {};\n").expect("write amda_nccl.ver");
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            script_path.display()
        );
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libnccl.so.2");
    } else {
        fs::write(&symver_rs, "").expect("write empty symver.rs");
    }
}
