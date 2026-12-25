fn main() {
    println!("cargo:rustc-check-cfg=cfg(amda_external_core_aot)");
    println!("cargo:rerun-if-env-changed=AMDA_NO_EMBED_AOT");
    if std::env::var_os("AMDA_NO_EMBED_AOT").is_some_and(|v| v == "1") {
        println!("cargo:rustc-cfg=amda_external_core_aot");
    }
}
