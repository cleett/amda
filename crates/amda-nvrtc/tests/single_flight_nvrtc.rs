//! Multi-process single-flight caching and corrupt-entry self-healing tests for `amda-nvrtc`.

use amda_nvrtc::{
    nvrtcAddNameExpression, nvrtcCompileProgram, nvrtcCreateProgram, nvrtcDestroyProgram,
    nvrtcGetCUBIN, nvrtcGetCUBINSize, nvrtcGetLoweredName, nvrtcGetPTX, nvrtcGetPTXSize,
    NvrtcProgram, NvrtcResult,
};
use core::ffi::{c_char, CStr};
use std::env;
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant, SystemTime};

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    env::temp_dir().join(format!("amda_nvrtc_sf_{tag}_{}_{nanos}", std::process::id()))
}

fn wait_for_file_count(dir: &Path, expected: usize, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        let count = fs::read_dir(dir)
            .map(|rd| rd.flatten().count())
            .unwrap_or(0);
        if count >= expected {
            return;
        }
        thread::sleep(Duration::from_millis(2));
    }
    panic!(
        "timed out waiting for {expected} files in {}",
        dir.display()
    );
}

#[cfg(unix)]
fn write_mock_clang_script(script_path: &Path, marker_dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let script = format!(
        "#!/bin/sh\n\
         set -eu\n\
         out=\"\"\n\
         prev=\"\"\n\
         for arg in \"$@\"; do\n\
           if [ \"$prev\" = \"-o\" ]; then\n\
             out=\"$arg\"\n\
           fi\n\
           prev=\"$arg\"\n\
         done\n\
         if [ -z \"$out\" ]; then\n\
           exit 2\n\
         fi\n\
         echo 1 > \"{}/clang.$$\"\n\
         sleep 0.15\n\
         cat > \"$out\" <<'EOF'\n\
.version 8.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry nvrtc_sf_kern(.param .u64 out_ptr) {{\n\
    ret;\n\
}}\n\
EOF\n",
        marker_dir.display()
    );
    fs::write(script_path, script).unwrap();
    let mut perms = fs::metadata(script_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(script_path, perms).unwrap();
}

fn run_single_nvrtc_compile() -> (String, Vec<u8>, String) {
    let src = CString::new(
        "extern \"C\" __global__ void nvrtc_sf_kern(float* out) { out[0] = 7.0f; }\n",
    )
    .unwrap();
    let name = CString::new("nvrtc_sf_kern.cu").unwrap();
    let expr = CString::new("nvrtc_sf_kern").unwrap();
    let opt = CString::new("--std=c++17").unwrap();
    let opts = [opt.as_ptr()];

    let mut prog: NvrtcProgram = core::ptr::null_mut();
    assert_eq!(
        nvrtcCreateProgram(
            &mut prog,
            src.as_ptr(),
            name.as_ptr(),
            0,
            core::ptr::null(),
            core::ptr::null(),
        ),
        NvrtcResult::NVRTC_SUCCESS
    );
    assert_eq!(
        nvrtcAddNameExpression(prog, expr.as_ptr()),
        NvrtcResult::NVRTC_SUCCESS
    );
    assert_eq!(
        nvrtcCompileProgram(prog, 1, opts.as_ptr()),
        NvrtcResult::NVRTC_SUCCESS
    );

    let mut ptx_sz = 0usize;
    assert_eq!(nvrtcGetPTXSize(prog, &mut ptx_sz), NvrtcResult::NVRTC_SUCCESS);
    assert!(ptx_sz > 1);
    let mut ptx_buf = vec![0u8; ptx_sz];
    assert_eq!(
        nvrtcGetPTX(prog, ptx_buf.as_mut_ptr() as *mut c_char),
        NvrtcResult::NVRTC_SUCCESS
    );
    let ptx = String::from_utf8(ptx_buf[..ptx_sz - 1].to_vec()).unwrap();

    let mut cubin_sz = 0usize;
    assert_eq!(
        nvrtcGetCUBINSize(prog, &mut cubin_sz),
        NvrtcResult::NVRTC_SUCCESS
    );
    assert!(cubin_sz > 0);
    let mut cubin = vec![0u8; cubin_sz];
    assert_eq!(
        nvrtcGetCUBIN(prog, cubin.as_mut_ptr() as *mut c_char),
        NvrtcResult::NVRTC_SUCCESS
    );

    let mut lowered_ptr: *const c_char = core::ptr::null();
    assert_eq!(
        nvrtcGetLoweredName(prog, expr.as_ptr(), &mut lowered_ptr),
        NvrtcResult::NVRTC_SUCCESS
    );
    let lowered = unsafe { CStr::from_ptr(lowered_ptr) }
        .to_str()
        .unwrap()
        .to_owned();

    assert_eq!(nvrtcDestroyProgram(&mut prog), NvrtcResult::NVRTC_SUCCESS);
    (ptx, cubin, lowered)
}

#[cfg(unix)]
#[test]
fn nvrtc_multiprocess_single_flight_and_corrupt_cache_recovery() {
    const NUM_RANKS: usize = 8;

    if let Ok(rank_str) = env::var("AMDA_NVRTC_SF_RANK") {
        let rank: usize = rank_str.parse().unwrap();
        let sync_dir = PathBuf::from(env::var("AMDA_NVRTC_SF_SYNC").unwrap());
        let out_dir = PathBuf::from(env::var("AMDA_NVRTC_SF_OUT").unwrap());

        if rank < NUM_RANKS {
            fs::write(sync_dir.join(format!("ready.{rank}")), b"1").unwrap();
            wait_for_file_count(&sync_dir, NUM_RANKS, Duration::from_secs(15));
        }

        let (ptx, cubin, lowered) = run_single_nvrtc_compile();
        assert!(ptx.contains(".visible .entry nvrtc_sf_kern"));
        assert_eq!(lowered, "nvrtc_sf_kern");
        fs::write(out_dir.join(format!("rank.{rank}.ptx")), ptx.as_bytes()).unwrap();
        fs::write(out_dir.join(format!("rank.{rank}.bin")), &cubin).unwrap();
        return;
    }

    let root = unique_temp_dir("mp8");
    let cache_dir = root.join("cache");
    let marker_dir = root.join("markers");
    let sync_dir = root.join("sync");
    let out_dir = root.join("out");
    for d in [&cache_dir, &marker_dir, &sync_dir, &out_dir] {
        fs::create_dir_all(d).unwrap();
    }

    let mock_clang = root.join("mock_clang.sh");
    write_mock_clang_script(&mock_clang, &marker_dir);

    let exe = env::current_exe().unwrap();
    let mut children = Vec::with_capacity(NUM_RANKS);
    for rank in 0..NUM_RANKS {
        children.push(
            Command::new(&exe)
                .args([
                    "--exact",
                    "nvrtc_multiprocess_single_flight_and_corrupt_cache_recovery",
                    "--nocapture",
                ])
                .env("AMDA_NVRTC_SF_RANK", rank.to_string())
                .env("AMDA_NVRTC_SF_SYNC", &sync_dir)
                .env("AMDA_NVRTC_SF_OUT", &out_dir)
                .env("AMDA_CACHE_DIR", &cache_dir)
                .env("AMDA_CLANG", &mock_clang)
                .env_remove("AMDA_DISABLE_EXTERNAL_LLVM")
                .env("AMDA_CACHE_FSYNC", "0")
                .spawn()
                .unwrap(),
        );
    }

    for (rank, mut child) in children.into_iter().enumerate() {
        let status = child.wait().unwrap();
        assert!(status.success(), "NVRTC rank {rank} failed: {status}");
    }

    let clang_calls: Vec<_> = fs::read_dir(&marker_dir).unwrap().flatten().collect();
    assert_eq!(
        clang_calls.len(),
        1,
        "NVRTC single-flight cache must invoke clang++ ONCE across {NUM_RANKS} concurrent processes, got {}",
        clang_calls.len()
    );

    let ref_ptx = fs::read(out_dir.join("rank.0.ptx")).unwrap();
    let ref_bin = fs::read(out_dir.join("rank.0.bin")).unwrap();
    assert!(!ref_ptx.is_empty() && !ref_bin.is_empty());
    for rank in 1..NUM_RANKS {
        assert_eq!(fs::read(out_dir.join(format!("rank.{rank}.ptx"))).unwrap(), ref_ptx);
        assert_eq!(fs::read(out_dir.join(format!("rank.{rank}.bin"))).unwrap(), ref_bin);
    }

    // Corrupt/truncate the cached .bin to 0 bytes and plant a corrupt .gfx942.hsaco:
    // verify the next NVRTC process ignores the empty/corrupt files and rebuilds cleanly.
    let nvrtc_dir = cache_dir.join("nvrtc");
    let mut cached_key_stem = None;
    for ent in fs::read_dir(&nvrtc_dir).unwrap().flatten() {
        let p = ent.path();
        if p.extension().and_then(|s| s.to_str()) == Some("bin") {
            cached_key_stem = p.file_stem().and_then(|s| s.to_str()).map(str::to_owned);
            fs::write(&p, b"").unwrap();
        }
    }
    let stem = cached_key_stem.expect("published .bin must exist in cache/nvrtc");
    fs::write(nvrtc_dir.join(format!("{stem}.gfx942.hsaco")), b"not-an-elf").unwrap();

    let heal_status = Command::new(&exe)
        .args([
            "--exact",
            "nvrtc_multiprocess_single_flight_and_corrupt_cache_recovery",
            "--nocapture",
        ])
        .env("AMDA_NVRTC_SF_RANK", "99")
        .env("AMDA_NVRTC_SF_SYNC", &sync_dir)
        .env("AMDA_NVRTC_SF_OUT", &out_dir)
        .env("AMDA_CACHE_DIR", &cache_dir)
        .env("AMDA_CLANG", &mock_clang)
        .env("AMDA_TARGET", "gfx942")
        .env_remove("AMDA_DISABLE_EXTERNAL_LLVM")
        .env("AMDA_CACHE_FSYNC", "0")
        .status()
        .unwrap();
    assert!(heal_status.success());

    let clang_calls_after_heal: Vec<_> = fs::read_dir(&marker_dir).unwrap().flatten().collect();
    assert_eq!(
        clang_calls_after_heal.len(),
        2,
        "empty .bin and non-ELF .hsaco must miss and trigger a single rebuild"
    );
    assert_eq!(fs::read(nvrtc_dir.join(format!("{stem}.bin"))).unwrap(), ref_bin);

    let _ = fs::remove_dir_all(&root);
}
