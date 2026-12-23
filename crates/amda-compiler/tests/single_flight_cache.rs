//! Multi-process single-flight disk cache, crash recovery, and corrupt-HSACO self-healing tests.

use amda_compiler::cache::{
    acquire_single_flight_lock, is_plausible_elf64_hsaco, sha256, to_hex, ArtifactCache,
    CacheOutcome, CacheStats,
};
use amda_compiler::{CompileTier, Compiler, TierPolicy};
use amda_elf::{parse_hsaco, IsaTarget};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime};

const SAMPLE_PTX: &str = r#"
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry sf_write_magic(.param .u64 out_ptr, .param .u32 val) {
        .reg .b64 %rd<3>;
        .reg .b32 %r<2>;
        ld.param.u64 %rd1, [out_ptr];
        ld.param.u32 %r1, [val];
        cvta.to.global.u64 %rd2, %rd1;
        st.global.u32 [%rd2], %r1;
        ret;
    }
"#;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    env::temp_dir().join(format!("amda_sf_{tag}_{}_{nanos}", std::process::id()))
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

#[test]
fn multiprocess_16_ranks_single_flight_and_lock_free_readers() {
    const NUM_RANKS: usize = 16;

    // Child worker branch when invoked by parent test process.
    if let Ok(rank_str) = env::var("AMDA_SF_CHILD_RANK") {
        let rank: usize = rank_str.parse().expect("parse rank");
        let cache_dir = PathBuf::from(env::var("AMDA_SF_CACHE_DIR").unwrap());
        let marker_dir = PathBuf::from(env::var("AMDA_SF_MARKER_DIR").unwrap());
        let sync_dir = PathBuf::from(env::var("AMDA_SF_SYNC_DIR").unwrap());
        let out_dir = PathBuf::from(env::var("AMDA_SF_OUT_DIR").unwrap());

        let key = ArtifactCache::compute_key(
            IsaTarget::Gfx942,
            CompileTier::Tier0Fast,
            SAMPLE_PTX.as_bytes(),
        );

        // Synchronize all 16 OS processes before entering get_or_try_compile.
        fs::write(sync_dir.join(format!("ready.{rank}")), b"1").unwrap();
        wait_for_file_count(&sync_dir, NUM_RANKS, Duration::from_secs(15));

        let cache = ArtifactCache::new(Some(cache_dir));
        let outcome = cache
            .get_or_try_compile(
                &key,
                |bytes| parse_hsaco(bytes).is_ok_and(|img| img.isa == IsaTarget::Gfx942),
                || {
                    let marker = marker_dir.join(format!("compile.rank{rank}.pid{}", std::process::id()));
                    fs::write(&marker, b"compiled").unwrap();

                    // Hold LOCK_EX briefly while compiling a real ELF64 HSACO so all 15 sibling
                    // processes contend on the single-flight lock before atomic publication.
                    let uncached = Compiler::with_cache_dir(None);
                    let art = uncached
                        .compile_ptx_with_policy(
                            SAMPLE_PTX,
                            IsaTarget::Gfx942,
                            TierPolicy::ForceTier0,
                        )?;
                    thread::sleep(Duration::from_millis(160));
                    let hsaco = art.hsaco.clone();
                    Ok((art.hsaco, hsaco, true))
                },
            )
            .expect("child get_or_try_compile must succeed");

        let bytes = match outcome {
            CacheOutcome::Hit { bytes, .. } => bytes,
            CacheOutcome::Compiled(bytes) => bytes,
        };
        assert!(is_plausible_elf64_hsaco(&bytes));
        assert!(parse_hsaco(&bytes).is_ok());

        let stats = cache.stats();
        let digest = to_hex(&sha256(&bytes));
        fs::write(
            out_dir.join(format!("rank.{rank}.result")),
            format!(
                "{} {} {} {} {}",
                stats.hits,
                stats.misses,
                stats.waited_hits,
                bytes.len(),
                digest
            ),
        )
        .unwrap();
        return;
    }

    let root = unique_temp_dir("mp16");
    let cache_dir = root.join("cache");
    let marker_dir = root.join("markers");
    let sync_dir = root.join("sync");
    let out_dir = root.join("out");
    for d in [&cache_dir, &marker_dir, &sync_dir, &out_dir] {
        fs::create_dir_all(d).unwrap();
    }

    let key = ArtifactCache::compute_key(
        IsaTarget::Gfx942,
        CompileTier::Tier0Fast,
        SAMPLE_PTX.as_bytes(),
    );
    let hsaco_path = cache_dir.join(format!("{}.hsaco", to_hex(&key)));

    // Spawn 4 concurrent lock-free reader threads polling the target .hsaco path continuously
    // before, during, and after atomic publication to verify 0 torn/corrupt reads.
    let stop_readers = Arc::new(AtomicBool::new(false));
    let corrupt_reads = Arc::new(AtomicUsize::new(0));
    let valid_reads = Arc::new(AtomicUsize::new(0));
    let mut reader_handles = Vec::new();
    for _ in 0..4 {
        let stop = Arc::clone(&stop_readers);
        let corrupt = Arc::clone(&corrupt_reads);
        let valid = Arc::clone(&valid_reads);
        let path = hsaco_path.clone();
        let cdir = cache_dir.clone();
        reader_handles.push(thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if let Ok(bytes) = fs::read(&path) {
                    if !is_plausible_elf64_hsaco(&bytes) || parse_hsaco(&bytes).is_err() {
                        corrupt.fetch_add(1, Ordering::Relaxed);
                    } else {
                        valid.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let probe_cache = ArtifactCache::new(Some(cdir.clone()));
                if let Some(bytes) = probe_cache.get(&key) {
                    if !is_plausible_elf64_hsaco(&bytes) || parse_hsaco(&bytes).is_err() {
                        corrupt.fetch_add(1, Ordering::Relaxed);
                    } else {
                        valid.fetch_add(1, Ordering::Relaxed);
                    }
                }
                thread::yield_now();
            }
        }));
    }

    let exe = env::current_exe().expect("current test binary path");
    let mut children = Vec::with_capacity(NUM_RANKS);
    for rank in 0..NUM_RANKS {
        children.push(
            Command::new(&exe)
                .args([
                    "--exact",
                    "multiprocess_16_ranks_single_flight_and_lock_free_readers",
                    "--nocapture",
                ])
                .env("AMDA_SF_CHILD_RANK", rank.to_string())
                .env("AMDA_SF_CACHE_DIR", &cache_dir)
                .env("AMDA_SF_MARKER_DIR", &marker_dir)
                .env("AMDA_SF_SYNC_DIR", &sync_dir)
                .env("AMDA_SF_OUT_DIR", &out_dir)
                .env("AMDA_CACHE_FSYNC", "0")
                .spawn()
                .expect("spawn child test worker"),
        );
    }

    for (rank, mut child) in children.into_iter().enumerate() {
        let status = child.wait().expect("wait child");
        assert!(status.success(), "child rank {rank} failed with {status}");
    }

    // Let lock-free readers observe the published file a few more times, then join.
    thread::sleep(Duration::from_millis(20));
    stop_readers.store(true, Ordering::Relaxed);
    for h in reader_handles {
        h.join().unwrap();
    }

    assert_eq!(
        corrupt_reads.load(Ordering::Relaxed),
        0,
        "lock-free readers must observe 0 torn or corrupt HSACO reads"
    );
    assert!(
        valid_reads.load(Ordering::Relaxed) > 0,
        "lock-free readers should observe published valid HSACO reads"
    );

    let markers: Vec<_> = fs::read_dir(&marker_dir).unwrap().flatten().collect();
    assert_eq!(
        markers.len(),
        1,
        "compile callback must execute ONCE across all 16 concurrent processes, got {}",
        markers.len()
    );

    let disk_bytes = fs::read(&hsaco_path).expect("published .hsaco must exist");
    assert!(is_plausible_elf64_hsaco(&disk_bytes));
    let parsed = parse_hsaco(&disk_bytes).expect("published .hsaco must parse");
    assert_eq!(parsed.isa, IsaTarget::Gfx942);
    let expected_digest = to_hex(&sha256(&disk_bytes));

    let mut compiler_winners = 0usize;
    let mut waited_hit_ranks = 0usize;
    for rank in 0..NUM_RANKS {
        let raw = fs::read_to_string(out_dir.join(format!("rank.{rank}.result"))).unwrap();
        let parts: Vec<&str> = raw.split_whitespace().collect();
        assert_eq!(parts.len(), 5);
        let hits: u64 = parts[0].parse().unwrap();
        let misses: u64 = parts[1].parse().unwrap();
        let waited_hits: u64 = parts[2].parse().unwrap();
        let byte_len: usize = parts[3].parse().unwrap();
        let digest = parts[4];

        assert_eq!(byte_len, disk_bytes.len());
        assert_eq!(digest, expected_digest);

        if misses == 1 {
            assert_eq!((hits, waited_hits), (0, 0));
            compiler_winners += 1;
        } else {
            assert_eq!(
                (hits, misses, waited_hits),
                (1, 0, 1),
                "waiter rank {rank} must record hits=1, misses=0, waited_hits=1"
            );
            waited_hit_ranks += 1;
        }
    }
    assert_eq!(compiler_winners, 1);
    assert_eq!(waited_hit_ranks, NUM_RANKS - 1);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn crashing_lock_holder_releases_flock_and_waiters_recover() {
    if let Ok(role) = env::var("AMDA_SF_CRASH_ROLE") {
        let cache_dir = PathBuf::from(env::var("AMDA_SF_CACHE_DIR").unwrap());
        let sync_dir = PathBuf::from(env::var("AMDA_SF_SYNC_DIR").unwrap());
        let key = ArtifactCache::compute_key(
            IsaTarget::Gfx1100,
            CompileTier::Tier0Fast,
            SAMPLE_PTX.as_bytes(),
        );
        let hex = to_hex(&key);

        if role == "crasher" {
            let _guard =
                acquire_single_flight_lock(&cache_dir, &hex).expect("acquire lock in crasher");
            // Leave an orphaned partial .tmp.* file behind and exit abruptly without renaming.
            fs::write(
                cache_dir.join(format!(".tmp.{hex}.hsaco.{}.1", std::process::id())),
                b"\x7fELFpartial",
            )
            .unwrap();
            fs::write(sync_dir.join("locked"), b"1").unwrap();
            thread::sleep(Duration::from_millis(120));
            std::process::exit(99);
        } else {
            let compiler = Compiler::with_cache_dir(Some(cache_dir));
            let art = compiler
                .compile_ptx_with_policy(SAMPLE_PTX, IsaTarget::Gfx1100, TierPolicy::ForceTier0)
                .expect("waiter must recover after lock holder crash");
            assert!(is_plausible_elf64_hsaco(&art.hsaco));
            assert_eq!(parse_hsaco(&art.hsaco).unwrap().isa, IsaTarget::Gfx1100);
            fs::write(sync_dir.join(format!("done.{role}")), &art.hsaco).unwrap();
            return;
        }
    }

    let root = unique_temp_dir("crash_recover");
    let cache_dir = root.join("cache");
    let sync_dir = root.join("sync");
    fs::create_dir_all(&cache_dir).unwrap();
    fs::create_dir_all(&sync_dir).unwrap();

    let exe = env::current_exe().unwrap();
    let mut crasher = Command::new(&exe)
        .args([
            "--exact",
            "crashing_lock_holder_releases_flock_and_waiters_recover",
            "--nocapture",
        ])
        .env("AMDA_SF_CRASH_ROLE", "crasher")
        .env("AMDA_SF_CACHE_DIR", &cache_dir)
        .env("AMDA_SF_SYNC_DIR", &sync_dir)
        .spawn()
        .unwrap();

    wait_for_file_count(&sync_dir, 1, Duration::from_secs(10));

    let mut waiters = Vec::new();
    for idx in 0..4 {
        waiters.push(
            Command::new(&exe)
                .args([
                    "--exact",
                    "crashing_lock_holder_releases_flock_and_waiters_recover",
                    "--nocapture",
                ])
                .env("AMDA_SF_CRASH_ROLE", format!("waiter_{idx}"))
                .env("AMDA_SF_CACHE_DIR", &cache_dir)
                .env("AMDA_SF_SYNC_DIR", &sync_dir)
                .env("AMDA_CACHE_FSYNC", "0")
                .spawn()
                .unwrap(),
        );
    }

    let crash_status = crasher.wait().unwrap();
    assert_eq!(crash_status.code(), Some(99));

    let mut reference_hsaco: Option<Vec<u8>> = None;
    for (idx, mut w) in waiters.into_iter().enumerate() {
        let status = w.wait().unwrap();
        assert!(status.success(), "waiter {idx} failed after crasher exit");
        let bytes = fs::read(sync_dir.join(format!("done.waiter_{idx}"))).unwrap();
        assert!(parse_hsaco(&bytes).is_ok());
        if let Some(ref expected) = reference_hsaco {
            assert_eq!(&bytes, expected);
        } else {
            reference_hsaco = Some(bytes);
        }
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn compiler_rebuilds_corrupt_and_section_truncated_disk_hsacos() {
    let dir = unique_temp_dir("corrupt_compiler");
    fs::create_dir_all(&dir).unwrap();

    let key = ArtifactCache::compute_key(
        IsaTarget::Gfx1151,
        CompileTier::Tier0Fast,
        SAMPLE_PTX.as_bytes(),
    );
    let hsaco_path = dir.join(format!("{}.hsaco", to_hex(&key)));

    // 1. Short non-ELF64 junk file on disk (< 64 bytes).
    fs::write(&hsaco_path, b"corrupt-truncated").unwrap();
    let c1 = Compiler::with_cache_dir(Some(dir.clone()));
    let healed1 = c1
        .compile_ptx_with_policy(SAMPLE_PTX, IsaTarget::Gfx1151, TierPolicy::Auto)
        .expect("Auto compile must self-heal short corrupt .hsaco");
    assert!(!healed1.cache_hit);
    assert_eq!(
        c1.cache_stats(),
        CacheStats {
            hits: 0,
            misses: 1,
            waited_hits: 0,
        }
    );
    assert_eq!(fs::read(&hsaco_path).unwrap(), healed1.hsaco);

    // 2. Plausible 64-byte ELF64 header but truncated mid-section (> 64 bytes, invalid section table).
    let truncated_mid_elf = healed1.hsaco[..72].to_vec();
    assert!(is_plausible_elf64_hsaco(&truncated_mid_elf));
    assert!(parse_hsaco(&truncated_mid_elf).is_err());
    fs::write(&hsaco_path, &truncated_mid_elf).unwrap();

    let c2 = Compiler::with_cache_dir(Some(dir.clone()));
    let healed2 = c2
        .compile_ptx_with_policy(SAMPLE_PTX, IsaTarget::Gfx1151, TierPolicy::ForceTier0)
        .expect("ForceTier0 compile must self-heal mid-section truncated .hsaco");
    assert!(!healed2.cache_hit);
    assert_eq!(fs::read(&hsaco_path).unwrap(), healed2.hsaco);

    // 3. Subsequent warm compiler hits the self-healed .hsaco cleanly.
    let c3 = Compiler::with_cache_dir(Some(dir.clone()));
    let warm = c3
        .compile_ptx_with_policy(SAMPLE_PTX, IsaTarget::Gfx1151, TierPolicy::Auto)
        .expect("warm compile must hit self-healed .hsaco");
    assert!(warm.cache_hit);
    assert_eq!(warm.hsaco, healed2.hsaco);
    assert_eq!(
        c3.cache_stats(),
        CacheStats {
            hits: 1,
            misses: 0,
            waited_hits: 0,
        }
    );

    let _ = fs::remove_dir_all(&dir);
}
