//! Pure-Rust SHA-256 hasher and persistent in-memory + optional disk artifact cache.

use crate::error::CompileError;
use crate::llvm_toolchain::LlvmToolchain;
use crate::tier::CompileTier;
use amda_elf::IsaTarget;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::RwLock;
use std::time::{Duration, SystemTime};

/// Cache namespace epoch bumped whenever HSACO ABI or IR serialization layout changes.
pub const COMPILER_CACHE_EPOCH: &str = "amda-compiler-v0.9.0-m9";

pub(crate) const NATIVE_CACHE_SALT: &[u8] = b"native-exec-v3-int1\0";
pub(crate) const TIER1_PTX_CACHE_SALT: &[u8] = b"tier1-ptx-ir-v19-rank2-cpasync-mfmasched\0";

/// Returns `true` when external LLVM codegen tools (`llc` + `ld.lld`) are available and enabled.
pub fn tier1_has_external_llvm() -> bool {
    if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1") {
        return false;
    }
    #[cfg(test)]
    {
        LlvmToolchain::discover().has_codegen_tools()
    }
    #[cfg(not(test))]
    {
        static HAS_TOOLS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS_TOOLS.get_or_init(|| LlvmToolchain::discover().has_codegen_tools())
    }
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Computes the FIPS 180-4 SHA-256 digest of `input`.
pub fn sha256(input: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(input.len() + 72);
    padded.extend_from_slice(input);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let b = &chunk[i * 4..i * 4 + 4];
            w[i] = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut out = [0u8; 32];
    for (idx, word) in state.iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Formats a SHA-256 digest as lowercase hexadecimal.
pub fn to_hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Snapshot of artifact cache hits, misses, and cross-process single-flight waited hits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub waited_hits: u64,
}

/// Outcome of [`ArtifactCache::get_or_try_compile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheOutcome<T> {
    /// Served from in-memory or disk cache (`waited` is `true` when satisfied after waiting on a single-flight lock).
    Hit { bytes: Vec<u8>, waited: bool },
    /// Compiled fresh via the miss closure.
    Compiled(T),
}

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);
static LOCK_FALLBACK_LOGGED: AtomicBool = AtomicBool::new(false);

const STALE_TMP_MAX_AGE: Duration = Duration::from_secs(3600);

/// Returns `true` when `bytes` begins with a plausible 64-bit little-endian ELF header
/// (`>= 64` bytes, `\x7fELF`, `ELFCLASS64 = 2`, `ELFDATA2LSB = 1`).
pub fn is_plausible_elf64_hsaco(bytes: &[u8]) -> bool {
    bytes.len() >= 64 && &bytes[..4] == b"\x7fELF" && bytes[4] == 2 && bytes[5] == 1
}

fn sweep_stale_tmp_files(dir: &Path, max_age: Duration) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with(".tmp.") {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        if let Ok(modified) = meta.modified() {
            if let Ok(age) = now.duration_since(modified) {
                if age > max_age {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
}

/// Atomically publishes `bytes` to `<dir>/<file_name>` via a per-process/sequence temporary file,
/// optional `fdatasync` (`AMDA_CACHE_FSYNC != "0"`), and POSIX `rename(2)`.
pub fn write_bytes_atomic(dir: &Path, file_name: &str, bytes: &[u8]) -> Result<(), CompileError> {
    fs::create_dir_all(dir)
        .map_err(|e| CompileError::CacheIo(format!("create cache dir {}: {e}", dir.display())))?;
    sweep_stale_tmp_files(dir, STALE_TMP_MAX_AGE);

    let pid = std::process::id();
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".tmp.{file_name}.{pid}.{seq}"));
    let final_path = dir.join(file_name);

    let write_res = (|| -> Result<(), std::io::Error> {
        let mut file = fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        if std::env::var("AMDA_CACHE_FSYNC").as_deref() != Ok("0") {
            file.sync_data()?;
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(CompileError::CacheIo(format!(
            "write temp {}: {err}",
            tmp_path.display()
        )));
    }

    if let Err(err) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CompileError::CacheIo(format!(
            "rename {} -> {}: {err}",
            tmp_path.display(),
            final_path.display()
        )));
    }

    Ok(())
}

#[cfg(unix)]
extern "C" {
    fn flock(fd: core::ffi::c_int, operation: core::ffi::c_int) -> core::ffi::c_int;
}

#[cfg(unix)]
const LOCK_EX: core::ffi::c_int = 2;
#[cfg(unix)]
const LOCK_UN: core::ffi::c_int = 8;

fn log_lock_fallback_once(path: &Path, err: &std::io::Error) {
    if std::env::var("AMDA_TRACE_CACHE").as_deref() == Ok("1")
        && !LOCK_FALLBACK_LOGGED.swap(true, Ordering::Relaxed)
    {
        eprintln!(
            "[amda-cache] single-flight lock unavailable at {} ({err}); proceeding unlocked with atomic rename",
            path.display()
        );
    }
}

/// RAII guard holding an exclusive advisory `flock(2)` on `<dir>/locks/<key_name>.lock`.
///
/// Never unlinks the `.lock` file so all concurrent processes lock the exact same inode;
/// dropping the guard (or receiving `SIGKILL`) releases `LOCK_EX` automatically.
pub struct FileLockGuard {
    #[cfg(unix)]
    file: fs::File,
    #[cfg(not(unix))]
    _private: (),
}

#[cfg(unix)]
impl Drop for FileLockGuard {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        // Explicitly release LOCK_EX before closing the file descriptor so a concurrent fork()
        // in another thread cannot briefly prolong the lock prior to execve() closing O_CLOEXEC fds.
        // SAFETY: `self.file` owns a valid open file descriptor for the lifetime of `self`.
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}

/// Acquires a per-key exclusive advisory file lock under `<dir>/locks/<key_name>.lock`.
///
/// Returns `None` if `<dir>/locks` cannot be created (e.g. read-only mount) or if the filesystem
/// does not support `flock(2)` (`EOPNOTSUPP` / `ENOLCK`), allowing callers to proceed unlocked
/// with crash-safe atomic `rename`.
pub fn acquire_single_flight_lock(dir: &Path, key_name: &str) -> Option<FileLockGuard> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;

        let locks_dir = dir.join("locks");
        if let Err(err) = fs::create_dir_all(&locks_dir) {
            log_lock_fallback_once(&locks_dir, &err);
            return None;
        }
        let lock_path = locks_dir.join(format!("{key_name}.lock"));
        let file = match fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
        {
            Ok(f) => f,
            Err(err) => {
                log_lock_fallback_once(&lock_path, &err);
                return None;
            }
        };

        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open descriptor and `LOCK_EX` is a standard flock op.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
            if rc == 0 {
                return Some(FileLockGuard { file });
            }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            log_lock_fallback_once(&lock_path, &err);
            return None;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (dir, key_name);
        let _ = &log_lock_fallback_once;
        None
    }
}

/// Thread-safe HSACO artifact cache backed by memory and optionally `AMDA_CACHE_DIR`.
pub struct ArtifactCache {
    mem: RwLock<HashMap<[u8; 32], Vec<u8>>>,
    disk_dir: Option<PathBuf>,
    hits: AtomicU64,
    misses: AtomicU64,
    waited_hits: AtomicU64,
}

impl ArtifactCache {
    /// Creates an artifact cache using `AMDA_CACHE_DIR` if set in the environment.
    pub fn from_env() -> Self {
        let disk_dir = std::env::var_os("AMDA_CACHE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self::new(disk_dir)
    }

    /// Creates an artifact cache with an explicit optional disk directory.
    pub fn new(disk_dir: Option<PathBuf>) -> Self {
        Self {
            mem: RwLock::new(HashMap::new()),
            disk_dir,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            waited_hits: AtomicU64::new(0),
        }
    }

    /// Computes the deterministic cache key for `(compiler_version, target_isa, tier, llvm_avail, source_bytes)`.
    pub fn compute_key(target: IsaTarget, tier: CompileTier, source: &[u8]) -> [u8; 32] {
        let mut buf = Vec::with_capacity(COMPILER_CACHE_EPOCH.len() + 42 + source.len());
        buf.extend_from_slice(COMPILER_CACHE_EPOCH.as_bytes());
        buf.push(0);
        buf.extend_from_slice(target.as_str().as_bytes());
        buf.push(0);
        buf.push(tier.as_tag());
        buf.push(0);
        buf.extend_from_slice(b"ptx-fp-mode-v4\0");
        let external = tier == CompileTier::Tier1Optimizing && tier1_has_external_llvm();
        if tier == CompileTier::Tier1Optimizing {
            buf.push(u8::from(external));
            buf.push(0);
            // Tier 1 without LLVM could cache a placeholder after native register allocation failed.
            if !external {
                buf.extend_from_slice(b"native-regalloc-v2\0");
            }
        }
        if target == IsaTarget::Gfx1030 {
            if tier == CompileTier::Tier0Fast || !external {
                buf.extend_from_slice(b"gfx1030-isa-v2\0");
            } else {
                buf.extend_from_slice(b"gfx1030-llvm-v4\0");
            }
        }
        if target.is_gfx12_family()
            && (tier == CompileTier::Tier0Fast || !external)
        {
            buf.extend_from_slice(b"gfx12-isa-v2\0");
        }
        // Invalidate stale Tier 1 PTX disk-cache entries and old native divergent back-edge
        // lowering without changing embedded LLVM AOT bundle keys.
        if external {
            buf.extend_from_slice(TIER1_PTX_CACHE_SALT);
        } else {
            buf.extend_from_slice(NATIVE_CACHE_SALT);
        }
        buf.extend_from_slice(b"ptx-cvt-bits-v3\0");
        buf.extend_from_slice(source);
        sha256(&buf)
    }

    /// Computes the LLVM-independent AOT bundle lookup key (`llvm = 1` for Tier 1).
    pub fn compute_aot_key(target: IsaTarget, tier: CompileTier, source: &[u8]) -> [u8; 32] {
        crate::aot::compute_aot_key(COMPILER_CACHE_EPOCH, target, tier, source)
    }

    pub(crate) fn record_hit(&self) {
        self.hits.fetch_add(1, Ordering::Relaxed);
    }

    /// Speculatively probes memory and disk cache with a caller validation transform,
    /// recording a hit only when `accept` succeeds and without incrementing `misses` when absent.
    pub(crate) fn probe_cached_with<T>(
        &self,
        key: &[u8; 32],
        mut accept: impl FnMut(Vec<u8>) -> Option<T>,
    ) -> Option<T> {
        let mem_candidate = self
            .mem
            .read()
            .ok()
            .and_then(|guard| guard.get(key).cloned());
        if let Some(bytes) = mem_candidate {
            if is_plausible_elf64_hsaco(&bytes) {
                if let Some(out) = accept(bytes) {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Some(out);
                }
            }
        }

        if let Some(dir) = &self.disk_dir {
            let path = dir.join(format!("{}.hsaco", to_hex(key)));
            if let Ok(bytes) = fs::read(&path) {
                if is_plausible_elf64_hsaco(&bytes) {
                    if let Some(out) = accept(bytes.clone()) {
                        if let Ok(mut guard) = self.mem.write() {
                            guard.insert(*key, bytes);
                        }
                        self.hits.fetch_add(1, Ordering::Relaxed);
                        return Some(out);
                    }
                }
            }
        }

        None
    }

    /// Speculatively probes memory and disk cache without incrementing `misses` when absent.
    pub(crate) fn probe_cached(&self, key: &[u8; 32]) -> Option<Vec<u8>> {
        self.probe_cached_with(key, Some)
    }

    /// Looks up a cached HSACO artifact by key.
    ///
    /// Corrupt or truncated files on disk failing [`is_plausible_elf64_hsaco`] are treated as
    /// cache misses so callers rebuild and overwrite them cleanly.
    pub fn get(&self, key: &[u8; 32]) -> Option<Vec<u8>> {
        if let Some(bytes) = self.probe_cached(key) {
            return Some(bytes);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Looks up `key` via a lock-free fast path (in-memory `RwLock` then lock-free disk read),
    /// falling back on miss to a per-key cross-process single-flight `flock` + double-checked
    /// read + `compile` callback + atomic `rename` publication.
    pub fn get_or_try_compile<T, U, C>(
        &self,
        key: &[u8; 32],
        usable: U,
        compile: C,
    ) -> Result<CacheOutcome<T>, CompileError>
    where
        U: Fn(&[u8]) -> bool,
        C: FnOnce() -> Result<(T, Vec<u8>, bool), CompileError>,
    {
        // 1. Lock-free fast path: check in-memory map, then lock-free disk file.
        if let Some(bytes) = self.try_read_valid_mem(key, &usable) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(CacheOutcome::Hit {
                bytes,
                waited: false,
            });
        }

        let hex = to_hex(key);
        let file_name = format!("{hex}.hsaco");

        if let Some(dir) = &self.disk_dir {
            if let Some(bytes) = Self::try_read_valid_disk(&dir.join(&file_name), &usable) {
                self.put_memory_only(*key, &bytes);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(CacheOutcome::Hit {
                    bytes,
                    waited: false,
                });
            }
        }

        // 2. Single-flight advisory lock + double-checked memory & disk read.
        let lock_guard = self
            .disk_dir
            .as_deref()
            .and_then(|dir| acquire_single_flight_lock(dir, &hex));

        if lock_guard.is_some() {
            if let Some(bytes) = self.try_read_valid_mem(key, &usable) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                self.waited_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(CacheOutcome::Hit {
                    bytes,
                    waited: true,
                });
            }
            if let Some(dir) = &self.disk_dir {
                if let Some(bytes) = Self::try_read_valid_disk(&dir.join(&file_name), &usable) {
                    self.put_memory_only(*key, &bytes);
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    self.waited_hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(CacheOutcome::Hit {
                        bytes,
                        waited: true,
                    });
                }
            }
        }

        // 3. True miss: run compile callback under single-flight lock and publish atomically.
        self.misses.fetch_add(1, Ordering::Relaxed);
        let (output, hsaco_bytes, persist_to_disk) = compile()?;
        self.put_memory_only(*key, &hsaco_bytes);
        if persist_to_disk {
            if let Some(dir) = &self.disk_dir {
                write_bytes_atomic(dir, &file_name, &hsaco_bytes)?;
            }
        }
        drop(lock_guard);
        Ok(CacheOutcome::Compiled(output))
    }

    fn try_read_valid_mem(&self, key: &[u8; 32], usable: &impl Fn(&[u8]) -> bool) -> Option<Vec<u8>> {
        let candidate = self
            .mem
            .read()
            .ok()
            .and_then(|guard| guard.get(key).cloned())?;
        (is_plausible_elf64_hsaco(&candidate) && usable(&candidate)).then_some(candidate)
    }

    fn try_read_valid_disk(path: &Path, usable: &impl Fn(&[u8]) -> bool) -> Option<Vec<u8>> {
        let bytes = fs::read(path).ok()?;
        (is_plausible_elf64_hsaco(&bytes) && usable(&bytes)).then_some(bytes)
    }

    /// Stores an artifact only for the lifetime of this compiler.
    pub(crate) fn put_memory_only(&self, key: [u8; 32], hsaco: &[u8]) {
        if let Ok(mut guard) = self.mem.write() {
            guard.insert(key, hsaco.to_vec());
        }
    }

    /// Stores a compiled HSACO artifact under `key` in memory and atomically on disk (if configured).
    pub fn put(&self, key: [u8; 32], hsaco: &[u8]) -> Result<(), CompileError> {
        self.put_memory_only(key, hsaco);
        if let Some(dir) = &self.disk_dir {
            let file_name = format!("{}.hsaco", to_hex(&key));
            write_bytes_atomic(dir, &file_name, hsaco)?;
        }
        Ok(())
    }

    /// Returns cumulative hit/miss/waited_hit statistics.
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            waited_hits: self.waited_hits.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_elf64_hsaco(tag: u8) -> Vec<u8> {
        let mut buf = vec![0u8; 128];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[64] = tag;
        buf
    }

    fn temp_test_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("amda_cache_{label}_{}_{nanos}", std::process::id()))
    }

    #[test]
    fn plausible_elf64_hsaco_rejects_truncated_and_bad_magic() {
        assert!(!is_plausible_elf64_hsaco(b""));
        assert!(!is_plausible_elf64_hsaco(b"\x7fELF\x02\x01short"));
        let mut bad_class = fake_elf64_hsaco(1);
        bad_class[4] = 1; // ELFCLASS32
        assert!(!is_plausible_elf64_hsaco(&bad_class));
        let mut bad_endian = fake_elf64_hsaco(1);
        bad_endian[5] = 2; // ELFDATA2MSB
        assert!(!is_plausible_elf64_hsaco(&bad_endian));
        assert!(is_plausible_elf64_hsaco(&fake_elf64_hsaco(7)));
    }

    #[test]
    fn write_bytes_atomic_sweeps_stale_tmp_and_preserves_fresh_tmp() {
        let dir = temp_test_dir("sweep");
        fs::create_dir_all(&dir).unwrap();

        let stale_tmp = dir.join(".tmp.deadbeef.hsaco.99999.1");
        {
            let f = fs::File::create(&stale_tmp).unwrap();
            f.set_modified(SystemTime::now() - Duration::from_secs(7200))
                .unwrap();
        }
        let fresh_tmp = dir.join(".tmp.inflight.hsaco.99999.2");
        fs::write(&fresh_tmp, b"in-flight").unwrap();
        let regular_file = dir.join("keep.hsaco");
        fs::write(&regular_file, fake_elf64_hsaco(3)).unwrap();

        let payload = fake_elf64_hsaco(9);
        write_bytes_atomic(&dir, "published.hsaco", &payload).unwrap();

        assert!(!stale_tmp.exists(), "stale >1h .tmp.* file must be swept");
        assert!(fresh_tmp.exists(), "fresh <1h .tmp.* file must not be removed");
        assert!(regular_file.exists(), "non-.tmp files must not be removed");
        assert_eq!(fs::read(dir.join("published.hsaco")).unwrap(), payload);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_disk_hsaco_is_treated_as_miss_and_self_heals() {
        let dir = temp_test_dir("self_heal");
        fs::create_dir_all(&dir).unwrap();

        let key = sha256(b"corrupt-self-heal-key");
        let hsaco_path = dir.join(format!("{}.hsaco", to_hex(&key)));
        fs::write(&hsaco_path, b"\x7fELF\x02\x01truncated").unwrap();

        let cache = ArtifactCache::new(Some(dir.clone()));
        assert!(cache.get(&key).is_none(), "truncated HSACO must miss");
        assert_eq!(
            cache.stats(),
            CacheStats {
                hits: 0,
                misses: 1,
                waited_hits: 0,
            }
        );

        let healed = fake_elf64_hsaco(0x42);
        let outcome = cache
            .get_or_try_compile(&key, |_| true, || Ok((42usize, healed.clone(), true)))
            .unwrap();
        assert_eq!(outcome, CacheOutcome::Compiled(42));
        assert_eq!(fs::read(&hsaco_path).unwrap(), healed);

        let fresh_cache = ArtifactCache::new(Some(dir.clone()));
        let hit = fresh_cache
            .get_or_try_compile(
                &key,
                |_| true,
                || -> Result<(usize, Vec<u8>, bool), CompileError> {
                    panic!("healed disk HSACO must hit without recompiling")
                },
            )
            .unwrap();
        assert_eq!(
            hit,
            CacheOutcome::Hit {
                bytes: healed,
                waited: false,
            }
        );
        assert_eq!(
            fresh_cache.stats(),
            CacheStats {
                hits: 1,
                misses: 0,
                waited_hits: 0,
            }
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tier1_ptx_cache_salt_preserves_aot_keys_and_salts_external_tier1_key() {
        let src = b".version 8.0\n.target sm_80\n.visible .entry k() { ret; }\n";

        // 1. Embedded AOT keys must remain 100% invariant (no TIER1_PTX_CACHE_SALT).
        let mut expected_aot_gfx942 = Vec::new();
        expected_aot_gfx942.extend_from_slice(COMPILER_CACHE_EPOCH.as_bytes());
        expected_aot_gfx942.push(0);
        expected_aot_gfx942.extend_from_slice(IsaTarget::Gfx942.as_str().as_bytes());
        expected_aot_gfx942.push(0);
        expected_aot_gfx942.push(CompileTier::Tier1Optimizing.as_tag());
        expected_aot_gfx942.push(0);
        expected_aot_gfx942.push(1u8);
        expected_aot_gfx942.push(0);
        let mut expected_ext_gfx942 = expected_aot_gfx942.clone();
        let pos = expected_ext_gfx942.len() - 2;
        expected_ext_gfx942.splice(pos..pos, b"ptx-fp-mode-v4\0".iter().copied());
        expected_aot_gfx942.extend_from_slice(src);
        expected_ext_gfx942.extend_from_slice(TIER1_PTX_CACHE_SALT);
        expected_ext_gfx942.extend_from_slice(b"ptx-cvt-bits-v3\0");
        expected_ext_gfx942.extend_from_slice(src);

        let aot_key =
            ArtifactCache::compute_aot_key(IsaTarget::Gfx942, CompileTier::Tier1Optimizing, src);
        assert_eq!(
            aot_key,
            sha256(&expected_aot_gfx942),
            "compute_aot_key must remain unchanged for core_builtin.amda-aot compatibility"
        );

        let disk_key =
            ArtifactCache::compute_key(IsaTarget::Gfx942, CompileTier::Tier1Optimizing, src);
        assert_ne!(
            disk_key, aot_key,
            "Tier 1 disk cache key must differ from unsalted AOT key"
        );
        if tier1_has_external_llvm() {
            assert_eq!(
                disk_key,
                sha256(&expected_ext_gfx942),
                "external LLVM Tier 1 compute_key must include TIER1_PTX_CACHE_SALT"
            );
        }
    }
}
