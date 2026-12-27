#![forbid(unsafe_code)]

//! Minimal pure-`std` RAII temporary directory helper used by Kotogram tests.
//!
//! Avoids pulling platform-conditional crates (such as `windows-sys`) into the
//! workspace lockfile so cross-platform `cargo metadata --offline --locked`
//! succeeds on Linux-only Cargo caches.

use std::env;
use std::fs::{self, DirBuilder};
use std::io;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_ATTEMPTS: u32 = 65_536;
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A directory in `std::env::temp_dir()` that is removed when dropped.
#[derive(Debug)]
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Creates a new uniquely named temporary directory inside the OS temp dir.
    pub fn new() -> io::Result<Self> {
        let base = env::temp_dir();
        let pid = process::id();
        let mut builder = DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }

        for _ in 0..MAX_ATTEMPTS {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let candidate = base.join(format!("kg-tmp-{pid}-{nanos}-{seq}"));
            match builder.create(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }

        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary directory",
        ))
    }

    /// Returns the filesystem path of the temporary directory.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Convenience wrapper matching `tempfile::tempdir()`.
pub fn tempdir() -> io::Result<TempDir> {
    TempDir::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_unique_dirs_and_removes_on_drop() {
        let first = TempDir::new().expect("create first tempdir");
        let second = tempdir().expect("create second tempdir");
        let first_path = first.path().to_path_buf();
        let second_path = second.path().to_path_buf();

        assert_ne!(first_path, second_path);
        assert!(first_path.is_dir());
        assert!(second_path.is_dir());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&first_path)
                .expect("stat tempdir")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o700);
        }

        fs::write(first_path.join("nested.txt"), b"ok").expect("write child file");
        drop(first);
        drop(second);

        assert!(!first_path.exists());
        assert!(!second_path.exists());
    }
}
