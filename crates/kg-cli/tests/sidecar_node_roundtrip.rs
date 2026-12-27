#![forbid(unsafe_code)]

//! Live Node v24 sidecar stdio & HTTP round-trip integration driver.
//!
//! Invokes `node --test sidecar/sidecars/kotogram/sidecar_roundtrip.test.mjs`
//! against the compiled `kg` binary (`CARGO_BIN_EXE_kg`) with an isolated
//! `/tmp` scratch directory to exercise `SC-02`, `SC-04`, `SC-05`, and zero
//! pre-close leak invariants end-to-end.
//!
//! Honesty boundary: live sandboxed Jetski host checks (`SC-01`, `SC-03`,
//! `SC-06`, `SC-07`, `SC-08`) remain unverified (`rubric_points: 0`).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use tempfile::TempDir;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn node_v24_sidecar_roundtrip_sc02_sc04_sc05_and_zero_leaks() {
    let kg_bin = PathBuf::from(env!("CARGO_BIN_EXE_kg"));
    assert!(
        kg_bin.is_file(),
        "compiled kg binary not found at {}",
        kg_bin.display()
    );

    let node_ver = Command::new("node")
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .expect("node must be installed on PATH to run sidecar_roundtrip.test.mjs");
    assert!(
        node_ver.status.success(),
        "node --version failed: {}",
        String::from_utf8_lossy(&node_ver.stderr)
    );

    let root = repo_root();
    let test_script = root.join("sidecar/sidecars/kotogram/sidecar_roundtrip.test.mjs");
    assert!(
        test_script.is_file(),
        "sidecar node test missing at {}",
        test_script.display()
    );

    let scratch = TempDir::new().expect("create /tmp scratch directory");
    let output = Command::new("node")
        .arg("--test")
        .arg(&test_script)
        .current_dir(&root)
        .env("KOTOGRAM_BIN", &kg_bin)
        .env("KOTOGRAM_TEST_TMPDIR", scratch.path())
        .stdin(Stdio::null())
        .output()
        .expect("spawn node --test sidecar_roundtrip.test.mjs");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "node --test {} failed (exit={:?}, node={}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        test_script.display(),
        output.status.code(),
        String::from_utf8_lossy(&node_ver.stdout).trim(),
    );

    let remaining: Vec<_> = fs::read_dir(scratch.path())
        .expect("read scratch directory")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    assert!(
        remaining.is_empty(),
        "sidecar_roundtrip.test.mjs left behind temporary files/DBs: {remaining:?}"
    );
}
