#![forbid(unsafe_code)]

//! Cross-target native CLI == real `wasmtime` (`wasm32-wasip1`) execution parity
//! and `wasm32-unknown-unknown` compilation checks for `kg-input` (`R6-IME-16`).

#[cfg(not(target_arch = "wasm32"))]
mod host_parity {
    use std::env;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use serde_json::Value;

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crates/kg-input sits two levels under workspace root")
            .to_path_buf()
    }

    /// Isolated sibling target dir so nested `cargo` never deadlocks on the outer
    /// `cargo test` target lock and never writes artifacts into the git worktree.
    fn isolated_target_dir(suffix: &str) -> PathBuf {
        if let Some(raw) = env::var_os("CARGO_TARGET_DIR") {
            if !raw.is_empty() {
                let raw_path = PathBuf::from(raw);
                let abs = if raw_path.is_absolute() {
                    raw_path
                } else {
                    env::current_dir()
                        .expect("resolve current_dir")
                        .join(raw_path)
                };
                if let Some(name) = abs.file_name().and_then(|n| n.to_str()) {
                    return abs.with_file_name(format!("{name}-{suffix}"));
                }
            }
        }
        env::temp_dir().join(format!("kotogram-{suffix}"))
    }

    fn find_wasmtime() -> PathBuf {
        if let Some(explicit) = env::var_os("WASMTIME") {
            if !explicit.is_empty() {
                return PathBuf::from(explicit);
            }
        }
        if Command::new("wasmtime")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return PathBuf::from("wasmtime");
        }
        if let Some(home) = env::var_os("HOME") {
            let candidate = PathBuf::from(home).join(".local/bin/wasmtime");
            if candidate.is_file() {
                return candidate;
            }
        }
        panic!("`wasmtime` executable not found on PATH or at ~/.local/bin/wasmtime");
    }

    fn run_cargo(args: &[&str], target_dir: &Path) {
        let output = Command::new(env!("CARGO"))
            .args(args)
            .current_dir(workspace_root())
            .env("CARGO_TARGET_DIR", target_dir)
            .output()
            .unwrap_or_else(|e| panic!("failed to spawn cargo {args:?}: {e}"));
        assert!(
            output.status.success(),
            "cargo {:?} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
            args,
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    fn first_diff_context(a: &[u8], b: &[u8]) -> String {
        let min_len = a.len().min(b.len());
        let idx = (0..min_len).find(|&i| a[i] != b[i]).unwrap_or(min_len);
        let start = idx.saturating_sub(40);
        let end_a = (idx + 40).min(a.len());
        let end_b = (idx + 40).min(b.len());
        format!(
            "first diff at byte {idx} (native len={}, wasm len={})\nnative: {:?}\nwasm:   {:?}",
            a.len(),
            b.len(),
            String::from_utf8_lossy(&a[start..end_a]),
            String::from_utf8_lossy(&b[start..end_b]),
        )
    }

    #[test]
    fn native_cli_and_wasmtime_outputs_are_byte_for_byte_identical() {
        let target_dir = isolated_target_dir("nested-wasm-parity-kg-input");
        let wasmtime = find_wasmtime();

        run_cargo(
            &[
                "build",
                "--offline",
                "--locked",
                "-p",
                "kg-input",
                "--example",
                "wasm_golden_parity",
                "--features",
                "wasm",
            ],
            &target_dir,
        );
        run_cargo(
            &[
                "build",
                "--offline",
                "--locked",
                "-p",
                "kg-input",
                "--example",
                "wasm_golden_parity",
                "--target",
                "wasm32-wasip1",
                "--features",
                "wasm",
            ],
            &target_dir,
        );

        let native_bin = target_dir
            .join("debug")
            .join("examples")
            .join(format!("wasm_golden_parity{}", env::consts::EXE_SUFFIX));
        let wasm_bin = target_dir
            .join("wasm32-wasip1")
            .join("debug")
            .join("examples")
            .join("wasm_golden_parity.wasm");
        assert!(
            native_bin.is_file(),
            "missing native example binary at {}",
            native_bin.display()
        );
        assert!(
            wasm_bin.is_file(),
            "missing wasm32-wasip1 example binary at {}",
            wasm_bin.display()
        );

        let native_out = Command::new(&native_bin)
            .output()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", native_bin.display()));
        assert!(
            native_out.status.success(),
            "native wasm_golden_parity failed: {}",
            String::from_utf8_lossy(&native_out.stderr)
        );
        assert!(
            native_out.stderr.is_empty(),
            "unexpected native stderr: {}",
            String::from_utf8_lossy(&native_out.stderr)
        );

        // Execute bare `wasmtime` with zero preopened directories to confirm pure deterministic WASM.
        let wasm_out = Command::new(&wasmtime)
            .arg(&wasm_bin)
            .output()
            .unwrap_or_else(|e| panic!("failed to run wasmtime {}: {e}", wasm_bin.display()));
        assert!(
            wasm_out.status.success(),
            "wasmtime wasm_golden_parity failed: {}",
            String::from_utf8_lossy(&wasm_out.stderr)
        );
        assert!(
            wasm_out.stderr.is_empty(),
            "unexpected wasmtime stderr: {}",
            String::from_utf8_lossy(&wasm_out.stderr)
        );

        assert!(
            !native_out.stdout.is_empty(),
            "parity stdout must be non-empty"
        );
        assert!(
            native_out.stdout == wasm_out.stdout,
            "native CLI != wasmtime stdout for kg-input:\n{}",
            first_diff_context(&native_out.stdout, &wasm_out.stdout)
        );

        let parsed: Value = serde_json::from_slice(&native_out.stdout)
            .expect("parity stdout must be valid canonical JSON");
        assert_eq!(parsed["schema"].as_str(), Some("kg-input.wasm-parity.v1"));
        assert_eq!(parsed["suite"].as_str(), Some("R6-IME-16"));
        assert_eq!(
            parsed["totals"]["dual_transcript_count"].as_u64(),
            Some(7),
            "expected all 7 golden transcripts"
        );
        assert!(
            parsed["totals"]["dual_transcript_steps"]
                .as_u64()
                .unwrap_or(0)
                >= 150,
            "expected >= 150 golden transcript steps"
        );
        assert!(
            parsed["totals"]["dual_word_case_count"]
                .as_u64()
                .unwrap_or(0)
                >= 50,
            "expected >= 50 dual word cases"
        );
    }

    #[test]
    fn wasm32_unknown_unknown_no_default_features_compiles() {
        let target_dir = isolated_target_dir("nested-wasm-parity-kg-input");
        run_cargo(
            &[
                "check",
                "--offline",
                "--locked",
                "-p",
                "kg-input",
                "--target",
                "wasm32-unknown-unknown",
                "--no-default-features",
                "--features",
                "wasm",
            ],
            &target_dir,
        );
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm32_in_process {
    use kg_input::wasm::WasmInputSession;
    use kg_input::{InputEngine, InputEvent};

    #[test]
    fn wasm32_in_process_session_parity_smoke() {
        let events = [
            InputEvent::Key { ch: 'k' },
            InputEvent::Key { ch: 'i' },
            InputEvent::Key { ch: 'n' },
            InputEvent::Key { ch: '\'' },
            InputEvent::Key { ch: 'e' },
            InputEvent::Key { ch: 'n' },
            InputEvent::Enter,
        ];
        let mut engine = InputEngine::default();
        let mut wasm = WasmInputSession::new();
        for ev in events {
            assert_eq!(wasm.apply(ev.clone()), engine.apply(ev));
        }
        assert_eq!(wasm.snapshot(), engine.snapshot());
    }
}
