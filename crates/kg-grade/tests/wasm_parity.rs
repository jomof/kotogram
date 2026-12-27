#![forbid(unsafe_code)]

//! Cross-target native CLI == real `wasmtime` (`wasm32-wasip1`) execution parity
//! and `wasm32-unknown-unknown` compilation checks for `kg-grade` (`R6-LAT-21`).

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
            .expect("crates/kg-grade sits two levels under workspace root")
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
        let target_dir = isolated_target_dir("nested-wasm-parity-kg-grade");
        let wasmtime = find_wasmtime();

        run_cargo(
            &[
                "build",
                "--offline",
                "--locked",
                "-p",
                "kg-grade",
                "--example",
                "wasm_grade_parity",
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
                "kg-grade",
                "--example",
                "wasm_grade_parity",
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
            .join(format!("wasm_grade_parity{}", env::consts::EXE_SUFFIX));
        let wasm_bin = target_dir
            .join("wasm32-wasip1")
            .join("debug")
            .join("examples")
            .join("wasm_grade_parity.wasm");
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
            "native wasm_grade_parity failed: {}",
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
            "wasmtime wasm_grade_parity failed: {}",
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
            "native CLI != wasmtime stdout for kg-grade:\n{}",
            first_diff_context(&native_out.stdout, &wasm_out.stdout)
        );

        let parsed: Value = serde_json::from_slice(&native_out.stdout)
            .expect("parity stdout must be valid canonical JSON");
        assert_eq!(parsed["schema"].as_str(), Some("kg-grade.wasm-parity.v1"));
        assert_eq!(parsed["suite"].as_str(), Some("R6-LAT-21"));
        assert_eq!(
            parsed["totals"]["dual_scenario_count"].as_u64(),
            Some(7),
            "expected all 7 dual grading scenario groups"
        );
        assert!(
            parsed["totals"]["total_dual_turns"].as_u64().unwrap_or(0) >= 50,
            "expected >= 50 dual grading turns"
        );
        assert_eq!(
            parsed["totals"]["give_up_scenario_count"].as_u64(),
            Some(5),
            "expected all 5 give-up scenarios"
        );
        assert_eq!(
            parsed["totals"]["validation_error_checks"].as_u64(),
            Some(3),
            "expected all 3 structural validation error parity checks"
        );
    }

    #[test]
    fn wasm32_unknown_unknown_no_default_features_compiles() {
        let target_dir = isolated_target_dir("nested-wasm-parity-kg-grade");
        run_cargo(
            &[
                "check",
                "--offline",
                "--locked",
                "-p",
                "kg-grade",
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
    use std::collections::BTreeMap;

    use kg_grade::wasm::WasmGradeSession;
    use kg_grade::{
        GradeSession, LpId, Realization, RealizationId, RealizationLattice, RegisterPolicy,
        SessionStatus, SlotId, SlotSpec,
    };

    #[test]
    fn wasm32_in_process_session_parity_smoke() {
        let lattice = RealizationLattice {
            lattice_id: "symbolic_fixture:wasm_parity_smoke".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Any,
            terminal_punctuation: "。".to_string(),
            slots: vec![SlotSpec {
                id: SlotId::new("s0"),
                display_order: 0,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: false,
                realizations: vec![Realization {
                    id: RealizationId::new("r0"),
                    accepted_surfaces: vec!["きのう".to_string()],
                    canonical_display: "きのう".to_string(),
                    register: None,
                    branch_constraints: BTreeMap::new(),
                    is_alternate_only: false,
                    probed_lps: vec![LpId::new("lp:lex:kinou")],
                    exposed_lps: Vec::new(),
                    is_contrast_near_miss: false,
                    contrast_failed_lps: Vec::new(),
                    contrast_code: None,
                }],
            }],
            ordering: Vec::new(),
            lp_bindings: Vec::new(),
        };

        let mut native = GradeSession::new(lattice.clone()).expect("valid lattice");
        let mut wasm = WasmGradeSession::new(lattice).expect("valid lattice");
        assert_eq!(wasm.partial_display(), native.render_partial_display());
        let native_res = native.submit("きのう");
        let wasm_res = wasm.submit("きのう");
        assert_eq!(wasm_res, native_res);
        assert_eq!(wasm_res.status, SessionStatus::Completed);
        assert_eq!(wasm.partial_display(), native.render_partial_display());
    }
}
