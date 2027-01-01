#![forbid(unsafe_code)]

//! Cross-target native CLI == real `wasmtime` (`wasm32-wasip1`) execution parity
//! and `wasm32-unknown-unknown` compilation checks for `kg-grade` (`R6-LAT-21`).

#[cfg(not(target_arch = "wasm32"))]
mod host_parity {
    use std::env;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};

    use serde_json::{json, Value};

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

    fn run_bridge_with_stdin(exe: &Path, extra_arg: Option<&Path>, req: &Value) -> Vec<u8> {
        let mut cmd = Command::new(exe);
        if let Some(arg) = extra_arg {
            cmd.arg(arg);
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("failed to spawn {}: {e}", exe.display()));
        {
            let stdin = child.stdin.as_mut().expect("piped stdin");
            let body = serde_json::to_vec(req).expect("serialize request");
            stdin.write_all(&body).expect("write request to stdin");
        }
        let output = child.wait_with_output().expect("wait for bridge child");
        assert!(
            output.status.success(),
            "{} failed (status {:?}): {}",
            exe.display(),
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.stderr.is_empty(),
            "unexpected stderr from {}: {}",
            exe.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    }

    fn assert_bridge_parity(
        native_bin: &Path,
        wasmtime: &Path,
        wasm_bin: &Path,
        req: &Value,
    ) -> Value {
        let native_out = run_bridge_with_stdin(native_bin, None, req);
        let wasm_out = run_bridge_with_stdin(wasmtime, Some(wasm_bin), req);
        assert!(
            native_out == wasm_out,
            "native != wasmtime stdout for kg_wasm_bridge:\n{}",
            first_diff_context(&native_out, &wasm_out)
        );
        serde_json::from_slice(&native_out).expect("bridge stdout must be valid JSON")
    }

    #[test]
    fn kg_wasm_bridge_native_and_wasmtime_outputs_are_byte_identical_across_all_ops() {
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
                "kg_wasm_bridge",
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
                "kg_wasm_bridge",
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
            .join(format!("kg_wasm_bridge{}", env::consts::EXE_SUFFIX));
        let wasm_bin = target_dir
            .join("wasm32-wasip1")
            .join("debug")
            .join("examples")
            .join("kg_wasm_bridge.wasm");
        assert!(native_bin.is_file(), "missing {}", native_bin.display());
        assert!(wasm_bin.is_file(), "missing {}", wasm_bin.display());

        // 1. input_apply
        let inp_res = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "input_apply",
                "mode": "auto",
                "committed": "き",
                "pending_romaji": "n",
                "ime_composing": false,
                "ime_preedit": "",
                "events": [{ "kind": "key", "ch": "o" }, { "kind": "enter" }]
            }),
        );
        assert_eq!(inp_res["ok"], json!(true));
        assert_eq!(inp_res["submitted"], json!("きの"));
        assert_eq!(inp_res["snapshot"]["display"], json!(""));

        // Shared lattice + side tables for grade_card & diff_attempts
        let lattice = json!({
            "lattice_id": "lat:bridge_parity",
            "is_symbolic_fixture": false,
            "register_policy": {
                "kind": "required",
                "required": "polite",
                "required_target_lps": ["lp:lex:nomu"]
            },
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_mizu_wo",
                            "accepted_surfaces": ["みずを", "水を"],
                            "canonical_display": "みずを",
                            "register": null,
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": ["lp:lex:mizu", "lp:gram.wo"],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        },
                        {
                            "id": "r_mizu_ha_nm",
                            "accepted_surfaces": ["みずは", "水は"],
                            "canonical_display": "みずは",
                            "register": null,
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": [],
                            "exposed_lps": [],
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": ["lp:gram.wo"],
                            "contrast_code": "wrong_particle_wa"
                        }
                    ]
                },
                {
                    "id": "s1",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_nomimashita",
                            "accepted_surfaces": ["のみました", "飲みました"],
                            "canonical_display": "のみました",
                            "register": "polite",
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": ["lp:lex:nomu"],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        }
                    ]
                }
            ],
            "ordering": [{ "before": "s0", "after": "s1" }],
            "lp_bindings": []
        });
        let host_partials = json!([
            {
                "slot_id": "s0",
                "host_surfaces": ["みず", "水"],
                "host_display": "みず"
            }
        ]);
        let sentence_alts = json!([
            {
                "id": "salt_nomimasu",
                "accepted_surfaces": ["みずをのみます", "水を飲みます"],
                "slot_readings": ["みずを", "のみます"],
                "canonical_display": "みずをのみます",
                "register": "polite",
                "is_alternate_only": false,
                "probed_lps": ["lp:lex:mizu", "lp:gram.wo", "lp:lex:nomu"],
                "exposed_lps": []
            }
        ]);
        let near_miss_hints = json!({
            "s0": { "みずは": "Use を to mark the direct object." }
        });

        // 2a. grade_card: SentenceAlternative one-shot
        let g_alt = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": lattice,
                "slot_host_partials": host_partials,
                "sentence_alternatives": sentence_alts,
                "near_miss_hints": near_miss_hints,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "水を飲みます" }
            }),
        );
        assert_eq!(g_alt["completed"], json!(true));
        assert_eq!(g_alt["ready_to_submit"], json!(true));
        assert_eq!(g_alt["credit_bps"], json!(10000));
        assert_eq!(g_alt["effective_score"], json!(20));
        assert_eq!(g_alt["score_delta"], json!(20));
        assert_eq!(g_alt["locked_register"], json!("polite"));
        assert_eq!(
            g_alt["damped_evidence"]["lp:lex:nomu"],
            json!("unaided_correct")
        );

        // 2b. grade_card: HostStemPartial + near-miss hint + iterative completion
        let g_nm = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": lattice,
                "slot_host_partials": host_partials,
                "sentence_alternatives": sentence_alts,
                "near_miss_hints": near_miss_hints,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [{ "kind": "submit", "input": "mizu" }],
                "action": { "kind": "submit", "input": "mizuha" }
            }),
        );
        assert_eq!(g_nm["accepted"], json!(false));
        assert_eq!(g_nm["feedback_code"], json!("REJECT_CONTRAST_NEAR_MISS"));
        assert_eq!(
            g_nm["near_miss_hint"],
            json!("Use を to mark the direct object.")
        );
        assert_eq!(g_nm["last_contrast_near_misses"], json!([["s0", "みずは"]]));
        assert_eq!(g_nm["collapsed_partial"], json!("みず___"));

        // 2c. grade_card: hint + Teach damping
        let g_teach = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": lattice,
                "slot_host_partials": host_partials,
                "sentence_alternatives": sentence_alts,
                "near_miss_hints": near_miss_hints,
                "deal_mode": "teach",
                "srs_update_eligible": true,
                "history": [{ "kind": "hint" }],
                "action": { "kind": "submit", "input": "水を飲みました" }
            }),
        );
        assert_eq!(g_teach["completed"], json!(true));
        assert_eq!(g_teach["hints_used"], json!(1));
        assert_eq!(g_teach["credit_tier"], json!("assisted_partial"));
        assert_eq!(g_teach["credit_bps"], json!(5000));
        assert_eq!(g_teach["effective_score"], json!(10));
        assert_eq!(
            g_teach["damped_evidence"]["lp:lex:nomu"],
            json!("assisted_or_hint")
        );

        // 2d. grade_card: give_up
        let g_give_up = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": lattice,
                "slot_host_partials": host_partials,
                "sentence_alternatives": sentence_alts,
                "near_miss_hints": near_miss_hints,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [{ "kind": "submit", "input": "みずは" }],
                "action": { "kind": "give_up", "answer_revealed": true }
            }),
        );
        assert_eq!(g_give_up["given_up"], json!(true));
        assert_eq!(g_give_up["status"], json!("given_up"));
        assert_eq!(g_give_up["feedback_code"], json!("ATTEMPT_GIVEN_UP"));
        assert_eq!(
            g_give_up["damped_evidence"]["lp:gram.wo"],
            json!("unaided_error")
        );
        assert_eq!(
            g_give_up["damped_evidence"]["lp:lex:nomu"],
            json!("exposed_only")
        );

        // 2e. grade_card: challenge_unseen_alt
        let g_chal = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": lattice,
                "slot_host_partials": host_partials,
                "sentence_alternatives": sentence_alts,
                "near_miss_hints": near_miss_hints,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "challenge_unseen_alt", "candidate": "水をいただきました" }
            }),
        );
        assert_eq!(g_chal["abstained"], json!(true));
        assert_eq!(g_chal["status"], json!("abstained"));
        assert_eq!(g_chal["feedback_code"], json!("ABSTAIN_UNSEEN_ALT"));
        assert_eq!(
            g_chal["damped_evidence"]["lp:lex:nomu"],
            json!("abstain_unseen_alt")
        );

        // 2f. grade_card: D26 standalone copula (`です` / `だ` register mismatch) + #466 (`full_slot + trailing host_partial`)
        let cop_lattice = json!({
            "lattice_id": "lat:d26_466_parity",
            "is_symbolic_fixture": false,
            "register_policy": {
                "kind": "required",
                "required": "polite",
                "required_target_lps": ["lp:gram.desu"]
            },
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s0_mod",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_tomo",
                            "accepted_surfaces": ["ともだちの", "友達の"],
                            "canonical_display": "ともだちの",
                            "register": null,
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": ["lp:gram.no"],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        }
                    ]
                },
                {
                    "id": "s1_n",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_sensei",
                            "accepted_surfaces": ["せんせいが", "先生が"],
                            "canonical_display": "せんせいが",
                            "register": null,
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": ["lp:lex.sensei"],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        }
                    ]
                },
                {
                    "id": "s2_cop",
                    "display_order": 2,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_desu",
                            "accepted_surfaces": ["です"],
                            "canonical_display": "です",
                            "register": "polite",
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": ["lp:gram.desu"],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        },
                        {
                            "id": "r_da",
                            "accepted_surfaces": ["だ"],
                            "canonical_display": "だ",
                            "register": "casual",
                            "branch_constraints": {},
                            "is_alternate_only": true,
                            "probed_lps": [],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        }
                    ]
                }
            ],
            "ordering": [
                { "before": "s0_mod", "after": "s1_n" },
                { "before": "s1_n", "after": "s2_cop" }
            ],
            "lp_bindings": []
        });
        let cop_partials = json!([
            {
                "slot_id": "s0_mod",
                "host_surfaces": ["ともだち", "友達"],
                "host_display": "ともだち"
            },
            {
                "slot_id": "s1_n",
                "host_surfaces": ["せんせい", "先生"],
                "host_display": "せんせい"
            }
        ]);

        let g_cop_desu = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": cop_lattice,
                "slot_host_partials": cop_partials,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "desu" }
            }),
        );
        assert_eq!(g_cop_desu["accepted"], json!(true));
        assert_eq!(g_cop_desu["feedback_code"], json!("SLOT_FILLED"));
        assert_eq!(g_cop_desu["collapsed_partial"], json!("___です"));

        let g_cop_da = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": cop_lattice,
                "slot_host_partials": cop_partials,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "da" }
            }),
        );
        assert_eq!(g_cop_da["accepted"], json!(false));
        assert_eq!(g_cop_da["feedback_code"], json!("REJECT_REGISTER_MISMATCH"));

        let g_multi_partial = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": cop_lattice,
                "slot_host_partials": cop_partials,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "tomodachinosensei" }
            }),
        );
        assert_eq!(g_multi_partial["accepted"], json!(true));
        assert_eq!(g_multi_partial["feedback_code"], json!("SLOT_FILLED"));
        assert_eq!(
            g_multi_partial["collapsed_partial"],
            json!("ともだちのせんせい___")
        );

        let g_lone_aux = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": cop_lattice,
                "slot_host_partials": cop_partials,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "masu" }
            }),
        );
        assert_eq!(g_lone_aux["accepted"], json!(false));
        assert_eq!(g_lone_aux["feedback_code"], json!("REJECT_LONE_FRAGMENT"));

        // 2g. grade_card: D37 strict-slot-subset `is_alternate_only` SentenceAlternative
        //     (`お茶を飲む` on `私はお茶を飲む。` completes without target credit instead of `SLOT_FILLED`).
        let d37_lattice = json!({
            "lattice_id": "lat:d37_ocha_parity",
            "is_symbolic_fixture": false,
            "register_policy": {
                "kind": "required",
                "required": "casual",
                "required_target_lps": ["lp:lex.watashi.i"]
            },
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s0_watashi",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_watashi_ha",
                            "accepted_surfaces": ["わたしは", "私は"],
                            "canonical_display": "わたしは",
                            "register": null,
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": ["lp:lex.watashi.i", "lp:gram.wa.topic"],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        }
                    ]
                },
                {
                    "id": "s1_ocha",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_ocha_wo",
                            "accepted_surfaces": ["おちゃを", "お茶を"],
                            "canonical_display": "おちゃを",
                            "register": null,
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": ["lp:lex.ocha", "lp:gram.wo"],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        }
                    ]
                },
                {
                    "id": "s2_nomu",
                    "display_order": 2,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_nomu",
                            "accepted_surfaces": ["のむ", "飲む"],
                            "canonical_display": "のむ",
                            "register": "casual",
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": ["lp:lex.nomu"],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        }
                    ]
                }
            ],
            "ordering": [
                { "before": "s0_watashi", "after": "s1_ocha" },
                { "before": "s1_ocha", "after": "s2_nomu" }
            ],
            "lp_bindings": []
        });
        let d37_alts = json!([
            {
                "id": "salt_ocha_wo_nomu",
                "accepted_surfaces": ["おちゃをのむ", "お茶を飲む"],
                "slot_readings": ["おちゃを", "のむ"],
                "canonical_display": "おちゃをのむ",
                "register": "casual",
                "is_alternate_only": true,
                "probed_lps": [],
                "exposed_lps": ["lp:lex.ocha", "lp:gram.wo", "lp:lex.nomu"]
            }
        ]);

        let g_d37_alt = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": d37_lattice,
                "sentence_alternatives": d37_alts,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "お茶を飲む" }
            }),
        );
        assert_eq!(g_d37_alt["accepted"], json!(true));
        assert_eq!(g_d37_alt["completed"], json!(true));
        assert_eq!(g_d37_alt["feedback_code"], json!("ATTEMPT_COMPLETED"));
        assert_eq!(
            g_d37_alt["damped_evidence"]["lp:lex.watashi.i"],
            json!("unobserved")
        );

        let g_d37_part = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": d37_lattice,
                "sentence_alternatives": d37_alts,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "お茶を" }
            }),
        );
        assert_eq!(g_d37_part["accepted"], json!(true));
        assert_eq!(g_d37_part["completed"], json!(false));
        assert_eq!(g_d37_part["feedback_code"], json!("SLOT_FILLED"));
        assert_eq!(g_d37_part["collapsed_partial"], json!("___おちゃを___"));

        let g_d37_canon = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": d37_lattice,
                "sentence_alternatives": d37_alts,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "私はお茶を飲む" }
            }),
        );
        assert_eq!(g_d37_canon["accepted"], json!(true));
        assert_eq!(g_d37_canon["completed"], json!(true));
        assert_eq!(g_d37_canon["credit_bps"], json!(10000));
        assert_eq!(
            g_d37_canon["damped_evidence"]["lp:lex.watashi.i"],
            json!("unaided_correct")
        );

        // 2h. grade_card: D38 predicate + SFP HostStemPartial + D37 interaction (`ある` -> `ある___`,
        //     then `よ` -> `___あるよ`; and `ある` -> `家に薬がある` -> SentenceAlternative completes).
        let d38_lattice = json!({
            "lattice_id": "lat:d38_aru_yo_parity",
            "is_symbolic_fixture": false,
            "register_policy": {
                "kind": "required",
                "required": "casual",
                "required_target_lps": ["lp:gram.ni.static-existence"]
            },
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s0_loc",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_loc",
                        "accepted_surfaces": ["いえに", "家に"],
                        "canonical_display": "いえに",
                        "register": null,
                        "branch_constraints": {},
                        "is_alternate_only": false,
                        "probed_lps": ["lp:gram.ni.static-existence"],
                        "exposed_lps": [],
                        "is_contrast_near_miss": false,
                        "contrast_failed_lps": [],
                        "contrast_code": null
                    }]
                },
                {
                    "id": "s1_subj",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_subj",
                        "accepted_surfaces": ["くすりが", "薬が"],
                        "canonical_display": "くすりが",
                        "register": null,
                        "branch_constraints": {},
                        "is_alternate_only": false,
                        "probed_lps": ["lp:lex.kusuri.medicine"],
                        "exposed_lps": [],
                        "is_contrast_near_miss": false,
                        "contrast_failed_lps": [],
                        "contrast_code": null
                    }]
                },
                {
                    "id": "s2_pred_sfp",
                    "display_order": 2,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "r_pred",
                        "accepted_surfaces": ["あるよ"],
                        "canonical_display": "あるよ",
                        "register": "casual",
                        "branch_constraints": {},
                        "is_alternate_only": false,
                        "probed_lps": ["lp:lex.aru.exist"],
                        "exposed_lps": [],
                        "is_contrast_near_miss": false,
                        "contrast_failed_lps": [],
                        "contrast_code": null
                    }]
                }
            ],
            "ordering": [
                { "before": "s0_loc", "after": "s1_subj" },
                { "before": "s1_subj", "after": "s2_pred_sfp" }
            ],
            "lp_bindings": []
        });
        let d38_partials = json!([{
            "slot_id": "s2_pred_sfp",
            "host_surfaces": ["ある"],
            "host_display": "ある"
        }]);
        let d38_alts = json!([{
            "id": "salt_ie_ni_kusuri_ga_aru",
            "accepted_surfaces": ["いえにくすりがある", "家に薬がある"],
            "slot_readings": ["いえに", "くすりが", "ある"],
            "canonical_display": "いえにくすりがある",
            "register": "casual",
            "is_alternate_only": true,
            "probed_lps": [],
            "exposed_lps": ["lp:gram.ni.static-existence", "lp:lex.kusuri.medicine", "lp:lex.aru.exist"]
        }]);

        let g_d38_partial = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": d38_lattice,
                "slot_host_partials": d38_partials,
                "sentence_alternatives": d38_alts,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "aru" }
            }),
        );
        assert_eq!(g_d38_partial["accepted"], json!(true));
        assert_eq!(g_d38_partial["completed"], json!(false));
        assert_eq!(g_d38_partial["feedback_code"], json!("SLOT_FILLED"));
        assert_eq!(g_d38_partial["collapsed_partial"], json!("___ある___"));

        let g_d38_sfp = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": d38_lattice,
                "slot_host_partials": d38_partials,
                "sentence_alternatives": d38_alts,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [{ "kind": "submit", "input": "aru" }],
                "action": { "kind": "submit", "input": "yo" }
            }),
        );
        assert_eq!(g_d38_sfp["accepted"], json!(true));
        assert_eq!(g_d38_sfp["completed"], json!(false));
        assert_eq!(g_d38_sfp["collapsed_partial"], json!("___あるよ"));

        let g_d38_d37_alt = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": d38_lattice,
                "slot_host_partials": d38_partials,
                "sentence_alternatives": d38_alts,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [{ "kind": "submit", "input": "aru" }],
                "action": { "kind": "submit", "input": "家に薬がある" }
            }),
        );
        assert_eq!(g_d38_d37_alt["accepted"], json!(true));
        assert_eq!(g_d38_d37_alt["completed"], json!(true));
        assert_eq!(g_d38_d37_alt["feedback_code"], json!("ATTEMPT_COMPLETED"));
        assert_eq!(
            g_d38_d37_alt["collapsed_partial"],
            json!("いえにくすりがある。")
        );

        // 3. grade_vocab
        let vocab_spec = json!({
            "quiz_kind": "meaning_to_surface",
            "accepted_surfaces": ["水", "みず"],
            "accepted_readings": ["みず"],
            "confusables": [{ "sibling_lp_id": "lp:lex.ocha", "accepted_surfaces": ["お茶", "おちゃ"] }]
        });
        let v_ok = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_vocab",
                "vocab_spec": vocab_spec,
                "raw_input": "mizu",
                "had_error": false,
                "hints_used": 0
            }),
        );
        assert_eq!(v_ok["accepted"], json!(true));
        assert_eq!(v_ok["feedback_code"], json!("VOCAB_RECALL_CORRECT"));
        assert_eq!(v_ok["score_delta"], json!(10));

        let v_nm = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_vocab",
                "vocab_spec": vocab_spec,
                "raw_input": "ocha",
                "had_error": false,
                "hints_used": 0
            }),
        );
        assert_eq!(v_nm["accepted"], json!(false));
        assert_eq!(v_nm["confusable_near_miss"], json!(true));
        assert_eq!(v_nm["feedback_code"], json!("VOCAB_CONFUSABLE_NEAR_MISS"));

        let v_err = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_vocab",
                "vocab_spec": vocab_spec,
                "raw_input": "yama",
                "had_error": false,
                "hints_used": 0
            }),
        );
        assert_eq!(v_err["accepted"], json!(false));
        assert_eq!(v_err["feedback_code"], json!("VOCAB_RECALL_ERROR"));
        assert_eq!(v_err["score_delta"], json!(0));

        // 4. diff_attempts (sentence with alts + vocab)
        let d_sent = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "diff_attempts",
                "lattice": lattice,
                "slot_host_partials": host_partials,
                "sentence_alternatives": sentence_alts,
                "extra_readings": [["水", "みず"], ["飲", "の"]],
                "attempts": [{ "raw_input": "水を飲みまそ" }]
            }),
        );
        assert_eq!(
            d_sent["attempt_diffs"][0]["aligned_target"],
            json!("みずをのみます")
        );
        assert_eq!(d_sent["attempt_diffs"][0]["edit_distance"], json!(1));

        let d_vocab = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "diff_attempts",
                "vocab_targets": ["みず"],
                "attempts": [{ "raw_input": "みじ" }]
            }),
        );
        assert_eq!(d_vocab["attempt_diffs"][0]["aligned_target"], json!("みず"));
        assert_eq!(d_vocab["attempt_diffs"][0]["edit_distance"], json!(1));

        // 5. Kanji/okurigana orthography normalization parity across grade_card, grade_vocab, and diff_attempts.
        let ortho_lattice = json!({
            "lattice_id": "lat:ortho_parity",
            "is_symbolic_fixture": false,
            "register_policy": { "kind": "any" },
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": false,
                    "realizations": [{
                        "id": "r0",
                        "accepted_surfaces": ["こどもたちに", "子どもたちに"],
                        "canonical_display": "こどもたちに",
                        "register": null,
                        "branch_constraints": {},
                        "is_alternate_only": false,
                        "probed_lps": ["lp:lex.kodomotachi"],
                        "exposed_lps": [],
                        "is_contrast_near_miss": false,
                        "contrast_failed_lps": [],
                        "contrast_code": null
                    }]
                },
                {
                    "id": "s1",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": false,
                    "realizations": [{
                        "id": "r1",
                        "accepted_surfaces": ["わらわれた", "笑われた"],
                        "canonical_display": "わらわれた",
                        "register": "casual",
                        "branch_constraints": {},
                        "is_alternate_only": false,
                        "probed_lps": ["lp:lex.warau"],
                        "exposed_lps": [],
                        "is_contrast_near_miss": false,
                        "contrast_failed_lps": [],
                        "contrast_code": null
                    }]
                }
            ],
            "ordering": [{ "before": "s0", "after": "s1" }],
            "lp_bindings": []
        });
        let g_ortho = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": ortho_lattice,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "子供たちに笑われた" }
            }),
        );
        assert_eq!(g_ortho["accepted"], json!(true));
        assert_eq!(g_ortho["completed"], json!(true));
        assert_eq!(g_ortho["one_shot_complete"], json!(true));

        let d_ortho = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "diff_attempts",
                "lattice": ortho_lattice,
                "attempts": [{ "raw_input": "子供たちに笑われた" }]
            }),
        );
        assert_eq!(
            d_ortho["attempt_diffs"][0]["normalized_hiragana"],
            json!("こどもたちにわらわれた")
        );
        assert_eq!(d_ortho["attempt_diffs"][0]["edit_distance"], json!(0));

        let iri_zen_lattice = json!({
            "lattice_id": "lat:iri_zen_parity",
            "is_symbolic_fixture": false,
            "register_policy": { "kind": "any" },
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": false,
                    "realizations": [{
                        "id": "r0",
                        "accepted_surfaces": ["いりぐちは", "入口は"],
                        "canonical_display": "いりぐちは",
                        "register": null,
                        "branch_constraints": {},
                        "is_alternate_only": false,
                        "probed_lps": ["lp:lex.iriguchi"],
                        "exposed_lps": [],
                        "is_contrast_near_miss": false,
                        "contrast_failed_lps": [],
                        "contrast_code": null
                    }]
                },
                {
                    "id": "s1",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "＿＿",
                    "requires_bound_host": false,
                    "realizations": [{
                        "id": "r1",
                        "accepted_surfaces": ["ぜんぜん"],
                        "canonical_display": "ぜんぜん",
                        "register": null,
                        "branch_constraints": {},
                        "is_alternate_only": false,
                        "probed_lps": ["lp:lex.zenzen"],
                        "exposed_lps": [],
                        "is_contrast_near_miss": false,
                        "contrast_failed_lps": [],
                        "contrast_code": null
                    }]
                }
            ],
            "ordering": [{ "before": "s0", "after": "s1" }],
            "lp_bindings": []
        });
        let g_iri_zen = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_card",
                "lattice": iri_zen_lattice,
                "deal_mode": "practice",
                "srs_update_eligible": true,
                "history": [],
                "action": { "kind": "submit", "input": "入り口は全然" }
            }),
        );
        assert_eq!(g_iri_zen["accepted"], json!(true));
        assert_eq!(g_iri_zen["completed"], json!(true));

        let v_kodomo = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "grade_vocab",
                "vocab_spec": {
                    "quiz_kind": "meaning_to_surface",
                    "accepted_surfaces": ["子供", "こども"],
                    "accepted_readings": ["こども"],
                    "confusables": []
                },
                "raw_input": "子ども",
                "had_error": false,
                "hints_used": 0
            }),
        );
        assert_eq!(v_kodomo["accepted"], json!(true));
        assert_eq!(v_kodomo["feedback_code"], json!("VOCAB_RECALL_CORRECT"));

        let d_vocab_kodomo = assert_bridge_parity(
            &native_bin,
            &wasmtime,
            &wasm_bin,
            &json!({
                "wasm_abi": "v1",
                "op": "diff_attempts",
                "vocab_targets": ["こども"],
                "attempts": [{ "raw_input": "子ども" }]
            }),
        );
        assert_eq!(
            d_vocab_kodomo["attempt_diffs"][0]["normalized_hiragana"],
            json!("こども")
        );
        assert_eq!(d_vocab_kodomo["attempt_diffs"][0]["edit_distance"], json!(0));

        // 6. 2-slot kun'yomi verb-stem + auxiliary lattices reject okurigana-stripped stems identically across native and wasm.
        let two_slot_neg_cases = [
            ("かたづけ", "片付け", "ます", "片付ます"),
            ("かたづけ", "片付け", "ません", "片付ません"),
            ("とりつけ", "取り付け", "ます", "取付ます"),
            ("みなおし", "見直し", "ます", "見直ます"),
            ("しめきり", "締め切り", "ます", "締切ます"),
            ("うりきれ", "売り切れ", "ました", "売切ました"),
            ("ひっこし", "引っ越し", "ます", "引越ます"),
            ("とりくみ", "取り組み", "ます", "取組ます"),
            ("もうしこみ", "申し込み", "ます", "申込ます"),
        ];
        for (stem_read, stem_kanji, aux, bad_attempt) in two_slot_neg_cases {
            let two_slot_lat = json!({
                "lattice_id": "lat:two_slot_stem_guard",
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [
                    {
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "＿＿",
                        "requires_bound_host": false,
                        "realizations": [{
                            "id": "r0",
                            "accepted_surfaces": [stem_read, stem_kanji],
                            "canonical_display": stem_read,
                            "register": null,
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": ["lp:lex.x"],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        }]
                    },
                    {
                        "id": "s1",
                        "display_order": 1,
                        "optional": false,
                        "placeholder": "＿＿",
                        "requires_bound_host": false,
                        "realizations": [{
                            "id": "r1",
                            "accepted_surfaces": [aux],
                            "canonical_display": aux,
                            "register": "polite",
                            "branch_constraints": {},
                            "is_alternate_only": false,
                            "probed_lps": ["lp:morph.x"],
                            "exposed_lps": [],
                            "is_contrast_near_miss": false,
                            "contrast_failed_lps": [],
                            "contrast_code": null
                        }]
                    }
                ],
                "ordering": [{ "before": "s0", "after": "s1" }],
                "lp_bindings": []
            });
            let g_neg = assert_bridge_parity(
                &native_bin,
                &wasmtime,
                &wasm_bin,
                &json!({
                    "wasm_abi": "v1",
                    "op": "grade_card",
                    "lattice": two_slot_lat,
                    "deal_mode": "practice",
                    "srs_update_eligible": true,
                    "history": [],
                    "action": { "kind": "submit", "input": bad_attempt }
                }),
            );
            assert_eq!(
                g_neg["accepted"],
                json!(false),
                "{bad_attempt:?} must be rejected against {stem_kanji} + {aux}"
            );
            assert_eq!(g_neg["completed"], json!(false));
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wasm"))]
mod wasm_surface_parity {
    use std::collections::BTreeMap;

    use kg_grade::wasm::WasmGradeSession;
    use kg_grade::{
        CreditTier, EvidenceKind, GradeSession, HostStemPartial, LpId, Realization, RealizationId,
        RealizationLattice, Register, RegisterPolicy, SentenceAlternative, SessionStatus, SlotId,
        SlotSpec,
    };

    #[test]
    fn wasm_grade_session_extended_methods_match_grade_session() {
        let lattice = RealizationLattice {
            lattice_id: "symbolic_fixture:extended_surface".to_owned(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Required {
                required: Register::Polite,
                required_target_lps: vec![LpId::new("lp:lex:nomu")],
            },
            terminal_punctuation: "。".to_owned(),
            slots: vec![SlotSpec {
                id: SlotId::new("s0"),
                display_order: 0,
                optional: false,
                placeholder: "＿＿".to_owned(),
                requires_bound_host: true,
                realizations: vec![
                    Realization {
                        id: RealizationId::new("r0"),
                        accepted_surfaces: vec!["みずをのみました".to_owned()],
                        canonical_display: "みずをのみました".to_owned(),
                        register: Some(Register::Polite),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![LpId::new("lp:lex:nomu")],
                        exposed_lps: vec![],
                        is_contrast_near_miss: false,
                        contrast_failed_lps: vec![],
                        contrast_code: None,
                    },
                    Realization {
                        id: RealizationId::new("r0_nm"),
                        accepted_surfaces: vec!["みずはのみました".to_owned()],
                        canonical_display: "みずはのみました".to_owned(),
                        register: Some(Register::Polite),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![],
                        exposed_lps: vec![],
                        is_contrast_near_miss: true,
                        contrast_failed_lps: vec![LpId::new("lp:lex:nomu")],
                        contrast_code: Some("wrong_wa".to_owned()),
                    },
                ],
            }],
            ordering: vec![],
            lp_bindings: vec![],
        };
        let partials = vec![HostStemPartial {
            slot_id: SlotId::new("s0"),
            host_surfaces: vec!["みず".to_owned()],
            host_display: "みず".to_owned(),
        }];
        let alts = vec![SentenceAlternative {
            id: RealizationId::new("salt_1"),
            accepted_surfaces: vec!["みずをのみます".to_owned()],
            slot_readings: vec!["みずをのみます".to_owned()],
            canonical_display: "みずをのみます".to_owned(),
            register: Some(Register::Polite),
            is_alternate_only: false,
            probed_lps: vec![LpId::new("lp:lex:nomu")],
            exposed_lps: vec![],
        }];

        let mut native =
            GradeSession::with_side_tables(lattice.clone(), partials.clone(), alts.clone())
                .expect("valid side tables");
        let mut wasm =
            WasmGradeSession::with_side_tables(lattice, partials, alts).expect("valid side tables");

        assert_eq!(wasm.status(), native.status());
        assert_eq!(wasm.ready_to_submit(), false);
        assert_eq!(wasm.locked_register(), None);
        assert_eq!(wasm.lattice(), native.lattice());

        let _ = native.submit("みずはのみました");
        let _ = wasm.submit("みずはのみました");
        assert_eq!(
            wasm.last_contrast_near_misses(),
            vec![(SlotId::new("s0"), "みずはのみました".to_owned())]
        );
        assert_eq!(wasm.audit_log(), native.audit_log());
        assert_eq!(wasm.learner_view(), native.learner_view());

        let _ = native.submit("みずをのみます");
        let _ = wasm.submit("みずをのみます");
        assert_eq!(wasm.status(), SessionStatus::Completed);
        assert!(wasm.ready_to_submit());
        assert_eq!(wasm.locked_register(), Some("polite"));
        assert_eq!(wasm.metrics(), native.metrics());
        assert_eq!(wasm.effective_score(), native.metrics().effective_score);
        assert_eq!(wasm.credit_bps(), native.metrics().credit_bps);
        assert_eq!(wasm.credit_tier(), CreditTier::AssistedPartial);

        // Also check give_up & give_up_with_reveal on a fresh session.
        let lat_gu = wasm.lattice().clone();
        let mut g_native = GradeSession::new(lat_gu.clone()).unwrap();
        let mut g_wasm = WasmGradeSession::new(lat_gu).unwrap();
        assert_eq!(g_wasm.give_up(), g_native.give_up());
        assert_eq!(g_wasm.status(), SessionStatus::GivenUp);

        let lat_rev = wasm.lattice().clone();
        let mut r_native = GradeSession::new(lat_rev.clone()).unwrap();
        let mut r_wasm = WasmGradeSession::new(lat_rev).unwrap();
        assert_eq!(
            r_wasm.give_up_with_reveal(true),
            r_native.give_up_with_reveal(true)
        );
        assert_eq!(
            r_wasm.damped_srs_evidence().get(&LpId::new("lp:lex:nomu")),
            Some(&EvidenceKind::ExposedOnly)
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
