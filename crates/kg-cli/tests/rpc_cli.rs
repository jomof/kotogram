#![forbid(unsafe_code)]

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

use kg_rpc::{
    ERR_IDEMPOTENCY_PAYLOAD_MISMATCH, ERR_INVALID_PARAMS, ERR_UNAUTHORIZED,
    METHOD_ADMIN_CLOCK_ADVANCE, SUPPORTED_METHODS,
};
use kg_store::{EventStore, RedbEventStore};
use serde_json::{json, Value};
use tempfile::TempDir;
use uuid::Uuid;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

const FORBIDDEN_PRE_CLOSE_KEYS: &[&str] = &[
    "prompt_id",
    "slot_count",
    "display_mask",
    "target_lp_ids",
    "lp_id",
    "lp_ids",
    "matched_slot",
    "slot_id",
    "slot_ids",
    "hint_target_slot",
    "hint_target_lp",
    "recorded_evidence",
    "recorded_evidence_count",
    "closure_evidence",
    "answer_key",
    "expected_token",
    "expected_tokens",
    "lattice_id",
    "answer_glosses",
    "tried_attempts",
    "attempt_diffs",
];

const CORE_PRE_CLOSE_SECRETS: &[&str] = &[
    "sym.prompt.n5.copula_01",
    "sym.prompt.n5.conj_pair_01",
    "sym.prompt.n4.role_contrast_01",
    "sym.prompt.n1.discont_clause_01",
    "sym.lp.n5.copula_01",
    "sym.lp.n5.topic_01",
    "sym.lp.n5.time_01",
    "sym.lp.n5.polite_past_01",
    "sym.lp.n5.plain_past_01",
    "sym.lp.n5.godan_mu_01",
    "sym.lp.n5.noun_01",
    "sym.lp.n5.obj_marker_01",
    "HINT:SLOT=",
    "kg_core_v1",
    "[___]",
];

fn assert_no_forbidden_keys(value: &Value, label: &str) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                assert!(
                    !FORBIDDEN_PRE_CLOSE_KEYS.contains(&k.as_str()),
                    "forbidden pre-close key '{k}' in {label}: {value}"
                );
                assert_no_forbidden_keys(v, label);
            }
        }
        Value::Array(items) => {
            for item in items {
                assert_no_forbidden_keys(item, label);
            }
        }
        _ => {}
    }
}

fn assert_pre_close_clean(result: &Value, extra_secrets: &[&str], label: &str) {
    assert_no_forbidden_keys(result, label);
    let raw = serde_json::to_string(result).unwrap();
    for needle in CORE_PRE_CLOSE_SECRETS.iter().chain(extra_secrets.iter()) {
        assert!(
            !raw.contains(needle),
            "forbidden pre-close substring '{needle}' leaked in {label}: {raw}"
        );
    }
}

fn send_ndjson(args: &[&str], env_vars: &[(&str, &str)], lines: &[Value]) -> Vec<Value> {
    let mut cmd = Command::new(kg_bin());
    cmd.arg("rpc")
        .args(args)
        .env_remove("KOTOGRAM_PROFILE_ID")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env_vars {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("spawn kg rpc");
    {
        let stdin = child.stdin.as_mut().unwrap();
        for line in lines {
            writeln!(stdin, "{line}").unwrap();
        }
    }
    let out = child.wait_with_output().expect("wait for kg rpc");
    assert!(
        out.status.success(),
        "kg rpc {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "kg rpc {:?} emitted unexpected stderr: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse NDJSON response line"))
        .collect()
}

#[test]
fn kg_rpc_defaults_to_core_engine_with_restart_and_zero_leaks() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("core_learner.redb");
    let db_arg = db_path.to_str().unwrap();

    // Process 1 (default engine, no `--engine` flag): session.next -> partial attempt.apply.
    let resp1 = send_ndjson(
        &["--state-db", db_arg, "--profile", "cli-core-user"],
        &[],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 0,
                    "session_id": "s-core-1"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.apply",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 1,
                    "session_id": "s-core-1",
                    "input": "sym_copula_polite"
                }
            }),
        ],
    );
    assert_eq!(resp1.len(), 2);
    assert_eq!(resp1[0]["result"]["session_rev"], 1);
    assert_eq!(resp1[0]["result"]["symbolic_fixture"], true);
    assert_eq!(resp1[0]["result"]["rubric_points"], 0);
    assert_eq!(resp1[0]["result"]["prompt"]["turn_id"], "turn_1");
    assert_eq!(resp1[0]["result"]["prompt"]["cue_code"], "[SYM:N5:001]");
    assert_pre_close_clean(
        &resp1[0]["result"],
        &[
            "sym_topic_a",
            "SYM_TOPIC_A",
            "sym_copula_polite",
            "SYM_COPULA_POLITE",
        ],
        "rpc core next1",
    );

    assert_eq!(resp1[1]["result"]["accepted"], true);
    assert_eq!(resp1[1]["result"]["more_needed"], true);
    assert_eq!(
        resp1[1]["result"]["placed_fragments"],
        json!(["SYM_COPULA_POLITE"])
    );
    assert_pre_close_clean(
        &resp1[1]["result"],
        &["sym_topic_a", "SYM_TOPIC_A"],
        "rpc core apply1",
    );

    // Process 2 (restart, no `--engine` flag): resume -> submit + replay + mismatch ->
    // next prompt -> register mismatch -> give_up.
    let submit_req_id = Uuid::new_v4();
    let resp2 = send_ndjson(
        &["--state-db", db_arg, "--profile", "cli-core-user"],
        &[],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session.resume",
                "params": { "session_id": "s-core-1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "attempt.submit",
                "params": {
                    "request_id": submit_req_id,
                    "session_rev": 2,
                    "session_id": "s-core-1",
                    "input": "sym_topic_a"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "attempt.submit",
                "params": {
                    "request_id": submit_req_id,
                    "session_rev": 2,
                    "session_id": "s-core-1",
                    "input": "sym_topic_a"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "attempt.submit",
                "params": {
                    "request_id": submit_req_id,
                    "session_rev": 2,
                    "session_id": "s-core-1",
                    "input": "sym_tamper"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "session.next",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 3,
                    "session_id": "s-core-1"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "attempt.apply",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 4,
                    "session_id": "s-core-1",
                    "input": "sym_pred_plain_past"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "session.give_up",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 5,
                    "session_id": "s-core-1"
                }
            }),
        ],
    );
    assert_eq!(resp2.len(), 7);
    assert_eq!(resp2[0]["result"]["session_rev"], 2);
    assert_eq!(resp2[0]["result"]["active_prompt"]["turn_id"], "turn_1");
    assert_eq!(
        resp2[0]["result"]["active_prompt"]["placed_fragments"],
        json!(["SYM_COPULA_POLITE"])
    );
    assert_eq!(
        resp2[0]["result"]["active_prompt"]["collapsed_partial"],
        "___SYM_COPULA_POLITE"
    );
    assert_eq!(
        resp2[0]["result"]["active_prompt"]["locked_register"],
        "polite"
    );
    assert_pre_close_clean(
        &resp2[0]["result"],
        &["sym_topic_a", "SYM_TOPIC_A"],
        "rpc core resume1",
    );

    assert_eq!(resp2[1]["result"]["completed"], true);
    assert_eq!(resp2[1]["result"]["idempotent_replay"], false);
    assert_eq!(resp2[1]["result"]["prompt_id"], "sym.prompt.n5.copula_01");
    assert_eq!(
        resp2[1]["result"]["completed_sentence"],
        "SYM_TOPIC_A SYM_COPULA_POLITE"
    );
    assert_eq!(resp2[1]["result"]["one_shot_complete"], false);
    assert_eq!(resp2[1]["result"]["iterative_partial_credit"], true);
    assert_eq!(resp2[1]["result"]["credit_bps"], 7_000);
    // D44: clean iterative partial preserves `unaided_correct` symmetrically on both Turn-1 and Turn-2+ slots
    // (graded as Hard(2) in FSRS without one-shot Durable credit).
    assert_eq!(
        resp2[1]["result"]["closure_evidence"],
        json!([
            { "lp_id": "sym.lp.n5.copula_01", "kind": "unaided_correct" },
            { "lp_id": "sym.lp.n5.topic_01", "kind": "unaided_correct" },
        ])
    );

    assert_eq!(resp2[2]["result"]["completed"], true);
    assert_eq!(resp2[2]["result"]["idempotent_replay"], true);
    assert_eq!(resp2[3]["error"]["code"], ERR_IDEMPOTENCY_PAYLOAD_MISMATCH);

    assert_eq!(resp2[4]["result"]["prompt"]["cue_code"], "[SYM:N5:002]");
    assert_eq!(resp2[4]["result"]["prompt"]["required_register"], "polite");
    assert_pre_close_clean(
        &resp2[4]["result"],
        &["sym_time_past", "sym_obj_bound", "sym_pred_polite_past"],
        "rpc core next2",
    );

    assert_eq!(resp2[5]["result"]["accepted"], false);
    assert_eq!(
        resp2[5]["result"]["feedback_code"],
        "REJECT_REGISTER_MISMATCH"
    );
    assert_pre_close_clean(
        &resp2[5]["result"],
        &["sym_time_past", "sym_obj_bound", "sym_pred_polite_past"],
        "rpc core register mismatch",
    );

    assert_eq!(resp2[6]["result"]["given_up"], true);
    assert_eq!(
        resp2[6]["result"]["prompt_id"],
        "sym.prompt.n5.conj_pair_01"
    );
    assert_eq!(
        resp2[6]["result"]["recorded_evidence"],
        json!([
            { "lp_id": "sym.lp.n5.godan_mu_01", "kind": "unobserved" },
            { "lp_id": "sym.lp.n5.noun_01", "kind": "unobserved" },
            { "lp_id": "sym.lp.n5.obj_marker_01", "kind": "unobserved" },
            { "lp_id": "sym.lp.n5.time_01", "kind": "unobserved" },
        ])
    );

    // Process 3 (restart via `--db` alias + `KOTOGRAM_PROFILE_ID`, no `--engine` flag):
    // verify session.resume and FSRS-7 scheduler summary survive restart.
    let resp3 = send_ndjson(
        &["--db", db_arg],
        &[("KOTOGRAM_PROFILE_ID", "cli-core-user")],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "session.resume",
                "params": { "session_id": "s-core-1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "profile.summary",
                "params": {}
            }),
        ],
    );
    assert_eq!(resp3.len(), 2);
    assert_eq!(resp3[0]["result"]["session_rev"], 6);
    assert!(resp3[0]["result"]["active_prompt"].is_null());
    assert_eq!(resp3[0]["result"]["prompts_completed"], 1);
    assert_eq!(resp3[0]["result"]["given_up_count"], 1);

    assert_eq!(resp3[1]["result"]["profile_id"], "cli-core-user");
    assert_eq!(resp3[1]["result"]["total_prompts_completed"], 1);
    assert_eq!(resp3[1]["result"]["scheduler"]["arm"], "fsrs7");
    // D44: clean iterative partial enters both `copula_01` and `topic_01` into FSRS-7 (`Hard(2)`)
    // alongside `polite_past_01` (`unaided_error` -> `Again(1)`), yielding 3 tracked LPs.
    assert_eq!(resp3[1]["result"]["scheduler"]["tracked_lp_count"], 3);
    assert_eq!(
        resp3[1]["result"]["lp_evidence"]["sym.lp.n5.topic_01"]["unaided_correct"],
        1
    );
    assert_eq!(
        resp3[1]["result"]["lp_evidence"]["sym.lp.n5.polite_past_01"]["unaided_error"],
        1
    );
    assert_eq!(
        resp3[1]["result"]["lp_evidence"]["sym.lp.n5.godan_mu_01"]["unobserved"],
        1
    );
    assert_eq!(
        resp3[1]["result"]["lp_evidence"]["sym.lp.n5.godan_mu_01"]["unaided_error"],
        0
    );

    // Explicit `--engine core` matches default behavior.
    let resp4 = send_ndjson(
        &[
            "--state-db",
            db_arg,
            "--profile",
            "cli-core-user",
            "--engine",
            "core",
        ],
        &[],
        &[json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "profile.summary",
            "params": {}
        })],
    );
    assert_eq!(resp4[0]["result"]["scheduler"]["arm"], "fsrs7");
}

#[test]
fn kg_rpc_stdio_roundtrip_idempotent_replay_and_restart_persistence() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("learner.redb");
    let db_arg = db_path.to_str().unwrap();

    let next_req_id = Uuid::new_v4();
    let submit_req_id = Uuid::new_v4();

    // Process 1: session.next -> attempt.submit -> exact idempotent replay -> payload mismatch.
    let resp1 = send_ndjson(
        &[
            "--state-db",
            db_arg,
            "--profile",
            "cli-rpc-user",
            "--engine",
            "symbolic",
        ],
        &[],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": {
                    "request_id": next_req_id,
                    "session_rev": 0,
                    "session_id": "s-cli-1"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": {
                    "request_id": submit_req_id,
                    "session_rev": 1,
                    "session_id": "s-cli-1",
                    "input": "tok_a tok_b"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "attempt.submit",
                "params": {
                    "request_id": submit_req_id,
                    "session_rev": 1,
                    "session_id": "s-cli-1",
                    "input": "tok_a tok_b"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "attempt.submit",
                "params": {
                    "request_id": submit_req_id,
                    "session_rev": 1,
                    "session_id": "s-cli-1",
                    "input": "tok_tamper"
                }
            }),
        ],
    );
    assert_eq!(resp1.len(), 4);
    assert_eq!(resp1[0]["result"]["session_rev"], 1);
    assert_eq!(resp1[0]["result"]["symbolic_fixture"], true);
    assert_eq!(resp1[0]["result"]["rubric_points"], 0);
    let next_json = serde_json::to_string(&resp1[0]["result"]).unwrap();
    assert!(!next_json.contains("tok_a"));
    assert!(!next_json.contains("tok_b"));

    assert_eq!(resp1[1]["result"]["completed"], true);
    assert_eq!(resp1[1]["result"]["session_rev"], 2);
    assert_eq!(resp1[1]["result"]["idempotent_replay"], false);

    assert_eq!(resp1[2]["result"]["completed"], true);
    assert_eq!(resp1[2]["result"]["session_rev"], 2);
    assert_eq!(resp1[2]["result"]["idempotent_replay"], true);

    assert_eq!(resp1[3]["error"]["code"], ERR_IDEMPOTENCY_PAYLOAD_MISMATCH);

    // Process 2: restart against same redb; replay survives restart without duplicate credit.
    let resp2 = send_ndjson(
        &[
            "--state-db",
            db_arg,
            "--profile",
            "cli-rpc-user",
            "--engine",
            "symbolic",
        ],
        &[],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "attempt.submit",
                "params": {
                    "request_id": submit_req_id,
                    "session_rev": 1,
                    "session_id": "s-cli-1",
                    "input": "tok_a tok_b"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "profile.summary",
                "params": {}
            }),
        ],
    );
    assert_eq!(resp2.len(), 2);
    assert_eq!(resp2[0]["result"]["idempotent_replay"], true);
    assert_eq!(resp2[0]["result"]["session_rev"], 2);
    assert_eq!(resp2[1]["result"]["profile_id"], "cli-rpc-user");
    assert_eq!(resp2[1]["result"]["total_prompts_completed"], 1);

    // Process 3: verify `--db` alias and `KOTOGRAM_PROFILE_ID` fallback (sidecar compatibility).
    let resp3 = send_ndjson(
        &["--db", db_arg, "--engine", "symbolic"],
        &[("KOTOGRAM_PROFILE_ID", "cli-rpc-user")],
        &[json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "profile.summary",
            "params": {}
        })],
    );
    assert_eq!(resp3.len(), 1);
    assert_eq!(resp3[0]["result"]["profile_id"], "cli-rpc-user");
    assert_eq!(resp3[0]["result"]["total_prompts_completed"], 1);
}

#[test]
fn kg_rpc_refuses_state_db_inside_git_repo_corrupt_file_and_blank_profile() {
    let repo_root = TempDir::new().unwrap();
    let repo_dir = repo_root.path().join("secret-rpc-git-repo");
    fs::create_dir_all(&repo_dir).unwrap();
    let init = Command::new("git")
        .args(["-C", repo_dir.to_str().unwrap(), "init", "-q"])
        .output()
        .expect("git init");
    assert!(init.status.success());

    let inside_db = repo_dir.join("private-secret.redb");
    let out_git = Command::new(kg_bin())
        .args(["rpc", "--state-db", inside_db.to_str().unwrap()])
        .env("RUST_BACKTRACE", "1")
        .stdin(Stdio::null())
        .output()
        .expect("run kg rpc inside git");
    assert!(
        !out_git.status.success(),
        "kg rpc must refuse opening a redb file inside a git repo"
    );
    assert!(!inside_db.exists());
    let git_stderr = String::from_utf8_lossy(&out_git.stderr);
    assert_eq!(git_stderr, "failed to open state store\n");
    assert!(!git_stderr.contains("secret-rpc-git-repo"));

    let tmp = TempDir::new().unwrap();
    let corrupt_db = tmp.path().join("secret-corrupt.redb");
    fs::write(&corrupt_db, b"not a valid redb database file").unwrap();
    let out_corrupt = Command::new(kg_bin())
        .args(["rpc", "--state-db", corrupt_db.to_str().unwrap()])
        .env("RUST_BACKTRACE", "1")
        .stdin(Stdio::null())
        .output()
        .expect("run kg rpc on corrupt redb");
    assert!(
        !out_corrupt.status.success(),
        "kg rpc must reject corrupt redb files"
    );
    let corrupt_stderr = String::from_utf8_lossy(&out_corrupt.stderr);
    assert_eq!(corrupt_stderr, "failed to open state store\n");
    assert!(!corrupt_stderr.contains("secret-corrupt"));

    let ok_db = tmp.path().join("blank-profile.redb");
    let out_blank = Command::new(kg_bin())
        .args([
            "rpc",
            "--state-db",
            ok_db.to_str().unwrap(),
            "--profile",
            "   ",
        ])
        .stdin(Stdio::null())
        .output()
        .expect("run kg rpc with blank profile");
    assert!(!out_blank.status.success());
    assert!(!ok_db.exists());
    assert_eq!(
        String::from_utf8_lossy(&out_blank.stderr),
        "profile id must not be empty\n"
    );

    let bad_engine_db = tmp.path().join("bad-engine.redb");
    let out_bad_engine = Command::new(kg_bin())
        .args([
            "rpc",
            "--state-db",
            bad_engine_db.to_str().unwrap(),
            "--engine",
            "bogus",
        ])
        .stdin(Stdio::null())
        .output()
        .expect("run kg rpc with invalid engine");
    assert!(!out_bad_engine.status.success());
    assert!(!bad_engine_db.exists());
}

#[test]
fn kg_rpc_virtual_clock_stamps_events_advances_days_and_rejects_default_or_serve() {
    assert!(!SUPPORTED_METHODS.contains(&METHOD_ADMIN_CLOCK_ADVANCE));

    let tmp = TempDir::new().unwrap();

    // Without --virtual-clock-ms, admin.clock_advance fails closed with ERR_UNAUTHORIZED.
    let default_db = tmp.path().join("default-clock.redb");
    let default_resp = send_ndjson(
        &["--state-db", default_db.to_str().unwrap(), "--profile", "p-def"],
        &[],
        &[json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": METHOD_ADMIN_CLOCK_ADVANCE,
            "params": { "target_unix_ms": 1_700_000_000_000_i64 }
        })],
    );
    assert_eq!(default_resp[0]["error"]["code"], ERR_UNAUTHORIZED);

    // `kg serve` must not accept `--virtual-clock-ms`.
    let serve_help = Command::new(kg_bin())
        .args(["serve", "--help"])
        .output()
        .expect("kg serve --help");
    assert!(serve_help.status.success());
    assert!(
        !String::from_utf8_lossy(&serve_help.stdout).contains("virtual-clock-ms"),
        "kg serve must not expose --virtual-clock-ms"
    );

    // Negative --virtual-clock-ms fails cleanly.
    let neg_db = tmp.path().join("neg-clock.redb");
    let out_neg = Command::new(kg_bin())
        .args([
            "rpc",
            "--state-db",
            neg_db.to_str().unwrap(),
            "--virtual-clock-ms",
            "-5",
        ])
        .stdin(Stdio::null())
        .output()
        .expect("run kg rpc negative virtual clock");
    assert!(!out_neg.status.success());
    assert!(!neg_db.exists());
    assert_eq!(
        String::from_utf8_lossy(&out_neg.stderr),
        "virtual clock must be non-negative\n"
    );

    // With --virtual-clock-ms, StoredEvent::server_timestamp_ms uses virtual time and advances across UTC days.
    let day0_ms: i64 = 1_700_000_000_000; // 2023-11-14T22:13:20Z
    let day1_ms: i64 = day0_ms + 86_400_000; // +24h (next UTC day)
    let vdb = tmp.path().join("virtual-clock.redb");
    let resp = send_ndjson(
        &[
            "--state-db",
            vdb.to_str().unwrap(),
            "--profile",
            "p-virt",
            "--engine",
            "symbolic",
            "--virtual-clock-ms",
            &day0_ms.to_string(),
        ],
        &[],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 0,
                    "session_id": "s-vc"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": METHOD_ADMIN_CLOCK_ADVANCE,
                "params": { "target_unix_ms": day1_ms }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": METHOD_ADMIN_CLOCK_ADVANCE,
                "params": { "target_unix_ms": day0_ms }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "attempt.submit",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 1,
                    "session_id": "s-vc",
                    "input": "tok_a tok_b"
                }
            }),
        ],
    );
    assert!(resp[0]["result"].is_object());
    assert_eq!(resp[1]["result"]["now_ms"], day1_ms);
    assert_eq!(resp[2]["error"]["code"], ERR_INVALID_PARAMS);
    assert_eq!(resp[3]["result"]["completed"], true);

    let store = RedbEventStore::open(&vdb).unwrap();
    let events = store.read_events("p-virt", 0).unwrap();
    assert_eq!(events.len(), 3);
    assert_eq!(events[0].server_timestamp_ms, day0_ms);
    assert_eq!(events[1].server_timestamp_ms, day0_ms);
    assert_eq!(events[2].server_timestamp_ms, day1_ms);
    assert_ne!(
        events[0].server_timestamp_ms.div_euclid(86_400_000),
        events[2].server_timestamp_ms.div_euclid(86_400_000)
    );
}
