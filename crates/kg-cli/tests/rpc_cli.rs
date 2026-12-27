#![forbid(unsafe_code)]

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

use kg_rpc::ERR_IDEMPOTENCY_PAYLOAD_MISMATCH;
use serde_json::{json, Value};
use tempfile::TempDir;
use uuid::Uuid;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn send_ndjson(args: &[&str], env_vars: &[(&str, &str)], lines: &[Value]) -> Vec<Value> {
    let mut cmd = Command::new(kg_bin());
    cmd.arg("rpc")
        .args(args)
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
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse NDJSON response line"))
        .collect()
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
        &["--state-db", db_arg, "--profile", "cli-rpc-user"],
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
        &["--state-db", db_arg, "--profile", "cli-rpc-user"],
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
        &["--db", db_arg],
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
    let repo_tmp = TempDir::new().unwrap();
    let init = Command::new("git")
        .args(["-C", repo_tmp.path().to_str().unwrap(), "init", "-q"])
        .output()
        .expect("git init");
    assert!(init.status.success());

    let inside_db = repo_tmp.path().join("private.redb");
    let out_git = Command::new(kg_bin())
        .args(["rpc", "--state-db", inside_db.to_str().unwrap()])
        .stdin(Stdio::null())
        .output()
        .expect("run kg rpc inside git");
    assert!(
        !out_git.status.success(),
        "kg rpc must refuse opening a redb file inside a git repo"
    );
    assert!(!inside_db.exists());

    let tmp = TempDir::new().unwrap();
    let corrupt_db = tmp.path().join("corrupt.redb");
    fs::write(&corrupt_db, b"not a valid redb database file").unwrap();
    let out_corrupt = Command::new(kg_bin())
        .args(["rpc", "--state-db", corrupt_db.to_str().unwrap()])
        .stdin(Stdio::null())
        .output()
        .expect("run kg rpc on corrupt redb");
    assert!(
        !out_corrupt.status.success(),
        "kg rpc must reject corrupt redb files"
    );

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
}
