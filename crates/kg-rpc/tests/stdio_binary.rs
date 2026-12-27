use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

#[test]
fn stdio_child_process_binary_persists_across_restarts() {
    let bin = env!("CARGO_BIN_EXE_kg-rpc-stdio");
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("child_learner.redb");

    // Run 1: spawn child process, execute session.next + attempt.submit, close stdin.
    let mut child1 = Command::new(bin)
        .args(["--db", db_path.to_str().unwrap(), "--profile", "spawn-user"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let stdin = child1.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 0,
                    "session_id": "s-child"
                }
            })
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 1,
                    "session_id": "s-child",
                    "input": "tok_a tok_b"
                }
            })
        )
        .unwrap();
    }
    let out1 = child1.wait_with_output().unwrap();
    assert!(
        out1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let resp1: Vec<Value> = String::from_utf8(out1.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(resp1.len(), 2);
    assert_eq!(resp1[1]["result"]["completed"], true);

    // Run 2: respawn against same redb file and confirm state persisted across process restarts.
    let mut child2 = Command::new(bin)
        .args(["--db", db_path.to_str().unwrap(), "--profile", "spawn-user"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child2.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "profile.summary",
                "params": {}
            })
        )
        .unwrap();
    }
    let out2 = child2.wait_with_output().unwrap();
    assert!(out2.status.success());
    let resp2: Value =
        serde_json::from_str(String::from_utf8(out2.stdout).unwrap().trim()).unwrap();
    assert_eq!(resp2["result"]["profile_id"], "spawn-user");
    assert_eq!(resp2["result"]["total_prompts_completed"], 1);
}
