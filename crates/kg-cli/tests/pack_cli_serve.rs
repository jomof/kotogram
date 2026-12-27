#![forbid(unsafe_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use kg_cli::preview::load_and_validate_pack;
use kg_rpc::PREVIEW_PACK_SCHEMA;
use serde_json::{json, Value};
use tempfile::TempDir;
use uuid::Uuid;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn synthetic_pack_json() -> Value {
    json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
            "preview": "LBL_PREVIEW",
            "teach": "LBL_TEACH",
            "example": "LBL_EXAMPLE",
            "practice": "LBL_PRACTICE",
            "so_far": "LBL_SO_FAR",
            "more_needed": "[LBL_MORE]",
            "placed": "LBL_PLACED",
            "not_placed": "LBL_NOT_PLACED",
            "duplicate": "LBL_DUPLICATE",
            "bind": "LBL_BIND",
            "register_mismatch": "LBL_REG_MISMATCH",
            "order": "LBL_ORDER",
            "complete": "LBL_COMPLETE",
            "hint": "LBL_HINT",
            "answer": "LBL_ANSWER",
            "challenge": "LBL_CHALLENGE",
            "actions": "LBL_ACTIONS",
            "continue": "LBL_CONTINUE",
            "stop": "LBL_STOP",
            "again": "LBL_AGAIN",
            "saved": "LBL_SAVED",
            "review": "LBL_REVIEW"
        },
        "items": [
            {
                "id": "st:cli.a/intro",
                "target_lp": "lp:cli.a",
                "explanation": "EXP_CLI_A",
                "example": "EX_CLI_A",
                "prompt": "PROMPT_CLI_A",
                "support": ["SUP_CLI_A"],
                "hint": "HINT_CLI_A",
                "answer": "ANS_CLI_A",
                "lattice": {
                    "lattice_id": "lat:cli_a",
                    "is_symbolic_fixture": false,
                    "register_policy": {
                        "kind": "required",
                        "required": "polite",
                        "required_target_lps": ["lp:cli.a"]
                    },
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "s1",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r1",
                                    "accepted_surfaces": ["ぱぴ"],
                                    "canonical_display": "ぱぴ",
                                    "probed_lps": ["lp:cli.a_lead"]
                                }
                            ]
                        },
                        {
                            "id": "s2",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r2",
                                    "accepted_surfaces": ["ぽぱ"],
                                    "canonical_display": "ぽぱ",
                                    "register": "polite",
                                    "probed_lps": ["lp:cli.a"]
                                }
                            ]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:cli.b/intro",
                "target_lp": "lp:cli.b",
                "explanation": "EXP_CLI_B",
                "example": "EX_CLI_B",
                "prompt": "PROMPT_CLI_B",
                "support": [],
                "hint": "HINT_CLI_B",
                "answer": "ANS_CLI_B",
                "lattice": {
                    "lattice_id": "lat:cli_b",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "",
                    "slots": [
                        {
                            "id": "sb1",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "rb1",
                                    "accepted_surfaces": ["ぬね"],
                                    "canonical_display": "ぬね",
                                    "probed_lps": ["lp:cli.b"]
                                }
                            ]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            }
        ]
    })
}

fn write_pack(path: &Path) {
    fs::write(
        path,
        serde_json::to_vec_pretty(&synthetic_pack_json()).unwrap(),
    )
    .unwrap();
}

fn send_ndjson(args: &[&str], lines: &[Value]) -> Vec<Value> {
    let mut child = Command::new(kg_bin())
        .arg("rpc")
        .args(args)
        .env_remove("KOTOGRAM_PROFILE_ID")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kg rpc");
    {
        let stdin = child.stdin.as_mut().unwrap();
        for line in lines {
            writeln!(stdin, "{line}").unwrap();
        }
    }
    let out = child.wait_with_output().expect("wait kg rpc");
    assert!(
        out.status.success(),
        "kg rpc failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

struct ChildGuard(Child);

impl ChildGuard {
    fn stop_and_read_stderr(mut self) -> String {
        let stderr = self.0.stderr.take();
        let _ = self.0.kill();
        let _ = self.0.wait();
        let mut buf = String::new();
        if let Some(mut pipe) = stderr {
            let _ = pipe.read_to_string(&mut buf);
        }
        buf
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn spawn_serve(args: &[&str], token: &str) -> (ChildGuard, SocketAddr) {
    let mut child = Command::new(kg_bin())
        .arg("serve")
        .args(args)
        .env("KG_SERVE_TOKEN", token)
        .env_remove("KOTOGRAM_PROFILE_ID")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kg serve");
    let stdout = child.stdout.take().unwrap();
    let mut line = String::new();
    BufReader::new(stdout).read_line(&mut line).unwrap();
    let url = line.trim();
    let addr = url
        .strip_prefix("http://")
        .unwrap_or_else(|| panic!("expected http:// URL, got '{url}'"))
        .parse::<SocketAddr>()
        .unwrap();
    (ChildGuard(child), addr)
}

fn http_rpc(addr: SocketAddr, token: &str, id: u64, method: &str, params: Value) -> Value {
    let body = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    })
    .to_string();
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let req = format!(
        "POST /rpc HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Sidecar-Token: {token}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut buf = Vec::new();
    let _ = stream.read_to_end(&mut buf);
    let split = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    serde_json::from_slice(&buf[split + 4..]).unwrap()
}

#[test]
fn kg_rpc_pack_roundtrip_teach_practice_romaji_restart_and_sha_parity() {
    let tmp = TempDir::new().unwrap();
    let pack_path = tmp.path().join("cli-pack.json");
    let db_path = tmp.path().join("rpc-pack.redb");
    write_pack(&pack_path);
    let expected_sha = load_and_validate_pack(&pack_path).unwrap().sha256;
    let pack_arg = pack_path.to_str().unwrap();
    let db_arg = db_path.to_str().unwrap();

    // Process 1: Teach -> BeginPractice -> unfinished romaji -> valid romaji ("papi" -> "ぱぴ").
    let r1 = send_ndjson(
        &[
            "--state-db",
            db_arg,
            "--profile",
            "pack-user",
            "--pack",
            pack_arg,
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "attempt.submit",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "attempt.apply",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 2,
                    "session_id": "s1",
                    "input": "k"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "attempt.apply",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 3,
                    "session_id": "s1",
                    "input": "papi"
                }
            }),
        ],
    );
    assert_eq!(
        r1[0]["result"]["content_edition"],
        format!("dev-preview:{expected_sha}")
    );
    assert_eq!(r1[0]["result"]["deal_mode"], "teach");
    assert_eq!(
        r1[0]["result"]["prompt"]["teaching"]["explanation"],
        "EXP_CLI_A"
    );
    assert_eq!(r1[0]["result"]["rubric_points"], 0);
    assert_eq!(r1[0]["result"]["prompt"]["rubric_points_eligible"], false);

    assert_eq!(r1[1]["result"]["feedback_code"], "BEGIN_PRACTICE");
    assert_eq!(r1[1]["result"]["deal_mode"], "practice");
    assert_eq!(r1[1]["result"]["prompt"]["prompt"], "PROMPT_CLI_A");
    let prac_raw = serde_json::to_string(&r1[1]["result"]).unwrap();
    for secret in [
        "EXP_CLI_A",
        "EX_CLI_A",
        "HINT_CLI_A",
        "ANS_CLI_A",
        "ぱぴ",
        "ぽぱ",
    ] {
        assert!(!prac_raw.contains(secret), "leaked {secret}");
    }

    assert_eq!(r1[2]["result"]["accepted"], false);
    assert_eq!(r1[2]["result"]["feedback_code"], "unfinished");
    assert_eq!(r1[3]["result"]["accepted"], true);
    assert_eq!(r1[3]["result"]["placed_fragments"], json!(["ぱぴ"]));

    // Process 2: restart -> resume -> complete with romaji ("popa" -> "ぽぱ") -> next (lp:cli.b) -> give_up.
    let r2 = send_ndjson(
        &[
            "--state-db",
            db_arg,
            "--profile",
            "pack-user",
            "--pack",
            pack_arg,
        ],
        &[
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "session.resume",
                "params": { "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "attempt.submit",
                "params": {
                    "request_id": Uuid::new_v4(),
                    "session_rev": 4,
                    "session_id": "s1",
                    "input": "popa"
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "session.next",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 5, "session_id": "s1" }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "session.give_up",
                "params": { "request_id": Uuid::new_v4(), "session_rev": 6, "session_id": "s1" }
            }),
        ],
    );
    assert_eq!(
        r2[0]["result"]["active_prompt"]["placed_fragments"],
        json!(["ぱぴ"])
    );
    assert_eq!(r2[1]["result"]["completed"], true);
    assert_eq!(r2[1]["result"]["completed_sentence"], "ぱぴ ぽぱ。");
    assert_eq!(
        r2[1]["result"]["closure_evidence"],
        json!([
            { "lp_id": "lp:cli.a", "kind": "assisted_or_hint" },
            { "lp_id": "lp:cli.a_lead", "kind": "assisted_or_hint" },
        ])
    );
    assert_eq!(r2[2]["result"]["deal_mode"], "teach");
    assert_eq!(
        r2[2]["result"]["prompt"]["teaching"]["explanation"],
        "EXP_CLI_B"
    );
    assert_eq!(r2[3]["result"]["given_up"], true);
    assert_eq!(r2[3]["result"]["accepted_answer"], "ANS_CLI_B");
    assert_eq!(
        r2[3]["result"]["recorded_evidence"],
        json!([{ "lp_id": "lp:cli.b", "kind": "unobserved" }])
    );
}

#[test]
fn kg_serve_pack_roundtrip_and_restart_persistence() {
    let tmp = TempDir::new().unwrap();
    let pack_path = tmp.path().join("serve-pack.json");
    let db_path = tmp.path().join("serve-pack.redb");
    write_pack(&pack_path);
    let pack_arg = pack_path.to_str().unwrap();
    let db_arg = db_path.to_str().unwrap();
    let tok = "serve-pack-token";

    let (srv1, addr1) = spawn_serve(
        &[
            "--state-db",
            db_arg,
            "--port",
            "0",
            "--profile",
            "web-pack-user",
            "--pack",
            pack_arg,
        ],
        tok,
    );
    let n1 = http_rpc(
        addr1,
        tok,
        1,
        "session.next",
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "sw1" }),
    );
    assert_eq!(n1["result"]["deal_mode"], "teach");
    assert_eq!(
        n1["result"]["prompt"]["teaching"]["explanation"],
        "EXP_CLI_A"
    );

    let begin = http_rpc(
        addr1,
        tok,
        2,
        "attempt.submit",
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "sw1" }),
    );
    assert_eq!(begin["result"]["deal_mode"], "practice");
    assert!(begin["result"]["prompt"].get("teaching").is_none());

    let apply = http_rpc(
        addr1,
        tok,
        3,
        "attempt.apply",
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "sw1",
            "input": "ぱぴ"
        }),
    );
    assert_eq!(apply["result"]["accepted"], true);
    assert!(srv1.stop_and_read_stderr().is_empty());

    // Restart and finish.
    let (srv2, addr2) = spawn_serve(
        &[
            "--state-db",
            db_arg,
            "--port",
            "0",
            "--profile",
            "web-pack-user",
            "--pack",
            pack_arg,
        ],
        tok,
    );
    let res = http_rpc(
        addr2,
        tok,
        4,
        "session.resume",
        json!({ "session_id": "sw1" }),
    );
    assert_eq!(
        res["result"]["active_prompt"]["placed_fragments"],
        json!(["ぱぴ"])
    );
    let done = http_rpc(
        addr2,
        tok,
        5,
        "attempt.submit",
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "sw1",
            "input": "popa"
        }),
    );
    assert_eq!(done["result"]["completed"], true);
    assert_eq!(done["result"]["completed_sentence"], "ぱぴ ぽぱ。");
    assert!(srv2.stop_and_read_stderr().is_empty());
}

#[test]
fn kg_rpc_and_serve_reject_invalid_pack_without_leaking_paths_or_creating_db() {
    let tmp = TempDir::new().unwrap();
    let secret_dir = tmp.path().join("secret-pack-dir-99");
    fs::create_dir_all(&secret_dir).unwrap();
    let missing_pack = secret_dir.join("missing-secret.json");
    let bad_pack = secret_dir.join("corrupt-secret.json");
    fs::write(&bad_pack, b"{\"secret_key\": ").unwrap();
    let good_pack = secret_dir.join("good.json");
    write_pack(&good_pack);

    for (pack, expected_msg) in [
        (&missing_pack, "failed to read pack file"),
        (&bad_pack, "pack file is not valid JSON"),
    ] {
        let rpc_db = tmp.path().join("rpc-should-not-exist.redb");
        let out_rpc = Command::new(kg_bin())
            .args([
                "rpc",
                "--state-db",
                rpc_db.to_str().unwrap(),
                "--pack",
                pack.to_str().unwrap(),
            ])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(!out_rpc.status.success());
        assert!(!rpc_db.exists());
        let stderr = String::from_utf8_lossy(&out_rpc.stderr);
        assert_eq!(stderr, format!("{expected_msg}\n"));
        assert!(!stderr.contains("secret-pack-dir-99"));

        let serve_db = tmp.path().join("serve-should-not-exist.redb");
        let out_serve = Command::new(kg_bin())
            .args([
                "serve",
                "--state-db",
                serve_db.to_str().unwrap(),
                "--token",
                "tok",
                "--pack",
                pack.to_str().unwrap(),
            ])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(!out_serve.status.success());
        assert!(!serve_db.exists());
        let serve_stderr = String::from_utf8_lossy(&out_serve.stderr);
        assert!(serve_stderr.contains(expected_msg), "stderr={serve_stderr}");
        assert!(!serve_stderr.contains("secret-pack-dir-99"));
    }

    // `--engine symbolic --pack` fails closed for both commands.
    let sym_db = tmp.path().join("sym-pack.redb");
    let out_rpc_sym = Command::new(kg_bin())
        .args([
            "rpc",
            "--state-db",
            sym_db.to_str().unwrap(),
            "--engine",
            "symbolic",
            "--pack",
            good_pack.to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!out_rpc_sym.status.success());
    assert!(!sym_db.exists());
    assert_eq!(
        String::from_utf8_lossy(&out_rpc_sym.stderr),
        "--pack requires --engine core\n"
    );

    let out_serve_sym = Command::new(kg_bin())
        .args([
            "serve",
            "--state-db",
            sym_db.to_str().unwrap(),
            "--token",
            "tok",
            "--engine",
            "symbolic",
            "--pack",
            good_pack.to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!out_serve_sym.status.success());
    assert!(!sym_db.exists());
    assert!(
        String::from_utf8_lossy(&out_serve_sym.stderr).contains("--pack requires --engine core")
    );
}
