#![forbid(unsafe_code)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Output};

use kg_rpc::{
    load_preview_pack, AuthContext, CoreSessionEngine, FixedClock, RpcDispatcher,
    METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT, METHOD_SESSION_NEXT,
};
use kg_store::{EventStore, LearnerEventPayload, RedbEventStore, StoreError};
use serde_json::{json, Value};
use tempfile::TempDir;
use uuid::Uuid;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn synthetic_pack_json() -> Value {
    json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview",
            "teach": "New",
            "example": "Example",
            "practice": "Practice",
            "so_far": "So far",
            "more_needed": "[more]",
            "placed": "Placed",
            "not_placed": "Not placed",
            "duplicate": "Duplicate",
            "bind": "Bind",
            "register_mismatch": "Register mismatch",
            "order": "Order",
            "complete": "Complete",
            "hint": "Hint",
            "answer": "Answer",
            "challenge": "Challenge",
            "actions": "Actions",
            "continue": "Continue",
            "stop": "Stop",
            "again": "Again",
            "saved": "Saved",
            "review": "Review"
        },
        "items": [
            {
                "id": "item_01",
                "target_lp": "lp:sym.target_01",
                "explanation": "Use polite particle form.",
                "example": "Example 01",
                "prompt": "Make polite sentence one",
                "support": [],
                "hint": "Hint 01",
                "answer": "ぱぴぽぱ。",
                "lattice": {
                    "lattice_id": "sym:lat_01",
                    "is_symbolic_fixture": true,
                    "register_policy": {
                        "kind": "required",
                        "required": "polite",
                        "required_target_lps": ["lp:sym.reg_01"]
                    },
                    "terminal_punctuation": "。",
                    "slots": [
                        {
                            "id": "slot_a",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_a_canon",
                                    "accepted_surfaces": ["ぱぴ", "ぱぴalt"],
                                    "canonical_display": "ぱぴ",
                                    "probed_lps": ["lp:sym.target_01"]
                                },
                                {
                                    "id": "r_a_nm",
                                    "accepted_surfaces": ["ぱぷねあみす"],
                                    "canonical_display": "ぱぷねあみす",
                                    "is_contrast_near_miss": true,
                                    "contrast_code": "NM_PARTICLE"
                                }
                            ]
                        },
                        {
                            "id": "slot_b",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_b_polite",
                                    "accepted_surfaces": ["ぽぱ"],
                                    "canonical_display": "ぽぱ",
                                    "register": "polite",
                                    "probed_lps": ["lp:sym.target_01"]
                                },
                                {
                                    "id": "r_b_casual",
                                    "accepted_surfaces": ["ぽぱだ"],
                                    "canonical_display": "ぽぱだ",
                                    "register": "casual",
                                    "probed_lps": ["lp:sym.target_01"]
                                }
                            ]
                        }
                    ],
                    "ordering": [
                        { "before": "slot_a", "after": "slot_b" }
                    ],
                    "lp_bindings": []
                }
            },
            {
                "id": "item_02",
                "target_lp": "lp:sym.target_02",
                "explanation": "Explanation 02",
                "example": "Example 02",
                "prompt": "Make sentence two",
                "support": [],
                "hint": "Hint 02",
                "answer": "ぬね",
                "lattice": {
                    "lattice_id": "sym:lat_02",
                    "is_symbolic_fixture": true,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "",
                    "slots": [
                        {
                            "id": "slot_c",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "r_c_canon",
                                    "accepted_surfaces": ["ぬね"],
                                    "canonical_display": "ぬね",
                                    "probed_lps": ["lp:sym.target_02"]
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

fn dispatch_rpc(
    dispatcher: &RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock>,
    profile_id: &str,
    id: u64,
    method: &str,
    params: Value,
) -> Value {
    let auth = AuthContext::new(profile_id);
    let req = kg_rpc::JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: Some(json!(id)),
        method: method.to_owned(),
        params: Some(params),
    };
    let resp = dispatcher.handle_request(&auth, req);
    assert!(
        resp.error.is_none(),
        "RPC {method} failed for {profile_id}: {:?}",
        resp.error
    );
    resp.result.expect("RPC result")
}

fn commit_session_script(
    store: &RedbEventStore,
    profile_id: &str,
    session_id: &str,
    request_id: Uuid,
    timestamp_ms: i64,
    events: Vec<LearnerEventPayload>,
) {
    let expected_rev = store.session_rev(profile_id, session_id).unwrap();
    store
        .commit_command(kg_store::CommitInput {
            profile_id: profile_id.to_owned(),
            session_id: session_id.to_owned(),
            request_id,
            method: "test.script".to_owned(),
            request_hash: format!("hash-{request_id}"),
            expected_session_rev: expected_rev,
            server_timestamp_ms: timestamp_ms,
            content_edition: "dev-preview:test".to_owned(),
            events,
            response_json: json!({ "ok": true }),
        })
        .expect("commit scripted events");
}

fn journal_input(input: &str) -> String {
    format!(
        "\x1ekg_core_v1:{}",
        serde_json::to_string(&json!({ "op": "input", "input": input })).unwrap()
    )
}

fn journal_marker(op: &str) -> String {
    format!(
        "\x1ekg_core_v1:{}",
        serde_json::to_string(&json!({ "op": op })).unwrap()
    )
}

fn run_export(args: &[&str]) -> Output {
    Command::new(kg_bin())
        .arg("corpus")
        .arg("export-mistakes")
        .args(args)
        .output()
        .expect("run kg corpus export-mistakes")
}

fn run_export_json(args: &[&str]) -> Value {
    let out = run_export(args);
    assert!(
        out.status.success(),
        "kg corpus export-mistakes {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("parse export-mistakes JSON")
}

#[test]
fn export_mistakes_scans_live_and_archive_filters_noise_and_is_pii_free() {
    let tmp = TempDir::new().unwrap();
    let pack_path = tmp.path().join("pack.json");
    fs::write(
        &pack_path,
        serde_json::to_vec_pretty(&synthetic_pack_json()).unwrap(),
    )
    .unwrap();

    let data_dir = tmp.path().join("sidecar_data");
    let archive_dir = data_dir.join("archive");
    fs::create_dir_all(&archive_dir).unwrap();

    let live_db = data_dir.join("learner.redb");
    let arch_db = archive_dir.join("learner-2026-12-28T20-00-00Z.redb");

    let forged_req_alice = Uuid::parse_str("11111111-2222-4333-8444-555555555555").unwrap();
    let forged_ts = 1_766_959_200_123_i64;

    // Archive DB: alice places slot_a with alt ("ぱぴalt"), then fails with unexplained "ちがうことば"
    // plus near-miss ("ぱぷねあみす"), register mismatch ("ぽぱだ"), 1-char noise ("あ"),
    // punctuation ("。。。"), and non-input journal markers.
    {
        let store = RedbEventStore::open(&arch_db).unwrap();
        commit_session_script(
            &store,
            "alice-secret-id",
            "sess-secret-99",
            forged_req_alice,
            forged_ts,
            vec![
                LearnerEventPayload::SessionStarted {
                    session_id: "sess-secret-99".to_owned(),
                    content_edition: "dev-preview:test".to_owned(),
                },
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-secret-99".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    target_lp_ids: vec!["lp:sym.target_01".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-secret-99".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    completed: false,
                    display_mask: journal_marker("begin_practice"),
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptApplied {
                    session_id: "sess-secret-99".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    slot_id: Some("slot_a".to_owned()),
                    accepted: true,
                    display_mask: journal_input("ぱぴalt"),
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptApplied {
                    session_id: "sess-secret-99".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    slot_id: None,
                    accepted: false,
                    display_mask: journal_input("ぱぷねあみす"), // curated near miss -> exclude
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptApplied {
                    session_id: "sess-secret-99".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    slot_id: None,
                    accepted: false,
                    display_mask: journal_input("ぽぱだ"), // register mismatch -> exclude
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptApplied {
                    session_id: "sess-secret-99".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    slot_id: None,
                    accepted: false,
                    display_mask: journal_input("あ"), // 1-char noise -> exclude
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptApplied {
                    session_id: "sess-secret-99".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    slot_id: None,
                    accepted: false,
                    display_mask: journal_input("。。。"), // pure punctuation -> exclude
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptApplied {
                    session_id: "sess-secret-99".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    slot_id: None,
                    accepted: false,
                    display_mask: journal_marker("unfinished_input"),
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-secret-99".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    completed: false,
                    display_mask: journal_input("ちがうことば"), // unexplained -> INCLUDE!
                    evidence: vec![],
                },
            ],
        );
    }

    // Live DB:
    // - Same alice-secret-id repeats ("item_01", "ちがうことば") after reset -> count becomes 2, distinct_profiles stays 1!
    // - bob-id makes ("item_01", "ちがうことば") with slot_a ("ぱぴ") placed -> count 3, distinct_profiles 2!
    // - 5 distinct profiles make ("item_02", "むりなご") -> count 5, distinct_profiles 5!
    // - Also live RPC turn for carol-id completes item_02 canonically -> accepted, excluded!
    {
        let store = RedbEventStore::open(&live_db).unwrap();
        commit_session_script(
            &store,
            "alice-secret-id",
            "sess-alice-2",
            Uuid::new_v4(),
            forged_ts + 1_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-alice-2".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    target_lp_ids: vec!["lp:sym.target_01".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptApplied {
                    session_id: "sess-alice-2".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    slot_id: Some("slot_a".to_owned()),
                    accepted: true,
                    display_mask: journal_input("ぱぴ"),
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-alice-2".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    completed: false,
                    display_mask: journal_input("  ちがうことば  "),
                    evidence: vec![],
                },
            ],
        );

        commit_session_script(
            &store,
            "bob-id",
            "sess-bob-1",
            Uuid::new_v4(),
            forged_ts + 2_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-bob-1".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    target_lp_ids: vec!["lp:sym.target_01".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptApplied {
                    session_id: "sess-bob-1".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    slot_id: Some("slot_a".to_owned()),
                    accepted: true,
                    display_mask: journal_input("ぱぴ"),
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-bob-1".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    completed: false,
                    display_mask: journal_input("ちがうことば"),
                    evidence: vec![],
                },
            ],
        );

        for (i, pid) in ["p1", "p2", "p3", "p4", "p5"].iter().enumerate() {
            commit_session_script(
                &store,
                pid,
                &format!("sess-{i}"),
                Uuid::new_v4(),
                forged_ts + 3_000 + i as i64,
                vec![
                    LearnerEventPayload::PromptAssigned {
                        session_id: format!("sess-{i}"),
                        prompt_id: "item_02".to_owned(),
                        target_lp_ids: vec!["lp:sym.target_02".to_owned()],
                        is_symbolic_fixture: true,
                    },
                    LearnerEventPayload::AttemptSubmitted {
                        session_id: format!("sess-{i}"),
                        prompt_id: "item_02".to_owned(),
                        completed: false,
                        display_mask: journal_input("むりなご"),
                        evidence: vec![],
                    },
                ],
            );
        }
    }

    // Also drive a real CoreSessionEngine RPC roundtrip in live_db where carol submits an unexplained
    // reject and then succeeds on canonical answer.
    {
        let loaded = load_preview_pack(&pack_path).unwrap();
        let engine = CoreSessionEngine::from_preview_pack(loaded).unwrap();
        let store = RedbEventStore::open(&live_db).unwrap();
        let dispatcher = RpcDispatcher::new(store, engine, FixedClock::new(forged_ts + 9_000));
        let next = dispatch_rpc(
            &dispatcher,
            "carol-rpc",
            1,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "carol-s1",
            }),
        );
        let mut rev = next["session_rev"].as_u64().unwrap();
        let bad = dispatch_rpc(
            &dispatcher,
            "carol-rpc",
            2,
            METHOD_ATTEMPT_APPLY,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "carol-s1",
                "input": "おかしな入力"
            }),
        );
        rev = bad["session_rev"].as_u64().unwrap();
        let _done = dispatch_rpc(
            &dispatcher,
            "carol-rpc",
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "carol-s1",
                "input": "ぱぴ"
            }),
        );
    }

    let data_dir_str = data_dir.to_str().unwrap();
    let pack_str = pack_path.to_str().unwrap();

    // 1. Default --min-profiles 1, scanning directory recursively (live + archive), 2x byte-identical.
    let out1 = run_export(&["--db", data_dir_str, "--pack", pack_str]);
    let out2 = run_export(&["--db", data_dir_str, "--pack", pack_str]);
    assert!(
        out1.status.success(),
        "{}",
        String::from_utf8_lossy(&out1.stderr)
    );
    assert_eq!(
        out1.stdout, out2.stdout,
        "export-mistakes must be deterministic 2x"
    );

    let raw_json = String::from_utf8(out1.stdout.clone()).unwrap();
    let report: Value = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(report["schema"], "kotogram-mistake-export/v1");
    assert_eq!(report["min_profiles"], 1);
    assert_eq!(report["cluster_count"], 3);
    assert_eq!(report["total_rejects"], 9);

    let clusters = report["clusters"].as_array().unwrap();
    // Sorted by count DESC: ("item_02", "むりなご") count=5, ("item_01", "ちがうことば") count=3, rpc ("おかしな入力") count=1.
    assert_eq!(clusters[0]["prompt_id"], "item_02");
    assert_eq!(clusters[0]["normalized_input"], "むりなご");
    assert_eq!(clusters[0]["count"], 5);
    assert_eq!(clusters[0]["distinct_profiles"], 5);
    assert_eq!(clusters[0]["reject_reason"], "REJECT_UNMATCHED_TOKEN");
    assert_eq!(clusters[0]["placed_before"], json!([]));

    assert_eq!(clusters[1]["prompt_id"], "item_01");
    assert_eq!(clusters[1]["target_lp"], "lp:sym.target_01");
    assert_eq!(clusters[1]["prompt_en"], "Make polite sentence one");
    assert_eq!(clusters[1]["expected_answer"], "ぱぴぽぱ。");
    assert_eq!(clusters[1]["normalized_input"], "ちがうことば");
    assert_eq!(clusters[1]["count"], 3);
    assert_eq!(clusters[1]["distinct_profiles"], 2);
    // Representative most-common placed_before is ["ぱぴ"] (2 of 3 occurrences vs ["ぱぴalt"] 1 of 3).
    assert_eq!(clusters[1]["placed_before"], json!(["ぱぴ"]));
    assert_eq!(clusters[1]["reject_reason"], "REJECT_UNMATCHED_TOKEN");

    assert_eq!(clusters[2]["normalized_input"], "おかしな入力");
    assert_eq!(clusters[2]["count"], 1);
    assert_eq!(clusters[2]["distinct_profiles"], 1);

    // STRICT PII-FREE NEGATIVE ASSERTIONS:
    for forbidden in [
        "profile_id",
        "session_id",
        "request_id",
        "alice-secret-id",
        "bob-id",
        "carol-rpc",
        "sess-secret-99",
        "sess-alice-2",
        "11111111-2222-4333-8444-555555555555",
        &forged_ts.to_string(),
        "learner.redb",
        ".redb",
        data_dir_str,
        pack_str,
    ] {
        assert!(
            !raw_json.contains(forbidden),
            "PII/path leak: found `{forbidden}` in output:\n{raw_json}"
        );
    }

    // 2. --min-profiles 2 and --min-profiles 5 filtering.
    let min2 = run_export_json(&[
        "--db",
        data_dir_str,
        "--pack",
        pack_str,
        "--min-profiles",
        "2",
    ]);
    assert_eq!(min2["cluster_count"], 2);
    assert_eq!(min2["clusters"][0]["distinct_profiles"], 5);
    assert_eq!(min2["clusters"][1]["distinct_profiles"], 2);

    let min5 = run_export_json(&[
        "--db",
        data_dir_str,
        "--pack",
        pack_str,
        "--min-profiles",
        "5",
    ]);
    assert_eq!(min5["cluster_count"], 1);
    assert_eq!(min5["clusters"][0]["normalized_input"], "むりなご");

    // 3. --seen-ledger deduplication (read-only unless --update-seen-ledger is passed).
    let ledger_path = tmp.path().join("seen-ledger.json");
    let ledger_str = ledger_path.to_str().unwrap();
    let dry_ledger = run_export_json(&[
        "--db",
        data_dir_str,
        "--pack",
        pack_str,
        "--min-profiles",
        "5",
        "--seen-ledger",
        ledger_str,
    ]);
    assert_eq!(dry_ledger["cluster_count"], 1);
    assert!(
        !ledger_path.exists(),
        "--seen-ledger must not be created without --update-seen-ledger"
    );

    let updated = run_export_json(&[
        "--db",
        data_dir_str,
        "--pack",
        pack_str,
        "--min-profiles",
        "5",
        "--seen-ledger",
        ledger_str,
        "--update-seen-ledger",
    ]);
    assert_eq!(updated["cluster_count"], 1);
    assert!(ledger_path.exists());

    // Now min-profiles=5 returns 0 clusters (already seen), while min-profiles=2 still returns the 1 unseen cluster.
    let after_seen_5 = run_export_json(&[
        "--db",
        data_dir_str,
        "--pack",
        pack_str,
        "--min-profiles",
        "5",
        "--seen-ledger",
        ledger_str,
    ]);
    assert_eq!(after_seen_5["cluster_count"], 0);
    assert_eq!(after_seen_5["total_rejects"], 0);

    let after_seen_2 = run_export_json(&[
        "--db",
        data_dir_str,
        "--pack",
        pack_str,
        "--min-profiles",
        "2",
        "--seen-ledger",
        ledger_str,
    ]);
    assert_eq!(after_seen_2["cluster_count"], 1);
    assert_eq!(
        after_seen_2["clusters"][0]["normalized_input"],
        "ちがうことば"
    );
}

#[test]
fn export_mistakes_guards_paths_and_batches_enqueue_mq() {
    let tmp = TempDir::new().unwrap();
    let pack_path = tmp.path().join("pack.json");
    fs::write(
        &pack_path,
        serde_json::to_vec_pretty(&synthetic_pack_json()).unwrap(),
    )
    .unwrap();

    let db_path = tmp.path().join("single.redb");
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        commit_session_script(
            &store,
            "user-a",
            "sess-a",
            Uuid::new_v4(),
            1_766_959_300_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-a".to_owned(),
                    prompt_id: "item_02".to_owned(),
                    target_lp_ids: vec!["lp:sym.target_02".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-a".to_owned(),
                    prompt_id: "item_02".to_owned(),
                    completed: false,
                    display_mask: journal_input("まちがいA"),
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-a".to_owned(),
                    prompt_id: "item_02".to_owned(),
                    completed: false,
                    display_mask: journal_input("まちがいB"),
                    evidence: vec![],
                },
            ],
        );
    }

    let db_str = db_path.to_str().unwrap();
    let pack_str = pack_path.to_str().unwrap();

    // Refuse .redb and .git output paths.
    let bad_redb_out = tmp.path().join("bad.redb");
    let res_redb = run_export(&[
        "--db",
        db_str,
        "--pack",
        pack_str,
        "--out",
        bad_redb_out.to_str().unwrap(),
    ]);
    assert!(!res_redb.status.success());

    let fake_git_out = tmp.path().join(".git/mistakes.json");
    let res_git = run_export(&[
        "--db",
        db_str,
        "--pack",
        pack_str,
        "--out",
        fake_git_out.to_str().unwrap(),
    ]);
    assert!(!res_git.status.success());

    // Mock mqctl binary to verify batching threshold (--min-batch 3 vs --flush) and zero .redb paths.
    let mq_log = tmp.path().join("mqctl_calls.log");
    let mock_mqctl = tmp.path().join("mock-mqctl.sh");
    fs::write(
        &mock_mqctl,
        format!("#!/bin/sh\nprintf '%s\\n' \"$*\" >> {}\n", mq_log.display()),
    )
    .unwrap();
    fs::set_permissions(&mock_mqctl, fs::Permissions::from_mode(0o755)).unwrap();

    // 2 clusters < default --min-batch 3 without --flush -> must NOT invoke mqctl.
    let out_skipped = Command::new(kg_bin())
        .env("KOTOGRAM_MQCTL_BIN", &mock_mqctl)
        .args([
            "corpus",
            "export-mistakes",
            "--db",
            db_str,
            "--pack",
            pack_str,
            "--enqueue-mq",
            "kotogram/work",
        ])
        .output()
        .unwrap();
    assert!(out_skipped.status.success());
    assert!(
        !mq_log.exists(),
        "mqctl must not be called when cluster_count < min_batch without --flush"
    );

    // With --flush (or --min-batch 2), mqctl add IS invoked with --key mistake-mining-<hash> and PII-free JSON.
    let out_path = tmp.path().join("exported.json");
    let out_flushed = Command::new(kg_bin())
        .env("KOTOGRAM_MQCTL_BIN", &mock_mqctl)
        .args([
            "corpus",
            "export-mistakes",
            "--db",
            db_str,
            "--pack",
            pack_str,
            "--out",
            out_path.to_str().unwrap(),
            "--enqueue-mq",
            "kotogram/work",
            "--flush",
        ])
        .output()
        .unwrap();
    assert!(
        out_flushed.status.success(),
        "{}",
        String::from_utf8_lossy(&out_flushed.stderr)
    );
    assert!(out_path.is_file());
    let log_text = fs::read_to_string(&mq_log).expect("mqctl log created");
    assert!(log_text.contains("add --key mistake-mining-"));
    assert!(log_text.contains("kotogram/work"));
    assert!(log_text.contains("kotogram-mistake-export/v1"));
    assert!(log_text.contains("まちがいA"));
    assert!(
        !log_text.contains(".redb"),
        "mqctl body/args must never reference .redb paths"
    );
    assert!(
        !log_text.contains("user-a"),
        "mqctl body/args must never contain profile_id"
    );
    assert!(
        !log_text.contains("sess-a"),
        "mqctl body/args must never contain session_id"
    );
}

#[test]
fn redb_read_only_helpers_and_profile_reset_replay_work_cleanly() {
    let tmp = TempDir::new().unwrap();
    let missing = tmp.path().join("missing.redb");
    assert!(RedbEventStore::open_read_only(&missing).is_err());
    assert!(
        !missing.exists(),
        "open_read_only must not create missing files"
    );

    let pack_path = tmp.path().join("pack.json");
    fs::write(
        &pack_path,
        serde_json::to_vec_pretty(&synthetic_pack_json()).unwrap(),
    )
    .unwrap();

    let db_path = tmp.path().join("reset_test.redb");
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        commit_session_script(
            &store,
            "prof-z",
            "sess-1",
            Uuid::new_v4(),
            1_766_959_400_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-1".to_owned(),
                    prompt_id: "item_02".to_owned(),
                    target_lp_ids: vec!["lp:sym.target_02".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-1".to_owned(),
                    prompt_id: "item_02".to_owned(),
                    completed: false,
                    display_mask: journal_input("まちがいZ。"),
                    evidence: vec![],
                },
                LearnerEventPayload::ProfileReset {
                    reason: "user_reset".to_owned(),
                },
                // AttemptSubmitted after ProfileReset with no PromptAssigned must not match item_02.
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-1".to_owned(),
                    prompt_id: "item_02".to_owned(),
                    completed: false,
                    display_mask: journal_input("ごみのこ"),
                    evidence: vec![],
                },
            ],
        );
        commit_session_script(
            &store,
            "prof-a",
            "sess-2",
            Uuid::new_v4(),
            1_766_959_401_000,
            vec![LearnerEventPayload::SessionStarted {
                session_id: "sess-2".to_owned(),
                content_edition: "dev-preview:test".to_owned(),
            }],
        );
    }

    let ro = RedbEventStore::open_read_only(&db_path).unwrap();
    assert_eq!(ro.list_profiles().unwrap(), vec!["prof-a", "prof-z"]);
    let all = ro.read_all_events().unwrap();
    assert_eq!(all.get("prof-z").map(Vec::len), Some(4));
    assert_eq!(all.get("prof-a").map(Vec::len), Some(1));

    let out = run_export_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
    ]);
    assert_eq!(out["cluster_count"], 1);
    assert_eq!(out["clusters"][0]["normalized_input"], "まちがいZ");
    assert_eq!(out["clusters"][0]["count"], 1);
}

#[test]
fn export_mistakes_accepts_compiled_sentence_alternatives_without_unmatched_export() {
    let tmp = TempDir::new().unwrap();
    let mut pack = synthetic_pack_json();
    pack["items"][0]["sentence_alternatives"] = json!([
        {
            "id": "item_01_salt_0",
            "accepted_surfaces": ["ぽぱ", "ぱぴをぽぱ"],
            "slot_readings": ["ぽぱ"],
            "canonical_display": "ぽぱ",
            "register": "polite",
            "is_alternate_only": false,
            "probed_lps": ["lp:sym.target_01"],
            "exposed_lps": []
        }
    ]);
    let pack_path = tmp.path().join("pack.json");
    fs::write(&pack_path, serde_json::to_vec_pretty(&pack).unwrap()).unwrap();

    let db_path = tmp.path().join("salt_replay.redb");
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        commit_session_script(
            &store,
            "prof-alt",
            "sess-alt",
            Uuid::new_v4(),
            1_766_959_500_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-alt".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    target_lp_ids: vec!["lp:sym.target_01".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-alt".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    completed: true,
                    display_mask: journal_input("ぱぴをぽぱ。"),
                    evidence: vec![],
                },
            ],
        );
        commit_session_script(
            &store,
            "prof-alt",
            "sess-alt-2",
            Uuid::new_v4(),
            1_766_959_501_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-alt-2".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    target_lp_ids: vec!["lp:sym.target_01".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-alt-2".to_owned(),
                    prompt_id: "item_01".to_owned(),
                    completed: false,
                    display_mask: journal_input("ほんとうのまちがい。"),
                    evidence: vec![],
                },
            ],
        );
    }

    let out = run_export_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
    ]);
    assert_eq!(out["cluster_count"], 1, "{out}");
    assert_eq!(out["clusters"][0]["normalized_input"], "ほんとうのまちがい");
    assert_eq!(
        out["clusters"][0]["reject_reason"],
        "REJECT_UNMATCHED_TOKEN"
    );
}

#[test]
fn export_mistakes_recovers_dirty_live_db_copy_without_mutating_source() {
    let tmp = TempDir::new().unwrap();
    let pack_path = tmp.path().join("pack.json");
    fs::write(
        &pack_path,
        serde_json::to_vec_pretty(&synthetic_pack_json()).unwrap(),
    )
    .unwrap();

    let live_db = tmp.path().join("live_writer.redb");
    let dirty_snapshot = tmp.path().join("dirty_snapshot.redb");

    // Keep `live_store` open while copying & exporting so the redb header stays dirty
    // (`recovery_required == true`), reproducing a live sidecar snapshot (#983).
    let live_store = RedbEventStore::open(&live_db).unwrap();
    commit_session_script(
        &live_store,
        "prof-live",
        "sess-live",
        Uuid::new_v4(),
        1_766_959_600_000,
        vec![
            LearnerEventPayload::PromptAssigned {
                session_id: "sess-live".to_owned(),
                prompt_id: "item_02".to_owned(),
                target_lp_ids: vec!["lp:sym.target_02".to_owned()],
                is_symbolic_fixture: true,
            },
            LearnerEventPayload::AttemptSubmitted {
                session_id: "sess-live".to_owned(),
                prompt_id: "item_02".to_owned(),
                completed: false,
                display_mask: journal_input("らいぶまちがい。"),
                evidence: vec![],
            },
        ],
    );
    fs::copy(&live_db, &dirty_snapshot).unwrap();
    let live_bytes_before = fs::read(&live_db).unwrap();

    // 1. Exporting directly against the still-open live DB succeeds without touching `live_db`.
    let out_live = run_export_json(&[
        "--db",
        live_db.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
    ]);
    assert_eq!(out_live["cluster_count"], 1, "{out_live}");
    assert_eq!(
        out_live["clusters"][0]["normalized_input"],
        "らいぶまちがい"
    );
    assert_eq!(
        fs::read(&live_db).unwrap(),
        live_bytes_before,
        "live_db must remain byte-identical"
    );
    drop(live_store);

    // 2. Confirm the copied dirty snapshot fails `open_read_only` with `DatabaseRepairAborted`,
    //    lock it 0o444, and verify `export-mistakes` repairs only its disposable temp copy.
    assert!(matches!(
        RedbEventStore::open_read_only(&dirty_snapshot),
        Err(StoreError::DatabaseRepairAborted(_))
    ));
    let dirty_bytes_before = fs::read(&dirty_snapshot).unwrap();
    fs::set_permissions(&dirty_snapshot, fs::Permissions::from_mode(0o444)).unwrap();

    let out_snap = run_export_json(&[
        "--db",
        dirty_snapshot.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
    ]);
    assert_eq!(out_snap["cluster_count"], 1, "{out_snap}");
    assert_eq!(
        out_snap["clusters"][0]["normalized_input"],
        "らいぶまちがい"
    );
    assert_eq!(
        fs::read(&dirty_snapshot).unwrap(),
        dirty_bytes_before,
        "dirty_snapshot must remain byte-identical"
    );
    let perms = fs::metadata(&dirty_snapshot).unwrap().permissions();
    assert!(
        perms.readonly(),
        "dirty_snapshot permissions must stay 0o444"
    );
    fs::set_permissions(&dirty_snapshot, fs::Permissions::from_mode(0o644)).unwrap();
}
