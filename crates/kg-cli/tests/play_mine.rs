#![forbid(unsafe_code)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Output};

use kg_store::{EventStore, EvidenceKind, LearnerEventPayload, LpEvidenceRecord, RedbEventStore};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn make_simple_item(
    id: &str,
    target_lp: &str,
    support_lps: &[&str],
    register: Option<&str>,
    band: &str,
    surface: &str,
) -> Value {
    let register_policy = match register {
        Some(reg) => json!({
            "kind": "required",
            "required": reg,
            "required_target_lps": [target_lp]
        }),
        None => json!({ "kind": "any" }),
    };
    json!({
        "id": id,
        "target_lp": target_lp,
        "explanation": format!("Explanation for {id}"),
        "example": format!("Example {id}"),
        "prompt": format!("Prompt {id}"),
        "support": [],
        "support_lps": support_lps,
        "hint": format!("Hint {id}"),
        "answer": surface,
        "band": band,
        "lattice": {
            "lattice_id": format!("sym:lat_{id}"),
            "is_symbolic_fixture": true,
            "register_policy": register_policy,
            "terminal_punctuation": "",
            "slots": [
                {
                    "id": "slot_0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_0",
                            "accepted_surfaces": [surface],
                            "canonical_display": surface,
                            "register": register,
                            "probed_lps": [target_lp]
                        }
                    ]
                }
            ],
            "ordering": [],
            "lp_bindings": []
        }
    })
}

fn make_vocab_item(
    vocab_id: &str,
    lp_id: &str,
    band: &str,
    required_register: Option<&str>,
    surface: &str,
    prompt_token: &str,
) -> Value {
    json!({
        "vocab_item_id": vocab_id,
        "lp_id": lp_id,
        "lp_kind": "lexeme_sense",
        "fixture_kind": "symbolic_fixture",
        "rubric_points_eligible": false,
        "band": band,
        "quiz_kind": "meaning_to_surface",
        "prompt_token": prompt_token,
        "required_register": required_register,
        "accepted_surfaces": [surface],
        "canonical_display": surface,
        "accepted_readings": [surface],
        "hint_cues": [],
        "confusables": [],
        "is_holdout": false,
        "is_root": true
    })
}

fn pack_envelope(items: Vec<Value>, vocab_items: Vec<Value>) -> Value {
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
        "items": items,
        "vocab_items": vocab_items
    })
}

fn commit_events(
    store: &RedbEventStore,
    profile_id: &str,
    session_id: &str,
    timestamp_ms: i64,
    events: Vec<LearnerEventPayload>,
) {
    let expected_rev = store.session_rev(profile_id, session_id).unwrap();
    let req_id = Uuid::new_v4();
    store
        .commit_command(kg_store::CommitInput {
            profile_id: profile_id.to_owned(),
            session_id: session_id.to_owned(),
            request_id: req_id,
            method: "test.script".to_owned(),
            request_hash: format!("hash-{req_id}"),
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

fn journal_off_target(input: &str, key: &str) -> String {
    format!(
        "\x1ekg_core_v1:{}",
        serde_json::to_string(&json!({ "op": "off_target", "input": input, "key": key })).unwrap()
    )
}

fn journal_moved_on() -> String {
    format!(
        "\x1ekg_core_v1:{}",
        serde_json::to_string(&json!({ "op": "moved_on" })).unwrap()
    )
}

fn vocab_graded_cmd(turn_id: &str, lp_id: &str, evidence: &str) -> LearnerEventPayload {
    LearnerEventPayload::PreviewCommand {
        session_id: "sess-vocab".to_owned(),
        pack_sha256: "test_sha".to_owned(),
        action: "vocab:graded".to_owned(),
        argument: Some(
            json!({
                "turn_id": turn_id,
                "lp_id": lp_id,
                "evidence": evidence,
                "completed": true,
                "given_up": false,
                "abstained": false
            })
            .to_string(),
        ),
    }
}

fn run_mine(args: &[&str]) -> Output {
    Command::new(kg_bin())
        .arg("corpus")
        .arg("mine-play")
        .args(args)
        .output()
        .expect("run kg corpus mine-play")
}

fn run_mine_json(args: &[&str]) -> Value {
    let out = run_mine(args);
    assert!(
        out.status.success(),
        "kg corpus mine-play {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("parse mine-play JSON")
}

#[test]
fn gate1_novelty_exhaustion_unseen_le_1_and_canonical_ticket_fields() {
    let tmp = TempDir::new().unwrap();
    let pack = pack_envelope(
        vec![
            // Support vocab LP so items can depend on it
            make_simple_item(
                "sup_1",
                "lp:lex.sup_one",
                &[],
                Some("polite"),
                "N5",
                "すぷいち",
            ),
            // LP A: 2 eligible sentences, 1 seen -> unseen_count == 1 (triggers!)
            make_simple_item(
                "gram_a_1",
                "lp:gram.a_exhausted",
                &["lp:lex.sup_one"],
                Some("polite"),
                "N5",
                "あいち",
            ),
            make_simple_item(
                "gram_a_2",
                "lp:gram.a_exhausted",
                &["lp:lex.sup_one"],
                Some("polite"),
                "N5",
                "あに",
            ),
            // LP B: 3 eligible sentences, 1 seen -> unseen_count == 2 (does NOT trigger!)
            make_simple_item(
                "gram_b_1",
                "lp:gram.b_plenty",
                &[],
                Some("polite"),
                "N5",
                "びいち",
            ),
            make_simple_item(
                "gram_b_2",
                "lp:gram.b_plenty",
                &[],
                Some("polite"),
                "N5",
                "びに",
            ),
            make_simple_item(
                "gram_b_3",
                "lp:gram.b_plenty",
                &[],
                Some("polite"),
                "N5",
                "びさん",
            ),
        ],
        vec![make_vocab_item(
            "vocab:lex.sup_one",
            "lp:lex.sup_one",
            "N5",
            None,
            "すぷいち",
            "sup one",
        )],
    );
    let pack_path = tmp.path().join("pack.json");
    fs::write(&pack_path, serde_json::to_vec_pretty(&pack).unwrap()).unwrap();

    let db_path = tmp.path().join("learner.redb");
    let now_ms = 1_770_000_000_000_i64;
    let old_ms = now_ms - 30 * 86_400_000;
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        // Introduce lp:lex.sup_one (1 exposure on 1 sentence -> also unseen_count == 0)
        commit_events(
            &store,
            "p-exhaust",
            "s1",
            old_ms,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: "sup_1".to_owned(),
                    target_lp_ids: vec!["lp:lex.sup_one".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "s1".to_owned(),
                    prompt_id: "sup_1".to_owned(),
                    completed: true,
                    display_mask: journal_input("すぷいち"),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:lex.sup_one".to_owned(),
                        kind: EvidenceKind::UnaidedCorrect,
                    }],
                },
            ],
        );
        // Introduce lp:gram.a_exhausted via gram_a_1 (1 unseen left: gram_a_2)
        commit_events(
            &store,
            "p-exhaust",
            "s1",
            old_ms + 1_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: "gram_a_1".to_owned(),
                    target_lp_ids: vec!["lp:gram.a_exhausted".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "s1".to_owned(),
                    prompt_id: "gram_a_1".to_owned(),
                    completed: true,
                    display_mask: journal_input("あいち"),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:gram.a_exhausted".to_owned(),
                        kind: EvidenceKind::UnaidedCorrect,
                    }],
                },
            ],
        );
        // Introduce lp:gram.b_plenty via gram_b_1 (2 unseen left -> must NOT trigger!)
        commit_events(
            &store,
            "p-exhaust",
            "s1",
            old_ms + 2_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: "gram_b_1".to_owned(),
                    target_lp_ids: vec!["lp:gram.b_plenty".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "s1".to_owned(),
                    prompt_id: "gram_b_1".to_owned(),
                    completed: true,
                    display_mask: journal_input("びいち"),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:gram.b_plenty".to_owned(),
                        kind: EvidenceKind::UnaidedCorrect,
                    }],
                },
            ],
        );
    }

    let now_str = now_ms.to_string();
    let out = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--now-ms",
        &now_str,
    ]);

    assert_eq!(out["schema"], "kotogram-play-mine/v1");
    let tickets = out["anti_repetition"].as_array().unwrap();
    let gram_a = tickets
        .iter()
        .find(|t| t["anchor_lp"] == "lp:gram.a_exhausted")
        .expect("lp:gram.a_exhausted must trigger anti_repetition");
    assert!(
        tickets.iter().all(|t| t["anchor_lp"] != "lp:gram.b_plenty"),
        "lp:gram.b_plenty has 2 unseen sentences and must not trigger: {tickets:?}"
    );
    assert_eq!(gram_a["eligible_pool_size"], 2);
    assert_eq!(gram_a["unseen_count"], 1);
    assert_eq!(gram_a["min_exposures"], 0);
    assert_eq!(gram_a["max_exposures"], 1);
    assert_eq!(gram_a["naturalness_first"], true);
    assert_eq!(gram_a["demand_profiles"], 1);
    assert_eq!(gram_a["register_hint"], "polite");
    assert_eq!(gram_a["constraints"]["required_formality"], "polite");
    assert!(
        gram_a["allowed_support_sample"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "lp:lex.sup_one")
    );
}

#[test]
fn gate2_high_repetition_and_short_recency_trigger_even_with_4_sentences() {
    let tmp = TempDir::new().unwrap();
    let pack = pack_envelope(
        vec![
            // LP recent: 4 sentences, all seen once recently (2 days ago < 14 days)
            make_simple_item(
                "rec_1",
                "lp:gram.recent",
                &[],
                Some("casual"),
                "N5",
                "れいち",
            ),
            make_simple_item("rec_2", "lp:gram.recent", &[], Some("casual"), "N5", "れに"),
            make_simple_item(
                "rec_3",
                "lp:gram.recent",
                &[],
                Some("casual"),
                "N5",
                "れさん",
            ),
            make_simple_item(
                "rec_4",
                "lp:gram.recent",
                &[],
                Some("casual"),
                "N5",
                "れよん",
            ),
            // LP high_rep: 4 sentences, all seen twice long ago (30 days, > 50 turns)
            make_simple_item(
                "rep_1",
                "lp:gram.high_rep",
                &[],
                Some("casual"),
                "N5",
                "りいち",
            ),
            make_simple_item(
                "rep_2",
                "lp:gram.high_rep",
                &[],
                Some("casual"),
                "N5",
                "りに",
            ),
            make_simple_item(
                "rep_3",
                "lp:gram.high_rep",
                &[],
                Some("casual"),
                "N5",
                "りさん",
            ),
            make_simple_item(
                "rep_4",
                "lp:gram.high_rep",
                &[],
                Some("casual"),
                "N5",
                "りよん",
            ),
            // LP stale_ok: 4 sentences, all seen once 40 days ago and > 50 turns ago -> NO short_recency / NO min_exposures_ge_2
            make_simple_item(
                "ok_1",
                "lp:gram.stale_ok",
                &[],
                Some("casual"),
                "N5",
                "おいち",
            ),
            make_simple_item(
                "ok_2",
                "lp:gram.stale_ok",
                &[],
                Some("casual"),
                "N5",
                "おに",
            ),
            make_simple_item(
                "ok_3",
                "lp:gram.stale_ok",
                &[],
                Some("casual"),
                "N5",
                "おさん",
            ),
            make_simple_item(
                "ok_4",
                "lp:gram.stale_ok",
                &[],
                Some("casual"),
                "N5",
                "およん",
            ),
            // LP plenty_unseen: 4 sentences, 2 seen and 2 unseen -> must NOT trigger at all
            make_simple_item(
                "pu_1",
                "lp:gram.plenty_unseen",
                &[],
                Some("casual"),
                "N5",
                "ぷいち",
            ),
            make_simple_item(
                "pu_2",
                "lp:gram.plenty_unseen",
                &[],
                Some("casual"),
                "N5",
                "ぷに",
            ),
            make_simple_item(
                "pu_3",
                "lp:gram.plenty_unseen",
                &[],
                Some("casual"),
                "N5",
                "ぷさん",
            ),
            make_simple_item(
                "pu_4",
                "lp:gram.plenty_unseen",
                &[],
                Some("casual"),
                "N5",
                "ぷよん",
            ),
            // Filler item to push stale_ok turns_ago > 50
            make_simple_item(
                "filler_1",
                "lp:gram.filler",
                &[],
                Some("casual"),
                "N5",
                "ふいち",
            ),
            make_simple_item(
                "filler_2",
                "lp:gram.filler",
                &[],
                Some("casual"),
                "N5",
                "ふに",
            ),
            make_simple_item(
                "filler_3",
                "lp:gram.filler",
                &[],
                Some("casual"),
                "N5",
                "ふさん",
            ),
            make_simple_item(
                "filler_4",
                "lp:gram.filler",
                &[],
                Some("casual"),
                "N5",
                "ふよん",
            ),
        ],
        vec![],
    );
    let pack_path = tmp.path().join("pack.json");
    fs::write(&pack_path, serde_json::to_vec_pretty(&pack).unwrap()).unwrap();

    let db_path = tmp.path().join("learner.redb");
    let now_ms = 1_770_000_000_000_i64;
    let forty_days_ago = now_ms - 40 * 86_400_000;
    let thirty_days_ago = now_ms - 30 * 86_400_000;
    let two_days_ago = now_ms - 2 * 86_400_000;

    {
        let store = RedbEventStore::open(&db_path).unwrap();
        // 1. stale_ok seen once each 40 days ago
        for (idx, (pid, ans)) in [
            ("ok_1", "おいち"),
            ("ok_2", "おに"),
            ("ok_3", "おさん"),
            ("ok_4", "およん"),
        ]
        .iter()
        .enumerate()
        {
            commit_events(
                &store,
                "p-recency",
                "s1",
                forty_days_ago + (idx as i64) * 1_000,
                vec![
                    LearnerEventPayload::PromptAssigned {
                        session_id: "s1".to_owned(),
                        prompt_id: (*pid).to_owned(),
                        target_lp_ids: vec!["lp:gram.stale_ok".to_owned()],
                        is_symbolic_fixture: true,
                    },
                    LearnerEventPayload::AttemptSubmitted {
                        session_id: "s1".to_owned(),
                        prompt_id: (*pid).to_owned(),
                        completed: true,
                        display_mask: journal_input(ans),
                        evidence: vec![LpEvidenceRecord {
                            lp_id: "lp:gram.stale_ok".to_owned(),
                            kind: EvidenceKind::UnaidedCorrect,
                        }],
                    },
                ],
            );
        }

        // 2. high_rep seen twice each 30 days ago
        for round in 0..2 {
            for (idx, (pid, ans)) in [
                ("rep_1", "りいち"),
                ("rep_2", "りに"),
                ("rep_3", "りさん"),
                ("rep_4", "りよん"),
            ]
            .iter()
            .enumerate()
            {
                commit_events(
                    &store,
                    "p-recency",
                    "s1",
                    thirty_days_ago + round * 100_000 + (idx as i64) * 1_000,
                    vec![
                        LearnerEventPayload::PromptAssigned {
                            session_id: "s1".to_owned(),
                            prompt_id: (*pid).to_owned(),
                            target_lp_ids: vec!["lp:gram.high_rep".to_owned()],
                            is_symbolic_fixture: true,
                        },
                        LearnerEventPayload::AttemptSubmitted {
                            session_id: "s1".to_owned(),
                            prompt_id: (*pid).to_owned(),
                            completed: true,
                            display_mask: journal_input(ans),
                            evidence: vec![LpEvidenceRecord {
                                lp_id: "lp:gram.high_rep".to_owned(),
                                kind: EvidenceKind::UnaidedCorrect,
                            }],
                        },
                    ],
                );
            }
        }

        // 3. 55 filler turns so stale_ok and high_rep have turns_ago > 50
        for i in 0..55 {
            commit_events(
                &store,
                "p-recency",
                "s2",
                thirty_days_ago + 1_000_000 + i * 1_000,
                vec![LearnerEventPayload::PromptAssigned {
                    session_id: "s2".to_owned(),
                    prompt_id: "filler_1".to_owned(),
                    target_lp_ids: vec!["lp:gram.filler".to_owned()],
                    is_symbolic_fixture: true,
                }],
            );
        }

        // 4. recent seen once each 2 days ago (< 14 recency_days)
        for (idx, (pid, ans)) in [
            ("rec_1", "れいち"),
            ("rec_2", "れに"),
            ("rec_3", "れさん"),
            ("rec_4", "れよん"),
        ]
        .iter()
        .enumerate()
        {
            commit_events(
                &store,
                "p-recency",
                "s3",
                two_days_ago + (idx as i64) * 1_000,
                vec![
                    LearnerEventPayload::PromptAssigned {
                        session_id: "s3".to_owned(),
                        prompt_id: (*pid).to_owned(),
                        target_lp_ids: vec!["lp:gram.recent".to_owned()],
                        is_symbolic_fixture: true,
                    },
                    LearnerEventPayload::AttemptSubmitted {
                        session_id: "s3".to_owned(),
                        prompt_id: (*pid).to_owned(),
                        completed: true,
                        display_mask: journal_input(ans),
                        evidence: vec![LpEvidenceRecord {
                            lp_id: "lp:gram.recent".to_owned(),
                            kind: EvidenceKind::UnaidedCorrect,
                        }],
                    },
                ],
            );
        }
        // 5. plenty_unseen: 2 of 4 sentences seen (unseen_count == 2 -> must NOT trigger)
        for (idx, (pid, ans)) in [("pu_1", "ぷいち"), ("pu_2", "ぷに")].iter().enumerate() {
            commit_events(
                &store,
                "p-recency",
                "s4",
                forty_days_ago + (idx as i64) * 1_000,
                vec![
                    LearnerEventPayload::PromptAssigned {
                        session_id: "s4".to_owned(),
                        prompt_id: (*pid).to_owned(),
                        target_lp_ids: vec!["lp:gram.plenty_unseen".to_owned()],
                        is_symbolic_fixture: true,
                    },
                    LearnerEventPayload::AttemptSubmitted {
                        session_id: "s4".to_owned(),
                        prompt_id: (*pid).to_owned(),
                        completed: true,
                        display_mask: journal_input(ans),
                        evidence: vec![LpEvidenceRecord {
                            lp_id: "lp:gram.plenty_unseen".to_owned(),
                            kind: EvidenceKind::UnaidedCorrect,
                        }],
                    },
                ],
            );
        }
    }

    let now_str = now_ms.to_string();
    let out = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--recency-days",
        "14",
        "--recency-turns",
        "50",
        "--now-ms",
        &now_str,
    ]);

    let tickets = out["anti_repetition"].as_array().unwrap();
    let recent = tickets
        .iter()
        .find(|t| t["anchor_lp"] == "lp:gram.recent")
        .expect("short recency must trigger even with 4 sentences");
    assert_eq!(recent["eligible_pool_size"], 4);
    assert_eq!(recent["unseen_count"], 0);
    assert_eq!(recent["min_exposures"], 1);
    assert!(recent["oldest_last_seen_days"].as_f64().unwrap() < 14.0);
    assert!(recent["oldest_last_seen_turns_ago"].as_u64().unwrap() < 50);
    assert!(
        recent["trigger_reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r == "short_recency")
    );

    let high_rep = tickets
        .iter()
        .find(|t| t["anchor_lp"] == "lp:gram.high_rep")
        .expect("min_exposures >= 2 must trigger even with 4 sentences and long recency");
    assert_eq!(high_rep["eligible_pool_size"], 4);
    assert_eq!(high_rep["min_exposures"], 2);
    assert_eq!(high_rep["milestone_tier"], 2);
    assert!(
        high_rep["trigger_reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r == "min_exposures_ge_2")
    );

    let stale_ok = tickets
        .iter()
        .find(|t| t["anchor_lp"] == "lp:gram.stale_ok")
        .expect("stale_ok still has unseen_count == 0");
    assert!(
        !stale_ok["trigger_reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r == "short_recency" || r == "min_exposures_ge_2"),
        "stale_ok must not have short_recency or min_exposures_ge_2: {stale_ok}"
    );
    assert!(
        recent["priority_score"].as_f64().unwrap() > stale_ok["priority_score"].as_f64().unwrap()
    );
    assert!(
        high_rep["priority_score"].as_f64().unwrap() > stale_ok["priority_score"].as_f64().unwrap()
    );

    assert!(
        tickets
            .iter()
            .all(|t| t["anchor_lp"] != "lp:gram.plenty_unseen"),
        "plenty_unseen with 2 unseen sentences must NOT trigger: {tickets:?}"
    );
}

#[test]
fn gate3_overused_support_lps_detection() {
    let tmp = TempDir::new().unwrap();
    let pack = pack_envelope(
        vec![
            make_simple_item(
                "v_over",
                "lp:lex.overused_v",
                &[],
                Some("polite"),
                "N5",
                "おぶ",
            ),
            make_simple_item(
                "v_fresh",
                "lp:lex.fresh_v",
                &[],
                Some("polite"),
                "N5",
                "ふぶ",
            ),
            make_simple_item(
                "g_1",
                "lp:gram.anchor",
                &["lp:lex.overused_v"],
                Some("polite"),
                "N5",
                "がいち",
            ),
            make_simple_item(
                "g_2",
                "lp:gram.anchor",
                &["lp:lex.overused_v", "lp:lex.fresh_v"],
                Some("polite"),
                "N5",
                "がに",
            ),
        ],
        vec![
            make_vocab_item(
                "vocab:over",
                "lp:lex.overused_v",
                "N5",
                None,
                "おぶ",
                "over",
            ),
            make_vocab_item("vocab:fresh", "lp:lex.fresh_v", "N5", None, "ふぶ", "fresh"),
        ],
    );
    let pack_path = tmp.path().join("pack.json");
    fs::write(&pack_path, serde_json::to_vec_pretty(&pack).unwrap()).unwrap();

    let db_path = tmp.path().join("learner.redb");
    let now_ms = 1_770_000_000_000_i64;
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        for (idx, (pid, lp, ans)) in [
            ("v_over", "lp:lex.overused_v", "おぶ"),
            ("v_fresh", "lp:lex.fresh_v", "ふぶ"),
            ("g_1", "lp:gram.anchor", "がいち"),
            ("g_2", "lp:gram.anchor", "がに"),
        ]
        .iter()
        .enumerate()
        {
            commit_events(
                &store,
                "p-support",
                "s1",
                now_ms - 10_000 + (idx as i64) * 1_000,
                vec![
                    LearnerEventPayload::PromptAssigned {
                        session_id: "s1".to_owned(),
                        prompt_id: (*pid).to_owned(),
                        target_lp_ids: vec![(*lp).to_owned()],
                        is_symbolic_fixture: true,
                    },
                    LearnerEventPayload::AttemptSubmitted {
                        session_id: "s1".to_owned(),
                        prompt_id: (*pid).to_owned(),
                        completed: true,
                        display_mask: journal_input(ans),
                        evidence: vec![LpEvidenceRecord {
                            lp_id: (*lp).to_owned(),
                            kind: EvidenceKind::UnaidedCorrect,
                        }],
                    },
                ],
            );
        }
    }

    let now_str = now_ms.to_string();
    let out = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--now-ms",
        &now_str,
    ]);

    let ticket = out["anti_repetition"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["anchor_lp"] == "lp:gram.anchor")
        .expect("anchor must trigger");
    let overused = ticket["overused_support_lps"].as_array().unwrap();
    assert_eq!(overused, &vec![json!("lp:lex.overused_v")]);
    assert_eq!(
        ticket["avoid_overused_support"],
        json!(["lp:lex.overused_v"])
    );
    assert_eq!(ticket["writer_hint"], "vary / avoid if natural");
    let allowed = ticket["allowed_support_sample"].as_array().unwrap();
    assert!(allowed.iter().any(|v| v == "lp:lex.fresh_v"));
    assert!(
        !allowed.iter().any(|v| v == "lp:lex.overused_v"),
        "overused support LP should be excluded from allowed_support_sample: {allowed:?}"
    );
}

#[test]
fn gate4_co_target_pairs_standalone_pass_sentence_miss_and_max_pairs_cap() {
    let tmp = TempDir::new().unwrap();
    let pack = pack_envelope(
        vec![
            make_simple_item("g1_p", "lp:gram.g1", &[], Some("polite"), "N5", "ぎいち"),
            make_simple_item("g2_p", "lp:gram.g2", &[], Some("polite"), "N5", "ぎに"),
            make_simple_item(
                "g_unseen_p",
                "lp:gram.g_covered",
                &[],
                Some("polite"),
                "N5",
                "ごういち",
            ),
            // g_covered + v_covered ALREADY has an unseen joint eligible sentence!
            make_simple_item(
                "g_cov_joint",
                "lp:gram.g_covered",
                &["lp:lex.v_covered"],
                Some("polite"),
                "N5",
                "ごうどう",
            ),
            make_simple_item(
                "v1_s",
                "lp:lex.v1_miss",
                &[],
                Some("polite"),
                "N5",
                "ぶいち",
            ),
            make_simple_item("v2_s", "lp:lex.v2_due", &[], Some("polite"), "N5", "ぶに"),
            make_simple_item(
                "v_cov_s",
                "lp:lex.v_covered",
                &[],
                Some("polite"),
                "N5",
                "ぶこぶ",
            ),
            make_simple_item(
                "v_cas_s",
                "lp:lex.v_casual",
                &[],
                Some("casual"),
                "N5",
                "ぶかす",
            ),
            make_simple_item("v_n1_s", "lp:lex.v_n1", &[], Some("polite"), "N1", "ぶえぬ"),
        ],
        vec![
            make_vocab_item("vocab:v1", "lp:lex.v1_miss", "N5", None, "ぶいち", "v1"),
            make_vocab_item("vocab:v2", "lp:lex.v2_due", "N5", None, "ぶに", "v2"),
            make_vocab_item(
                "vocab:vcov",
                "lp:lex.v_covered",
                "N5",
                None,
                "ぶこぶ",
                "vcov",
            ),
            make_vocab_item(
                "vocab:vcas",
                "lp:lex.v_casual",
                "N5",
                Some("casual"),
                "ぶかす",
                "vcas",
            ),
            make_vocab_item("vocab:vn1", "lp:lex.v_n1", "N1", None, "ぶえぬ", "vn1"),
        ],
    );
    let pack_path = tmp.path().join("pack.json");
    fs::write(&pack_path, serde_json::to_vec_pretty(&pack).unwrap()).unwrap();

    let db_path = tmp.path().join("learner.redb");
    let now_ms = 1_770_000_000_000_i64;
    let two_days_ago = now_ms - 2 * 86_400_000;
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        // Struggling grammar g1, due grammar g2, struggling grammar g_covered
        for (idx, (pid, lp, ans, kind)) in [
            ("g1_p", "lp:gram.g1", "ぎいち", EvidenceKind::UnaidedError),
            ("g2_p", "lp:gram.g2", "ぎに", EvidenceKind::UnaidedError),
            (
                "v_cov_s",
                "lp:lex.v_covered",
                "ぶこぶ",
                EvidenceKind::UnaidedError,
            ),
            // v1_miss: missed in sentences (UnaidedError)
            (
                "v1_s",
                "lp:lex.v1_miss",
                "ぶいち",
                EvidenceKind::UnaidedError,
            ),
            // v2_due: missed in sentences
            ("v2_s", "lp:lex.v2_due", "ぶに", EvidenceKind::UnaidedError),
            // Incompatible register (casual) and distant band (N1)
            (
                "v_cas_s",
                "lp:lex.v_casual",
                "ぶかす",
                EvidenceKind::UnaidedError,
            ),
            (
                "v_n1_s",
                "lp:lex.v_n1",
                "ぶえぬ",
                EvidenceKind::UnaidedError,
            ),
        ]
        .iter()
        .enumerate()
        {
            commit_events(
                &store,
                "p-pairs",
                "s1",
                two_days_ago + (idx as i64) * 1_000,
                vec![
                    LearnerEventPayload::PromptAssigned {
                        session_id: "s1".to_owned(),
                        prompt_id: (*pid).to_owned(),
                        target_lp_ids: vec![(*lp).to_owned()],
                        is_symbolic_fixture: true,
                    },
                    LearnerEventPayload::AttemptSubmitted {
                        session_id: "s1".to_owned(),
                        prompt_id: (*pid).to_owned(),
                        completed: true,
                        display_mask: journal_input(ans),
                        evidence: vec![LpEvidenceRecord {
                            lp_id: (*lp).to_owned(),
                            kind: *kind,
                        }],
                    },
                ],
            );
        }
        // Make g_covered struggling via g_unseen_p while leaving g_cov_joint UNSEEN!
        commit_events(
            &store,
            "p-pairs",
            "s1",
            two_days_ago + 10_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: "g_unseen_p".to_owned(),
                    target_lp_ids: vec!["lp:gram.g_covered".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::PromptGivenUp {
                    session_id: "s1".to_owned(),
                    prompt_id: "g_unseen_p".to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:gram.g_covered".to_owned(),
                        kind: EvidenceKind::UnaidedError,
                    }],
                },
            ],
        );

        // Standalone pass (`VocabStandaloneRecall`) on `lp:lex.v1_miss`!
        commit_events(
            &store,
            "p-pairs",
            "sess-vocab",
            two_days_ago + 20_000,
            vec![vocab_graded_cmd(
                "vturn-1",
                "lp:lex.v1_miss",
                "vocab_standalone_recall",
            )],
        );
    }

    let now_str = now_ms.to_string();
    let out_all = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--now-ms",
        &now_str,
    ]);
    let pairs = out_all["co_target_pairs"].as_array().unwrap();
    assert!(!pairs.is_empty());

    // Top-ranked pairs must have passed_standalone_missed_in_sentence == true (`lp:lex.v1_miss`)
    assert_eq!(pairs[0]["co_target_lps"], json!(["lp:lex.v1_miss"]));
    assert_eq!(pairs[0]["passed_standalone_missed_in_sentence"], true);
    assert_eq!(pairs[0]["allow_reject_or_split"], true);
    assert_eq!(pairs[0]["naturalness_first"], true);
    assert_eq!(pairs[0]["register_hint"], "polite");

    // Verify incompatible register (`casual`) and distant band (`N1`) are excluded,
    // and (`lp:gram.g_covered`, `lp:lex.v_covered`) is excluded because `g_cov_joint` is unseen & eligible.
    for p in pairs {
        let anchor = p["anchor_lp"].as_str().unwrap();
        let co = p["co_target_lps"][0].as_str().unwrap();
        assert_ne!(co, "lp:lex.v_casual", "incompatible casual vocab leaked");
        assert_ne!(co, "lp:lex.v_n1", "incompatible N1 vocab leaked");
        assert!(
            !(anchor == "lp:gram.g_covered" && co == "lp:lex.v_covered"),
            "pair with unseen joint eligible sentence must not be emitted: {p}"
        );
    }

    // Verify --max-pairs 2 cap.
    let out_capped = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--max-pairs",
        "2",
        "--now-ms",
        &now_str,
    ]);
    assert_eq!(out_capped["co_target_pairs"].as_array().unwrap().len(), 2);
    assert_eq!(out_capped["co_target_pairs_count"], 2);
}

#[test]
fn gate5_friction_hotspots_and_min_profiles_filtering() {
    let tmp = TempDir::new().unwrap();
    let pack = pack_envelope(
        vec![
            make_simple_item("p_off", "lp:gram.f1", &[], Some("polite"), "N5", "おふ"),
            make_simple_item("p_mov", "lp:gram.f2", &[], Some("polite"), "N5", "むぶ"),
            make_simple_item("p_hint", "lp:gram.f3", &[], Some("polite"), "N5", "ひん"),
            make_simple_item("p_fb", "lp:gram.f4", &[], Some("polite"), "N5", "ふぶ"),
        ],
        vec![],
    );
    let pack_path = tmp.path().join("pack.json");
    fs::write(&pack_path, serde_json::to_vec_pretty(&pack).unwrap()).unwrap();

    let db_path = tmp.path().join("learner.redb");
    let now_ms = 1_770_000_000_000_i64;
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        // Profile A triggers all 4 friction prompts
        commit_events(
            &store,
            "raw-secret-profile-alpha",
            "sess-secret-1",
            now_ms - 50_000,
            vec![
                // Repeated OffTarget on p_off
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_off".to_owned(),
                    target_lp_ids: vec!["lp:gram.f1".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptApplied {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_off".to_owned(),
                    slot_id: None,
                    accepted: false,
                    display_mask: journal_off_target("alt1", "k1"),
                    evidence: vec![],
                },
                LearnerEventPayload::AttemptApplied {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_off".to_owned(),
                    slot_id: None,
                    accepted: false,
                    display_mask: journal_off_target("alt2", "k2"),
                    evidence: vec![],
                },
                // Repeated MovedOn on p_mov
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_mov".to_owned(),
                    target_lp_ids: vec!["lp:gram.f2".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_mov".to_owned(),
                    completed: false,
                    display_mask: journal_moved_on(),
                    evidence: vec![],
                },
                LearnerEventPayload::PromptGivenUp {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_mov".to_owned(),
                    evidence: vec![],
                },
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_mov".to_owned(),
                    target_lp_ids: vec!["lp:gram.f2".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_mov".to_owned(),
                    completed: false,
                    display_mask: journal_moved_on(),
                    evidence: vec![],
                },
                LearnerEventPayload::PromptGivenUp {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_mov".to_owned(),
                    evidence: vec![],
                },
                // High hint rate on p_hint (2/2 turns hinted)
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_hint".to_owned(),
                    target_lp_ids: vec!["lp:gram.f3".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::HintIssued {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_hint".to_owned(),
                    hint_level: 1,
                },
                LearnerEventPayload::PromptGivenUp {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_hint".to_owned(),
                    evidence: vec![],
                },
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_hint".to_owned(),
                    target_lp_ids: vec!["lp:gram.f3".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::HintIssued {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_hint".to_owned(),
                    hint_level: 1,
                },
                LearnerEventPayload::PromptGivenUp {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_hint".to_owned(),
                    evidence: vec![],
                },
                // FeedbackSubmitted ("My answer is valid") on p_fb
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_fb".to_owned(),
                    target_lp_ids: vec!["lp:gram.f4".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::FeedbackSubmitted {
                    session_id: "sess-secret-1".to_owned(),
                    prompt_id: "p_fb".to_owned(),
                    kind: "unseen_alt_challenge".to_owned(),
                    ticket_id: "tkt_raw_1".to_owned(),
                    evidence: vec![],
                },
            ],
        );

        // Profile B also hits p_fb (so p_fb has distinct_profiles == 2)
        commit_events(
            &store,
            "raw-secret-profile-beta",
            "sess-secret-2",
            now_ms - 40_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "sess-secret-2".to_owned(),
                    prompt_id: "p_fb".to_owned(),
                    target_lp_ids: vec!["lp:gram.f4".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::FeedbackSubmitted {
                    session_id: "sess-secret-2".to_owned(),
                    prompt_id: "p_fb".to_owned(),
                    kind: "unseen_alt_challenge".to_owned(),
                    ticket_id: "tkt_raw_2".to_owned(),
                    evidence: vec![],
                },
            ],
        );
    }

    let now_str = now_ms.to_string();
    let out1 = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--now-ms",
        &now_str,
    ]);
    let hs1 = out1["friction_hotspots"].as_array().unwrap();
    assert_eq!(hs1.len(), 4, "{hs1:?}");
    let p_off = hs1.iter().find(|h| h["prompt_id"] == "p_off").unwrap();
    assert_eq!(p_off["off_target_count"], 2);
    let p_mov = hs1.iter().find(|h| h["prompt_id"] == "p_mov").unwrap();
    assert_eq!(p_mov["moved_on_count"], 2);
    let p_hint = hs1.iter().find(|h| h["prompt_id"] == "p_hint").unwrap();
    assert_eq!(p_hint["hint_count"], 2);
    assert_eq!(p_hint["hint_rate"], 1.0);
    let p_fb = hs1.iter().find(|h| h["prompt_id"] == "p_fb").unwrap();
    assert_eq!(p_fb["unseen_alt_challenge_count"], 2);
    assert_eq!(p_fb["distinct_profiles"], 2);

    // Verify --min-profiles 2 keeps only p_fb
    let out2 = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--min-profiles",
        "2",
        "--now-ms",
        &now_str,
    ]);
    let hs2 = out2["friction_hotspots"].as_array().unwrap();
    assert_eq!(hs2.len(), 1);
    assert_eq!(hs2[0]["prompt_id"], "p_fb");
}

#[test]
fn gate6_seen_ledger_dedup_and_tier_escalation_2_3_5_without_touching_mistake_seen() {
    let tmp = TempDir::new().unwrap();
    let pack = pack_envelope(
        vec![make_simple_item(
            "esc_1",
            "lp:gram.escalate",
            &[],
            Some("polite"),
            "N5",
            "えす",
        )],
        vec![],
    );
    let pack_path = tmp.path().join("pack.json");
    fs::write(&pack_path, serde_json::to_vec_pretty(&pack).unwrap()).unwrap();

    let db_path = tmp.path().join("learner.redb");
    let ledger_path = tmp.path().join("play-seen.json");
    let mistake_seen_dir = tmp.path().join("mistake-mining");
    fs::create_dir_all(&mistake_seen_dir).unwrap();
    let mistake_seen_path = mistake_seen_dir.join("seen.json");
    let sentinel = "{\n  \"schema\": \"kotogram-mistake-seen-ledger/v1\",\n  \"entries\": []\n}\n";
    fs::write(&mistake_seen_path, sentinel).unwrap();

    let now_ms = 1_770_000_000_000_i64;
    let now_str = now_ms.to_string();

    let push_exposure = |ts: i64| {
        let store = RedbEventStore::open(&db_path).unwrap();
        commit_events(
            &store,
            "p-esc",
            "s1",
            ts,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "s1".to_owned(),
                    prompt_id: "esc_1".to_owned(),
                    target_lp_ids: vec!["lp:gram.escalate".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "s1".to_owned(),
                    prompt_id: "esc_1".to_owned(),
                    completed: true,
                    display_mask: journal_input("えす"),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:gram.escalate".to_owned(),
                        kind: EvidenceKind::UnaidedCorrect,
                    }],
                },
            ],
        );
    };

    // Refuse using mistake-mining/seen.json as --seen-ledger
    push_exposure(now_ms - 100_000);
    let bad_ledger_res = run_mine(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--seen-ledger",
        mistake_seen_path.to_str().unwrap(),
        "--update-seen-ledger",
        "--now-ms",
        &now_str,
    ]);
    assert!(!bad_ledger_res.status.success());

    // Exposure 1 -> tier 1 emitted
    let r1 = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--seen-ledger",
        ledger_path.to_str().unwrap(),
        "--update-seen-ledger",
        "--now-ms",
        &now_str,
    ]);
    assert_eq!(r1["anti_repetition_count"], 1);
    assert_eq!(r1["anti_repetition"][0]["milestone_tier"], 1);

    // Repeat with no new exposure -> deduplicated!
    let r1_dup = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--seen-ledger",
        ledger_path.to_str().unwrap(),
        "--update-seen-ledger",
        "--now-ms",
        &now_str,
    ]);
    assert_eq!(r1_dup["anti_repetition_count"], 0);

    // Exposure 2 -> escalates to tier 2!
    push_exposure(now_ms - 80_000);
    let r2 = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--seen-ledger",
        ledger_path.to_str().unwrap(),
        "--update-seen-ledger",
        "--now-ms",
        &now_str,
    ]);
    assert_eq!(r2["anti_repetition_count"], 1);
    assert_eq!(r2["anti_repetition"][0]["min_exposures"], 2);
    assert_eq!(r2["anti_repetition"][0]["milestone_tier"], 2);

    // Exposure 3 -> escalates to tier 3!
    push_exposure(now_ms - 60_000);
    let r3 = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--seen-ledger",
        ledger_path.to_str().unwrap(),
        "--update-seen-ledger",
        "--now-ms",
        &now_str,
    ]);
    assert_eq!(r3["anti_repetition_count"], 1);
    assert_eq!(r3["anti_repetition"][0]["min_exposures"], 3);
    assert_eq!(r3["anti_repetition"][0]["milestone_tier"], 3);

    // Exposure 4 -> still tier 3 -> deduplicated!
    push_exposure(now_ms - 40_000);
    let r4 = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--seen-ledger",
        ledger_path.to_str().unwrap(),
        "--update-seen-ledger",
        "--now-ms",
        &now_str,
    ]);
    assert_eq!(r4["anti_repetition_count"], 0);

    // Exposure 5 -> escalates to tier 5!
    push_exposure(now_ms - 20_000);
    let r5 = run_mine_json(&[
        "--db",
        db_path.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--seen-ledger",
        ledger_path.to_str().unwrap(),
        "--update-seen-ledger",
        "--now-ms",
        &now_str,
    ]);
    assert_eq!(r5["anti_repetition_count"], 1);
    assert_eq!(r5["anti_repetition"][0]["min_exposures"], 5);
    assert_eq!(r5["anti_repetition"][0]["milestone_tier"], 5);

    // mistake-mining/seen.json must remain untouched
    assert_eq!(fs::read_to_string(&mistake_seen_path).unwrap(), sentinel);
}

#[test]
fn gate7_determinism_zero_pii_archive_scanning_dirty_db_and_mq_wiring() {
    let tmp = TempDir::new().unwrap();
    let pack = pack_envelope(
        vec![make_simple_item(
            "det_1",
            "lp:gram.det",
            &[],
            Some("polite"),
            "N5",
            "でと",
        )],
        vec![],
    );
    let pack_path = tmp.path().join("pack.json");
    fs::write(&pack_path, serde_json::to_vec_pretty(&pack).unwrap()).unwrap();

    let data_dir = tmp.path().join("data");
    let archive_dir = data_dir.join("archive");
    fs::create_dir_all(&archive_dir).unwrap();
    let live_db = data_dir.join("learner.redb");
    let arch_db = archive_dir.join("learner-old.redb");

    let now_ms = 1_770_000_000_000_i64;
    {
        let arch = RedbEventStore::open(&arch_db).unwrap();
        commit_events(
            &arch,
            "secret-profile-arch",
            "secret-sess-arch",
            now_ms - 50_000,
            vec![
                LearnerEventPayload::PromptAssigned {
                    session_id: "secret-sess-arch".to_owned(),
                    prompt_id: "det_1".to_owned(),
                    target_lp_ids: vec!["lp:gram.det".to_owned()],
                    is_symbolic_fixture: true,
                },
                LearnerEventPayload::AttemptSubmitted {
                    session_id: "secret-sess-arch".to_owned(),
                    prompt_id: "det_1".to_owned(),
                    completed: false,
                    display_mask: journal_input("あやまりのにゅうりょく"),
                    evidence: vec![],
                },
            ],
        );
    }

    // Keep live_store open (dirty redb header) while running mine-play on live_db!
    let live_store = RedbEventStore::open(&live_db).unwrap();
    commit_events(
        &live_store,
        "secret-profile-live",
        "secret-sess-live",
        now_ms - 10_000,
        vec![
            LearnerEventPayload::PromptAssigned {
                session_id: "secret-sess-live".to_owned(),
                prompt_id: "det_1".to_owned(),
                target_lp_ids: vec!["lp:gram.det".to_owned()],
                is_symbolic_fixture: true,
            },
            LearnerEventPayload::FeedbackSubmitted {
                session_id: "secret-sess-live".to_owned(),
                prompt_id: "det_1".to_owned(),
                kind: "unseen_alt_challenge".to_owned(),
                ticket_id: "tkt_secret_live".to_owned(),
                evidence: vec![],
            },
        ],
    );
    let live_bytes_before = fs::read(&live_db).unwrap();

    let now_str = now_ms.to_string();
    let run1 = run_mine(&[
        "--db",
        live_db.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--now-ms",
        &now_str,
    ]);
    assert!(
        run1.status.success(),
        "{}",
        String::from_utf8_lossy(&run1.stderr)
    );
    let run2 = run_mine(&[
        "--db",
        live_db.to_str().unwrap(),
        "--pack",
        pack_path.to_str().unwrap(),
        "--now-ms",
        &now_str,
    ]);
    assert!(run2.status.success());
    assert_eq!(
        run1.stdout, run2.stdout,
        "mine-play with --now-ms must be 2x byte-identical"
    );

    let out_str = String::from_utf8(run1.stdout).unwrap();
    for forbidden in [
        "secret-profile-arch",
        "secret-profile-live",
        "secret-sess-arch",
        "secret-sess-live",
        "tkt_secret_live",
        ".redb",
        tmp.path().to_str().unwrap(),
    ] {
        assert!(
            !out_str.contains(forbidden),
            "forbidden PII/path `{forbidden}` leaked into output: {out_str}"
        );
    }

    let parsed: Value = serde_json::from_str(&out_str).unwrap();
    assert_eq!(parsed["profiles_scanned"], 2);
    assert_eq!(parsed["mistakes_summary"]["cluster_count"], 1);
    assert_eq!(parsed["mistakes_summary"]["total_rejects"], 1);

    assert_eq!(
        fs::read(&live_db).unwrap(),
        live_bytes_before,
        "live_db must remain untouched"
    );
    drop(live_store);

    // Verify --out refuses .redb and .git, and --enqueue-mq respects --min-batch / --flush
    let bad_out = tmp.path().join("bad.redb");
    assert!(
        !run_mine(&[
            "--db",
            live_db.to_str().unwrap(),
            "--pack",
            pack_path.to_str().unwrap(),
            "--out",
            bad_out.to_str().unwrap(),
            "--now-ms",
            &now_str,
        ])
        .status
        .success()
    );

    let mq_log = tmp.path().join("mqctl.log");
    let mock_mq = tmp.path().join("mock-mq.sh");
    fs::write(
        &mock_mq,
        format!("#!/bin/sh\nprintf '%s\\n' \"$*\" >> {}\n", mq_log.display()),
    )
    .unwrap();
    fs::set_permissions(&mock_mq, fs::Permissions::from_mode(0o755)).unwrap();

    let out_file = tmp.path().join("play-report.json");
    let mq_res = Command::new(kg_bin())
        .env("KOTOGRAM_MQCTL_BIN", &mock_mq)
        .args([
            "corpus",
            "mine-play",
            "--db",
            live_db.to_str().unwrap(),
            "--pack",
            pack_path.to_str().unwrap(),
            "--out",
            out_file.to_str().unwrap(),
            "--enqueue-mq",
            "kotogram/play-work",
            "--min-batch",
            "10",
            "--flush",
            "--now-ms",
            &now_str,
        ])
        .output()
        .unwrap();
    assert!(mq_res.status.success());
    assert!(out_file.is_file());
    let log_body = fs::read_to_string(&mq_log).unwrap();
    assert!(log_body.contains("add --key play-mining-"));
    assert!(log_body.contains("kotogram/play-work"));
    assert!(log_body.contains("kotogram-play-mine/v1"));
}
