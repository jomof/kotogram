#![forbid(unsafe_code)]

//! Integration tests for D20 Row 7 `CoreRpcSimBackend` (`kg-sim`).
//!
//! Strictly uses inline `symbolic_fixture` synthetic packs (`rubric_points = 0`)
//! with non-lexical kana syllables — zero authored Japanese prose.

use std::io::Cursor;
use std::path::PathBuf;

use kg_cli::kg_contracts::StudyActivityMode;
use kg_cli::kg_rpc::{
    parse_preview_pack_bytes, serve_stdio, AuthContext, CoreSessionEngine, RpcDispatcher,
    SystemClock, METHOD_SESSION_NEXT, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
};
use kg_sim::core_rpc_backend::{
    convert_with_input_engine, run_core_rpc_suite_loaded, run_stdio_roundtrip_check,
    CoreRpcSimBackend, CoreRpcSimConfig, CORE_RPC_EPISTEMIC_DISCLAIMER,
};
use kg_sim::privileged::{run_privileged_coverage, PrivilegedConfig};
use kg_sim::protocol::{
    PrivilegedOracle, RequestIdGen, RpcError, SessionNextResult, SessionRev, SimBackend, SimMode,
};
use kg_store::RedbEventStore;
use serde_json::{json, Value};
use tempfile::TempDir;

fn synthetic_row7_items() -> Vec<Value> {
    vec![
        json!({
            "id": "st:row7.root_a/intro",
            "target_lp": "lp:gram.row7_root_a",
            "band": "N5",
            "role": "intro",
            "is_tail": false,
            "explanation": "SYM_EXP_ROOT_A",
            "example": "\u{3071}\u{3074} \u{3077}\u{307A}\u{3002}",
            "prompt": "SYM_PROMPT_ROOT_A",
            "support": ["\u{4E00} (\u{3071}\u{3074})"],
            "hint": "SYM_HINT_ROOT_A",
            "answer": "\u{3071}\u{3074} \u{3077}\u{307A}\u{3002}",
            "slot_host_partials": [
                {
                    "slot_id": "s_host",
                    "host_surfaces": ["\u{3077}"],
                    "host_display": "\u{3077}"
                }
            ],
            "sentence_alternatives": [
                {
                    "id": "alt_root_a_fc",
                    "accepted_surfaces": ["\u{3071}\u{3074}\u{3077}\u{307A}\u{3002}"],
                    "slot_readings": ["\u{3071}\u{3074}", "\u{3077}\u{307A}"],
                    "canonical_display": "\u{3071}\u{3074}\u{3077}\u{307A}\u{3002}",
                    "probed_lps": ["lp:gram.row7_root_a"],
                    "is_alternate_only": false
                },
                {
                    "id": "alt_root_a_meaning_only",
                    "accepted_surfaces": ["\u{307D}\u{3071}\u{3077}\u{307A}\u{3002}"],
                    "slot_readings": ["\u{307D}\u{3071}", "\u{3077}\u{307A}"],
                    "canonical_display": "\u{307D}\u{3071}\u{3077}\u{307A}\u{3002}",
                    "probed_lps": [],
                    "is_alternate_only": true
                }
            ],
            "lattice": {
                "lattice_id": "sym:lat_row7_root_a",
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "\u{3002}",
                "slots": [
                    {
                        "id": "s_a",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "r_a",
                                "accepted_surfaces": ["\u{3071}\u{3074}"],
                                "canonical_display": "\u{3071}\u{3074}",
                                "probed_lps": ["lp:gram.row7_root_a"]
                            }
                        ]
                    },
                    {
                        "id": "s_host",
                        "display_order": 1,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "r_host",
                                "accepted_surfaces": ["\u{3077}\u{307A}"],
                                "canonical_display": "\u{3077}\u{307A}",
                                "probed_lps": ["lp:gram.row7_root_a"]
                            }
                        ]
                    }
                ],
                "ordering": [],
                "lp_bindings": [
                    {
                        "lp_id": "lp:gram.row7_root_a",
                        "required_slots": ["s_a", "s_host"],
                        "required_branch": {}
                    }
                ]
            }
        }),
        json!({
            "id": "st:row7.root_b/intro",
            "target_lp": "lp:lex.row7_root_b",
            "band": "N5",
            "role": "intro",
            "is_tail": false,
            "explanation": "SYM_EXP_ROOT_B",
            "example": "\u{306C}\u{306D}\u{3002}",
            "prompt": "SYM_PROMPT_ROOT_B",
            "support": [],
            "hint": "SYM_HINT_ROOT_B",
            "answer": "\u{306C}\u{306D}\u{3002}",
            "lattice": {
                "lattice_id": "sym:lat_row7_root_b",
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "\u{3002}",
                "slots": [
                    {
                        "id": "s_b",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "r_b",
                                "accepted_surfaces": ["\u{306C}\u{306D}"],
                                "canonical_display": "\u{306C}\u{306D}",
                                "probed_lps": ["lp:lex.row7_root_b"]
                            }
                        ]
                    }
                ],
                "ordering": [],
                "lp_bindings": [
                    {
                        "lp_id": "lp:lex.row7_root_b",
                        "required_slots": ["s_b"],
                        "required_branch": {}
                    }
                ]
            }
        }),
        json!({
            "id": "st:row7.nonroot_c/intro",
            "target_lp": "lp:gram.row7_nonroot_c",
            "band": "N4",
            "role": "intro",
            "is_tail": false,
            "prereq_lps": ["lp:gram.row7_root_a"],
            "explanation": "SYM_EXP_C",
            "example": "\u{307E}\u{307F}\u{3002}",
            "prompt": "SYM_PROMPT_C",
            "support": [],
            "hint": "SYM_HINT_C",
            "answer": "\u{307E}\u{307F}\u{3002}",
            "lattice": {
                "lattice_id": "sym:lat_row7_c",
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "\u{3002}",
                "slots": [
                    {
                        "id": "s_c",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "r_c",
                                "accepted_surfaces": ["\u{307E}\u{307F}"],
                                "canonical_display": "\u{307E}\u{307F}",
                                "probed_lps": ["lp:gram.row7_nonroot_c"]
                            }
                        ]
                    }
                ],
                "ordering": [],
                "lp_bindings": [
                    {
                        "lp_id": "lp:gram.row7_nonroot_c",
                        "required_slots": ["s_c"],
                        "required_branch": {}
                    }
                ]
            }
        }),
        json!({
            "id": "st:row7.tail_n1/intro",
            "target_lp": "lp:disc.row7_tail_n1",
            "band": "N1",
            "role": "intro",
            "is_tail": true,
            "prereq_lps": ["lp:gram.row7_root_a"],
            "explanation": "SYM_EXP_TAIL",
            "example": "\u{3089}\u{308A}\u{3002}",
            "prompt": "SYM_PROMPT_TAIL",
            "support": [],
            "hint": "SYM_HINT_TAIL",
            "answer": "\u{3089}\u{308A}\u{3002}",
            "lattice": {
                "lattice_id": "sym:lat_row7_tail",
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "\u{3002}",
                "slots": [
                    {
                        "id": "s_t",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "r_t",
                                "accepted_surfaces": ["\u{3089}\u{308A}"],
                                "canonical_display": "\u{3089}\u{308A}",
                                "probed_lps": ["lp:disc.row7_tail_n1"]
                            }
                        ]
                    }
                ],
                "ordering": [],
                "lp_bindings": [
                    {
                        "lp_id": "lp:disc.row7_tail_n1",
                        "required_slots": ["s_t"],
                        "required_branch": {}
                    }
                ]
            }
        }),
        json!({
            "id": "st:row7.tail_v/intro",
            "target_lp": "lp:lex.row7_tail_v",
            "band": "N1",
            "role": "intro",
            "is_tail": true,
            "prereq_lps": ["lp:gram.row7_root_a"],
            "explanation": "SYM_EXP_TAIL_V",
            "example": "\u{308F}\u{3092}\u{3002}",
            "prompt": "SYM_PROMPT_TAIL_V",
            "support": [],
            "hint": "SYM_HINT_TAIL_V",
            "answer": "\u{308F}\u{3092}\u{3002}",
            "lattice": {
                "lattice_id": "sym:lat_row7_tail_v",
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "\u{3002}",
                "slots": [
                    {
                        "id": "s_tv",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "r_tv",
                                "accepted_surfaces": ["\u{308F}\u{3092}"],
                                "canonical_display": "\u{308F}\u{3092}",
                                "probed_lps": ["lp:lex.row7_tail_v"]
                            }
                        ]
                    }
                ],
                "ordering": [],
                "lp_bindings": [
                    {
                        "lp_id": "lp:lex.row7_tail_v",
                        "required_slots": ["s_tv"],
                        "required_branch": {}
                    }
                ]
            }
        }),
    ]
}

fn synthetic_row7_pack() -> Value {
    json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
            "preview": "SYM_PREVIEW",
            "teach": "SYM_TEACH",
            "example": "SYM_EXAMPLE",
            "practice": "SYM_PRACTICE",
            "so_far": "SYM_SO_FAR",
            "more_needed": "[SYM_MORE]",
            "placed": "SYM_PLACED",
            "not_placed": "SYM_NOT_PLACED",
            "duplicate": "SYM_DUP",
            "bind": "SYM_BIND",
            "register_mismatch": "SYM_REG_MISMATCH",
            "order": "SYM_ORDER",
            "complete": "SYM_COMPLETE",
            "hint": "SYM_HINT",
            "answer": "SYM_ANSWER",
            "challenge": "SYM_CHALLENGE",
            "actions": "SYM_ACTIONS",
            "continue": "SYM_CONTINUE",
            "stop": "SYM_STOP",
            "again": "SYM_AGAIN",
            "saved": "SYM_SAVED",
            "review": "SYM_REVIEW"
        },
        "items": synthetic_row7_items(),
        "vocab_items": [
            {
                "vocab_item_id": "vocab:lex.row7_root_b",
                "lp_id": "lp:lex.row7_root_b",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "SYM_VOCAB_PROMPT_B",
                "required_register": null,
                "accepted_surfaces": ["\u{306C}\u{306D}"],
                "canonical_display": "\u{306C}\u{306D}",
                "canonical_reading": "\u{306C}\u{306D}",
                "accepted_readings": ["\u{306C}\u{306D}"],
                "hint_cues": ["SYM_VOCAB_HINT_B"],
                "confusables": [],
                "is_holdout": false,
                "is_root": true,
                "is_tail": false
            },
            {
                "vocab_item_id": "vocab:lex.row7_tail_v",
                "lp_id": "lp:lex.row7_tail_v",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N1",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "SYM_VOCAB_PROMPT_TAIL",
                "required_register": null,
                "accepted_surfaces": ["\u{308F}\u{3092}"],
                "canonical_display": "\u{308F}\u{3092}",
                "canonical_reading": "\u{308F}\u{3092}",
                "accepted_readings": ["\u{308F}\u{3092}"],
                "hint_cues": ["SYM_VOCAB_HINT_TAIL"],
                "confusables": [],
                "is_holdout": false,
                "is_root": false,
                "is_tail": true
            }
        ]
    })
}

fn find_kg_binary() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let target_debug = exe.parent()?.parent()?;
    let candidate = target_debug.join("kg");
    candidate.is_file().then_some(candidate)
}

#[test]
fn core_rpc_frozen_offline_privileged_and_blind_cover_sentences_alts_and_vocab() {
    let bytes = serde_json::to_vec(&synthetic_row7_pack()).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).expect("parse synthetic row7 pack");
    let seeds = [1, 2, 3, 4, 5];

    for activity in [
        StudyActivityMode::SentenceProduction,
        StudyActivityMode::VocabStandalone,
        StudyActivityMode::MixedInterleaved,
    ] {
        let report_a =
            run_core_rpc_suite_loaded(&loaded, &[SimMode::FrozenOffline], activity, &seeds, 35, 1)
                .expect("run core rpc suite");
        let report_b =
            run_core_rpc_suite_loaded(&loaded, &[SimMode::FrozenOffline], activity, &seeds, 35, 1)
                .expect("run deterministic repeat");

        assert_eq!(report_a.schema, "kg-sim-core-rpc-report/v1");
        assert_eq!(report_a.rubric_points, 0);
        assert_eq!(report_a.epistemic_disclaimer, CORE_RPC_EPISTEMIC_DISCLAIMER);
        assert!(
            report_a.summary.privileged_all_completed,
            "activity={activity:?} privileged runs failed: {:?}",
            report_a.privileged_runs
        );
        assert!(
            report_a.summary.blind_all_completed,
            "activity={activity:?} blind runs failed: {:?}",
            report_a.blind_runs
        );
        assert!(
            report_a.summary.all_no_idle_ok,
            "activity={activity:?} unexpected idle: {:?}",
            report_a.blind_runs
        );
        assert!(
            report_a.summary.all_tail_starvation_ok,
            "activity={activity:?} tail starvation: {:?}",
            report_a.privileged_runs
        );
        assert_eq!(report_a.summary.deadlock_count, 0);
        assert!(report_a.summary.total_romaji_keystrokes > 0);
        assert_eq!(report_a.summary.total_direct_non_ascii_chars, 0);

        for run in &report_a.privileged_runs {
            assert_eq!(run.durable_lps, run.total_lps);
            assert_eq!(run.tail_durable, run.tail_total);
        }

        let json_a = serde_json::to_string(&report_a).unwrap();
        let json_b = serde_json::to_string(&report_b).unwrap();
        assert_eq!(json_a, json_b, "reports must be 2x byte-identical");
    }
}

#[test]
fn core_rpc_corpus_growth_holds_back_non_root_enqueues_and_promotes() {
    let bytes = serde_json::to_vec(&synthetic_row7_pack()).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).expect("parse synthetic row7 pack");

    let report = run_core_rpc_suite_loaded(
        &loaded,
        &[SimMode::CorpusGrowth],
        StudyActivityMode::MixedInterleaved,
        &[1, 2],
        35,
        1,
    )
    .expect("run corpus growth suite");

    assert!(
        report.summary.privileged_all_completed,
        "privileged growth failed: {:?}",
        report.privileged_runs
    );
    assert!(
        report.summary.blind_all_completed,
        "blind growth failed: {:?}",
        report.blind_runs
    );
    assert!(report.summary.all_no_idle_ok);
    assert!(
        report.summary.all_tail_starvation_ok,
        "tail starvation failed: {:?}",
        report.privileged_runs
    );
    for run in &report.privileged_runs {
        assert_eq!(run.durable_lps, run.total_lps);
        assert!(
            run.corpus_tickets_enqueued > 0,
            "expected generation tickets enqueued: {run:?}"
        );
        assert_eq!(
            run.corpus_tickets_enqueued, run.corpus_tickets_promoted,
            "all enqueued tickets must promote"
        );
        assert!(
            run.corpus_fallback_serves > 0,
            "expected non-blocking fallback serve while ticket pending"
        );
        assert!(run.corpus_snapshot_version > 1);
    }
}

#[test]
fn core_rpc_blind_prompt_view_never_leaks_answers_or_internal_ids() {
    let bytes = serde_json::to_vec(&synthetic_row7_pack()).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).expect("parse synthetic row7 pack");
    let store = RedbEventStore::in_memory().unwrap();
    let mut backend = CoreRpcSimBackend::from_loaded_pack(
        loaded,
        store,
        CoreRpcSimConfig::blind(
            1,
            SimMode::FrozenOffline,
            StudyActivityMode::MixedInterleaved,
        ),
    )
    .unwrap();

    let mut ids = RequestIdGen::new(77);
    let mut rev = SessionRev(0);
    for _ in 0..4 {
        let (nr, res) = backend.session_next(&ids.next_id(), rev).unwrap();
        rev = nr;
        if let SessionNextResult::Prompt(view) = res {
            let serialized = format!("{view:?}");
            for secret in [
                "lp:gram.",
                "lp:lex.",
                "lp:disc.",
                "st:row7.",
                "vocab:lex.",
                "SYM_HINT_",
            ] {
                assert!(
                    !serialized.contains(secret),
                    "BlindPromptView leaked `{secret}`: {serialized}"
                );
            }
            let oracle = backend.oracle_snapshot();
            for ans in oracle.active_optimal_inputs {
                let (_, fb) = backend.attempt_submit(&ids.next_id(), rev, &ans).unwrap();
                rev = SessionRev(rev.0 + 1);
                if fb.completed {
                    break;
                }
            }
        }
    }
}

#[test]
fn core_rpc_stdio_child_process_roundtrip() {
    let bytes = serde_json::to_vec(&synthetic_row7_pack()).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).expect("parse synthetic row7 pack");

    // 1. In-process `serve_stdio` NDJSON round-trip covering SentenceAlternative + Vocab + Resume.
    let engine = CoreSessionEngine::from_preview_pack_with_seed(loaded.clone(), 1)
        .unwrap()
        .with_input_converter(convert_with_input_engine);
    let store = RedbEventStore::in_memory().unwrap();
    let dispatcher = RpcDispatcher::new(store, engine, SystemClock).with_admin_inspector(true);
    let auth = AuthContext::new("sim-stdio");

    let mut ids = RequestIdGen::new(99);
    let requests = vec![
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": METHOD_SESSION_SET_MODE,
            "params": {
                "request_id": ids.next_id().0,
                "session_rev": 0,
                "session_id": "stdio-s1",
                "activity_mode": "sentence_production"
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": METHOD_SESSION_NEXT,
            "params": {
                "request_id": ids.next_id().0,
                "session_rev": 1,
                "session_id": "stdio-s1",
                "mode": "practice"
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": METHOD_SESSION_RESUME,
            "params": { "session_id": "stdio-s1" }
        }),
    ];
    let mut input_bytes = Vec::new();
    for line in &requests {
        input_bytes.extend_from_slice(serde_json::to_string(line).unwrap().as_bytes());
        input_bytes.push(b'\n');
    }
    let mut out_bytes = Vec::new();
    serve_stdio(&dispatcher, &auth, Cursor::new(input_bytes), &mut out_bytes).unwrap();
    let out_str = String::from_utf8(out_bytes).unwrap();
    let responses: Vec<Value> = out_str
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(responses.len(), 3);
    assert!(
        responses.iter().all(|r| r["error"].is_null()),
        "stdio error responses: {responses:?}"
    );
    assert!(
        !responses[2]["result"]["active_prompt"].is_null(),
        "resume missing active_prompt: {:?}",
        responses[2]
    );

    // 2. If the `kg` binary is present in the target dir, also run the real OS pipe child check.
    if let Some(kg_bin) = find_kg_binary() {
        let dir = TempDir::new().unwrap();
        let pack_path = dir.path().join("row7-pack.json");
        std::fs::write(&pack_path, &bytes).unwrap();
        let stdio_report = run_stdio_roundtrip_check(&kg_bin, &pack_path)
            .expect("kg rpc --engine core --pack stdio child roundtrip");
        assert!(stdio_report.passed, "stdio check failed: {stdio_report:?}");
        assert_eq!(stdio_report.sentence_turns_completed, 1);
        assert_eq!(stdio_report.vocab_turns_completed, 1);
        assert!(stdio_report.resume_verified);
    }
}

#[test]
fn core_rpc_tail_starvation_and_idempotency_checks() {
    let bytes = serde_json::to_vec(&synthetic_row7_pack()).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).expect("parse synthetic row7 pack");

    // 1. Stale SessionRev is rejected fail-closed, and strict lag bound catches lag > 0.
    let mut cfg = CoreRpcSimConfig::privileged(
        1,
        SimMode::FrozenOffline,
        StudyActivityMode::SentenceProduction,
    );
    cfg.max_tail_peer_lag = 0;
    let store = RedbEventStore::in_memory().unwrap();
    let mut backend = CoreRpcSimBackend::from_loaded_pack(loaded, store, cfg).unwrap();

    let mut ids = RequestIdGen::new(1234);
    let r1 = ids.next_id();
    let err = backend.session_next(&r1, SessionRev(99)).unwrap_err();
    assert!(matches!(err, RpcError::StaleSessionRev { .. }));

    let cov_cfg = PrivilegedConfig::new("row7-strict-lag", SimMode::FrozenOffline, 1);
    let tel = run_privileged_coverage(&mut backend, &cov_cfg);
    assert!(tel.completed);
    let tail = backend.tail_metrics(true);
    assert_eq!(tail.tail_unadmitted_count, 0);
    // At least 1 non-tail LP (`root_b` or `nonroot_c`) is admitted while `tail_n1` waits,
    // proving the quantitative lag detector fires when the threshold is tightened to 0.
    assert!(!tail.tail_starvation_ok);
    assert!(tail.max_consecutive_non_tail_while_tail_unlocked > 0);
    assert!(tail.tail_starved_past_lag_count > 0);

    // 2. Passing run verifies tail_starved_past_lag_count == 0 when lag bound is satisfied.
    let loaded_ok = parse_preview_pack_bytes(&bytes).expect("parse synthetic row7 pack");
    let mut cfg_ok = CoreRpcSimConfig::privileged(
        1,
        SimMode::FrozenOffline,
        StudyActivityMode::SentenceProduction,
    );
    cfg_ok.max_tail_peer_lag = 4;
    let store_ok = RedbEventStore::in_memory().unwrap();
    let mut backend_ok = CoreRpcSimBackend::from_loaded_pack(loaded_ok, store_ok, cfg_ok).unwrap();
    let cov_ok = PrivilegedConfig::new("row7-ok-lag", SimMode::FrozenOffline, 1);
    let tel_ok = run_privileged_coverage(&mut backend_ok, &cov_ok);
    assert!(tel_ok.completed);
    let tail_ok = backend_ok.tail_metrics(true);
    assert_eq!(tail_ok.tail_starved_past_lag_count, 0);
    assert!(tail_ok.tail_starvation_ok);
}

#[test]
fn core_rpc_diagnose_blockers_reports_prereq_any_of_and_untaught_in_pack_support() {
    let mut pack = synthetic_row7_pack();
    let items = pack["items"].as_array_mut().unwrap();
    let base_lattice = items[0]["lattice"].clone();

    // 1. Item blocked on an external LP missing from the pack.
    items.push(json!({
        "id": "st:row7.blocked_ext/intro",
        "target_lp": "lp:gram.blocked_ext",
        "band": "N5",
        "role": "intro",
        "is_tail": false,
        "support_lps": ["lp:lex.external_missing"],
        "explanation": "SYM_EXP_BEXT",
        "example": "\u{3071}\u{3074} \u{3077}\u{307A}\u{3002}",
        "prompt": "SYM_PROMPT_BEXT",
        "support": ["\u{4E00} (\u{3071}\u{3074})"],
        "hint": "SYM_HINT_BEXT",
        "answer": "\u{3071}\u{3074} \u{3077}\u{307A}\u{3002}",
        "lattice": base_lattice
    }));
    // 2. Item blocked on an untaught in-pack support LP (`lp:gram.blocked_ext`).
    items.push(json!({
        "id": "st:row7.blocked_inpack/intro",
        "target_lp": "lp:gram.blocked_inpack_sup",
        "band": "N5",
        "role": "intro",
        "is_tail": false,
        "support_lps": ["lp:gram.blocked_ext"],
        "explanation": "SYM_EXP_BINP",
        "example": "\u{3071}\u{3074} \u{3077}\u{307A}\u{3002}",
        "prompt": "SYM_PROMPT_BINP",
        "support": ["\u{4E00} (\u{3071}\u{3074})"],
        "hint": "SYM_HINT_BINP",
        "answer": "\u{3071}\u{3074} \u{3077}\u{307A}\u{3002}",
        "lattice": base_lattice
    }));
    // 3. Item blocked on `prereq_any_of` (`lp:gram.blocked_ext`).
    items.push(json!({
        "id": "st:row7.blocked_prereq_any/intro",
        "target_lp": "lp:gram.blocked_prereq_any",
        "band": "N5",
        "role": "intro",
        "is_tail": false,
        "prereq_any_of": [["lp:gram.blocked_ext"]],
        "explanation": "SYM_EXP_BANY",
        "example": "\u{3071}\u{3074} \u{3077}\u{307A}\u{3002}",
        "prompt": "SYM_PROMPT_BANY",
        "support": ["\u{4E00} (\u{3071}\u{3074})"],
        "hint": "SYM_HINT_BANY",
        "answer": "\u{3071}\u{3074} \u{3077}\u{307A}\u{3002}",
        "lattice": base_lattice
    }));

    let bytes = serde_json::to_vec(&pack).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).expect("parse blocker test pack");
    let backend = CoreRpcSimBackend::from_loaded_pack(
        loaded,
        RedbEventStore::in_memory().unwrap(),
        CoreRpcSimConfig::privileged(
            1,
            SimMode::FrozenOffline,
            StudyActivityMode::SentenceProduction,
        ),
    )
    .unwrap();

    let diagnoses = backend.diagnose_blockers();
    let by_lp: std::collections::BTreeMap<&str, &kg_sim::protocol::BlockerDiagnosis> =
        diagnoses.iter().map(|d| (d.lp_id.0.as_str(), d)).collect();

    assert_eq!(by_lp["lp:gram.blocked_ext"].reason, "missing_support_lp");
    assert!(by_lp["lp:gram.blocked_ext"]
        .related_lps
        .iter()
        .any(|lp| lp.0 == "lp:lex.external_missing"));

    assert_eq!(
        by_lp["lp:gram.blocked_inpack_sup"].reason,
        "untaught_support_lp"
    );
    assert!(by_lp["lp:gram.blocked_inpack_sup"]
        .related_lps
        .iter()
        .any(|lp| lp.0 == "lp:gram.blocked_ext"));

    assert_eq!(by_lp["lp:gram.blocked_prereq_any"].reason, "missing_prereq");
    assert!(by_lp["lp:gram.blocked_prereq_any"]
        .related_lps
        .iter()
        .any(|lp| lp.0 == "lp:gram.blocked_ext"));

    assert_eq!(
        by_lp["lp:gram.row7_root_a"].reason,
        "target_lp_not_yet_durable"
    );
}
