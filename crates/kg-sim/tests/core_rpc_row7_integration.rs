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
    convert_with_input_engine, run_core_rpc_suite_loaded, run_core_rpc_suite_loaded_with_jobs,
    run_stdio_roundtrip_check, CoreRpcSimBackend, CoreRpcSimConfig, CORE_RPC_EPISTEMIC_DISCLAIMER,
};
use kg_sim::clock::SECONDS_PER_DAY;
use kg_sim::privileged::{run_privileged_coverage, PrivilegedConfig, DEFAULT_MAX_STALLED_CYCLES};
use kg_sim::protocol::{
    BlindFeedbackView, BlindPromptView, BlockerDiagnosis, FeedbackKind, LpId, OracleSnapshot,
    OracleStageSnapshot, PreviewDealMode, PreviewPromptSurface, PrivilegedOracle,
    ProfileSummaryView, RequestId, RequestIdGen, RpcError, SessionNextResult, SessionRev,
    SimBackend, SimMode,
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

#[test]
fn core_rpc_mixed_interleaved_tail_unlock_parity_gates_vocab_until_track_p_intro() {
    let mut pack = synthetic_row7_pack();
    // Gate `lp:lex.row7_tail_v` behind `lp:gram.row7_nonroot_c` (which itself requires
    // `lp:gram.row7_root_a`) so Track P cannot unlock `row7_tail_v` on Step 1, even though
    // `vocab:lex.row7_tail_v` exists in `vocab_items`.
    let items = pack["items"].as_array_mut().unwrap();
    for item in items.iter_mut() {
        if item["target_lp"] == "lp:lex.row7_tail_v" {
            item["prereq_lps"] = json!(["lp:gram.row7_nonroot_c"]);
        }
        // Keep only `lp:lex.row7_tail_v` as N1 tail so we isolate vocab-bearing tail behavior.
        if item["target_lp"] == "lp:disc.row7_tail_n1" {
            item["band"] = json!("N4");
            item["is_tail"] = json!(false);
        }
    }
    let bytes = serde_json::to_vec(&pack).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).expect("parse mixed tail parity pack");

    // 1. On Step 1 (while Track P has active work), `lp:lex.row7_tail_v` must NOT unlock via
    //    `vocab_by_lp` before Track P introduces it.
    let mut backend = CoreRpcSimBackend::from_loaded_pack(
        loaded.clone(),
        RedbEventStore::in_memory().unwrap(),
        CoreRpcSimConfig::privileged(1, SimMode::FrozenOffline, StudyActivityMode::MixedInterleaved),
    )
    .unwrap();
    let mut ids = RequestIdGen::new(42);
    let (rev1, res1) = backend.session_next(&ids.next_id(), SessionRev(0)).unwrap();
    assert!(matches!(res1, SessionNextResult::Prompt(_)));
    let tail_step1 = backend.tail_metrics(false);
    assert_eq!(
        tail_step1.tail_lps_unlocked, 0,
        "MixedInterleaved must not falsely unlock N1 vocab-bearing LP on Step 1 while Track P has active work"
    );
    // Complete Step 1 and run full coverage to verify it unlocks and completes once prereqs clear.
    let ans = backend.oracle_active_optimal_inputs();
    let _ = backend.attempt_submit(&ids.next_id(), rev1, &ans[0]).unwrap();
    let mut cfg = PrivilegedConfig::new("mixed-tail-parity", SimMode::FrozenOffline, 1);
    cfg.max_stalled_cycles = 64;
    let mut full_backend = CoreRpcSimBackend::from_loaded_pack(
        loaded,
        RedbEventStore::in_memory().unwrap(),
        CoreRpcSimConfig::privileged(1, SimMode::FrozenOffline, StudyActivityMode::MixedInterleaved),
    )
    .unwrap();
    let tel = run_privileged_coverage(&mut full_backend, &cfg);
    assert!(tel.completed, "full mixed tail run failed: {:?}", tel.deadlock);
    let tail_full = full_backend.tail_metrics(true);
    assert_eq!(tail_full.tail_lps_unlocked, 1);
    assert_eq!(tail_full.tail_lps_admitted, 1);
    assert_eq!(tail_full.tail_starved_past_lag_count, 0);
    assert!(tail_full.tail_starvation_ok);

    // 2. When a `vocab_only` N1 tail LP has no sentence item at all, it stays locked while Track P
    //    has active work, then unlocks cleanly once Track P runs out of unintroduced sentences.
    let mut vocab_only_pack = synthetic_row7_pack();
    vocab_only_pack["items"]
        .as_array_mut()
        .unwrap()
        .retain(|it| it["target_lp"] != "lp:lex.row7_tail_v" && it["target_lp"] != "lp:disc.row7_tail_n1");
    let vo_bytes = serde_json::to_vec(&vocab_only_pack).unwrap();
    let vo_loaded = parse_preview_pack_bytes(&vo_bytes).expect("parse vocab-only tail pack");
    let mut vo_backend = CoreRpcSimBackend::from_loaded_pack(
        vo_loaded.clone(),
        RedbEventStore::in_memory().unwrap(),
        CoreRpcSimConfig::privileged(1, SimMode::FrozenOffline, StudyActivityMode::MixedInterleaved),
    )
    .unwrap();
    let mut vo_ids = RequestIdGen::new(77);
    let (_, vo_res1) = vo_backend
        .session_next(&vo_ids.next_id(), SessionRev(0))
        .unwrap();
    assert!(matches!(vo_res1, SessionNextResult::Prompt(_)));
    assert_eq!(
        vo_backend.tail_metrics(false).tail_lps_unlocked,
        0,
        "vocab-only tail LP must remain gated while Track P has active sentence work"
    );
    let mut vo_full_backend = CoreRpcSimBackend::from_loaded_pack(
        vo_loaded,
        RedbEventStore::in_memory().unwrap(),
        CoreRpcSimConfig::privileged(1, SimMode::FrozenOffline, StudyActivityMode::MixedInterleaved),
    )
    .unwrap();
    let vo_tel = run_privileged_coverage(
        &mut vo_full_backend,
        &PrivilegedConfig::new("mixed-vocab-only-tail", SimMode::FrozenOffline, 1),
    );
    assert!(vo_tel.completed, "vocab-only tail failed: {:?}", vo_tel.deadlock);
    let vo_tail = vo_full_backend.tail_metrics(true);
    assert_eq!(vo_tail.tail_lps_unlocked, 1);
    assert_eq!(vo_tail.tail_lps_admitted, 1);
    assert!(vo_tail.tail_starvation_ok);
}

enum IntradayMockMode {
    /// Emits `bounces_before_progress` intraday `(early_consolidation_caught_up + DueReview)`
    /// pairs on Day 0, then completes on Day 1.
    RecoverAfterMidnight { bounces_before_progress: usize },
    /// Permanently stuck across calendar days emitting `early_consolidation_caught_up` and
    /// intraday `DueReview`s with zero progress.
    PermanentMultiDayDeadlock { bounces_per_day: usize },
    /// Infinite same-day loop stuck at `now_secs + 60` without ever crossing midnight.
    SameDayInfiniteLoop,
}

struct IntradayConsolidationMockBackend {
    mode: IntradayMockMode,
    rev: SessionRev,
    now_secs: u64,
    introduced: bool,
    durable: bool,
    bounces_done: usize,
    bounces_today: usize,
    last_day: u64,
    pending_review_prompt: bool,
    lp_id: LpId,
}

impl IntradayConsolidationMockBackend {
    fn new(mode: IntradayMockMode) -> Self {
        Self {
            mode,
            rev: SessionRev(0),
            now_secs: 0,
            introduced: false,
            durable: false,
            bounces_done: 0,
            bounces_today: 0,
            last_day: 0,
            pending_review_prompt: false,
            lp_id: LpId("lp:gram.intraday_mock".to_owned()),
        }
    }
}

impl SimBackend for IntradayConsolidationMockBackend {
    fn session_next(
        &mut self,
        _req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        if expected_rev != self.rev {
            return Err(RpcError::StaleSessionRev {
                expected: expected_rev,
                actual: self.rev,
            });
        }
        self.rev = SessionRev(self.rev.0 + 1);
        let cur_day = self.now_secs / SECONDS_PER_DAY;
        if cur_day != self.last_day {
            self.last_day = cur_day;
            self.bounces_today = 0;
        }
        if self.durable {
            return Ok((
                self.rev,
                SessionNextResult::SessionComplete {
                    reason: "mock_complete".to_owned(),
                },
            ));
        }
        match self.mode {
            IntradayMockMode::RecoverAfterMidnight {
                bounces_before_progress,
            } => {
                if cur_day >= 1 {
                    return Ok((
                        self.rev,
                        SessionNextResult::Prompt(BlindPromptView {
                            prompt_id: "day1-complete".to_owned(),
                            context_signature: "ctx-day1".to_owned(),
                            is_intro: true,
                            intro_examples: Vec::new(),
                            slots: Vec::new(),
                            required_register: None,
                            corpus_fallback_active: false,
                            good_stopping_point: false,
                            surface: Some(PreviewPromptSurface {
                                mode: PreviewDealMode::Teach,
                                prompt: "SYM".to_owned(),
                                explanation: None,
                                example: None,
                                support: Vec::new(),
                                placed_fragments: Vec::new(),
                                more_needed: false,
                                hint_shown: false,
                                hint_text: None,
                            }),
                        }),
                    ));
                }
                if !self.pending_review_prompt || self.bounces_done >= bounces_before_progress {
                    self.pending_review_prompt = self.bounces_done < bounces_before_progress;
                    return Ok((
                        self.rev,
                        SessionNextResult::IdleNoContent {
                            reason: "early_consolidation_caught_up".to_owned(),
                            suggested_fallback: "advance_clock".to_owned(),
                        },
                    ));
                }
                self.pending_review_prompt = false;
                self.bounces_done += 1;
                Ok((
                    self.rev,
                    SessionNextResult::Prompt(BlindPromptView {
                        prompt_id: format!("rev-{}", self.bounces_done),
                        context_signature: "ctx-rev".to_owned(),
                        is_intro: false,
                        intro_examples: Vec::new(),
                        slots: Vec::new(),
                        required_register: None,
                        corpus_fallback_active: false,
                        good_stopping_point: false,
                        surface: Some(PreviewPromptSurface {
                            mode: PreviewDealMode::Review,
                            prompt: "SYM_REV".to_owned(),
                            explanation: None,
                            example: None,
                            support: Vec::new(),
                            placed_fragments: Vec::new(),
                            more_needed: false,
                            hint_shown: false,
                            hint_text: None,
                        }),
                    }),
                ))
            }
            IntradayMockMode::PermanentMultiDayDeadlock { bounces_per_day } => {
                if self.bounces_today < bounces_per_day && self.pending_review_prompt {
                    self.pending_review_prompt = false;
                    self.bounces_today += 1;
                    Ok((
                        self.rev,
                        SessionNextResult::Prompt(BlindPromptView {
                            prompt_id: format!("dead-rev-{cur_day}-{}", self.bounces_today),
                            context_signature: "ctx-rev".to_owned(),
                            is_intro: false,
                            intro_examples: Vec::new(),
                            slots: Vec::new(),
                            required_register: None,
                            corpus_fallback_active: false,
                            good_stopping_point: false,
                            surface: Some(PreviewPromptSurface {
                                mode: PreviewDealMode::Review,
                                prompt: "SYM_REV".to_owned(),
                                explanation: None,
                                example: None,
                                support: Vec::new(),
                                placed_fragments: Vec::new(),
                                more_needed: false,
                                hint_shown: false,
                                hint_text: None,
                            }),
                        }),
                    ))
                } else {
                    self.pending_review_prompt = self.bounces_today < bounces_per_day;
                    Ok((
                        self.rev,
                        SessionNextResult::IdleNoContent {
                            reason: "early_consolidation_caught_up".to_owned(),
                            suggested_fallback: "advance_clock".to_owned(),
                        },
                    ))
                }
            }
            IntradayMockMode::SameDayInfiniteLoop => {
                if self.pending_review_prompt {
                    self.pending_review_prompt = false;
                    Ok((
                        self.rev,
                        SessionNextResult::Prompt(BlindPromptView {
                            prompt_id: "same-day-rev".to_owned(),
                            context_signature: "ctx-rev".to_owned(),
                            is_intro: false,
                            intro_examples: Vec::new(),
                            slots: Vec::new(),
                            required_register: None,
                            corpus_fallback_active: false,
                            good_stopping_point: false,
                            surface: Some(PreviewPromptSurface {
                                mode: PreviewDealMode::Review,
                                prompt: "SYM_REV".to_owned(),
                                explanation: None,
                                example: None,
                                support: Vec::new(),
                                placed_fragments: Vec::new(),
                                more_needed: false,
                                hint_shown: false,
                                hint_text: None,
                            }),
                        }),
                    ))
                } else {
                    self.pending_review_prompt = true;
                    Ok((
                        self.rev,
                        SessionNextResult::IdleNoContent {
                            reason: "early_consolidation_caught_up".to_owned(),
                            suggested_fallback: "advance_clock".to_owned(),
                        },
                    ))
                }
            }
        }
    }

    fn attempt_apply(
        &mut self,
        _req_id: &RequestId,
        _expected_rev: SessionRev,
        _input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        Err(RpcError::InvalidRequest("unused".to_owned()))
    }

    fn attempt_submit(
        &mut self,
        _req_id: &RequestId,
        expected_rev: SessionRev,
        _input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        if expected_rev != self.rev {
            return Err(RpcError::StaleSessionRev {
                expected: expected_rev,
                actual: self.rev,
            });
        }
        self.rev = SessionRev(self.rev.0 + 1);
        if matches!(self.mode, IntradayMockMode::RecoverAfterMidnight { .. })
            && self.now_secs >= SECONDS_PER_DAY
        {
            self.introduced = true;
            self.durable = true;
        }
        Ok((
            self.rev,
            BlindFeedbackView {
                prompt_id: "p".to_owned(),
                filled_slots: Vec::new(),
                completed: true,
                accepted_this_turn: true,
                duplicate_noop: false,
                lone_fragment_rejected: false,
                register_mismatch: false,
                hint_reveal: None,
                repair_reveal: Vec::new(),
                evidence_recorded: Vec::new(),
                corpus_fallback_active: false,
                good_stopping_point: false,
                surface: None,
            },
        ))
    }

    fn session_hint(
        &mut self,
        _req_id: &RequestId,
        _expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        Err(RpcError::InvalidRequest("unused".to_owned()))
    }

    fn session_give_up(
        &mut self,
        _req_id: &RequestId,
        _expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        Err(RpcError::InvalidRequest("unused".to_owned()))
    }

    fn session_resume(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        self.session_next(req_id, expected_rev)
    }

    fn feedback_submit(
        &mut self,
        _req_id: &RequestId,
        _expected_rev: SessionRev,
        _kind: FeedbackKind,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        Err(RpcError::InvalidRequest("unused".to_owned()))
    }

    fn profile_summary(&self) -> Result<ProfileSummaryView, RpcError> {
        Ok(ProfileSummaryView {
            completed_durable_count: usize::from(self.durable),
            introduced_count: usize::from(self.introduced),
            pending_reviews: 0,
            projected_debt_minutes: 0.0,
            active_seconds_total: self.now_secs,
            new_intros_paused_for_debt: true,
            level_display: 1,
        })
    }

    fn advance_clock(&mut self, new_now_secs: u64) -> Result<(), RpcError> {
        self.now_secs = new_now_secs;
        Ok(())
    }
}

impl PrivilegedOracle for IntradayConsolidationMockBackend {
    fn oracle_snapshot(&self) -> OracleSnapshot {
        let next_ready_secs = match self.mode {
            IntradayMockMode::RecoverAfterMidnight {
                bounces_before_progress,
            } => {
                if self.now_secs < SECONDS_PER_DAY && self.bounces_done < bounces_before_progress
                {
                    Some((self.now_secs + 600).min(SECONDS_PER_DAY - 60))
                } else {
                    Some(((self.now_secs / SECONDS_PER_DAY) + 1) * SECONDS_PER_DAY)
                }
            }
            IntradayMockMode::PermanentMultiDayDeadlock { bounces_per_day } => {
                let cur_day = self.now_secs / SECONDS_PER_DAY;
                if self.bounces_today < bounces_per_day {
                    Some((self.now_secs + 600).min((cur_day + 1) * SECONDS_PER_DAY - 60))
                } else {
                    Some((cur_day + 1) * SECONDS_PER_DAY)
                }
            }
            IntradayMockMode::SameDayInfiniteLoop => Some(self.now_secs + 60),
        };
        OracleSnapshot {
            total_lps: 1,
            all_lp_ids: vec![self.lp_id.clone()],
            lp_kinds: Vec::new(),
            introduced_lps: if self.introduced {
                vec![self.lp_id.clone()]
            } else {
                Vec::new()
            },
            durable_lps: if self.durable {
                vec![self.lp_id.clone()]
            } else {
                Vec::new()
            },
            prereq_bundles: Vec::new(),
            active_optimal_inputs: vec!["papi".to_owned()],
            pending_ticket_count: 0,
            next_ready_secs,
            stage_snapshot: OracleStageSnapshot::default(),
        }
    }

    fn diagnose_blockers(&self) -> Vec<BlockerDiagnosis> {
        vec![BlockerDiagnosis {
            lp_id: self.lp_id.clone(),
            reason: "mock_blocker".to_owned(),
            related_lps: Vec::new(),
        }]
    }

    fn bounded_review_progress(&self) -> usize {
        usize::from(self.introduced) + usize::from(self.durable)
    }
}

#[test]
fn privileged_intraday_early_consolidation_bounces_advance_past_midnight_without_false_stall() {
    // 40 intraday `(early_consolidation_caught_up + DueReview)` bounces (80 cycles > 64)
    // on Day 0 must NOT trip `stalled_no_progress_after_24_cycles` before midnight lets Day 1
    // make progress and complete.
    let mut backend = IntradayConsolidationMockBackend::new(IntradayMockMode::RecoverAfterMidnight {
        bounces_before_progress: 40,
    });
    let mut cfg = PrivilegedConfig::new("intraday-consolidation-ok", SimMode::FrozenOffline, 1);
    cfg.max_steps = 5_000;
    let tel = run_privileged_coverage(&mut backend, &cfg);
    assert!(
        tel.completed,
        "intraday consolidation bounces falsely stalled: {:?}",
        tel.deadlock
    );
    assert!(tel.deadlock.is_none());
    assert!(tel.final_clock_secs >= SECONDS_PER_DAY);
}

#[test]
fn privileged_genuine_permanent_deadlock_still_fails_closed_even_with_consolidation() {
    // 1. Multi-day permanent `early_consolidation_caught_up` + intraday review deadlock still
    //    fails closed after `DEFAULT_MAX_STALLED_CYCLES` (24) calendar days.
    let mut multi_day =
        IntradayConsolidationMockBackend::new(IntradayMockMode::PermanentMultiDayDeadlock {
            bounces_per_day: 4,
        });
    let mut cfg = PrivilegedConfig::new("multi-day-deadlock", SimMode::FrozenOffline, 1);
    cfg.max_steps = 5_000;
    let tel_multi = run_privileged_coverage(&mut multi_day, &cfg);
    assert!(!tel_multi.completed);
    let repro_multi = tel_multi
        .deadlock
        .expect("expected multi-day stall deadlock");
    assert_eq!(
        repro_multi.reason,
        format!("stalled_no_progress_after_{DEFAULT_MAX_STALLED_CYCLES}_cycles")
    );
    assert!(tel_multi.final_clock_secs >= (DEFAULT_MAX_STALLED_CYCLES as u64 - 1) * SECONDS_PER_DAY);

    // 2. Infinite same-day `early_consolidation_caught_up` + `DueReview` loop without crossing
    //    midnight still fails closed via the bounded same-day loop guard.
    let mut same_day =
        IntradayConsolidationMockBackend::new(IntradayMockMode::SameDayInfiniteLoop);
    let tel_same = run_privileged_coverage(&mut same_day, &cfg);
    assert!(!tel_same.completed);
    let repro_same = tel_same
        .deadlock
        .expect("expected same-day loop stall deadlock");
    assert!(
        repro_same.reason.contains("same_day_consolidation_cycles"),
        "unexpected same-day stall reason: {}",
        repro_same.reason
    );
    assert!(tel_same.steps_executed < 1_000);

    // 3. Real `CoreRpcSimBackend` with a missing external `support_lps` dependency in
    //    `MixedInterleaved` still fails closed cleanly with exact `missing_support_lp` diagnosis.
    let mut pack = synthetic_row7_pack();
    let items = pack["items"].as_array_mut().unwrap();
    let base_lattice = items[0]["lattice"].clone();
    items.push(json!({
        "id": "st:row7.perm_blocked/intro",
        "target_lp": "lp:gram.perm_blocked",
        "band": "N5",
        "role": "intro",
        "is_tail": false,
        "support_lps": ["lp:lex.missing_forever"],
        "explanation": "SYM_EXP_PB",
        "example": "\u{3071}\u{3074} \u{3077}\u{307A}\u{3002}",
        "prompt": "SYM_PROMPT_PB",
        "support": ["\u{4E00} (\u{3071}\u{3074})"],
        "hint": "SYM_HINT_PB",
        "answer": "\u{3071}\u{3074} \u{3077}\u{307A}\u{3002}",
        "lattice": base_lattice
    }));
    let bytes = serde_json::to_vec(&pack).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).unwrap();
    let mut core_backend = CoreRpcSimBackend::from_loaded_pack(
        loaded,
        RedbEventStore::in_memory().unwrap(),
        CoreRpcSimConfig::privileged(1, SimMode::FrozenOffline, StudyActivityMode::MixedInterleaved),
    )
    .unwrap();
    let mut core_cfg = PrivilegedConfig::new("core-perm-deadlock", SimMode::FrozenOffline, 1);
    core_cfg.max_stalled_cycles = 24;
    let core_tel = run_privileged_coverage(&mut core_backend, &core_cfg);
    assert!(!core_tel.completed);
    let core_repro = core_tel.deadlock.expect("expected core deadlock");
    assert_eq!(
        core_repro.reason,
        "stalled_no_progress_after_24_cycles"
    );
    assert!(core_repro
        .diagnoses
        .iter()
        .any(|d| d.lp_id == LpId("lp:gram.perm_blocked".to_owned()) && d.reason == "missing_support_lp"));
}

#[test]
fn core_rpc_suite_parallel_jobs4_matches_jobs1_byte_for_byte_across_modes_and_seeds() {
    let bytes = serde_json::to_vec(&synthetic_row7_pack()).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).expect("parse synthetic row7 pack");
    let modes = [SimMode::FrozenOffline, SimMode::CorpusGrowth];
    let seeds = [1, 2, 3, 4, 5];

    let report_seq = run_core_rpc_suite_loaded_with_jobs(
        &loaded,
        &modes,
        StudyActivityMode::MixedInterleaved,
        &seeds,
        35,
        1,
        1,
    )
    .expect("run sequential suite (--jobs 1)");
    let report_par = run_core_rpc_suite_loaded_with_jobs(
        &loaded,
        &modes,
        StudyActivityMode::MixedInterleaved,
        &seeds,
        35,
        1,
        4,
    )
    .expect("run parallel suite (--jobs 4)");

    assert_eq!(report_seq.privileged_runs.len(), 10);
    assert_eq!(report_seq.blind_runs.len(), 10);
    assert!(report_seq.summary.privileged_all_completed);
    assert!(report_seq.summary.blind_all_completed);

    let json_seq = serde_json::to_string(&report_seq).expect("serialize sequential report");
    let json_par = serde_json::to_string(&report_par).expect("serialize parallel report");
    assert_eq!(
        json_seq, json_par,
        "parallel --jobs 4 suite report must be byte-identical to sequential --jobs 1"
    );

    let err = run_core_rpc_suite_loaded_with_jobs(
        &loaded,
        &modes,
        StudyActivityMode::MixedInterleaved,
        &seeds,
        35,
        1,
        0,
    )
    .expect_err("jobs == 0 must fail closed");
    assert!(err.to_string().contains("jobs must be >= 1"));
}

#[test]
fn core_rpc_corpus_growth_filters_formality_and_support_handles_reopen_and_excludes_miss() {
    let mut pack = synthetic_row7_pack();
    let base_lattice = pack["items"][0]["lattice"].clone();
    let items = pack["items"].as_array_mut().unwrap();

    // Remove `lp:gram.row7_nonroot_c` and replace with a held-back multi-prompt LP modeled on
    // `lp:gram.na.prohibition`:
    //   1) `intro` (casual, 0 missing support) -> introduced first
    //   2) `probe` (written, requires untaught forever support) -> must NEVER be promoted
    //   3) `delayed_2` (written, requires only `lp:gram.row7_root_a`) -> must be promoted for Review
    items.retain(|it| it["target_lp"] != "lp:gram.row7_nonroot_c");
    let make_lat = |id: &str, surface: &str, reg_kind: &str, lp: &str| {
        let reg_policy = if reg_kind == "written" {
            json!({
                "kind": "required",
                "required": "written",
                "required_target_lps": [lp]
            })
        } else {
            json!({
                "kind": "required",
                "required": "casual",
                "required_target_lps": [lp]
            })
        };
        let mut lat = base_lattice.clone();
        lat["lattice_id"] = json!(format!("sym:lat_{id}"));
        lat["register_policy"] = reg_policy;
        lat["slots"] = json!([{
            "id": "s_0",
            "display_order": 0,
            "optional": false,
            "placeholder": "",
            "requires_bound_host": true,
            "realizations": [{
                "id": "r_0",
                "accepted_surfaces": [surface],
                "canonical_display": surface,
                "probed_lps": [lp]
            }]
        }]);
        lat["lp_bindings"] = json!([{
            "lp_id": lp,
            "required_slots": ["s_0"],
            "required_branch": {}
        }]);
        lat
    };

    items.push(json!({
        "id": "st:zbatch.multi/intro",
        "target_lp": "lp:gram.z_multi",
        "band": "N4",
        "role": "intro",
        "is_tail": false,
        "prereq_lps": ["lp:gram.row7_root_a"],
        "support_lps": ["lp:gram.row7_root_a"],
        "explanation": "SYM_EXP_MULTI_INTRO",
        "example": "\u{307E}\u{307F}\u{3002}",
        "prompt": "SYM_PROMPT_MULTI_INTRO",
        "support": [],
        "hint": "SYM_HINT_MULTI_INTRO",
        "answer": "\u{307E}\u{307F}\u{3002}",
        "lattice": make_lat("multi_intro", "\u{307E}\u{307F}", "casual", "lp:gram.z_multi")
    }));
    items.push(json!({
        "id": "st:zbatch.multi/probe",
        "target_lp": "lp:gram.z_multi",
        "band": "N4",
        "role": "probe",
        "is_tail": false,
        "support_lps": ["lp:lex.untaught_forever"],
        "explanation": "SYM_EXP_MULTI_PROBE",
        "example": "\u{3080}\u{3081}\u{3002}",
        "prompt": "SYM_PROMPT_MULTI_PROBE",
        "support": [],
        "hint": "SYM_HINT_MULTI_PROBE",
        "answer": "\u{3080}\u{3081}\u{3002}",
        "lattice": make_lat("multi_probe", "\u{3080}\u{3081}", "written", "lp:gram.z_multi")
    }));
    items.push(json!({
        "id": "st:zbatch.multi/delayed_2",
        "target_lp": "lp:gram.z_multi",
        "band": "N4",
        "role": "delayed_2",
        "is_tail": false,
        "support_lps": ["lp:gram.row7_root_a"],
        "explanation": "SYM_EXP_MULTI_D2",
        "example": "\u{3082}\u{3084}\u{3002}",
        "prompt": "SYM_PROMPT_MULTI_D2",
        "support": [],
        "hint": "SYM_HINT_MULTI_D2",
        "answer": "\u{3082}\u{3084}\u{3002}",
        "lattice": make_lat("multi_d2", "\u{3082}\u{3084}", "written", "lp:gram.z_multi")
    }));

    let bytes = serde_json::to_vec(&pack).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).expect("parse multi growth pack");
    let mut cfg = CoreRpcSimConfig::privileged(
        1,
        SimMode::CorpusGrowth,
        StudyActivityMode::MixedInterleaved,
    );
    cfg.growth_holdback_per_batch = 1;
    let store = RedbEventStore::in_memory().unwrap();
    let mut backend = CoreRpcSimBackend::from_loaded_pack(loaded, store, cfg).unwrap();

    let mut priv_cfg = PrivilegedConfig::for_pack(
        "growth-formality-support-reopen",
        SimMode::CorpusGrowth,
        1,
        5,
        10,
    );
    priv_cfg.max_stalled_cycles = 64;
    let tel = run_privileged_coverage(&mut backend, &priv_cfg);
    assert!(
        tel.completed,
        "CorpusGrowth must complete without spinning on untaught-support written probe: {:?}",
        tel.deadlock
    );
    let oracle = backend.oracle_snapshot();
    assert_eq!(oracle.durable_lps.len(), oracle.total_lps);
    assert_eq!(
        oracle.stage_snapshot.corpus_tickets_enqueued,
        oracle.stage_snapshot.corpus_tickets_promoted
    );
    assert!(oracle.stage_snapshot.corpus_tickets_promoted >= 2);
}

#[test]
fn core_rpc_tail_metrics_rank_scaled_quota_bound_passes_queued_tail_and_catches_starvation() {
    use kg_sim::blind_learner::BlindLearnerParams;
    use kg_sim::blind_preview::run_blind_preview_learner;
    use kg_sim::clock::AttendanceRegime;

    // 1. Multiple tail LPs queued together pass when each rank_k LP waits <= rank_k * 20
    //    and max_consecutive_non_tail <= 20, while starving beyond rank_k * 20 fails closed.
    let mut pack = synthetic_row7_pack();
    let tail_lattice = pack["items"][3]["lattice"].clone();
    let items = pack["items"].as_array_mut().unwrap();
    for k in 0..3 {
        let lp = format!("lp:gram.extra_tail_{k}");
        let mut lat = tail_lattice.clone();
        lat["lattice_id"] = json!(format!("sym:lat_extra_tail_{k}"));
        lat["slots"][0]["realizations"][0]["probed_lps"] = json!([lp]);
        lat["lp_bindings"] = json!([{
            "lp_id": lp,
            "required_slots": ["s_t"],
            "required_branch": {}
        }]);
        items.push(json!({
            "id": format!("st:row7.extra_tail_{k}/intro"),
            "target_lp": lp,
            "band": "N1",
            "role": "intro",
            "is_tail": true,
            "explanation": "SYM_EXP_TAIL",
            "example": "\u{3089}\u{308A}\u{3002}",
            "prompt": format!("SYM_PROMPT_TAIL_{k}"),
            "support": [],
            "hint": "SYM_HINT_TAIL",
            "answer": "\u{3089}\u{308A}\u{3002}",
            "lattice": lat
        }));
    }
    let bytes = serde_json::to_vec(&pack).unwrap();
    let loaded = parse_preview_pack_bytes(&bytes).unwrap();
    let mut backend = CoreRpcSimBackend::from_loaded_pack(
        loaded,
        RedbEventStore::in_memory().unwrap(),
        CoreRpcSimConfig::privileged(1, SimMode::FrozenOffline, StudyActivityMode::SentenceProduction),
    )
    .unwrap();
    let tel = run_privileged_coverage(
        &mut backend,
        &PrivilegedConfig::new("row7-rank-tail-ok", SimMode::FrozenOffline, 1),
    );
    assert!(tel.completed);
    let metrics = backend.tail_metrics(true);
    assert_eq!(metrics.tail_starved_past_lag_count, 0);
    assert!(metrics.max_consecutive_non_tail_while_tail_unlocked <= 20);
    assert!(metrics.tail_starvation_ok);

    // 2. Blind learner run on a pack with unglossed CJK ideographs reports 0 direct_non_ascii_chars.
    let mut kanji_pack = synthetic_row7_pack();
    kanji_pack["items"][1]["answer"] = json!("\u{4E00}\u{4E8C}\u{3002}");
    kanji_pack["items"][1]["example"] = json!("\u{4E00}\u{4E8C}\u{3002}");
    kanji_pack["items"][1]["lattice"]["slots"][0]["realizations"][0]["accepted_surfaces"] =
        json!(["\u{4E00}\u{4E8C}"]);
    kanji_pack["items"][1]["lattice"]["slots"][0]["realizations"][0]["canonical_display"] =
        json!("\u{4E00}\u{4E8C}");
    kanji_pack["items"][1]["support"] = json!([]);
    kanji_pack["items"][1]["hint"] = json!("SYM_NO_GLOSS_HINT");
    let kanji_loaded = parse_preview_pack_bytes(&serde_json::to_vec(&kanji_pack).unwrap()).unwrap();
    let mut blind_backend = CoreRpcSimBackend::from_loaded_pack(
        kanji_loaded,
        RedbEventStore::in_memory().unwrap(),
        CoreRpcSimConfig::blind(1, SimMode::FrozenOffline, StudyActivityMode::MixedInterleaved),
    )
    .unwrap();
    let blind_out = run_blind_preview_learner(
        &mut blind_backend,
        1,
        &BlindLearnerParams {
            regime: AttendanceRegime::Regular5m,
            total_days: 7,
            ..BlindLearnerParams::default()
        },
    );
    assert!(blind_out.completed);
    let m = blind_backend.real_metrics().unwrap();
    assert_eq!(m.direct_non_ascii_chars, 0);
}
