#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

use kg_contracts::StudyActivityMode;
use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, ERR_INVALID_PARAMS, ERR_SESSION_REV_CONFLICT,
    FixedClock, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse, LiveCorpusOutcome,
    LiveCorpusRequest, LiveCorpusSelector, METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_SUBMIT,
    METHOD_PLACEMENT_DISMISS_OFFER, METHOD_PLACEMENT_START, METHOD_PROFILE_BOOST_DAILY_NEW,
    METHOD_PROFILE_SUMMARY, METHOD_SESSION_FLUSH_BATCH, METHOD_SESSION_NEXT,
    METHOD_SESSION_PREFETCH_BATCH, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE,
    PREVIEW_PACK_SCHEMA, RpcDispatcher, SessionEngine,
};
use kg_schedule::{HybridOverflowConfig, SelectorConfig};
use kg_store::RedbEventStore;
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

#[derive(Clone)]
struct SharedClock(Arc<AtomicI64>);

impl Clock for SharedClock {
    fn now_ms(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
}

fn rpc<E: SessionEngine, C: Clock>(
    d: &RpcDispatcher<RedbEventStore, E, C>,
    auth: &AuthContext,
    id: u64,
    method: &str,
    params: Value,
) -> JsonRpcResponse {
    d.handle_request(
        auth,
        JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(json!(id)),
            method: method.to_owned(),
            params: Some(params),
        },
    )
}

fn romaji_converter(raw: &str) -> String {
    match raw.trim() {
        "kaku_a" => "あいが".to_owned(),
        "kaku_i" => "いうが".to_owned(),
        "kaku_u" => "うえが".to_owned(),
        "kaku_e" => "えおが".to_owned(),
        "kaku_o" => "おかが".to_owned(),
        "kaku_ka" => "かきが".to_owned(),
        "kaku_ki" => "きくが".to_owned(),
        "kaku_alt_a" => "あいだ".to_owned(),
        "tatsu" => "たつ".to_owned(),
        other => other.to_owned(),
    }
}

fn make_sentence_item(idx: usize, host: &str, particle: &str, alt_surface: Option<&str>) -> Value {
    let prompt_id = format!("st:d19.item{idx}/intro");
    let lp_id = format!("lp:d19.item{idx}");
    let full_surface = format!("{host}{particle}");
    let nm_surface = format!("{host}は");
    let sentence_alternatives = match alt_surface {
        Some(alt) => json!([
            {
                "id": format!("alt_{idx}"),
                "accepted_surfaces": [alt],
                "slot_readings": [alt],
                "canonical_display": alt,
                "probed_lps": [lp_id.clone()]
            }
        ]),
        None => json!([]),
    };
    json!({
        "id": prompt_id,
        "target_lp": lp_id,
        "role": "intro",
        "band": "N5",
        "explanation": format!("Explanation for {full_surface}."),
        "example": format!("{full_surface}。"),
        "target_surface": full_surface,
        "example_ja": format!("{full_surface}。"),
        "example_reading": full_surface,
        "example_en": format!("Example {idx}."),
        "prompt": format!("Prompt {idx}"),
        "support": [format!("{host} (item {idx})")],
        "hint": format!("Hint for item {idx}"),
        "answer": format!("{full_surface}。"),
        "answer_ruby": [{ "text": format!("{full_surface}。") }],
        "answer_glosses": [{ "surface": full_surface, "gloss": format!("Item {idx}") }],
        "slot_ruby": {
            full_surface.clone(): [{ "text": full_surface }]
        },
        "slot_host_partials": [
            {
                "slot_id": "s0",
                "host_surfaces": [host],
                "host_display": host
            }
        ],
        "sentence_alternatives": sentence_alternatives,
        "near_miss_hints": {
            "s0": {
                nm_surface.clone(): format!("Near miss hint {idx}")
            }
        },
        "lattice": {
            "lattice_id": format!("preview:{prompt_id}"),
            "is_symbolic_fixture": false,
            "register_policy": { "kind": "any" },
            "terminal_punctuation": "。",
            "slots": [
                {
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": format!("r_{idx}_canon"),
                            "accepted_surfaces": [full_surface],
                            "canonical_display": full_surface,
                            "probed_lps": [lp_id]
                        },
                        {
                            "id": format!("r_{idx}_nm"),
                            "accepted_surfaces": [nm_surface],
                            "canonical_display": nm_surface,
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": [format!("lp:d19.item{idx}")],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                }
            ],
            "ordering": [],
            "lp_bindings": []
        }
    })
}

fn build_d19_pack(num_sentences: usize, include_multi_reading_vocab: bool) -> Vec<u8> {
    let specs = [
        ("あい", "が", Some("あいだ")),
        ("いう", "が", None),
        ("うえ", "が", None),
        ("えお", "が", None),
        ("おか", "が", None),
        ("かき", "が", None),
        ("きく", "が", None),
    ];
    let items: Vec<Value> = (0..num_sentences)
        .map(|i| {
            let (host, particle, alt) = specs[i % specs.len()];
            make_sentence_item(i + 1, host, particle, alt)
        })
        .collect();

    let vocab_items = if include_multi_reading_vocab {
        json!([
            {
                "vocab_item_id": "voc:d19.tatsu",
                "lp_id": "lp:lex.d19.tatsu",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "to stand up",
                "accepted_surfaces": ["立つ", "たつ"],
                "canonical_display": "立つ",
                "canonical_reading": "たつ",
                "accepted_readings": ["たつ", "だつ"],
                "hint_cues": ["starts with ta"]
            },
            {
                "vocab_item_id": "voc:d19.mizu",
                "lp_id": "lp:lex.d19.mizu",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "cool drinking liquid",
                "accepted_surfaces": ["水", "みず"],
                "canonical_display": "水",
                "canonical_reading": "みず",
                "accepted_readings": ["みず"],
                "hint_cues": ["starts with mi"]
            }
        ])
    } else {
        json!([])
    };

    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d19-test",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview",
            "teach": "New",
            "example": "Example",
            "practice": "Practice",
            "so_far": "So far",
            "more_needed": "More needed",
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
    });
    serde_json::to_vec(&pack).unwrap()
}

fn open_core_dispatcher(
    db_path: &Path,
    pack_bytes: &[u8],
    ts_ms: i64,
    strict_server: bool,
) -> RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock> {
    let engine = CoreSessionEngine::from_preview_pack_bytes(pack_bytes)
        .unwrap()
        .with_input_converter(romaji_converter);
    RpcDispatcher::new(
        RedbEventStore::open(db_path).unwrap(),
        engine,
        FixedClock::new(ts_ms),
    )
    .with_admin_inspector(true)
    .with_strict_server(strict_server)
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

fn assert_no_forbidden_pre_close_keys(value: &Value, ctx: &str) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                assert!(
                    !FORBIDDEN_PRE_CLOSE_KEYS.contains(&k.as_str()),
                    "{ctx}: forbidden pre-close key '{k}' leaked in {value}"
                );
                assert_no_forbidden_pre_close_keys(v, ctx);
            }
        }
        Value::Array(items) => {
            for item in items {
                assert_no_forbidden_pre_close_keys(item, ctx);
            }
        }
        _ => {}
    }
}

#[test]
fn default_resume_without_capabilities_stays_strict_server_and_leak_free() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("default_strict.redb");
    let bytes = build_d19_pack(4, false);
    let d = open_core_dispatcher(&db_path, &bytes, 1_700_000_000_000, false);
    let auth = AuthContext::new("learner-default");

    let resume = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(resume["client_grading"], "strict_server");
    assert_eq!(resume["batch_capable"], true);
    assert!(resume.get("wasm_abi").is_none());
    assert_no_forbidden_pre_close_keys(&resume, "default session.resume");

    let next = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_no_forbidden_pre_close_keys(&next, "strict session.next");

    let resume_active = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(resume_active["client_grading"], "strict_server");
    assert_no_forbidden_pre_close_keys(&resume_active, "active session.resume");

    // Unsupported wasm_abi also forces strict_server.
    let bad_abi = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": "s1",
            "client_capabilities": {
                "client_grading": "wasm_batch",
                "wasm_abi": "v2",
                "max_batch_size": 5
            }
        }),
    )
    .result
    .unwrap();
    assert_eq!(bad_abi["client_grading"], "strict_server");
    assert!(bad_abi.get("wasm_abi").is_none());
}

#[test]
fn strict_server_and_active_placement_reject_batch_rpcs_with_err_invalid_params() {
    let tmp = TempDir::new().unwrap();
    let bytes = build_d19_pack(7, false);
    let auth = AuthContext::new("learner-lockout");

    // 1. Server policy --strict-server lockout.
    let strict_db = tmp.path().join("strict.redb");
    let d_strict = open_core_dispatcher(&strict_db, &bytes, 1_700_000_000_000, true);
    let resume_strict = rpc(
        &d_strict,
        &auth,
        1,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": "s1",
            "client_capabilities": {
                "client_grading": "wasm_batch",
                "wasm_abi": "v1",
                "max_batch_size": 5
            }
        }),
    )
    .result
    .unwrap();
    assert_eq!(resume_strict["client_grading"], "strict_server");
    assert_eq!(resume_strict["batch_capable"], false);

    let err_prefetch = rpc(
        &d_strict,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "count": 4
        }),
    )
    .error
    .unwrap();
    assert_eq!(err_prefetch.code, ERR_INVALID_PARAMS);

    let err_flush = rpc(
        &d_strict,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": "batch_0001",
                "card_idx": 0,
                "prompt_id": "st:d19.item1/intro",
                "method": "attempt.submit",
                "input": "kaku_a"
            }]
        }),
    )
    .error
    .unwrap();
    assert_eq!(err_flush.code, ERR_INVALID_PARAMS);

    // 2. Active Placement lockout on non-strict dispatcher.
    let place_db = tmp.path().join("placement.redb");
    let d_place = open_core_dispatcher(&place_db, &bytes, 1_700_000_000_000, false);
    let pre_batch = rpc(
        &d_place,
        &auth,
        10,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "count": 3
        }),
    )
    .result
    .unwrap();
    let pre_batch_id = pre_batch["batch_id"].as_str().unwrap().to_owned();
    let pre_prompt_id = pre_batch["cards"][0]["prompt_id"]
        .as_str()
        .unwrap()
        .to_owned();

    let start = rpc(
        &d_place,
        &auth,
        11,
        METHOD_PLACEMENT_START,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1"
        }),
    );
    assert!(
        start.error.is_none(),
        "placement.start failed: {:?}",
        start.error
    );

    let resume_during_place = rpc(
        &d_place,
        &auth,
        12,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": "s1",
            "client_capabilities": {
                "client_grading": "wasm_batch",
                "wasm_abi": "v1",
                "max_batch_size": 5
            }
        }),
    )
    .result
    .unwrap();
    assert_eq!(resume_during_place["client_grading"], "strict_server");
    assert_eq!(resume_during_place["batch_capable"], false);

    let err_place_prefetch = rpc(
        &d_place,
        &auth,
        13,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "count": 4
        }),
    )
    .error
    .unwrap();
    assert_eq!(err_place_prefetch.code, ERR_INVALID_PARAMS);

    let err_place_flush = rpc(
        &d_place,
        &auth,
        14,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": pre_batch_id,
                "card_idx": 0,
                "prompt_id": pre_prompt_id,
                "method": "attempt.submit",
                "input": "kaku_a"
            }]
        }),
    )
    .error
    .unwrap();
    assert_eq!(err_place_flush.code, ERR_INVALID_PARAMS);
}

#[test]
fn wasm_batch_prefetch_single_tx_flush_and_replay_prefix_cache_parity() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("batch_flow.redb");
    let bytes = build_d19_pack(7, true);
    let ts = 1_700_000_000_000;
    let clock = Arc::new(AtomicI64::new(ts));
    let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
        .unwrap()
        .with_input_converter(romaji_converter);
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        engine,
        SharedClock(Arc::clone(&clock)),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("learner-wasm");

    // 1. Introduce 1 vocab LP first so MixedInterleaved interleaves both sentence & vocab cards.
    let init_voc = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": StudyActivityMode::VocabStandalone
        }),
    );
    assert!(init_voc.error.is_none());
    let b_voc = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "count": 1
        }),
    )
    .result
    .unwrap();
    let voc_bid = b_voc["batch_id"].as_str().unwrap().to_owned();
    let voc_pid = b_voc["cards"][0]["prompt_id"].as_str().unwrap().to_owned();
    let voc_aid = Uuid::new_v4();
    let voc_ans = if voc_pid == "voc:d19.tatsu" {
        "tatsu"
    } else {
        "みず"
    };
    let f_voc = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "actions": [{
                "action_request_id": voc_aid,
                "batch_id": voc_bid,
                "card_idx": 0,
                "prompt_id": voc_pid,
                "method": "attempt.submit",
                "input": voc_ans
            }]
        }),
    );
    assert!(f_voc.error.is_none());

    // Advance clock +10 days so the introduced vocab LP is due for MixedInterleaved review.
    let ts_day3 = ts + 10 * 86_400_000;
    clock.store(ts_day3, Ordering::SeqCst);

    // Switch to MixedInterleaved (rev 3 -> 4).
    let set_mixed = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "activity_mode": StudyActivityMode::MixedInterleaved
        }),
    );
    assert!(set_mixed.error.is_none());

    // Negotiate wasm_batch via session.resume.
    let resume0 = rpc(
        &d,
        &auth,
        5,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": "s1",
            "client_capabilities": {
                "client_grading": "wasm_batch",
                "wasm_abi": "v1",
                "max_batch_size": 5
            }
        }),
    )
    .result
    .unwrap();
    assert_eq!(resume0["client_grading"], "wasm_batch");
    assert_eq!(resume0["batch_capable"], true);
    assert_eq!(resume0["wasm_abi"], "v1");
    assert_eq!(resume0["recent_action_request_ids"], json!([voc_aid]));

    // 2. Prefetch 4 cards: must return distinct non-repeating LPs with SentenceAlternative,
    //    slot_host_partials, ruby, near_miss_hints, AND vocab_spec + canonical_reading when vocab is dealt.
    let prefetch = rpc(
        &d,
        &auth,
        6,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 4,
            "session_id": "s1",
            "count": 4
        }),
    )
    .result
    .unwrap();
    assert_eq!(prefetch["session_rev"], 5);
    let batch_id = prefetch["batch_id"].as_str().unwrap().to_owned();
    let cards = prefetch["cards"].as_array().unwrap();
    assert_eq!(cards.len(), 4);

    let mut seen_prompts = BTreeSet::new();
    let mut saw_vocab = false;
    let mut saw_sentence_alt = false;
    for (idx, card) in cards.iter().enumerate() {
        assert_eq!(card["card_idx"], idx);
        let pid = card["prompt_id"].as_str().unwrap().to_owned();
        assert!(
            seen_prompts.insert(pid.clone()),
            "duplicate prompt_id {pid}"
        );
        if card["activity_channel"] == "vocab_standalone" {
            saw_vocab = true;
            assert!(card["vocab_spec"]["accepted_surfaces"].is_array());
            if pid == "voc:d19.tatsu" {
                assert_eq!(card["canonical_reading"], "たつ");
                assert!(card["answer_ruby"].is_array());
                assert!(card["answer_glosses"].is_array());
            }
        } else {
            assert_eq!(card["activity_channel"], "sentence_production");
            assert!(card["lattice"].is_object());
            assert!(card["slot_host_partials"].is_array());
            assert!(card["near_miss_hints"].is_object());
            assert!(card["accepted_answer"].is_string());
            assert!(card["answer_ruby"].is_array());
            assert!(card["answer_glosses"].is_array());
            if pid == "st:d19.item1/intro" {
                let alts = card["sentence_alternatives"].as_array().unwrap();
                assert_eq!(alts.len(), 1);
                assert_eq!(alts[0]["canonical_display"], "あいだ");
                saw_sentence_alt = true;
            }
        }
    }
    assert!(
        saw_vocab,
        "MixedInterleaved batch should include vocab card; cards={cards:?}"
    );
    assert!(
        saw_sentence_alt,
        "batch should carry SentenceAlternative from #372"
    );

    // 3. Single-transaction flush of all 4 cards (using alt input on item1, romaji on others,
    //    and canonical kanji/reading on vocab).
    let answer_for_card = |card: &Value| -> &'static str {
        let pid = card["prompt_id"].as_str().unwrap();
        match pid {
            "st:d19.item1/intro" => "kaku_alt_a",
            "st:d19.item2/intro" => "kaku_i",
            "st:d19.item3/intro" => "kaku_u",
            "st:d19.item4/intro" => "kaku_e",
            "st:d19.item5/intro" => "kaku_o",
            "st:d19.item6/intro" => "kaku_ka",
            "st:d19.item7/intro" => "kaku_ki",
            "voc:d19.tatsu" => "tatsu",
            "voc:d19.mizu" => "みず",
            other => panic!("unexpected prompt {other}"),
        }
    };

    let mut actions = Vec::new();
    let mut action_ids = vec![voc_aid];
    for (idx, card) in cards.iter().enumerate() {
        let aid = Uuid::new_v4();
        action_ids.push(aid);
        actions.push(json!({
            "action_request_id": aid,
            "batch_id": batch_id,
            "card_idx": idx,
            "prompt_id": card["prompt_id"],
            "method": "attempt.submit",
            "input": answer_for_card(card)
        }));
    }

    let flush = rpc(
        &d,
        &auth,
        7,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 5,
            "session_id": "s1",
            "actions": actions
        }),
    )
    .result
    .unwrap();
    // Single transaction advances session_rev by exactly +1 for all 4 cards.
    assert_eq!(flush["session_rev"], 6);
    assert!(flush["score"].as_u64().unwrap() > 0);
    assert!(flush["level"].as_u64().unwrap() >= 1);
    assert!(flush["high_water_level"].as_u64().unwrap() >= 1);
    assert!(flush["level_progress_bps"].is_u64());
    assert!(flush["xp"].is_u64());
    assert!(flush["xp_to_next_level"].is_u64());
    assert!(flush["durable_count"].is_u64());
    assert!(flush["total_edition_lps"].is_u64());
    assert_eq!(flush["edition_ratified"], false);
    assert!(flush["leveled_up"].is_boolean());

    let results = flush["action_results"].as_array().unwrap();
    assert_eq!(results.len(), 4);
    for r in results {
        assert_eq!(r["skipped_duplicate"], false);
        assert_eq!(r["accepted"], true);
        assert_eq!(r["completed"], true);
    }

    // Advance +3 minutes so the Teach-introduced LPs pass same-day cooldown, then prefetch+flush
    // a Review batch so FSRS-7 `tracked_production` records are populated.
    let ts_review = ts_day3 + 180_000;
    clock.store(ts_review, Ordering::SeqCst);
    let prefetch_rev = rpc(
        &d,
        &auth,
        8,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 6,
            "session_id": "s1",
            "count": 4,
            "after_batch_id": batch_id
        }),
    )
    .result
    .unwrap();
    let rev_bid = prefetch_rev["batch_id"].as_str().unwrap().to_owned();
    let rev_cards = prefetch_rev["cards"].as_array().unwrap();
    let mut rev_actions = Vec::new();
    for (idx, card) in rev_cards.iter().enumerate() {
        let aid = Uuid::new_v4();
        action_ids.push(aid);
        rev_actions.push(json!({
            "action_request_id": aid,
            "batch_id": rev_bid,
            "card_idx": idx,
            "prompt_id": card["prompt_id"],
            "method": "attempt.submit",
            "input": answer_for_card(card)
        }));
    }
    let flush_rev = rpc(
        &d,
        &auth,
        9,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 7,
            "session_id": "s1",
            "actions": rev_actions
        }),
    )
    .result
    .unwrap();
    assert_eq!(flush_rev["session_rev"], 8);

    // Verify FSRS-7 records were populated by the single-tx flushes.
    let insp = rpc(
        &d,
        &auth,
        10,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert!(insp["counts"]["tracked_production"].as_u64().unwrap() >= 2);
    assert!(insp["counts"]["tracked_vocab"].as_u64().unwrap() >= 1);

    // 4. ReplayPrefixCache incremental == full replay parity on freshly reopened engine.
    let resume_cached = rpc(
        &d,
        &auth,
        11,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": "s1",
            "client_capabilities": {
                "client_grading": "wasm_batch",
                "wasm_abi": "v1"
            }
        }),
    )
    .result
    .unwrap();
    let summary_cached = rpc(&d, &auth, 12, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();

    let d_fresh = open_core_dispatcher(&db_path, &bytes, ts_review, false);
    let resume_fresh = rpc(
        &d_fresh,
        &auth,
        1,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": "s1",
            "client_capabilities": {
                "client_grading": "wasm_batch",
                "wasm_abi": "v1"
            }
        }),
    )
    .result
    .unwrap();
    let summary_fresh = rpc(&d_fresh, &auth, 2, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    let insp_fresh = rpc(
        &d_fresh,
        &auth,
        3,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();

    assert_eq!(resume_cached, resume_fresh);
    assert_eq!(summary_cached, summary_fresh);
    assert_eq!(insp, insp_fresh);
    assert_eq!(resume_fresh["recent_action_request_ids"], json!(action_ids));
}

#[test]
fn trust_rejects_forged_fields_and_stale_coordinates_prevent_cross_card_misgrading() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("trust_and_coords.redb");
    let bytes = build_d19_pack(4, false);
    let d = open_core_dispatcher(&db_path, &bytes, 1_700_000_000_000, false);
    let auth = AuthContext::new("learner-trust");

    let prefetch = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "count": 3
        }),
    )
    .result
    .unwrap();
    let batch_id = prefetch["batch_id"].as_str().unwrap().to_owned();
    let card0_pid = prefetch["cards"][0]["prompt_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let card1_pid = prefetch["cards"][1]["prompt_id"]
        .as_str()
        .unwrap()
        .to_owned();

    // 1. Forged client fields anywhere inside actions[0] must be rejected by trust.rs.
    for (field, val) in [
        ("grade", json!("unaided_correct")),
        ("score", json!(9999)),
        ("timestamp_ms", json!(1_700_000_000_000_i64)),
        ("evidence", json!([])),
        ("stability", json!(100.0)),
    ] {
        let mut action = json!({
            "action_request_id": Uuid::new_v4(),
            "batch_id": batch_id,
            "card_idx": 0,
            "prompt_id": card0_pid,
            "method": "attempt.submit",
            "input": "kaku_a"
        });
        action
            .as_object_mut()
            .unwrap()
            .insert(field.to_owned(), val);
        let resp = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s1",
                "actions": [action]
            }),
        );
        let err = resp.error.expect("forged action field must be rejected");
        assert_eq!(err.code, ERR_INVALID_PARAMS, "field={field}");
        assert_eq!(
            err.data.unwrap()["code"],
            "UNTRUSTED_CLIENT_FIELD",
            "field={field}"
        );
    }

    // 2. Mismatched (batch_id, card_idx, prompt_id) rejected cleanly without cross-card misgrading.
    let wrong_prompt = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": batch_id,
                "card_idx": 0,
                "prompt_id": card1_pid, // card 1's prompt_id on card 0!
                "method": "attempt.submit",
                "input": "kaku_i"
            }]
        }),
    )
    .error
    .unwrap();
    assert_eq!(wrong_prompt.code, ERR_INVALID_PARAMS);

    let wrong_batch = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": "batch_9999",
                "card_idx": 0,
                "prompt_id": card0_pid,
                "method": "attempt.submit",
                "input": "kaku_a"
            }]
        }),
    )
    .error
    .unwrap();
    assert_eq!(wrong_batch.code, ERR_INVALID_PARAMS);

    // 3. Stale session_rev rejected with ERR_SESSION_REV_CONFLICT.
    let stale_rev = rpc(
        &d,
        &auth,
        5,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": batch_id,
                "card_idx": 0,
                "prompt_id": card0_pid,
                "method": "attempt.submit",
                "input": "kaku_a"
            }]
        }),
    )
    .error
    .unwrap();
    assert_eq!(stale_rev.code, ERR_SESSION_REV_CONFLICT);

    // Verify zero score/events were committed by rejected flush attempts.
    let resume = rpc(
        &d,
        &auth,
        6,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(resume["session_rev"], 1);
    assert_eq!(resume["score"], 0);
    assert_eq!(resume["prompts_completed"], 0);
}

#[test]
fn duplicate_action_request_id_replay_across_restart_yields_zero_double_credit() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("crash_idemp.redb");
    let bytes = build_d19_pack(4, false);
    let ts = 1_700_000_000_000;
    let auth = AuthContext::new("learner-crash");

    let d1 = open_core_dispatcher(&db_path, &bytes, ts, false);
    let prefetch = rpc(
        &d1,
        &auth,
        1,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "count": 3
        }),
    )
    .result
    .unwrap();
    let batch_id = prefetch["batch_id"].as_str().unwrap().to_owned();
    let cards = prefetch["cards"].as_array().unwrap();

    let a0_id = Uuid::new_v4();
    let a1_id = Uuid::new_v4();
    let a2_id = Uuid::new_v4();

    let act0 = json!({
        "action_request_id": a0_id,
        "batch_id": batch_id,
        "card_idx": 0,
        "prompt_id": cards[0]["prompt_id"],
        "method": "attempt.submit",
        "input": "kaku_a"
    });
    let act1 = json!({
        "action_request_id": a1_id,
        "batch_id": batch_id,
        "card_idx": 1,
        "prompt_id": cards[1]["prompt_id"],
        "method": "attempt.submit",
        "input": "kaku_i"
    });
    let act2 = json!({
        "action_request_id": a2_id,
        "batch_id": batch_id,
        "card_idx": 2,
        "prompt_id": cards[2]["prompt_id"],
        "method": "attempt.submit",
        "input": "kaku_u"
    });

    // Commit [a0, a1].
    let flush1 = rpc(
        &d1,
        &auth,
        2,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "actions": [act0.clone(), act1.clone()]
        }),
    )
    .result
    .unwrap();
    assert_eq!(flush1["session_rev"], 2);
    let score_after_2 = flush1["score"].as_u64().unwrap();
    assert!(score_after_2 > 0);
    drop(d1);

    // Reopen fresh engine from disk (crash-restart) and replay larger outbox [a0, a1, a2]
    // with a brand-new outer request_id!
    let d2 = open_core_dispatcher(&db_path, &bytes, ts + 5_000, false);
    let resumed = rpc(
        &d2,
        &auth,
        1,
        METHOD_SESSION_RESUME,
        json!({
            "session_id": "s1",
            "client_capabilities": {
                "client_grading": "wasm_batch",
                "wasm_abi": "v1"
            }
        }),
    )
    .result
    .unwrap();
    assert_eq!(resumed["session_rev"], 2);
    assert_eq!(resumed["recent_action_request_ids"], json!([a0_id, a1_id]));

    let flush2 = rpc(
        &d2,
        &auth,
        2,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "actions": [act0.clone(), act1.clone(), act2]
        }),
    )
    .result
    .unwrap();
    assert_eq!(flush2["session_rev"], 3);
    let results2 = flush2["action_results"].as_array().unwrap();
    assert_eq!(results2[0]["skipped_duplicate"], true);
    assert_eq!(results2[0]["status"], "already_committed");
    assert_eq!(results2[1]["skipped_duplicate"], true);
    assert_eq!(results2[1]["status"], "already_committed");
    assert_eq!(results2[2]["skipped_duplicate"], false);
    assert_eq!(results2[2]["completed"], true);

    let score_after_3 = flush2["score"].as_u64().unwrap();
    let card2_delta = results2[2]["score_delta"].as_u64().unwrap();
    assert_eq!(
        score_after_3,
        score_after_2 + card2_delta,
        "replayed action_request_ids must yield 0 double credit"
    );

    // Replaying ONLY already-committed [a0, a1] with a new outer request_id succeeds with 0 delta.
    let flush_only_dups = rpc(
        &d2,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "actions": [act0, act1]
        }),
    )
    .result
    .unwrap();
    assert_eq!(flush_only_dups["session_rev"], 4);
    assert_eq!(flush_only_dups["score"], score_after_3);

    let summary = rpc(&d2, &auth, 4, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(summary["total_prompts_completed"], 3);
}

#[derive(Debug)]
struct MockMissOnThirdSelector {
    calls: AtomicUsize,
}

impl LiveCorpusSelector for MockMissOnThirdSelector {
    fn select_or_request(&self, req: &LiveCorpusRequest) -> Result<LiveCorpusOutcome, String> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        if n >= 2 {
            return Ok(LiveCorpusOutcome::Miss {
                ticket_id: format!("tkt_{}", req.anchor_lp),
                ticket_created: true,
                demand_count: 1,
                fallback_sentence_id: None,
            });
        }
        let num: usize = req
            .anchor_lp
            .strip_prefix("lp:d19.item")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        Ok(LiveCorpusOutcome::Hit {
            sentence_id: format!("st:d19.item{num}/intro"),
        })
    }
}

#[test]
fn prefetch_respects_daily_new_cap_live_corpus_miss_and_vocab_canonical_reading() {
    let tmp = TempDir::new().unwrap();
    let bytes = build_d19_pack(7, true);
    let ts = 1_700_000_000_000;
    let auth = AuthContext::new("learner-bounds");

    // 1. Respects daily_new_cap (strict cap = 5 with hybrid_overflow disabled): introduce 3 LPs
    //    via batch 1, then batch 2 requesting count=4 stops at 2 remaining new cards.
    let cap_db = tmp.path().join("cap.redb");
    let cap_engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
        .unwrap()
        .with_input_converter(romaji_converter)
        .with_selector_config(SelectorConfig {
            hybrid_overflow: HybridOverflowConfig::disabled(),
            ..SelectorConfig::default()
        });
    let d_cap = RpcDispatcher::new(
        RedbEventStore::open(&cap_db).unwrap(),
        cap_engine,
        FixedClock::new(ts),
    );
    // Force SentenceProduction so all 5 daily_new_cap slots go to sentence LPs predictably.
    let set_mode = rpc(
        &d_cap,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": StudyActivityMode::SentenceProduction
        }),
    );
    assert!(set_mode.error.is_none());

    let b1 = rpc(
        &d_cap,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "count": 3
        }),
    )
    .result
    .unwrap();
    let b1_id = b1["batch_id"].as_str().unwrap().to_owned();
    let b1_cards = b1["cards"].as_array().unwrap();
    assert_eq!(b1_cards.len(), 3);
    let mut b1_actions = Vec::new();
    for (idx, c) in b1_cards.iter().enumerate() {
        let pid = c["prompt_id"].as_str().unwrap();
        let inp = match pid {
            "st:d19.item1/intro" => "kaku_a",
            "st:d19.item2/intro" => "kaku_i",
            "st:d19.item3/intro" => "kaku_u",
            "st:d19.item4/intro" => "kaku_e",
            "st:d19.item5/intro" => "kaku_o",
            "st:d19.item6/intro" => "kaku_ka",
            "st:d19.item7/intro" => "kaku_ki",
            _ => unreachable!(),
        };
        b1_actions.push(json!({
            "action_request_id": Uuid::new_v4(),
            "batch_id": b1_id,
            "card_idx": idx,
            "prompt_id": pid,
            "method": "attempt.submit",
            "input": inp
        }));
    }
    let f1 = rpc(
        &d_cap,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "actions": b1_actions
        }),
    )
    .result
    .unwrap();
    assert_eq!(f1["pacing"]["new_introduced_today"], 3);
    let daily_cap = f1["pacing"]["daily_new_cap"].as_u64().unwrap();
    assert_eq!(daily_cap, 5);

    let b2 = rpc(
        &d_cap,
        &auth,
        4,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "count": 4,
            "after_batch_id": b1_id
        }),
    )
    .result
    .unwrap();
    let b2_cards = b2["cards"].as_array().unwrap();
    assert_eq!(
        b2_cards.len(),
        2,
        "prefetch_batch(4) must stop at daily_new_cap (5 - 3 = 2)"
    );

    // 2. Stops at LiveCorpusOutcome::Miss without fallback.
    let miss_db = tmp.path().join("live_miss.redb");
    let engine_miss = CoreSessionEngine::from_preview_pack_bytes(&bytes)
        .unwrap()
        .with_input_converter(romaji_converter)
        .with_live_corpus(Arc::new(MockMissOnThirdSelector {
            calls: AtomicUsize::new(0),
        }));
    let d_miss = RpcDispatcher::new(
        RedbEventStore::open(&miss_db).unwrap(),
        engine_miss,
        FixedClock::new(ts),
    );
    rpc(
        &d_miss,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": StudyActivityMode::SentenceProduction
        }),
    );
    let miss_batch = rpc(
        &d_miss,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "count": 5
        }),
    )
    .result
    .unwrap();
    assert_eq!(miss_batch["cards"].as_array().unwrap().len(), 2);

    // 3. VocabStandalone mode returns multi-reading canonical_reading (#375) + hint/give_up/feedback flush.
    let voc_db = tmp.path().join("vocab.redb");
    let d_voc = open_core_dispatcher(&voc_db, &bytes, ts, false);
    rpc(
        &d_voc,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": StudyActivityMode::VocabStandalone
        }),
    );
    let voc_batch = rpc(
        &d_voc,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "count": 4
        }),
    )
    .result
    .unwrap();
    let voc_cards = voc_batch["cards"].as_array().unwrap();
    assert_eq!(voc_cards.len(), 2);
    let tatsu_card = voc_cards
        .iter()
        .find(|c| c["prompt_id"] == "voc:d19.tatsu")
        .expect("voc:d19.tatsu in vocab batch");
    assert_eq!(tatsu_card["canonical_reading"], "たつ");
    assert_eq!(tatsu_card["accepted_answer"], "立つ");
    assert_eq!(tatsu_card["answer_glosses"][0]["reading"], "たつ");
    assert_eq!(tatsu_card["answer_ruby"][0]["reading"], "た");

    // Flush hint + give_up on card 0 and feedback.submit unseen_alt_challenge on card 1 in one tx.
    let voc_bid = voc_batch["batch_id"].as_str().unwrap();
    let voc_flush = rpc(
        &d_voc,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "actions": [
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": voc_bid,
                    "card_idx": 0,
                    "prompt_id": voc_cards[0]["prompt_id"],
                    "method": "session.hint"
                },
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": voc_bid,
                    "card_idx": 0,
                    "prompt_id": voc_cards[0]["prompt_id"],
                    "method": "session.give_up"
                },
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": voc_bid,
                    "card_idx": 1,
                    "prompt_id": voc_cards[1]["prompt_id"],
                    "method": "feedback.submit",
                    "kind": "unseen_alt_challenge",
                    "note": "variant"
                }
            ]
        }),
    )
    .result
    .unwrap();
    assert_eq!(voc_flush["session_rev"], 3);
    let vres = voc_flush["action_results"].as_array().unwrap();
    assert_eq!(vres[0]["status"], "in_progress");
    assert_eq!(vres[1]["given_up"], true);
    assert_eq!(vres[2]["abstained"], true);
}

#[test]
fn closed_batch_card_rejects_fresh_action_request_id_replay_across_tx_and_restart() {
    let tmp = TempDir::new().unwrap();
    let bytes = build_d19_pack(4, true);
    let ts = 1_700_000_000_000;
    let auth = AuthContext::new("learner-mf1-closed");

    // 1. Sentence card: same-tx, subsequent-tx, and cold-restart replay after `completed`.
    let sent_db = tmp.path().join("mf1_sentence.redb");
    let d_sent = open_core_dispatcher(&sent_db, &bytes, ts, false);
    let sent_batch = rpc(
        &d_sent,
        &auth,
        1,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "count": 3
        }),
    )
    .result
    .unwrap();
    let sent_bid = sent_batch["batch_id"].as_str().unwrap().to_owned();
    let sent_cards = sent_batch["cards"].as_array().unwrap();
    let c0_pid = sent_cards[0]["prompt_id"].as_str().unwrap().to_owned();
    let c1_pid = sent_cards[1]["prompt_id"].as_str().unwrap().to_owned();
    let c0_ans = sent_cards[0]["accepted_answer"]
        .as_str()
        .unwrap()
        .trim_end_matches('。')
        .to_owned();
    let c1_ans = sent_cards[1]["accepted_answer"]
        .as_str()
        .unwrap()
        .trim_end_matches('。')
        .to_owned();

    // 1a. Same-transaction duplicate coordinate with fresh action_request_id fails atomically.
    let same_tx_err = rpc(
        &d_sent,
        &auth,
        2,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "actions": [
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": sent_bid,
                    "card_idx": 0,
                    "prompt_id": c0_pid,
                    "method": "attempt.submit",
                    "input": c0_ans
                },
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": sent_bid,
                    "card_idx": 0,
                    "prompt_id": c0_pid,
                    "method": "attempt.submit",
                    "input": c0_ans
                }
            ]
        }),
    )
    .error
    .expect("same-tx replay of completed sentence card with fresh action_request_id must fail");
    assert_eq!(same_tx_err.code, ERR_INVALID_PARAMS);

    // Atomic rollback: zero score/completions committed by the rejected transaction.
    let after_abort = rpc(&d_sent, &auth, 3, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(after_abort["score"], 0);
    assert_eq!(after_abort["total_prompts_completed"], 0);

    // 1b. Commit card 0 cleanly once.
    let c0_aid = Uuid::new_v4();
    let commit_c0 = rpc(
        &d_sent,
        &auth,
        4,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "actions": [{
                "action_request_id": c0_aid,
                "batch_id": sent_bid,
                "card_idx": 0,
                "prompt_id": c0_pid,
                "method": "attempt.submit",
                "input": c0_ans
            }]
        }),
    )
    .result
    .unwrap();
    assert_eq!(commit_c0["session_rev"], 2);
    let score_after_c0 = commit_c0["score"].as_u64().unwrap();
    assert!(score_after_c0 > 0);

    // 1c. Subsequent-tx replay of card 0 with fresh action_request_id is rejected.
    let next_tx_err = rpc(
        &d_sent,
        &auth,
        5,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": sent_bid,
                "card_idx": 0,
                "prompt_id": c0_pid,
                "method": "attempt.submit",
                "input": c0_ans
            }]
        }),
    )
    .error
    .expect("subsequent-tx replay of completed sentence card must fail");
    assert_eq!(next_tx_err.code, ERR_INVALID_PARAMS);

    // 1d. Also commit `given_up` on card 1 and `abstained` (unseen_alt_challenge) on card 2.
    let c2_pid = sent_cards[2]["prompt_id"].as_str().unwrap().to_owned();
    let close_c1_c2 = rpc(
        &d_sent,
        &auth,
        6,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "actions": [
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": sent_bid,
                    "card_idx": 1,
                    "prompt_id": c1_pid,
                    "method": "session.give_up"
                },
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": sent_bid,
                    "card_idx": 2,
                    "prompt_id": c2_pid,
                    "method": "feedback.submit",
                    "kind": "unseen_alt_challenge",
                    "note": "alt"
                }
            ]
        }),
    )
    .result
    .unwrap();
    assert_eq!(close_c1_c2["session_rev"], 3);
    assert_eq!(close_c1_c2["score"], score_after_c0);
    let insp_before = rpc(
        &d_sent,
        &auth,
        7,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    drop(d_sent);

    // 1e. Cold-restart reopen: fresh action_request_id on completed (card 0), given_up (card 1),
    //     and abstained (card 2) are all rejected with ERR_INVALID_PARAMS, while idempotent
    //     replay of c0_aid still returns skipped_duplicate=true.
    let d_sent_reopen = open_core_dispatcher(&sent_db, &bytes, ts, false);
    for (req_id, card_idx, pid, method, input) in [
        (1, 0usize, &c0_pid, "attempt.submit", Some(c0_ans.as_str())),
        (2, 1usize, &c1_pid, "attempt.submit", Some(c1_ans.as_str())),
        (3, 1usize, &c1_pid, "session.give_up", None),
        (4, 2usize, &c2_pid, "attempt.submit", Some("きくが")),
    ] {
        let mut act = json!({
            "action_request_id": Uuid::new_v4(),
            "batch_id": sent_bid,
            "card_idx": card_idx,
            "prompt_id": pid,
            "method": method,
        });
        if let Some(inp) = input {
            act.as_object_mut()
                .unwrap()
                .insert("input".to_owned(), json!(inp));
        }
        let err = rpc(
            &d_sent_reopen,
            &auth,
            req_id,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 3,
                "session_id": "s1",
                "actions": [act]
            }),
        )
        .error
        .expect("cold-restart replay of closed sentence card must fail");
        assert_eq!(err.code, ERR_INVALID_PARAMS, "card_idx={card_idx}");
    }

    let idemp = rpc(
        &d_sent_reopen,
        &auth,
        5,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "actions": [{
                "action_request_id": c0_aid,
                "batch_id": sent_bid,
                "card_idx": 0,
                "prompt_id": c0_pid,
                "method": "attempt.submit",
                "input": c0_ans
            }]
        }),
    )
    .result
    .unwrap();
    assert_eq!(idemp["action_results"][0]["skipped_duplicate"], true);
    assert_eq!(idemp["action_results"][0]["status"], "already_committed");
    assert_eq!(idemp["score"], score_after_c0);

    let summary_sent = rpc(&d_sent_reopen, &auth, 6, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(summary_sent["score"], score_after_c0);
    assert_eq!(summary_sent["total_prompts_completed"], 1);
    let insp_after = rpc(
        &d_sent_reopen,
        &auth,
        7,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp_after, insp_before);

    // 2. Vocab card: same-tx, subsequent-tx, and cold-restart replay after `completed` & `given_up`.
    let voc_db = tmp.path().join("mf1_vocab.redb");
    let d_voc = open_core_dispatcher(&voc_db, &bytes, ts, false);
    rpc(
        &d_voc,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": StudyActivityMode::VocabStandalone
        }),
    );
    let voc_batch = rpc(
        &d_voc,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "count": 2
        }),
    )
    .result
    .unwrap();
    let voc_bid = voc_batch["batch_id"].as_str().unwrap().to_owned();
    let voc_cards = voc_batch["cards"].as_array().unwrap();
    let v0_pid = voc_cards[0]["prompt_id"].as_str().unwrap().to_owned();
    let v1_pid = voc_cards[1]["prompt_id"].as_str().unwrap().to_owned();
    let v0_ans = if v0_pid == "voc:d19.tatsu" {
        "tatsu"
    } else {
        "みず"
    };
    let v1_ans = if v1_pid == "voc:d19.tatsu" {
        "tatsu"
    } else {
        "みず"
    };

    // Same-tx replay on vocab card 0 rejected atomically.
    let voc_same_tx_err = rpc(
        &d_voc,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "actions": [
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": voc_bid,
                    "card_idx": 0,
                    "prompt_id": v0_pid,
                    "method": "attempt.submit",
                    "input": v0_ans
                },
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": voc_bid,
                    "card_idx": 0,
                    "prompt_id": v0_pid,
                    "method": "attempt.submit",
                    "input": v0_ans
                }
            ]
        }),
    )
    .error
    .expect("same-tx replay of completed vocab card must fail");
    assert_eq!(voc_same_tx_err.code, ERR_INVALID_PARAMS);

    // Complete vocab card 0 and give up vocab card 1 in one tx.
    let v0_aid = Uuid::new_v4();
    let voc_ok = rpc(
        &d_voc,
        &auth,
        4,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "actions": [
                {
                    "action_request_id": v0_aid,
                    "batch_id": voc_bid,
                    "card_idx": 0,
                    "prompt_id": v0_pid,
                    "method": "attempt.submit",
                    "input": v0_ans
                },
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": voc_bid,
                    "card_idx": 1,
                    "prompt_id": v1_pid,
                    "method": "session.give_up"
                }
            ]
        }),
    )
    .result
    .unwrap();
    assert_eq!(voc_ok["session_rev"], 3);
    let voc_score = voc_ok["score"].as_u64().unwrap();
    assert!(voc_score > 0);
    drop(d_voc);

    // Cold-restart reopen: replay on vocab card 0 (completed) and card 1 (given_up) both rejected.
    let d_voc_reopen = open_core_dispatcher(&voc_db, &bytes, ts + 5_000, false);
    for (req_id, card_idx, pid, ans) in [(1, 0usize, &v0_pid, v0_ans), (2, 1usize, &v1_pid, v1_ans)]
    {
        let err = rpc(
            &d_voc_reopen,
            &auth,
            req_id,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 3,
                "session_id": "s1",
                "actions": [{
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": voc_bid,
                    "card_idx": card_idx,
                    "prompt_id": pid,
                    "method": "attempt.submit",
                    "input": ans
                }]
            }),
        )
        .error
        .expect("cold-restart replay of closed vocab card must fail");
        assert_eq!(err.code, ERR_INVALID_PARAMS, "card_idx={card_idx}");
    }

    let voc_idemp = rpc(
        &d_voc_reopen,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 3,
            "session_id": "s1",
            "actions": [{
                "action_request_id": v0_aid,
                "batch_id": voc_bid,
                "card_idx": 0,
                "prompt_id": v0_pid,
                "method": "attempt.submit",
                "input": v0_ans
            }]
        }),
    )
    .result
    .unwrap();
    assert_eq!(voc_idemp["action_results"][0]["skipped_duplicate"], true);
    assert_eq!(
        voc_idemp["action_results"][0]["status"],
        "already_committed"
    );
    assert_eq!(voc_idemp["score"], voc_score);
}

#[test]
fn idempotent_retry_survives_beyond_64_actions_within_16_batch_window() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("window_512.redb");
    let bytes = build_d19_pack(40, false);
    let clock = Arc::new(AtomicI64::new(1_700_000_000_000));
    let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
        .unwrap()
        .with_input_converter(romaji_converter);
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        engine,
        SharedClock(Arc::clone(&clock)),
    );
    let auth = AuthContext::new("learner-window");

    let mut rev = 0u64;
    let mut rpc_id = 1u64;
    rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "activity_mode": StudyActivityMode::SentenceProduction
        }),
    );
    rev += 1;
    rpc_id += 1;

    let mut first_batch_id = String::new();
    let mut first_card_pid = String::new();
    let mut first_card_ans = String::new();
    let mut first_submit_aid = Uuid::nil();
    let mut total_actions = 0usize;
    let mut last_batch_id: Option<String> = None;

    // 10 batches * 4 cards * 2 actions (hint + submit) = 80 committed actions (> 64)
    // within the retained 16-batch window.
    for batch_idx in 0..10 {
        if batch_idx > 0 {
            clock.fetch_add(86_400_000, Ordering::SeqCst);
        }
        let mut pre_params = json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "count": 4
        });
        if let Some(ref prev_bid) = last_batch_id {
            pre_params
                .as_object_mut()
                .unwrap()
                .insert("after_batch_id".to_owned(), json!(prev_bid));
        }
        let pre = rpc(&d, &auth, rpc_id, METHOD_SESSION_PREFETCH_BATCH, pre_params)
            .result
            .unwrap();
        rev += 1;
        rpc_id += 1;

        let bid = pre["batch_id"].as_str().unwrap().to_owned();
        let cards = pre["cards"].as_array().unwrap();
        assert_eq!(cards.len(), 4);

        let mut actions = Vec::new();
        for (card_idx, card) in cards.iter().enumerate() {
            let pid = card["prompt_id"].as_str().unwrap().to_owned();
            let ans = card["accepted_answer"]
                .as_str()
                .unwrap()
                .trim_end_matches('。')
                .to_owned();
            let submit_aid = Uuid::new_v4();
            if batch_idx == 0 && card_idx == 0 {
                first_batch_id = bid.clone();
                first_card_pid = pid.clone();
                first_card_ans = ans.clone();
                first_submit_aid = submit_aid;
            }
            if card["deal_mode"] == "teach" {
                actions.push(json!({
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": bid,
                    "card_idx": card_idx,
                    "prompt_id": pid,
                    "method": "attempt.submit",
                    "input": ""
                }));
                total_actions += 1;
            }
            actions.push(json!({
                "action_request_id": Uuid::new_v4(),
                "batch_id": bid,
                "card_idx": card_idx,
                "prompt_id": pid,
                "method": "session.hint"
            }));
            actions.push(json!({
                "action_request_id": submit_aid,
                "batch_id": bid,
                "card_idx": card_idx,
                "prompt_id": pid,
                "method": "attempt.submit",
                "input": ans
            }));
            total_actions += 2;
        }
        let fl_resp = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "actions": actions
            }),
        );
        assert!(
            fl_resp.error.is_none(),
            "batch {batch_idx} flush failed: {:?}",
            fl_resp.error
        );
        let fl = fl_resp.result.unwrap();
        rev += 1;
        rpc_id += 1;
        assert_eq!(fl["session_rev"], rev);
        last_batch_id = Some(bid);
    }

    assert!(
        total_actions > 64,
        "expected >64 actions, got {total_actions}"
    );
    let score_before = rpc(&d, &auth, rpc_id, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap()["score"]
        .as_u64()
        .unwrap();
    drop(d);

    // After cold-restart, retrying the VERY FIRST action_request_id (> 64 actions ago) still
    // returns skipped_duplicate=true, status="already_committed" with 0 extra score, and
    // replaying that batch coordinate with a fresh action_request_id is still rejected.
    let d2 = open_core_dispatcher(&db_path, &bytes, clock.load(Ordering::SeqCst), false);
    let retry = rpc(
        &d2,
        &auth,
        1,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "actions": [{
                "action_request_id": first_submit_aid,
                "batch_id": first_batch_id,
                "card_idx": 0,
                "prompt_id": first_card_pid,
                "method": "attempt.submit",
                "input": first_card_ans
            }]
        }),
    )
    .result
    .unwrap();
    assert_eq!(retry["action_results"][0]["skipped_duplicate"], true);
    assert_eq!(retry["action_results"][0]["status"], "already_committed");
    assert_eq!(retry["score"], score_before);

    let fresh_err = rpc(
        &d2,
        &auth,
        2,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev + 1,
            "session_id": "s1",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": first_batch_id,
                "card_idx": 0,
                "prompt_id": first_card_pid,
                "method": "attempt.submit",
                "input": first_card_ans
            }]
        }),
    )
    .error
    .expect("fresh action_request_id on batch_0001 card 0 must be rejected");
    assert_eq!(fresh_err.code, ERR_INVALID_PARAMS);
}

#[test]
fn prefetch_and_flush_batch_report_early_consolidation_matching_strict_server() {
    let tmp = TempDir::new().unwrap();
    let bytes = build_d19_pack(7, true);
    let ts = 1_700_000_000_000;
    let auth = AuthContext::new("learner-ec-parity");

    let answer_for_sentence = |pid: &str| match pid {
        "st:d19.item1/intro" => "kaku_a",
        "st:d19.item2/intro" => "kaku_i",
        "st:d19.item3/intro" => "kaku_u",
        "st:d19.item4/intro" => "kaku_e",
        "st:d19.item5/intro" => "kaku_o",
        "st:d19.item6/intro" => "kaku_ka",
        "st:d19.item7/intro" => "kaku_ki",
        other => panic!("unexpected prompt_id {other}"),
    };

    let make_disp = |db_name: &str, strict: bool| {
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(romaji_converter)
            .with_selector_config(SelectorConfig {
                hybrid_overflow: HybridOverflowConfig::disabled(),
                ..SelectorConfig::default()
            });
        RpcDispatcher::new(
            RedbEventStore::open(tmp.path().join(db_name)).unwrap(),
            engine,
            FixedClock::new(ts),
        )
        .with_strict_server(strict)
    };

    // 1. wasm_batch: introduce 5 LPs to reach daily_new_cap=5, then verify flush_batch,
    //    prefetch_batch, and incomplete-card flush_batch all report early_consolidation=true.
    let d_batch = make_disp("ec_batch.redb", false);
    let mut rev = 0u64;
    let set_mode = rpc(
        &d_batch,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "activity_mode": StudyActivityMode::SentenceProduction
        }),
    );
    assert!(set_mode.error.is_none());
    rev += 1;

    let b1 = rpc(
        &d_batch,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "count": 3
        }),
    )
    .result
    .unwrap();
    rev = b1["session_rev"].as_u64().unwrap();
    assert_eq!(b1["pacing"]["early_consolidation"], false);
    assert_eq!(b1["pacing"]["daily_new_cap_reached"], false);

    let b1_id = b1["batch_id"].as_str().unwrap().to_owned();
    let b1_cards = b1["cards"].as_array().unwrap();
    assert_eq!(b1_cards.len(), 3);
    let b1_actions: Vec<Value> = b1_cards
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let pid = c["prompt_id"].as_str().unwrap();
            json!({
                "action_request_id": Uuid::new_v4(),
                "batch_id": b1_id,
                "card_idx": idx,
                "prompt_id": pid,
                "method": "attempt.submit",
                "input": answer_for_sentence(pid)
            })
        })
        .collect();
    let f0 = rpc(
        &d_batch,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "actions": b1_actions
        }),
    )
    .result
    .unwrap();
    rev = f0["session_rev"].as_u64().unwrap();
    assert_eq!(f0["pacing"]["early_consolidation"], false);
    assert_eq!(f0["pacing"]["daily_new_cap_reached"], false);

    let b1b = rpc(
        &d_batch,
        &auth,
        4,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "count": 4,
            "after_batch_id": b1_id
        }),
    )
    .result
    .unwrap();
    rev = b1b["session_rev"].as_u64().unwrap();
    assert_eq!(b1b["pacing"]["early_consolidation"], false);
    assert_eq!(b1b["pacing"]["daily_new_cap_reached"], false);
    let b1b_id = b1b["batch_id"].as_str().unwrap().to_owned();
    let b1b_cards = b1b["cards"].as_array().unwrap();
    assert_eq!(b1b_cards.len(), 2);
    let b1b_actions: Vec<Value> = b1b_cards
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let pid = c["prompt_id"].as_str().unwrap();
            json!({
                "action_request_id": Uuid::new_v4(),
                "batch_id": b1b_id,
                "card_idx": idx,
                "prompt_id": pid,
                "method": "attempt.submit",
                "input": answer_for_sentence(pid)
            })
        })
        .collect();
    let f1 = rpc(
        &d_batch,
        &auth,
        5,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "actions": b1b_actions
        }),
    )
    .result
    .unwrap();
    rev = f1["session_rev"].as_u64().unwrap();
    assert_eq!(f1["pacing"]["new_introduced_today"], 5);
    assert_eq!(f1["pacing"]["daily_new_cap"], 5);
    assert_eq!(f1["pacing"]["daily_new_cap_reached"], true);
    assert_eq!(f1["pacing"]["early_consolidation"], true);

    let b2_ec = rpc(
        &d_batch,
        &auth,
        6,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "count": 4,
            "after_batch_id": b1b_id
        }),
    )
    .result
    .unwrap();
    rev = b2_ec["session_rev"].as_u64().unwrap();
    assert_eq!(b2_ec["pacing"]["new_introduced_today"], 5);
    assert_eq!(b2_ec["pacing"]["daily_new_cap"], 5);
    assert_eq!(b2_ec["pacing"]["daily_new_cap_reached"], true);
    assert_eq!(b2_ec["pacing"]["early_consolidation"], true);

    let b2_id = b2_ec["batch_id"].as_str().unwrap().to_owned();
    let b2_c0 = &b2_ec["cards"].as_array().unwrap()[0];
    assert_eq!(b2_c0["stop_cue"], true);
    let b2_pid = b2_c0["prompt_id"].as_str().unwrap();
    let f2_hint = rpc(
        &d_batch,
        &auth,
        5,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": b2_id,
                "card_idx": 0,
                "prompt_id": b2_pid,
                "method": "session.hint"
            }]
        }),
    )
    .result
    .unwrap();
    rev = f2_hint["session_rev"].as_u64().unwrap();
    assert_eq!(f2_hint["pacing"]["early_consolidation"], true);
    assert_eq!(f2_hint["pacing"]["daily_new_cap_reached"], true);
    assert_eq!(f2_hint["pacing"]["daily_new_cap"], 5);

    // 2. Compare directly against strict_server session.next & session.resume after 5 completions.
    let d_strict = make_disp("ec_strict.redb", true);
    let mut s_rev = 0u64;
    let mut s_id = 1u64;
    rpc(
        &d_strict,
        &auth,
        s_id,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": s_rev,
            "session_id": "s1",
            "activity_mode": StudyActivityMode::SentenceProduction
        }),
    );
    s_rev += 1;
    s_id += 1;
    for _ in 0..5 {
        let n = rpc(
            &d_strict,
            &auth,
            s_id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": s_rev,
                "session_id": "s1"
            }),
        )
        .result
        .unwrap();
        s_rev = n["session_rev"].as_u64().unwrap();
        s_id += 1;
        let prompt_label = n["prompt"]["prompt"].as_str().unwrap();
        let inp = match prompt_label {
            "Prompt 1" => "kaku_a",
            "Prompt 2" => "kaku_i",
            "Prompt 3" => "kaku_u",
            "Prompt 4" => "kaku_e",
            "Prompt 5" => "kaku_o",
            "Prompt 6" => "kaku_ka",
            "Prompt 7" => "kaku_ki",
            other => panic!("unexpected prompt label {other}"),
        };
        let sub = rpc(
            &d_strict,
            &auth,
            s_id,
            "attempt.submit",
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": s_rev,
                "session_id": "s1",
                "input": inp
            }),
        )
        .result
        .unwrap();
        s_rev = sub["session_rev"].as_u64().unwrap();
        s_id += 1;
    }
    let strict_next = rpc(
        &d_strict,
        &auth,
        s_id,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": s_rev,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    let strict_resume = rpc(
        &d_strict,
        &auth,
        s_id + 1,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    for field in [
        "early_consolidation",
        "daily_new_cap_reached",
        "daily_new_cap",
        "new_introduced_today",
    ] {
        assert_eq!(
            b2_ec["pacing"][field], strict_next["pacing"][field],
            "prefetch {field}"
        );
        assert_eq!(
            f1["pacing"][field], strict_next["pacing"][field],
            "flush complete {field}"
        );
        assert_eq!(
            f2_hint["pacing"][field], strict_resume["pacing"][field],
            "flush hint {field}"
        );
    }

    // 3. Boosting daily_new_cap clears early_consolidation once the active EC card closes
    //    and in subsequent prefetch & flush calls.
    let boosted = rpc(
        &d_batch,
        &auth,
        6,
        METHOD_PROFILE_BOOST_DAILY_NEW,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "delta": 5
        }),
    )
    .result
    .unwrap();
    rev = boosted["session_rev"].as_u64().unwrap();
    assert_eq!(boosted["pacing"]["daily_new_cap"], 10);
    assert_eq!(boosted["pacing"]["daily_new_cap_reached"], false);

    let f2_close = rpc(
        &d_batch,
        &auth,
        7,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": b2_id,
                "card_idx": 0,
                "prompt_id": b2_pid,
                "method": "session.give_up"
            }]
        }),
    )
    .result
    .unwrap();
    rev = f2_close["session_rev"].as_u64().unwrap();
    assert_eq!(f2_close["pacing"]["early_consolidation"], false);
    assert_eq!(f2_close["pacing"]["daily_new_cap"], 10);
    assert_eq!(f2_close["pacing"]["daily_new_cap_reached"], false);

    let b3 = rpc(
        &d_batch,
        &auth,
        8,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "count": 2,
            "after_batch_id": b2_id
        }),
    )
    .result
    .unwrap();
    rev = b3["session_rev"].as_u64().unwrap();
    assert_eq!(b3["pacing"]["early_consolidation"], false);
    assert_eq!(b3["pacing"]["daily_new_cap"], 10);
    assert_eq!(b3["pacing"]["daily_new_cap_reached"], false);

    let b3_id = b3["batch_id"].as_str().unwrap().to_owned();
    let b3_c0_pid = b3["cards"][0]["prompt_id"].as_str().unwrap();
    let f3 = rpc(
        &d_batch,
        &auth,
        8,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": b3_id,
                "card_idx": 0,
                "prompt_id": b3_c0_pid,
                "method": "attempt.submit",
                "input": answer_for_sentence(b3_c0_pid)
            }]
        }),
    )
    .result
    .unwrap();
    assert_eq!(f3["pacing"]["early_consolidation"], false);
    assert_eq!(f3["pacing"]["daily_new_cap"], 10);
    assert_eq!(f3["pacing"]["daily_new_cap_reached"], false);

    // 4. VocabStandalone mode: reaching cap reports early_consolidation=true in flush & prefetch.
    let vocab_items: Vec<Value> = ["みず", "たつ", "ねこ", "いぬ", "とり", "やま"]
        .into_iter()
        .enumerate()
        .map(|(idx, word)| {
            let i = idx + 1;
            json!({
                "vocab_item_id": format!("voc:d19.ec{i}"),
                "lp_id": format!("lp:lex.d19.ec{i}"),
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": format!("word {i}"),
                "accepted_surfaces": [word],
                "canonical_display": word,
                "canonical_reading": word,
                "accepted_readings": [word],
                "hint_cues": ["cue"]
            })
        })
        .collect();
    let v_pack_json = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d19-ec-vocab",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview", "teach": "New", "example": "Example", "practice": "Practice",
            "so_far": "So far", "more_needed": "More needed", "placed": "Placed",
            "not_placed": "Not placed", "duplicate": "Duplicate", "bind": "Bind",
            "register_mismatch": "Register mismatch", "order": "Order", "complete": "Complete",
            "hint": "Hint", "answer": "Answer", "challenge": "Challenge", "actions": "Actions",
            "continue": "Continue", "stop": "Stop", "again": "Again", "saved": "Saved", "review": "Review"
        },
        "items": [make_sentence_item(1, "あい", "が", None)],
        "vocab_items": vocab_items
    });
    let v_bytes = serde_json::to_vec(&v_pack_json).unwrap();
    let v_engine = CoreSessionEngine::from_preview_pack_bytes(&v_bytes)
        .unwrap()
        .with_selector_config(SelectorConfig {
            hybrid_overflow: HybridOverflowConfig::disabled(),
            ..SelectorConfig::default()
        });
    let d_voc = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("ec_vocab.redb")).unwrap(),
        v_engine,
        FixedClock::new(ts),
    );
    rpc(
        &d_voc,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "sv",
            "activity_mode": StudyActivityMode::VocabStandalone
        }),
    );
    let vb1 = rpc(
        &d_voc,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "sv",
            "count": 5
        }),
    )
    .result
    .unwrap();
    let vb1_id = vb1["batch_id"].as_str().unwrap().to_owned();
    let vb1_actions: Vec<Value> = vb1["cards"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            json!({
                "action_request_id": Uuid::new_v4(),
                "batch_id": vb1_id,
                "card_idx": idx,
                "prompt_id": c["prompt_id"],
                "method": "attempt.submit",
                "input": c["accepted_answer"]
            })
        })
        .collect();
    let vf1 = rpc(
        &d_voc,
        &auth,
        3,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": vb1["session_rev"],
            "session_id": "sv",
            "actions": vb1_actions
        }),
    )
    .result
    .unwrap();
    assert_eq!(vf1["pacing"]["new_introduced_today"], 5);
    assert_eq!(vf1["pacing"]["daily_new_cap"], 5);
    assert_eq!(vf1["pacing"]["daily_new_cap_reached"], true);
    assert_eq!(vf1["pacing"]["early_consolidation"], true);

    let vb2 = rpc(
        &d_voc,
        &auth,
        4,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": vf1["session_rev"],
            "session_id": "sv",
            "count": 4,
            "after_batch_id": vb1_id
        }),
    )
    .result
    .unwrap();
    assert_eq!(vb2["pacing"]["early_consolidation"], true);
    assert_eq!(vb2["pacing"]["daily_new_cap_reached"], true);
    assert_eq!(vb2["pacing"]["daily_new_cap"], 5);
}

#[test]
fn batch_vocab_standalone_persists_tail_cursor_across_cold_restart() {
    let tmp = TempDir::new().expect("tempdir");
    let db_path = tmp.path().join("vocab_tail_cursor_restart.redb");
    let ts = 1_700_000_000_000i64;
    let auth = AuthContext::new("learner-vocab-tail");

    let mut vocab_items: Vec<Value> = ["みず", "たつ", "ねこ"]
        .into_iter()
        .enumerate()
        .map(|(idx, word)| {
            let i = idx + 1;
            json!({
                "vocab_item_id": format!("voc:d19.nt{i}"),
                "lp_id": format!("lp:lex.d19.nt{i}"),
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "is_tail": false,
                "quiz_kind": "meaning_to_surface",
                "prompt_token": format!("non-tail word {i}"),
                "accepted_surfaces": [word],
                "canonical_display": word,
                "canonical_reading": word,
                "accepted_readings": [word],
                "hint_cues": ["cue"]
            })
        })
        .collect();
    vocab_items.push(json!({
        "vocab_item_id": "voc:d19.tail1",
        "lp_id": "lp:lex.d19.tail1",
        "lp_kind": "lexeme_sense",
        "fixture_kind": "production",
        "rubric_points_eligible": false,
        "band": "N1",
        "is_tail": true,
        "quiz_kind": "meaning_to_surface",
        "prompt_token": "tail word",
        "accepted_surfaces": ["やま"],
        "canonical_display": "やま",
        "canonical_reading": "やま",
        "accepted_readings": ["やま"],
        "hint_cues": ["cue"]
    }));

    let pack_json = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d19-vocab-tail-cursor",
        "rubric_points": 0,
        "labels": {
            "preview": "Preview", "teach": "New", "example": "Example", "practice": "Practice",
            "so_far": "So far", "more_needed": "More needed", "placed": "Placed",
            "not_placed": "Not placed", "duplicate": "Duplicate", "bind": "Bind",
            "register_mismatch": "Register mismatch", "order": "Order", "complete": "Complete",
            "hint": "Hint", "answer": "Answer", "challenge": "Challenge", "actions": "Actions",
            "continue": "Continue", "stop": "Stop", "again": "Again", "saved": "Saved", "review": "Review"
        },
        "items": [make_sentence_item(1, "あい", "が", None)],
        "vocab_items": vocab_items
    });
    let pack_bytes = serde_json::to_vec(&pack_json).unwrap();

    let make_engine = || {
        CoreSessionEngine::from_preview_pack_bytes(&pack_bytes)
            .unwrap()
            .with_selector_config(SelectorConfig {
                tail_quota: 0.4,
                hybrid_overflow: HybridOverflowConfig::disabled(),
                ..SelectorConfig::default()
            })
    };

    // Session 1: prefetch 2 non-tail cards (accumulates vocab_tail_cursor.deficit = 0.8) and flush.
    let (b1_id, rev_after_b1) = {
        let d1 = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            make_engine(),
            FixedClock::new(ts),
        );
        rpc(
            &d1,
            &auth,
            1,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "sv",
                "activity_mode": StudyActivityMode::VocabStandalone
            }),
        );
        let b1 = rpc(
            &d1,
            &auth,
            2,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "sv",
                "count": 2
            }),
        )
        .result
        .unwrap();
        let b1_id = b1["batch_id"].as_str().unwrap().to_owned();
        let b1_cards = b1["cards"].as_array().unwrap();
        assert_eq!(b1_cards.len(), 2);
        assert_ne!(b1_cards[0]["prompt_id"], "voc:d19.tail1");
        assert_ne!(b1_cards[1]["prompt_id"], "voc:d19.tail1");

        let b1_actions: Vec<Value> = b1_cards
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                json!({
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": b1_id,
                    "card_idx": idx,
                    "prompt_id": c["prompt_id"],
                    "method": "attempt.submit",
                    "input": c["accepted_answer"]
                })
            })
            .collect();
        let f1 = rpc(
            &d1,
            &auth,
            3,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": b1["session_rev"],
                "session_id": "sv",
                "actions": b1_actions
            }),
        )
        .result
        .unwrap();
        (b1_id, f1["session_rev"].as_u64().unwrap())
    };

    // Cold restart 1: reopen RedbEventStore. Persisted deficit (0.8) + 0.4 >= 1.0 must select tail1.
    let (b2_id, rev_after_b2) = {
        let d2 = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            make_engine(),
            FixedClock::new(ts + 60_000),
        );
        let b2 = rpc(
            &d2,
            &auth,
            4,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev_after_b1,
                "session_id": "sv",
                "count": 1,
                "after_batch_id": b1_id
            }),
        )
        .result
        .unwrap();
        let b2_id = b2["batch_id"].as_str().unwrap().to_owned();
        let b2_cards = b2["cards"].as_array().unwrap();
        assert_eq!(b2_cards.len(), 1);
        assert_eq!(
            b2_cards[0]["prompt_id"], "voc:d19.tail1",
            "persisted vocab_tail_cursor must reserve the tail item after cold restart"
        );

        let f2 = rpc(
            &d2,
            &auth,
            5,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": b2["session_rev"],
                "session_id": "sv",
                "actions": [{
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": b2_id,
                    "card_idx": 0,
                    "prompt_id": "voc:d19.tail1",
                    "method": "attempt.submit",
                    "input": b2_cards[0]["accepted_answer"]
                }]
            }),
        )
        .result
        .unwrap();
        (b2_id, f2["session_rev"].as_u64().unwrap())
    };

    // Cold restart 2: deficit was reset to 0.2 after serving tail1, so next pick is non-tail nt3.
    let d3 = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        make_engine(),
        FixedClock::new(ts + 120_000),
    );
    let b3 = rpc(
        &d3,
        &auth,
        6,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev_after_b2,
            "session_id": "sv",
            "count": 1,
            "after_batch_id": b2_id
        }),
    )
    .result
    .unwrap();
    assert_eq!(b3["cards"][0]["prompt_id"], "voc:d19.nt3");
}

#[test]
fn vocab_graded_increments_turns_since_dismiss_across_cold_restart() {
    let bytes = build_d19_pack(7, true);
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("vocab_dismiss.redb");
    let auth = AuthContext::new("vocab-dismiss-user");
    let mut ts = 1_700_000_000_000i64;
    let mut rev = 0u64;
    let mut id = 1u64;

    let answer_for_prompt = |prompt: &str| -> &'static str {
        match prompt {
            "Prompt 1" => "kaku_a",
            "Prompt 2" => "kaku_i",
            "Prompt 3" => "kaku_u",
            "Prompt 4" => "kaku_e",
            "Prompt 5" => "kaku_o",
            "Prompt 6" => "kaku_ka",
            "Prompt 7" => "kaku_ki",
            other => panic!("unexpected sentence prompt {other}"),
        }
    };

    // Complete 6 fast sentence turns in SentenceProduction to trigger `placement_offer == true`.
    {
        let clock = SharedClock(Arc::new(AtomicI64::new(ts)));
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(romaji_converter);
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            engine,
            clock.clone(),
        )
        .with_admin_inspector(true);

        rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "activity_mode": "sentence_production"
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;

        for _ in 0..6 {
            let next = rpc(
                &d,
                &auth,
                id,
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
            )
            .result
            .unwrap();
            id += 1;
            rev += 1;
            let p = next["prompt"]["prompt"].as_str().unwrap().to_owned();
            if next["deal_mode"] == "teach" {
                rpc(
                    &d,
                    &auth,
                    id,
                    METHOD_ATTEMPT_SUBMIT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
                )
                .result
                .unwrap();
                id += 1;
                rev += 1;
            }
            ts += 5_000;
            clock.0.store(ts, Ordering::SeqCst);
            rpc(
                &d,
                &auth,
                id,
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s1",
                    "input": answer_for_prompt(&p)
                }),
            )
            .result
            .unwrap();
            id += 1;
            rev += 1;
            ts += 10_000;
            clock.0.store(ts, Ordering::SeqCst);
        }

        let dis = rpc(
            &d,
            &auth,
            id,
            METHOD_PLACEMENT_DISMISS_OFFER,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        assert_eq!(dis["pacing"]["placement_offer"], false);

        let insp_dis = rpc(
            &d,
            &auth,
            id,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        id += 1;
        assert_eq!(insp_dis["placement"]["dismiss_count"], 1);
        assert_eq!(insp_dis["placement"]["turns_since_dismiss"], 0);

        // Switch to vocab_standalone and complete 1 vocab turn (emits ACTION_VOCAB_GRADED).
        rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "activity_mode": "vocab_standalone"
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;

        let vn = rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        let v_ans = if vn["prompt"]["cue_code"] == "to stand up" {
            "たつ"
        } else {
            "みず"
        };
        ts += 5_000;
        clock.0.store(ts, Ordering::SeqCst);
        let vg = rpc(
            &d,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": v_ans
            }),
        )
        .result
        .unwrap();
        assert_eq!(vg["completed"], true);

        let insp = rpc(
            &d,
            &auth,
            id + 1,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(insp["placement"]["turns_since_dismiss"], 1);
    }

    // Cold restart: reopen RedbEventStore and confirm turns_since_dismiss == 1 persists.
    let engine_reopen = CoreSessionEngine::from_preview_pack_bytes(&bytes)
        .unwrap()
        .with_input_converter(romaji_converter);
    let d_reopen = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        engine_reopen,
        FixedClock::new(ts + 5_000),
    )
    .with_admin_inspector(true);
    let insp_reopen = rpc(
        &d_reopen,
        &auth,
        1,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp_reopen["placement"]["turns_since_dismiss"], 1);
}

#[test]
fn mixed_interleaved_vocab_cooldown_refresh_rotates_distinct_lps() {
    let mut item = serde_json::from_value::<Value>(json!(
        serde_json::from_slice::<Value>(&build_d19_pack(1, true)).unwrap()["items"][0]
    ))
    .unwrap();
    item["prereq_lps"] = json!(["lp:missing.prereq"]);

    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": serde_json::from_slice::<Value>(&build_d19_pack(1, true)).unwrap()["labels"],
        "items": [item],
        "vocab_items": [
            {
                "vocab_item_id": "voc:rot.alpha",
                "lp_id": "lp:rot.alpha",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "Alpha",
                "accepted_surfaces": ["あぱ"],
                "canonical_display": "あぱ",
                "accepted_readings": ["あぱ"],
                "hint_cues": ["Alpha hint"],
                "confusables": [],
                "is_holdout": false,
                "is_root": true
            },
            {
                "vocab_item_id": "voc:rot.beta",
                "lp_id": "lp:rot.beta",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": "N5",
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "Beta",
                "accepted_surfaces": ["べた"],
                "canonical_display": "べた",
                "accepted_readings": ["べた"],
                "hint_cues": ["Beta hint"],
                "confusables": [],
                "is_holdout": false,
                "is_root": true
            }
        ]
    });
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap();
    let d = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("rot.redb")).unwrap(),
        engine,
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("rot-user");

    let mut rev = 0u64;
    let mut id = 1u64;
    rpc(
        &d,
        &auth,
        id,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "activity_mode": "mixed_interleaved"
        }),
    )
    .result
    .unwrap();
    id += 1;
    rev += 1;

    // Turns 1 & 2 introduce the 2 root vocab items into same-day cooldown.
    let mut introduced = Vec::new();
    for _ in 0..2 {
        let n = rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        let tok = n["prompt"]["cue_code"].as_str().unwrap().to_owned();
        let ans = if tok == "Alpha" { "あぱ" } else { "べた" };
        introduced.push(tok);
        rpc(
            &d,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": ans
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
    }
    assert_eq!(introduced.len(), 2);

    // Turns 3 & 4 hit MixedInterleaved EarlyConsolidation CooldownRefresh and must rotate distinct LPs.
    let mut refresh_tokens = Vec::new();
    for _ in 0..2 {
        let n = rpc(
            &d,
            &auth,
            id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        assert_eq!(n["pacing"]["early_consolidation"], true);
        let tok = n["prompt"]["cue_code"].as_str().unwrap().to_owned();
        let ans = if tok == "Alpha" { "あぱ" } else { "べた" };
        refresh_tokens.push(tok);
        rpc(
            &d,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": ans
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
    }
    assert_ne!(
        refresh_tokens[0], refresh_tokens[1],
        "MixedInterleaved CooldownRefresh must rotate distinct LPs: {refresh_tokens:?}"
    );
}

#[test]
fn prefetch_batch_carries_near_miss_hints_ruby_and_evolves_teach_example_with_prov_snap() {
    let make_item = |id: &str,
                     target_lp: &str,
                     role: &str,
                     support_lps: Vec<&str>,
                     answer: &str,
                     surface: &str,
                     example_en: &str| {
        json!({
            "id": id,
            "target_lp": target_lp,
            "role": role,
            "explanation": format!("Explanation for {target_lp}"),
            "example": format!("{answer} ({surface}) \"{example_en}\""),
            "self_teach_example": {
                "example": format!("{answer} ({surface}) \"{example_en}\""),
                "target_surface": surface,
                "target_ruby": [{ "text": surface }],
                "example_reading": surface,
                "example_en": example_en
            },
            "prompt": format!("Prompt {id}"),
            "support": [],
            "support_lps": support_lps,
            "hint": "Hint",
            "answer": answer,
            "answer_ruby": [{ "text": answer }],
            "near_miss_hints": {
                "s0": {
                    "ざじ": "Use 食べる here."
                }
            },
            "near_miss_hints_ruby": {
                "s0": {
                    "ざじ": [
                        { "text": "Use " },
                        { "text": "食", "reading": "た" },
                        { "text": "べる here." }
                    ]
                }
            },
            "lattice": {
                "lattice_id": format!("preview:{id}"),
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [{
                    "id": "s0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": "r_ok",
                            "accepted_surfaces": [surface],
                            "canonical_display": surface,
                            "probed_lps": [target_lp]
                        },
                        {
                            "id": "r_nm",
                            "accepted_surfaces": ["ざじ"],
                            "canonical_display": "ざじ",
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": [target_lp],
                            "contrast_code": "contrast_near_miss"
                        }
                    ]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        })
    };

    // Card 0 teaches `lp:sup.known`. Once provisional state advances in `prefetch_batch`,
    // Card 1 (`lp:gram.target`) sees `lp:sup.known` in `prov_snap` and picks `sib_known`
    // ("まみ。") instead of `intro` ("ぽぱ。").
    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": serde_json::from_slice::<Value>(&build_d19_pack(1, false)).unwrap()["labels"],
        "items": [
            make_item(
                "st:sup.known/intro",
                "lp:sup.known",
                "intro",
                vec![],
                "ぱぴ。",
                "ぱぴ",
                "Known support"
            ),
            make_item(
                "st:gram.target/quizzed",
                "lp:gram.target",
                "probe",
                vec![],
                "ぷぺ。",
                "ぷぺ",
                "Quizzed answer"
            ),
            make_item(
                "st:gram.target/intro",
                "lp:gram.target",
                "intro",
                vec!["lp:sup.unknown"],
                "ぽぱ。",
                "ぽぱ",
                "Intro unknown support"
            ),
            make_item(
                "st:gram.target/sib_known",
                "lp:gram.target",
                "delayed_1",
                vec!["lp:sup.known"],
                "まみ。",
                "まみ",
                "Sibling known support"
            ),
            make_item(
                "st:sup.unknown/intro",
                "lp:sup.unknown",
                "intro",
                vec![],
                "むめ。",
                "むめ",
                "Unknown support"
            )
        ]
    });

    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("prefetch_teach_nm.redb");
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("pf-teach-nm");

    let pf = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "count": 2
        }),
    )
    .result
    .unwrap();
    let batch_id = pf["batch_id"].as_str().unwrap().to_owned();
    let cards = pf["cards"].as_array().unwrap();
    assert_eq!(cards.len(), 2);
    assert_eq!(cards[0]["prompt_id"], "st:sup.known/intro");
    assert_eq!(cards[1]["prompt_id"], "st:gram.target/quizzed");
    assert_eq!(cards[1]["deal_mode"], "teach");
    assert_eq!(cards[1]["teaching"]["example_ja"], "まみ。");
    assert_eq!(
        cards[1]["near_miss_hints_ruby"]["s0"]["ざじ"],
        json!([
            { "text": "Use " },
            { "text": "食", "reading": "た" },
            { "text": "べる here." }
        ])
    );
    let expected_teaching = cards[1]["teaching"].clone();

    // Flush completion of Card 0 and near-miss submission on Card 1 (leaving Card 1 active).
    let flush = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s1",
            "actions": [
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": batch_id,
                    "card_idx": 0,
                    "prompt_id": "st:sup.known/intro",
                    "method": "attempt.submit",
                    "input": "ぱぴ"
                },
                {
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": batch_id,
                    "card_idx": 1,
                    "prompt_id": "st:gram.target/quizzed",
                    "method": "attempt.submit",
                    "input": "ざじ"
                }
            ]
        }),
    )
    .result
    .unwrap();
    let r1 = &flush["action_results"][1]["view"];
    assert_eq!(r1["feedback_code"], "REJECT_CONTRAST_NEAR_MISS");
    assert_eq!(r1["near_miss_hint"], "Use 食べる here.");
    assert_eq!(
        r1["near_miss_hint_ruby"],
        cards[1]["near_miss_hints_ruby"]["s0"]["ざじ"]
    );
    assert_eq!(r1["teaching"], expected_teaching);

    // Resume after flush preserves the exact runtime-selected teaching card.
    let resumed = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(resumed["active_prompt"]["teaching"], expected_teaching);
}

#[test]
fn prefetch_after_batch_id_skips_unclosed_cards_and_respects_daily_new_cap() {
    let tmp = TempDir::new().unwrap();
    let auth = AuthContext::new("learner-after-batch");
    let ts = 1_700_000_000_000i64;

    let answer_for_sentence = |pid: &str| -> &'static str {
        match pid {
            "st:d19.item1/intro" => "kaku_a",
            "st:d19.item2/intro" => "kaku_i",
            "st:d19.item3/intro" => "kaku_u",
            "st:d19.item4/intro" => "kaku_e",
            "st:d19.item5/intro" => "kaku_o",
            "st:d19.item6/intro" => "kaku_ka",
            "st:d19.item7/intro" => "kaku_ki",
            other => panic!("unexpected sentence prompt {other}"),
        }
    };

    // 1. Sentence IntroduceNew + daily_new_cap=5 across partial flush boundary, then DueReview.
    {
        let bytes = build_d19_pack(7, false);
        let clock = Arc::new(AtomicI64::new(ts));
        let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_input_converter(romaji_converter)
            .with_selector_config(SelectorConfig {
                hybrid_overflow: HybridOverflowConfig::disabled(),
                ..SelectorConfig::default()
            });
        let d = RpcDispatcher::new(
            RedbEventStore::open(tmp.path().join("sentence_after_batch.redb")).unwrap(),
            engine,
            SharedClock(Arc::clone(&clock)),
        );
        rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
                "activity_mode": StudyActivityMode::SentenceProduction
            }),
        );

        // Introduce 2 cards first so 2/5 daily_new_cap is committed before batch_0002.
        let b0 = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s1",
                "count": 2
            }),
        )
        .result
        .unwrap();
        let b0_id = b0["batch_id"].as_str().unwrap().to_owned();
        let b0_actions: Vec<Value> = b0["cards"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let pid = c["prompt_id"].as_str().unwrap();
                json!({
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": b0_id,
                    "card_idx": idx,
                    "prompt_id": pid,
                    "method": "attempt.submit",
                    "input": answer_for_sentence(pid)
                })
            })
            .collect();
        let f0 = rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": b0["session_rev"],
                "session_id": "s1",
                "actions": b0_actions
            }),
        )
        .result
        .unwrap();
        assert_eq!(f0["pacing"]["new_introduced_today"], 2);

        // Prefetch 3 cards (daily cap slots 3, 4, 5). Flush only card_idx 0 and 1, leaving 2 unclosed.
        let b1 = rpc(
            &d,
            &auth,
            4,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": f0["session_rev"],
                "session_id": "s1",
                "count": 3,
                "after_batch_id": b0_id
            }),
        )
        .result
        .unwrap();
        let b1_id = b1["batch_id"].as_str().unwrap().to_owned();
        let b1_cards = b1["cards"].as_array().unwrap();
        assert_eq!(b1_cards.len(), 3);
        let unclosed_pid = b1_cards[2]["prompt_id"].as_str().unwrap().to_owned();

        let b1_partial_actions: Vec<Value> = b1_cards[..2]
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let pid = c["prompt_id"].as_str().unwrap();
                json!({
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": b1_id,
                    "card_idx": idx,
                    "prompt_id": pid,
                    "method": "attempt.submit",
                    "input": answer_for_sentence(pid)
                })
            })
            .collect();
        let f1 = rpc(
            &d,
            &auth,
            5,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": b1["session_rev"],
                "session_id": "s1",
                "actions": b1_partial_actions
            }),
        )
        .result
        .unwrap();
        assert_eq!(f1["pacing"]["new_introduced_today"], 4);

        // Prefetch next batch while card_idx=2 (5th daily new LP) is still unclosed!
        // Must NOT duplicate unclosed card_idx=2 AND must respect daily_new_cap=5 (no 6th Teach).
        let b2 = rpc(
            &d,
            &auth,
            6,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": f1["session_rev"],
                "session_id": "s1",
                "count": 3,
                "after_batch_id": b1_id
            }),
        )
        .result
        .unwrap();
        let b2_cards = b2["cards"].as_array().unwrap();
        assert!(
            b2_cards
                .iter()
                .all(|c| c["prompt_id"].as_str().unwrap() != unclosed_pid),
            "batch_0003 duplicated unclosed card {unclosed_pid}: {b2_cards:?}"
        );
        assert!(
            b2_cards.iter().all(|c| c["deal_mode"] != "teach"),
            "batch_0003 exceeded daily_new_cap=5 past unclosed IntroduceNew card: {b2_cards:?}"
        );

        // Now close b1's card_idx=2, advance +10 days so LPs are DueReview, and verify
        // DueReview partial flush leaves zero overlap with the subsequent prefetch batch.
        let f1_tail = rpc(
            &d,
            &auth,
            7,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": b2["session_rev"],
                "session_id": "s1",
                "actions": [{
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": b1_id,
                    "card_idx": 2,
                    "prompt_id": unclosed_pid,
                    "method": "attempt.submit",
                    "input": answer_for_sentence(&unclosed_pid)
                }]
            }),
        )
        .result
        .unwrap();

        clock.fetch_add(10 * 86_400_000, Ordering::SeqCst);
        let rev_b1 = rpc(
            &d,
            &auth,
            8,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": f1_tail["session_rev"],
                "session_id": "s1",
                "count": 3,
                "after_batch_id": b1_id
            }),
        )
        .result
        .unwrap();
        let rev_b1_id = rev_b1["batch_id"].as_str().unwrap().to_owned();
        let rev_b1_cards = rev_b1["cards"].as_array().unwrap();
        assert_eq!(rev_b1_cards.len(), 3);
        let unclosed_rev_pid = rev_b1_cards[2]["prompt_id"].as_str().unwrap().to_owned();

        let rev_partial: Vec<Value> = rev_b1_cards[..2]
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let pid = c["prompt_id"].as_str().unwrap();
                json!({
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": rev_b1_id,
                    "card_idx": idx,
                    "prompt_id": pid,
                    "method": "attempt.submit",
                    "input": answer_for_sentence(pid)
                })
            })
            .collect();
        let rev_f1 = rpc(
            &d,
            &auth,
            9,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev_b1["session_rev"],
                "session_id": "s1",
                "actions": rev_partial
            }),
        )
        .result
        .unwrap();

        let rev_b2 = rpc(
            &d,
            &auth,
            10,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev_f1["session_rev"],
                "session_id": "s1",
                "count": 3,
                "after_batch_id": rev_b1_id
            }),
        )
        .result
        .unwrap();
        let rev_b2_cards = rev_b2["cards"].as_array().unwrap();
        assert!(!rev_b2_cards.is_empty());
        assert!(
            rev_b2_cards
                .iter()
                .all(|c| c["prompt_id"].as_str().unwrap() != unclosed_rev_pid),
            "DueReview prefetch duplicated unclosed card {unclosed_rev_pid}: {rev_b2_cards:?}"
        );
    }

    // 2. Standalone vocab: prefetch(3, None) -> flush 0,1 (leaving 2 unclosed) ->
    //    prefetch(3, Some(b1)) must have zero overlap AND respect daily_new_cap=5.
    {
        let vocab_items: Vec<Value> = ["みず", "たつ", "ねこ", "いぬ", "とり", "やま", "かわ"]
            .into_iter()
            .enumerate()
            .map(|(idx, word)| {
                let i = idx + 1;
                json!({
                    "vocab_item_id": format!("voc:d19.ab{i}"),
                    "lp_id": format!("lp:lex.d19.ab{i}"),
                    "lp_kind": "lexeme_sense",
                    "fixture_kind": "production",
                    "rubric_points_eligible": false,
                    "band": "N5",
                    "quiz_kind": "meaning_to_surface",
                    "prompt_token": format!("word ab{i}"),
                    "accepted_surfaces": [word],
                    "canonical_display": word,
                    "canonical_reading": word,
                    "accepted_readings": [word],
                    "hint_cues": ["cue"]
                })
            })
            .collect();
        let mut pack: Value = serde_json::from_slice(&build_d19_pack(1, false)).unwrap();
        pack["vocab_items"] = Value::Array(vocab_items);
        let v_bytes = serde_json::to_vec(&pack).unwrap();
        let v_engine = CoreSessionEngine::from_preview_pack_bytes(&v_bytes)
            .unwrap()
            .with_selector_config(SelectorConfig {
                hybrid_overflow: HybridOverflowConfig::disabled(),
                ..SelectorConfig::default()
            });
        let d_voc = RpcDispatcher::new(
            RedbEventStore::open(tmp.path().join("vocab_after_batch.redb")).unwrap(),
            v_engine,
            FixedClock::new(ts),
        );
        rpc(
            &d_voc,
            &auth,
            1,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "sv",
                "activity_mode": StudyActivityMode::VocabStandalone
            }),
        );

        let vb0 = rpc(
            &d_voc,
            &auth,
            2,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "sv",
                "count": 2
            }),
        )
        .result
        .unwrap();
        let vb0_id = vb0["batch_id"].as_str().unwrap().to_owned();
        let vb0_actions: Vec<Value> = vb0["cards"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                json!({
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": vb0_id,
                    "card_idx": idx,
                    "prompt_id": c["prompt_id"],
                    "method": "attempt.submit",
                    "input": c["accepted_answer"]
                })
            })
            .collect();
        let vf0 = rpc(
            &d_voc,
            &auth,
            3,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": vb0["session_rev"],
                "session_id": "sv",
                "actions": vb0_actions
            }),
        )
        .result
        .unwrap();
        assert_eq!(vf0["pacing"]["new_introduced_today"], 2);

        let vb1 = rpc(
            &d_voc,
            &auth,
            4,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": vf0["session_rev"],
                "session_id": "sv",
                "count": 3,
                "after_batch_id": vb0_id
            }),
        )
        .result
        .unwrap();
        let vb1_id = vb1["batch_id"].as_str().unwrap().to_owned();
        let vb1_cards = vb1["cards"].as_array().unwrap();
        assert_eq!(vb1_cards.len(), 3);
        let unclosed_vocab_pid = vb1_cards[2]["prompt_id"].as_str().unwrap().to_owned();

        let vb1_partial: Vec<Value> = vb1_cards[..2]
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                json!({
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": vb1_id,
                    "card_idx": idx,
                    "prompt_id": c["prompt_id"],
                    "method": "attempt.submit",
                    "input": c["accepted_answer"]
                })
            })
            .collect();
        let vf1 = rpc(
            &d_voc,
            &auth,
            5,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": vb1["session_rev"],
                "session_id": "sv",
                "actions": vb1_partial
            }),
        )
        .result
        .unwrap();
        assert_eq!(vf1["pacing"]["new_introduced_today"], 4);

        let vb2 = rpc(
            &d_voc,
            &auth,
            6,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": vf1["session_rev"],
                "session_id": "sv",
                "count": 3,
                "after_batch_id": vb1_id
            }),
        )
        .result
        .unwrap();
        let vb2_cards = vb2["cards"].as_array().unwrap();
        assert!(
            vb2_cards
                .iter()
                .all(|c| c["prompt_id"].as_str().unwrap() != unclosed_vocab_pid),
            "vocab batch_0003 duplicated unclosed card {unclosed_vocab_pid}: {vb2_cards:?}"
        );
        assert!(
            vb2_cards
                .iter()
                .all(|c| c["srs_update_eligible"] == false || c["stop_cue"] == true),
            "vocab batch_0003 introduced beyond daily_new_cap=5: {vb2_cards:?}"
        );
    }
}

#[test]
fn mixed_interleaved_introduces_unintroduced_vocab_and_honors_daily_new_cap() {
    let vocab_items: Vec<Value> = ["みず", "たつ", "ねこ", "いぬ"]
        .into_iter()
        .enumerate()
        .map(|(idx, word)| {
            let i = idx + 1;
            json!({
                "vocab_item_id": format!("voc:mix.{i}"),
                "lp_id": format!("lp:lex.mix.{i}"),
                "lp_kind": "lexeme_sense",
                "fixture_kind": "production",
                "rubric_points_eligible": false,
                "band": if i == 4 { "N1" } else { "N5" },
                "is_tail": i == 4,
                "quiz_kind": "meaning_to_surface",
                "prompt_token": format!("word mix {i}"),
                "accepted_surfaces": [word],
                "canonical_display": word,
                "canonical_reading": word,
                "accepted_readings": [word],
                "hint_cues": ["cue"]
            })
        })
        .collect();
    let mut pack: Value = serde_json::from_slice(&build_d19_pack(4, false)).unwrap();
    pack["vocab_items"] = Value::Array(vocab_items);
    let bytes = serde_json::to_vec(&pack).unwrap();

    let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
        .unwrap()
        .with_input_converter(romaji_converter)
        .with_selector_config(SelectorConfig {
            hybrid_overflow: HybridOverflowConfig::disabled(),
            ..SelectorConfig::default()
        });
    let clock = Arc::new(AtomicI64::new(1_700_000_000_000));
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        engine,
        SharedClock(Arc::clone(&clock)),
    );
    let auth = AuthContext::new("learner-mixed-vocab-intro");

    // 1. In mode=review (intake_paused=true), MixedInterleaved still suppresses unintroduced vocab.
    let rev_mode = rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s_rev",
            "mode": "review"
        }),
    )
    .result
    .unwrap();
    assert_eq!(rev_mode["activity_channel"], "sentence_production");

    // 2. In default MixedInterleaved (practice), sentences run first while sentence work is active,
    //    then once sentences reach EarlyConsolidation, unintroduced standalone vocab (including N1
    //    tail) is introduced while strictly respecting combined daily_new_cap=5 across days.
    let mut rev = 0u64;
    let mut rpc_id = 10u64;
    let mut vocab_deals = 0usize;
    let mut sentence_deals = 0usize;
    let mut saw_tail_vocab = false;
    for day_idx in 0..2 {
        if day_idx > 0 {
            clock.fetch_add(86_400_000, Ordering::SeqCst);
        }
        let mut day_intros = 0usize;
        for _ in 0..12 {
            let next = rpc(
                &d,
                &auth,
                rpc_id,
                METHOD_SESSION_NEXT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": "s_prac"
                }),
            )
            .result
            .unwrap();
            rpc_id += 1;
            rev = next["session_rev"].as_u64().unwrap();

            if next["pacing"]["early_consolidation"] == true {
                break;
            }
            if next["activity_channel"] == "vocab_standalone" {
                vocab_deals += 1;
                if next["deal_mode"] != "review" {
                    day_intros += 1;
                }
                let cue = next["prompt"]["cue_code"].as_str().unwrap();
                if cue == "word mix 4" {
                    saw_tail_vocab = true;
                }
                let ans = match cue {
                    "word mix 1" => "みず",
                    "word mix 2" => "たつ",
                    "word mix 3" => "ねこ",
                    "word mix 4" => "いぬ",
                    other => panic!("unexpected vocab cue {other}"),
                };
                let sub = rpc(
                    &d,
                    &auth,
                    rpc_id,
                    METHOD_ATTEMPT_SUBMIT,
                    json!({
                        "request_id": Uuid::new_v4(),
                        "session_rev": rev,
                        "session_id": "s_prac",
                        "input": ans
                    }),
                )
                .result
                .unwrap();
                rpc_id += 1;
                rev = sub["session_rev"].as_u64().unwrap();
                assert_eq!(sub["completed"], true);
            } else {
                sentence_deals += 1;
                if next["deal_mode"] == "teach" {
                    day_intros += 1;
                    let begin = rpc(
                        &d,
                        &auth,
                        rpc_id,
                        METHOD_ATTEMPT_SUBMIT,
                        json!({
                            "request_id": Uuid::new_v4(),
                            "session_rev": rev,
                            "session_id": "s_prac",
                            "input": ""
                        }),
                    )
                    .result
                    .unwrap();
                    rpc_id += 1;
                    rev = begin["session_rev"].as_u64().unwrap();
                }
                let ans = match next["prompt"]["prompt"].as_str().unwrap() {
                    "Prompt 1" => "kaku_a",
                    "Prompt 2" => "kaku_i",
                    "Prompt 3" => "kaku_u",
                    "Prompt 4" => "kaku_e",
                    other => panic!("unexpected prompt {other}"),
                };
                let sub = rpc(
                    &d,
                    &auth,
                    rpc_id,
                    METHOD_ATTEMPT_SUBMIT,
                    json!({
                        "request_id": Uuid::new_v4(),
                        "session_rev": rev,
                        "session_id": "s_prac",
                        "input": ans
                    }),
                )
                .result
                .unwrap();
                rpc_id += 1;
                rev = sub["session_rev"].as_u64().unwrap();
                assert_eq!(sub["completed"], true);
            }
        }
        assert!(
            day_intros <= 5,
            "day {day_idx} exceeded daily_new_cap=5: {day_intros}"
        );
    }
    assert!(
        vocab_deals >= 4 && sentence_deals >= 4 && saw_tail_vocab,
        "expected MixedInterleaved to introduce all sentences ({sentence_deals}) and standalone vocab incl. N1 tail ({vocab_deals}, saw_tail={saw_tail_vocab})"
    );
}

#[test]
fn live_corpus_request_uses_known_lps_and_guards_ineligible_hit_and_fallback() {
    use std::sync::Mutex;

    #[derive(Debug)]
    struct RecordingSelector {
        requests: Mutex<Vec<LiveCorpusRequest>>,
        outcome: Mutex<LiveCorpusOutcome>,
    }

    impl LiveCorpusSelector for RecordingSelector {
        fn select_or_request(&self, req: &LiveCorpusRequest) -> Result<LiveCorpusOutcome, String> {
            self.requests.lock().unwrap().push(req.clone());
            Ok(self.outcome.lock().unwrap().clone())
        }
    }

    let mut pack: Value = serde_json::from_slice(&build_d19_pack(2, false)).unwrap();
    let base_lattice = pack["items"][0]["lattice"].clone();
    // Add an N1 item requiring untaught prereq `lp:d19.item2` and support `lp:d19.item1`.
    pack["items"].as_array_mut().unwrap().push(json!({
        "id": "st:d19.n1_tail/intro",
        "target_lp": "lp:d19.n1_tail",
        "band": "N1",
        "is_tail": true,
        "prereq_lps": ["lp:d19.item2"],
        "support_lps": ["lp:d19.item1"],
        "explanation": "N1 explanation",
        "example": "あ。",
        "prompt": "Prompt N1",
        "support": ["support"],
        "hint": "hint",
        "answer": "あい。",
        "lattice": base_lattice
    }));
    let bytes = serde_json::to_vec(&pack).unwrap();

    // 1. LiveCorpusRequest sets allowed_support = known_lps (empty on turn 1) and
    //    puts untaught catalog anchors into forbidden_untaught; ineligible Hit fails closed.
    let sel_hit = Arc::new(RecordingSelector {
        requests: Mutex::new(Vec::new()),
        outcome: Mutex::new(LiveCorpusOutcome::Hit {
            sentence_id: "st:d19.n1_tail/intro".to_owned(),
        }),
    });
    let d_hit = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_live_corpus(Arc::clone(&sel_hit) as Arc<dyn LiveCorpusSelector>),
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("learner-live-guard");
    let err_hit = rpc(
        &d_hit,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1"
        }),
    )
    .error
    .expect("ineligible N1 Hit must fail closed");
    assert_eq!(err_hit.code, ERR_INVALID_PARAMS);

    let reqs = sel_hit.requests.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    assert!(
        reqs[0].allowed_support.is_empty(),
        "allowed_support on turn 1 must be known_lps (empty), got {:?}",
        reqs[0].allowed_support
    );
    assert!(
        reqs[0].forbidden_untaught.contains("lp:d19.n1_tail"),
        "forbidden_untaught must block untaught pack anchors"
    );

    // 2. Ineligible N1 Miss fallback is rejected -> returns non-leaky corpus wait instead of leaking N1.
    let sel_miss = Arc::new(RecordingSelector {
        requests: Mutex::new(Vec::new()),
        outcome: Mutex::new(LiveCorpusOutcome::Miss {
            ticket_id: "tkt_n1".to_owned(),
            ticket_created: true,
            demand_count: 1,
            fallback_sentence_id: Some("st:d19.n1_tail/intro".to_owned()),
        }),
    });
    let d_miss = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes)
            .unwrap()
            .with_live_corpus(Arc::clone(&sel_miss) as Arc<dyn LiveCorpusSelector>),
        FixedClock::new(1_700_000_000_000),
    );
    let miss_res = rpc(
        &d_miss,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_eq!(miss_res["status"], "no_approved_content");
    assert!(miss_res["prompt"].is_null());
}

#[test]
fn prefetch_never_returns_empty_with_after_batch_id_and_falls_through_at_daily_cap() {
    let tmp = TempDir::new().unwrap();
    let auth = AuthContext::new("learner-no-empty-prefetch");
    let ts = 1_700_000_000_000i64;

    let answer_for = |pid: &str| -> &'static str {
        match pid {
            "st:d19.item1/intro" => "kaku_a",
            "st:d19.item2/intro" => "kaku_i",
            "st:d19.item3/intro" => "kaku_u",
            "st:d19.item4/intro" => "kaku_e",
            "st:d19.item5/intro" => "kaku_o",
            "st:d19.item6/intro" => "kaku_ka",
            "st:d19.item7/intro" => "kaku_ki",
            other => panic!("unexpected sentence prompt {other}"),
        }
    };

    // (a1) Sentence: 1-card pack where the ONLY eligible LP is unclosed in `after_batch_id` ->
    //      still returns >= 1 card (never `cards: []`).
    {
        let bytes = build_d19_pack(1, false);
        let d = RpcDispatcher::new(
            RedbEventStore::open(tmp.path().join("one_sentence.redb")).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes)
                .unwrap()
                .with_input_converter(romaji_converter),
            FixedClock::new(ts),
        );
        rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s_one",
                "activity_mode": StudyActivityMode::SentenceProduction
            }),
        );
        let b1 = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s_one",
                "count": 4
            }),
        )
        .result
        .unwrap();
        let b1_id = b1["batch_id"].as_str().unwrap();
        assert_eq!(b1["cards"].as_array().unwrap().len(), 1);

        let b2 = rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": b1["session_rev"],
                "session_id": "s_one",
                "count": 4,
                "after_batch_id": b1_id
            }),
        )
        .result
        .unwrap();
        assert!(
            !b2["cards"].as_array().unwrap().is_empty(),
            "single-card pack must never return cards: [] with after_batch_id"
        );
    }

    // (a2) Sentence: multi-card pack where `after_batch_id` points to an unclosed top-ranked card ->
    //      returns >= 1 non-duplicate card (`#1610`).
    {
        let bytes = build_d19_pack(3, false);
        let d = RpcDispatcher::new(
            RedbEventStore::open(tmp.path().join("top_ranked_unclosed.redb")).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes)
                .unwrap()
                .with_input_converter(romaji_converter),
            FixedClock::new(ts),
        );
        rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s_top",
                "activity_mode": StudyActivityMode::SentenceProduction
            }),
        );
        let b1 = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s_top",
                "count": 1
            }),
        )
        .result
        .unwrap();
        let b1_id = b1["batch_id"].as_str().unwrap();
        let b1_pid = b1["cards"][0]["prompt_id"].as_str().unwrap();

        let b2 = rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": b1["session_rev"],
                "session_id": "s_top",
                "count": 2,
                "after_batch_id": b1_id
            }),
        )
        .result
        .unwrap();
        let b2_cards = b2["cards"].as_array().unwrap();
        assert!(
            !b2_cards.is_empty(),
            "after_batch_id pointing to top-ranked unclosed card must return >= 1 card"
        );
        assert!(
            b2_cards
                .iter()
                .all(|c| c["prompt_id"].as_str().unwrap() != b1_pid),
            "b2 duplicated unclosed card {b1_pid}: {b2_cards:?}"
        );
    }

    // (b1) Sentence: `had_unclosed_prev` with `new_today >= daily_new_cap` -> falls through to
    //      non-empty EarlyConsolidation / Review card (never `cards: []`).
    {
        let bytes = build_d19_pack(7, false);
        let d = RpcDispatcher::new(
            RedbEventStore::open(tmp.path().join("cap_fallthrough.redb")).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes)
                .unwrap()
                .with_input_converter(romaji_converter)
                .with_selector_config(SelectorConfig {
                    hybrid_overflow: HybridOverflowConfig::disabled(),
                    ..SelectorConfig::default()
                }),
            FixedClock::new(ts),
        );
        rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s_cap",
                "activity_mode": StudyActivityMode::SentenceProduction
            }),
        );
        let b0 = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "s_cap",
                "count": 4
            }),
        )
        .result
        .unwrap();
        let b0_id = b0["batch_id"].as_str().unwrap().to_owned();
        let b0_actions: Vec<Value> = b0["cards"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let pid = c["prompt_id"].as_str().unwrap();
                json!({
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": b0_id,
                    "card_idx": idx,
                    "prompt_id": pid,
                    "method": "attempt.submit",
                    "input": answer_for(pid)
                })
            })
            .collect();
        let f0 = rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": b0["session_rev"],
                "session_id": "s_cap",
                "actions": b0_actions
            }),
        )
        .result
        .unwrap();
        assert_eq!(f0["pacing"]["new_introduced_today"], 4);

        // Give up / leave card 0 of b1 unclosed or close 1 and leave 5th unclosed; then prefetch b2
        // with `after_batch_id: b1_id` while `new_today >= daily_new_cap=5`.
        let b1 = rpc(
            &d,
            &auth,
            4,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": f0["session_rev"],
                "session_id": "s_cap",
                "count": 2,
                "after_batch_id": b0_id
            }),
        )
        .result
        .unwrap();
        let b1_id = b1["batch_id"].as_str().unwrap().to_owned();
        let b1_cards = b1["cards"].as_array().unwrap();
        assert_eq!(b1_cards.len(), 1);
        let unclosed_pid = b1_cards[0]["prompt_id"].as_str().unwrap().to_owned();

        let b2 = rpc(
            &d,
            &auth,
            5,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": b1["session_rev"],
                "session_id": "s_cap",
                "count": 3,
                "after_batch_id": b1_id
            }),
        )
        .result
        .unwrap();
        let b2_cards = b2["cards"].as_array().unwrap();
        assert!(
            !b2_cards.is_empty(),
            "had_unclosed_prev at daily_new_cap must fall through to non-empty consolidation card"
        );
        assert!(
            b2_cards
                .iter()
                .all(|c| c["prompt_id"].as_str().unwrap() != unclosed_pid),
            "b2 duplicated unclosed card {unclosed_pid}: {b2_cards:?}"
        );
        assert!(
            b2_cards.iter().all(|c| c["deal_mode"] != "teach"),
            "b2 exceeded daily_new_cap=5: {b2_cards:?}"
        );
    }

    // (b2) Standalone vocab: `after_batch_id` at daily_new_cap + 1-card fallback -> never `cards: []`.
    {
        let vocab_items: Vec<Value> = ["みず", "たつ", "ねこ", "いぬ", "とり", "やま"]
            .into_iter()
            .enumerate()
            .map(|(idx, word)| {
                let i = idx + 1;
                json!({
                    "vocab_item_id": format!("voc:d19.ne{i}"),
                    "lp_id": format!("lp:lex.d19.ne{i}"),
                    "lp_kind": "lexeme_sense",
                    "fixture_kind": "production",
                    "rubric_points_eligible": false,
                    "band": "N5",
                    "quiz_kind": "meaning_to_surface",
                    "prompt_token": format!("word ne{i}"),
                    "accepted_surfaces": [word],
                    "canonical_display": word,
                    "canonical_reading": word,
                    "accepted_readings": [word],
                    "hint_cues": ["cue"]
                })
            })
            .collect();
        let mut pack: Value = serde_json::from_slice(&build_d19_pack(1, false)).unwrap();
        pack["vocab_items"] = Value::Array(vocab_items);
        let v_bytes = serde_json::to_vec(&pack).unwrap();
        let d_voc = RpcDispatcher::new(
            RedbEventStore::open(tmp.path().join("vocab_cap_fallthrough.redb")).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&v_bytes)
                .unwrap()
                .with_selector_config(SelectorConfig {
                    hybrid_overflow: HybridOverflowConfig::disabled(),
                    ..SelectorConfig::default()
                }),
            FixedClock::new(ts),
        );
        rpc(
            &d_voc,
            &auth,
            1,
            METHOD_SESSION_SET_MODE,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "sv_cap",
                "activity_mode": StudyActivityMode::VocabStandalone
            }),
        );
        let vb0 = rpc(
            &d_voc,
            &auth,
            2,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 1,
                "session_id": "sv_cap",
                "count": 4
            }),
        )
        .result
        .unwrap();
        let vb0_id = vb0["batch_id"].as_str().unwrap().to_owned();
        let vb0_actions: Vec<Value> = vb0["cards"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                json!({
                    "action_request_id": Uuid::new_v4(),
                    "batch_id": vb0_id,
                    "card_idx": idx,
                    "prompt_id": c["prompt_id"],
                    "method": "attempt.submit",
                    "input": c["accepted_answer"]
                })
            })
            .collect();
        let vf0 = rpc(
            &d_voc,
            &auth,
            3,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": vb0["session_rev"],
                "session_id": "sv_cap",
                "actions": vb0_actions
            }),
        )
        .result
        .unwrap();
        assert_eq!(vf0["pacing"]["new_introduced_today"], 4);

        let vb1 = rpc(
            &d_voc,
            &auth,
            4,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": vf0["session_rev"],
                "session_id": "sv_cap",
                "count": 2,
                "after_batch_id": vb0_id
            }),
        )
        .result
        .unwrap();
        let vb1_id = vb1["batch_id"].as_str().unwrap().to_owned();
        let vb1_cards = vb1["cards"].as_array().unwrap();
        assert_eq!(vb1_cards.len(), 1);
        let unclosed_vocab_pid = vb1_cards[0]["prompt_id"].as_str().unwrap().to_owned();

        let vb2 = rpc(
            &d_voc,
            &auth,
            5,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": vb1["session_rev"],
                "session_id": "sv_cap",
                "count": 3,
                "after_batch_id": vb1_id
            }),
        )
        .result
        .unwrap();
        let vb2_cards = vb2["cards"].as_array().unwrap();
        assert!(
            !vb2_cards.is_empty(),
            "vocab had_unclosed_prev at daily_new_cap must never return cards: []"
        );
        assert!(
            vb2_cards
                .iter()
                .all(|c| c["prompt_id"].as_str().unwrap() != unclosed_vocab_pid),
            "vocab b2 duplicated unclosed card {unclosed_vocab_pid}: {vb2_cards:?}"
        );
        assert!(
            vb2_cards
                .iter()
                .all(|c| c["srs_update_eligible"] == false || c["stop_cue"] == true),
            "vocab b2 introduced beyond daily_new_cap=5: {vb2_cards:?}"
        );
    }
}

#[test]
fn prefetch_never_unlocks_support_or_prereq_lps_from_unclosed_cards() {
    let tmp = TempDir::new().unwrap();
    let auth = AuthContext::new("learner-untaught-guard");
    let ts = 1_700_000_000_000i64;

    let mut base_pack: Value = serde_json::from_slice(&build_d19_pack(1, false)).unwrap();
    let base_lattice = base_pack["items"][0]["lattice"].clone();
    let mk = |pid: &str, lp: &str, surface: &str, support_lps: Vec<&str>, prereq_lps: Vec<&str>| {
        let mut lat = base_lattice.clone();
        lat["lattice_id"] = json!(format!("preview:{pid}"));
        lat["slots"][0]["realizations"] = json!([{
            "id": format!("r_{pid}"),
            "accepted_surfaces": [surface],
            "canonical_display": surface,
            "probed_lps": [lp]
        }]);
        json!({
            "id": pid,
            "target_lp": lp,
            "role": "intro",
            "band": "N5",
            "explanation": format!("Exp {pid}"),
            "example": format!("{surface}。"),
            "target_surface": surface,
            "example_ja": format!("{surface}。"),
            "example_reading": surface,
            "example_en": format!("Ex {pid}"),
            "prompt": format!("Prompt {pid}"),
            "support": [],
            "support_lps": support_lps,
            "prereq_lps": prereq_lps,
            "hint": format!("Hint {pid}"),
            "answer": format!("{surface}。"),
            "lattice": lat
        })
    };

    base_pack["items"] = json!([
        mk("st:lex.x/intro", "lp:lex.x", "にゅーす", vec![], vec![]),
        mk(
            "st:gram.y/intro",
            "lp:gram.y",
            "みる",
            vec!["lp:lex.x"],
            vec![]
        ),
        mk(
            "st:gram.z/intro",
            "lp:gram.z",
            "よむ",
            vec![],
            vec!["lp:lex.x"]
        ),
        mk("st:lex.other/intro", "lp:lex.other", "あさ", vec![], vec![])
    ]);
    let bytes = serde_json::to_vec(&base_pack).unwrap();

    let d = RpcDispatcher::new(
        RedbEventStore::open(tmp.path().join("untaught_guard.redb")).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(ts),
    );
    rpc(
        &d,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s_guard",
            "activity_mode": StudyActivityMode::SentenceProduction
        }),
    );

    // 1. Within the same batch N: `lp:lex.x` in an earlier slot must NEVER unlock
    //    `st:gram.y/intro` (`support_lps`) or `st:gram.z/intro` (`prereq_lps`).
    let b1 = rpc(
        &d,
        &auth,
        2,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 1,
            "session_id": "s_guard",
            "count": 4
        }),
    )
    .result
    .unwrap();
    let b1_id = b1["batch_id"].as_str().unwrap().to_owned();
    let b1_cards = b1["cards"].as_array().unwrap();
    let b1_pids: Vec<&str> = b1_cards
        .iter()
        .map(|c| c["prompt_id"].as_str().unwrap())
        .collect();
    assert!(
        b1_pids.contains(&"st:lex.x/intro"),
        "expected st:lex.x/intro in b1: {b1_pids:?}"
    );
    assert!(
        !b1_pids.contains(&"st:gram.y/intro") && !b1_pids.contains(&"st:gram.z/intro"),
        "same-batch provisional card leaked untaught support/prereq prompt: {b1_pids:?}"
    );

    // 2. Across `after_batch_id` while `st:lex.x/intro` is STILL unclosed:
    //    must STILL NEVER unlock `st:gram.y/intro` or `st:gram.z/intro`.
    let b2 = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": b1["session_rev"],
            "session_id": "s_guard",
            "count": 4,
            "after_batch_id": b1_id
        }),
    )
    .result
    .unwrap();
    let b2_pids: Vec<&str> = b2["cards"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["prompt_id"].as_str().unwrap())
        .collect();
    assert!(
        !b2_pids.contains(&"st:gram.y/intro") && !b2_pids.contains(&"st:gram.z/intro"),
        "after_batch_id unclosed card leaked untaught support/prereq prompt: {b2_pids:?}"
    );

    // 3. Only after committing `st:lex.x/intro` via flush_batch do `gram.y` & `gram.z` unlock.
    let lex_x_idx = b1_cards
        .iter()
        .position(|c| c["prompt_id"] == "st:lex.x/intro")
        .unwrap();
    let f1 = rpc(
        &d,
        &auth,
        4,
        METHOD_SESSION_FLUSH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": b2["session_rev"],
            "session_id": "s_guard",
            "actions": [{
                "action_request_id": Uuid::new_v4(),
                "batch_id": b1_id,
                "card_idx": lex_x_idx,
                "prompt_id": "st:lex.x/intro",
                "method": "attempt.submit",
                "input": "にゅーす"
            }]
        }),
    )
    .result
    .unwrap();

    let b3 = rpc(
        &d,
        &auth,
        5,
        METHOD_SESSION_PREFETCH_BATCH,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": f1["session_rev"],
            "session_id": "s_guard",
            "count": 4
        }),
    )
    .result
    .unwrap();
    let b3_pids: Vec<&str> = b3["cards"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["prompt_id"].as_str().unwrap())
        .collect();
    assert!(
        b3_pids.contains(&"st:gram.y/intro") || b3_pids.contains(&"st:gram.z/intro"),
        "committed lp:lex.x must unlock downstream prompts: {b3_pids:?}"
    );
}

#[test]
fn partial_then_off_target_records_full_combined_sentence_and_replays() {
    use kg_store::{EventStore, LearnerEventPayload};

    let tmp = TempDir::new().unwrap();
    let auth = AuthContext::new("learner-partial-off-target");
    let ts = 1_700_000_000_000i64;

    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d19-test",
        "rubric_points": 0,
        "labels": serde_json::from_slice::<Value>(&build_d19_pack(1, false)).unwrap()["labels"],
        "items": [{
            "id": "st:gram.ga.subject/delayed_2",
            "target_lp": "lp:gram.ga.subject",
            "role": "delayed_2",
            "band": "N5",
            "explanation": "Use が to mark the subject.",
            "example": "水が冷たい。",
            "target_surface": "みずが",
            "example_ja": "水が冷たい。",
            "example_reading": "みずがつめたい",
            "example_en": "The water is cold.",
            "prompt": "Tell a friend the water is cold.",
            "support": ["水 (みず)", "冷たい (つめたい)"],
            "hint": "Use が after 水.",
            "answer": "水が冷たい。",
            "answer_ruby": [
                { "text": "水", "reading": "みず" },
                { "text": "が" },
                { "text": "冷", "reading": "つめ" },
                { "text": "たい。" }
            ],
            "answer_glosses": [],
            "slot_ruby": {
                "みずが": [{ "text": "水", "reading": "みず" }, { "text": "が" }],
                "みず": [{ "text": "水", "reading": "みず" }],
                "つめたい": [{ "text": "冷", "reading": "つめ" }, { "text": "たい" }]
            },
            "slot_host_partials": [],
            "sentence_alternatives": [],
            "near_miss_hints": {},
            "lattice": {
                "lattice_id": "preview:st:gram.ga.subject/delayed_2",
                "is_symbolic_fixture": false,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "。",
                "slots": [
                    {
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": "r_canon",
                                "accepted_surfaces": ["みずが", "水が"],
                                "canonical_display": "みずが",
                                "probed_lps": ["lp:gram.ga.subject"]
                            },
                            {
                                "id": "r_alt",
                                "accepted_surfaces": ["みず", "水"],
                                "canonical_display": "みず",
                                "is_alternate_only": true,
                                "probed_lps": []
                            }
                        ]
                    },
                    {
                        "id": "s1",
                        "display_order": 1,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "r_pred",
                            "accepted_surfaces": ["つめたい", "冷たい"],
                            "canonical_display": "つめたい",
                            "probed_lps": []
                        }]
                    }
                ],
                "ordering": [{ "before": "s0", "after": "s1" }],
                "lp_bindings": []
            }
        }],
        "vocab_items": []
    });
    let bytes = serde_json::to_vec(&pack).unwrap();

    // 1. strict_server mode + cold restart replay.
    let strict_db = tmp.path().join("partial_ot_strict.redb");
    {
        let store = RedbEventStore::open(&strict_db).unwrap();
        let d = RpcDispatcher::new(
            store,
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(ts),
        );
        let n0 = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s_strict"
            }),
        )
        .result
        .unwrap();
        let rev0 = n0["session_rev"].as_u64().unwrap();
        // Leave teach stage if needed.
        let r1 = rpc(
            &d,
            &auth,
            2,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev0,
                "session_id": "s_strict",
                "input": "冷たい"
            }),
        )
        .result
        .unwrap();
        assert_eq!(r1["accepted"], true);
        assert_eq!(r1["completed"], false);
        assert_eq!(r1["collapsed_partial"], "___つめたい");

        let r2 = rpc(
            &d,
            &auth,
            3,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": r1["session_rev"],
                "session_id": "s_strict",
                "input": "みず"
            }),
        )
        .result
        .unwrap();
        assert_eq!(r2["feedback_code"], "ACCEPTED_OFF_TARGET");
        assert_eq!(r2["completed"], false);
        assert_eq!(
            r2["off_target"]["answers"],
            json!(["水冷たい"]),
            "strict_server must record full combined off-target sentence, not just 'みず'"
        );
    }

    // Verify stored CoreJournalEntry::OffTarget carries full combined display and replays cleanly.
    {
        let store = RedbEventStore::open(&strict_db).unwrap();
        let events = store.read_events(&auth.profile_id, 0).unwrap();
        let ot_mask = events
            .iter()
            .find_map(|ev| match &ev.payload {
                LearnerEventPayload::AttemptSubmitted { display_mask, .. }
                    if display_mask.contains("\"off_target\"") =>
                {
                    Some(display_mask.as_str())
                }
                _ => None,
            })
            .expect("expected CoreJournalEntry::OffTarget in journal");
        assert!(
            ot_mask.contains("水冷たい"),
            "CoreJournalEntry::OffTarget must persist combined display: {ot_mask}"
        );

        let d_fresh = RpcDispatcher::new(
            store,
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(ts),
        );
        let resumed = rpc(
            &d_fresh,
            &auth,
            10,
            METHOD_SESSION_RESUME,
            json!({ "session_id": "s_strict" }),
        )
        .result
        .unwrap();
        assert_eq!(
            resumed["active_prompt"]["off_target"]["answers"],
            json!(["水冷たい"])
        );
    }

    // 2. wasm_batch flush_batch parity.
    {
        let batch_db = tmp.path().join("partial_ot_batch.redb");
        let d = RpcDispatcher::new(
            RedbEventStore::open(&batch_db).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(ts),
        );
        let b0 = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_PREFETCH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s_batch",
                "count": 1
            }),
        )
        .result
        .unwrap();
        let bid = b0["batch_id"].as_str().unwrap();
        let pid = b0["cards"][0]["prompt_id"].as_str().unwrap();
        let flush = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_FLUSH_BATCH,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": b0["session_rev"],
                "session_id": "s_batch",
                "actions": [
                    {
                        "action_request_id": Uuid::new_v4(),
                        "batch_id": bid,
                        "card_idx": 0,
                        "prompt_id": pid,
                        "method": "attempt.submit",
                        "input": "冷たい"
                    },
                    {
                        "action_request_id": Uuid::new_v4(),
                        "batch_id": bid,
                        "card_idx": 0,
                        "prompt_id": pid,
                        "method": "attempt.submit",
                        "input": "みず"
                    }
                ]
            }),
        )
        .result
        .unwrap();
        assert_eq!(
            flush["action_results"][1]["view"]["off_target"]["answers"],
            json!(["水冷たい"])
        );
    }
}
