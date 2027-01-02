#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use kg_contracts::JlptBand;
use kg_rpc::{
    AuthContext, CoreSessionEngine, FixedClock, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse,
    LiveCorpusOutcome, LiveCorpusRequest, LiveCorpusSelector, METHOD_ADMIN_SRS_INSPECTOR,
    METHOD_ATTEMPT_SUBMIT, METHOD_FEEDBACK_SUBMIT, METHOD_PLACEMENT_START,
    METHOD_PROFILE_SUMMARY, METHOD_SESSION_GIVE_UP, METHOD_SESSION_NEXT, METHOD_SESSION_SET_MODE,
    PREVIEW_PACK_SCHEMA, RpcDispatcher, SessionEngine,
};
use kg_store::{
    CommitInput, EventStore, EvidenceKind, LearnerEventPayload, LpEvidenceRecord, RedbEventStore,
};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

const DAY_MS: i64 = 86_400_000;

fn call<E: SessionEngine>(
    d: &RpcDispatcher<RedbEventStore, E, FixedClock>,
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

fn labels_json() -> Value {
    json!({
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
    })
}

fn make_single_slot_item(
    id: &str,
    target_lp: &str,
    prompt: &str,
    surface: &str,
    support_lps: &[&str],
    prereq_lps: &[&str],
    band: JlptBand,
) -> Value {
    let mut probed = vec![target_lp.to_owned()];
    for s in support_lps {
        if !probed.contains(&(*s).to_owned()) {
            probed.push((*s).to_owned());
        }
    }
    json!({
        "id": id,
        "target_lp": target_lp,
        "domain": if target_lp.starts_with("lp:lex.") { "vocab" } else { "grammar" },
        "band": band,
        "role": if id.ends_with("/intro") { "intro" } else { "probe" },
        "explanation": format!("Exp {id}"),
        "example": format!("{surface}。"),
        "example_parts": { "target_surface": surface },
        "prompt": prompt,
        "support": [],
        "support_lps": support_lps,
        "prereq_lps": prereq_lps,
        "hint": "Hint",
        "answer": format!("{surface}。"),
        "answer_ruby": [{ "text": format!("{surface}。") }],
        "answer_glosses": [{ "surface": surface, "gloss": prompt }],
        "lattice": {
            "lattice_id": format!("lat:{id}"),
            "is_symbolic_fixture": true,
            "register_policy": { "kind": "any" },
            "terminal_punctuation": "。",
            "slots": [{
                "id": "s0",
                "display_order": 0,
                "optional": false,
                "placeholder": "＿＿",
                "requires_bound_host": true,
                "realizations": [{
                    "id": "r_canon",
                    "accepted_surfaces": [surface],
                    "canonical_display": surface,
                    "probed_lps": probed
                }]
            }],
            "ordering": [],
            "lp_bindings": []
        },
        "is_holdout": false
    })
}

/// Anomaly 2A: Giving up directly on a Teach card (`in_teach_card == true`) must NOT poison
/// `known_mask` or `new_introduced_today`, and must stay 100% identical across cold disk replay.
#[test]
fn anomaly_2a_teach_give_up_does_not_poison_known_mask_or_cold_replay() {
    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [
            make_single_slot_item(
                "st:uchi/intro",
                "lp:lex.uchi.my-home",
                "my home",
                "うち",
                &[],
                &[],
                JlptBand::N5
            ),
            make_single_slot_item(
                "st:semai/probe",
                "lp:lex.semai.cramped",
                "my home is cramped",
                "うちがせまい",
                &["lp:lex.uchi.my-home"],
                &[],
                JlptBand::N5
            )
        ],
        "vocab_items": [],
        "lp_utilities": {
            "lp:lex.uchi.my-home": 0.9,
            "lp:lex.semai.cramped": 0.5
        }
    });
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("anomaly_2a.redb");
    let auth = AuthContext::new("learner-2a");
    let t0 = 1_700_000_000_000i64;

    let d1 = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    )
    .with_admin_inspector(true);

    // 1. Deal Teach card for lp:lex.uchi.my-home.
    let deal1 = call(
        &d1,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(deal1["deal_mode"], "teach");
    assert_eq!(deal1["prompt"]["prompt"], "my home");

    // 2. Give up immediately on the Teach card (without entering practice!).
    let gu = call(
        &d1,
        &auth,
        2,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(gu["given_up"], true);

    // 3. Downstream item `st:semai/probe` (which requires `lp:lex.uchi.my-home` as support_lp)
    // must remain gated and MUST NOT be dealt on live OR cold-replayed engine!
    let live_summary = call(&d1, &auth, 3, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(live_summary["pacing"]["new_introduced_today"], 0);
    assert_eq!(live_summary["scheduler"]["tracked_lp_count"], 0);

    let live_insp = call(
        &d1,
        &auth,
        4,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(live_insp["counts"]["eligible_prompts"], 1);

    let deal2_live = call(
        &d1,
        &auth,
        5,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(deal2_live["deal_mode"], "teach");
    assert_eq!(
        deal2_live["prompt"]["prompt"], "my home",
        "must re-offer my home Teach card, never deal cramped with untaught support"
    );

    // Cold-replay parity check from disk!
    drop(d1);
    let d_cold = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0 + 1_000),
    )
    .with_admin_inspector(true);
    let cold_insp = call(
        &d_cold,
        &auth,
        6,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(cold_insp["counts"]["eligible_prompts"], 1);
    assert_eq!(cold_insp["selection"]["active_lp_id"], "lp:lex.uchi.my-home");
}

/// Anomaly 1B: Legacy `id_crosswalk` alias (`lp:lex.sensei` -> `lp:lex.sensei.teacher`) merges
/// historical FSRS records on replay without splitting history, and slot-surface fallback in
/// `lp_labels` avoids emitting raw `lp:...` labels when `sentence_matched_lp_label` returns `None`.
#[test]
fn anomaly_1b_legacy_crosswalk_merges_fsrs_and_slot_fallback_avoids_raw_lp_id() {
    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [
            make_single_slot_item(
                "st:sensei/intro",
                "lp:lex.sensei.teacher",
                "teacher",
                "先生",
                &[],
                &[],
                JlptBand::N5
            ),
            {
                "id": "st:mo.also/delayed_1",
                "target_lp": "lp:gram.mo.also",
                "domain": "grammar",
                "band": JlptBand::N5,
                "role": "delayed_1",
                "explanation": "Exp also",
                "example": "先生も来た。",
                "example_parts": { "target_surface": "も" },
                "prompt": "the teacher came too",
                "support": [],
                // Deliberately contains legacy pre-rename `lp:lex.sensei` AND an unstaged LP
                // (`lp:gram.ta.past`) that only lives in slot `s2` canonical realization!
                "support_lps": ["lp:lex.sensei"],
                "prereq_lps": [],
                "hint": "Hint",
                "answer": "先生も来た。",
                "answer_ruby": [{ "text": "先生も来た。" }],
                "answer_glosses": [],
                "lattice": {
                    "lattice_id": "lat:mo_also",
                    "is_symbolic_fixture": true,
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
                                "accepted_surfaces": ["先生", "せんせい"],
                                "canonical_display": "先生",
                                "probed_lps": ["lp:lex.sensei"]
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
                                "accepted_surfaces": ["も"],
                                "canonical_display": "も",
                                "probed_lps": ["lp:gram.mo.also"]
                            }]
                        },
                        {
                            "id": "s2",
                            "display_order": 2,
                            "optional": false,
                            "placeholder": "＿＿",
                            "requires_bound_host": false,
                            "realizations": [{
                                "id": "r2",
                                "accepted_surfaces": ["来た", "きた"],
                                "canonical_display": "来た",
                                "exposed_lps": ["lp:gram.ta.past"]
                            }]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                },
                "sentence_alternatives": [
                    {
                        "id": "salt_0",
                        "accepted_surfaces": ["あの人も来た", "あのひともきた"],
                        "slot_readings": ["あのひともきた"],
                        "canonical_display": "あの人も来た",
                        "is_alternate_only": false,
                        "probed_lps": ["lp:gram.mo.also"],
                        "exposed_lps": ["lp:gram.ta.past"]
                    }
                ],
                "is_holdout": false
            }
        ],
        "vocab_items": [],
        "lp_utilities": {
            "lp:lex.sensei.teacher": 0.9,
            "lp:gram.mo.also": 0.7
        }
    });
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("anomaly_1b.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("scout-1b");

    // Seed historical event log with legacy `lp:lex.sensei` already reviewed once,
    // plus a subsequent completion on `st:mo.also/delayed_1` using `lp:lex.sensei`.
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        let req1 = Uuid::new_v4();
        store
            .commit_command(CommitInput {
                profile_id: "scout-1b".to_owned(),
                session_id: "s0".to_owned(),
                request_id: req1,
                method: "attempt.submit".to_owned(),
                request_hash: req1.to_string(),
                expected_session_rev: 0,
                server_timestamp_ms: t0,
                content_edition: "legacy".to_owned(),
                events: vec![
                    LearnerEventPayload::PromptAssigned {
                        session_id: "s0".to_owned(),
                        prompt_id: "st:sensei/intro".to_owned(),
                        target_lp_ids: vec!["lp:lex.sensei".to_owned()],
                        is_symbolic_fixture: true,
                    },
                    LearnerEventPayload::AttemptSubmitted {
                        session_id: "s0".to_owned(),
                        prompt_id: "st:sensei/intro".to_owned(),
                        completed: true,
                        display_mask: "done".to_owned(),
                        evidence: vec![LpEvidenceRecord {
                            lp_id: "lp:lex.sensei".to_owned(),
                            kind: EvidenceKind::UnaidedCorrect,
                        }],
                    },
                ],
                response_json: json!({}),
            })
            .unwrap();
    }

    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0 + DAY_MS),
    )
    .with_admin_inspector(true);

    // 1. Historical `lp:lex.sensei` merged into `lp:lex.sensei.teacher` (tracked_lp_count == 1, not 2!).
    let summary = call(&d, &auth, 1, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(summary["scheduler"]["tracked_lp_count"], 1);
    assert!(summary["lp_evidence"].get("lp:lex.sensei.teacher").is_some());
    assert!(summary["lp_evidence"].get("lp:lex.sensei").is_none());

    // 2. Completing `st:mo.also/delayed_1` via the alternative `あの人も来た` emits canonical
    //    `lp:lex.sensei.teacher` (never `lp:lex.sensei`), and `lp:gram.ta.past` (whose slot is not
    //    in `salt_0`, so `sentence_matched_lp_label` returns `None`) falls back to canonical slot
    //    surface `"来た"` instead of leaking raw `"lp:gram.ta.past"`.
    let nxt = call(
        &d,
        &auth,
        2,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s0" }),
    )
    .result
    .unwrap();
    let target_prompt = nxt["prompt"]["prompt"].as_str().unwrap().to_owned();
    let answer_text = if target_prompt == "the teacher came too" {
        "あの人も来た"
    } else {
        "先生"
    };
    let sub = call(
        &d,
        &auth,
        3,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s0",
            "input": answer_text
        }),
    )
    .result
    .unwrap();
    assert_eq!(sub["completed"], true);

    let insp = call(
        &d,
        &auth,
        4,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s0" }),
    )
    .result
    .unwrap();
    let lq_json = serde_json::to_string(&insp["last_question"]).unwrap();
    assert!(
        !lq_json.contains("\"lp:lex.sensei\""),
        "raw legacy lp:lex.sensei leaked: {lq_json}"
    );
    if target_prompt == "the teacher came too" {
        let affected = insp["last_question"]["affected_lps"].as_array().unwrap();
        let past = affected
            .iter()
            .find(|a| a["lp_id"] == "lp:gram.ta.past")
            .expect("lp:gram.ta.past in affected_lps");
        assert_eq!(
            past["label"], "来た",
            "expected slot fallback label '来た', got {past:?}"
        );
    }
}

/// Anomaly 4: Un-promptable placement LPs (requiring unstaged `support_lps`) and contextually
/// suppressed standalone vocab MUST NOT inflate `due_lp_count`, `vocab_due_count`, or
/// `projected_7d_debt_min` (`daily_new_cap == 0` trap), and `next_due_at_ms` must stay clean.
#[test]
fn anomaly_4_unpromptable_placement_and_suppressed_vocab_do_not_inflate_due_or_trap_cap() {
    let mut items = Vec::new();
    let mut utilities = serde_json::Map::new();
    // 10 promptable N5 grammar items + 20 un-promptable items requiring an unstaged support LP.
    for i in 0..10 {
        let lp = format!("lp:gram.ok_{i:02}");
        utilities.insert(lp.clone(), json!(0.8));
        items.push(make_single_slot_item(
            &format!("st:ok_{i:02}/probe"),
            &lp,
            &format!("OK_{i:02}"),
            &format!("あ{i}"),
            &[],
            &[],
            JlptBand::N5,
        ));
    }
    for i in 0..20 {
        let lp = format!("lp:gram.blocked_{i:02}");
        utilities.insert(lp.clone(), json!(0.5));
        items.push(make_single_slot_item(
            &format!("st:blocked_{i:02}/probe"),
            &lp,
            &format!("BLK_{i:02}"),
            &format!("い{i}"),
            &["lp:sym.unstaged_missing"],
            &[],
            JlptBand::N4,
        ));
    }
    // 1 promptable vocab LP with a standalone vocab item so we can test contextual suppression.
    utilities.insert("lp:lex.mizu.water".to_owned(), json!(0.9));
    items.push(make_single_slot_item(
        "st:mizu/probe",
        "lp:lex.mizu.water",
        "water",
        "みず",
        &[],
        &[],
        JlptBand::N5,
    ));

    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": items,
        "vocab_items": [{
            "vocab_item_id": "vocab:mizu",
            "lp_id": "lp:lex.mizu.water",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "symbolic_fixture",
            "rubric_points_eligible": false,
            "band": JlptBand::N5,
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "water",
            "accepted_surfaces": ["みず"],
            "canonical_display": "みず",
            "canonical_reading": "みず",
            "accepted_readings": ["みず"],
            "hint_cues": [],
            "confusables": [],
            "is_holdout": false,
            "is_root": true
        }],
        "lp_utilities": utilities
    });
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("anomaly_4.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("learner-4");

    // Seed a legacy-style placement:completed event containing 20 un-promptable Track-P items
    // due immediately (target_s90_days = 1.0 -> raw_due_at ~ Day 1) PLUS a due standalone vocab
    // item suppressed by a recent contextual unaided pass.
    {
        let store = RedbEventStore::open(&db_path).unwrap();
        let req1 = Uuid::new_v4();
        let mut comp_items: Vec<Value> = (0..20)
            .map(|i| {
                json!({
                    "lp_id": format!("lp:gram.blocked_{i:02}"),
                    "tier": "placement_stratum_credit",
                    "target_s90_days": 1.0,
                    "difficulty": 5.0,
                    "sf_ratio": 0.5,
                    "track_p_eligible": true,
                    "domain": "grammar",
                    "band_rank": 1
                })
            })
            .collect();
        comp_items.push(json!({
            "lp_id": "lp:lex.mizu.water",
            "tier": "placement_vocab_pass",
            "target_s90_days": 2.0,
            "difficulty": 5.0,
            "sf_ratio": 0.5,
            "track_p_eligible": false,
            "domain": "vocab",
            "band_rank": 0
        }));
        let comp_arg = serde_json::to_string(&json!({
            "placement_id": "plc_1",
            "reason": "converged",
            "seed_salt": 1,
            "turns_spent": 10,
            "grammar_lo": 20,
            "vocab_lo": 1,
            "items": comp_items
        }))
        .unwrap();
        store
            .commit_command(CommitInput {
                profile_id: "learner-4".to_owned(),
                session_id: "s1".to_owned(),
                request_id: req1,
                method: "placement.next".to_owned(),
                request_hash: req1.to_string(),
                expected_session_rev: 0,
                server_timestamp_ms: t0,
                content_edition: "g33-4-test".to_owned(),
                events: vec![LearnerEventPayload::PreviewCommand {
                    session_id: "s1".to_owned(),
                    pack_sha256: "test".to_owned(),
                    action: "placement:completed".to_owned(),
                    argument: Some(comp_arg),
                }],
                response_json: json!({}),
            })
            .unwrap();
        // Contextual unaided pass on lp:lex.mizu.water on Day 3 -> suppresses
        // standalone vocab even after placement due date arrives!
        let req2 = Uuid::new_v4();
        store
            .commit_command(CommitInput {
                profile_id: "learner-4".to_owned(),
                session_id: "s1".to_owned(),
                request_id: req2,
                method: "attempt.submit".to_owned(),
                request_hash: req2.to_string(),
                expected_session_rev: 1,
                server_timestamp_ms: t0 + 3 * DAY_MS,
                content_edition: "g33-4-test".to_owned(),
                events: vec![LearnerEventPayload::AttemptSubmitted {
                    session_id: "s1".to_owned(),
                    prompt_id: "st:mizu/probe".to_owned(),
                    completed: true,
                    display_mask: "done".to_owned(),
                    evidence: vec![LpEvidenceRecord {
                        lp_id: "lp:lex.mizu.water".to_owned(),
                        kind: EvidenceKind::UnaidedCorrect,
                    }],
                }],
                response_json: json!({}),
            })
            .unwrap();
    }

    // Advance to Day 3.5 (within 24h suppression of contextual pass, past Day 1–2 placement dues).
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0 + 3 * DAY_MS + 3_600_000),
    )
    .with_admin_inspector(true);

    let summary = call(&d, &auth, 1, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(
        summary["scheduler"]["due_lp_count"], 0,
        "un-promptable placement LPs must not inflate due_lp_count: {summary}"
    );
    assert_eq!(
        summary["vocab_due_count"], 0,
        "contextually suppressed vocab must not inflate vocab_due_count: {summary}"
    );
    assert!(
        summary["pacing"]["daily_new_cap"].as_u64().unwrap() > 0,
        "un-promptable placement LPs must not trap daily_new_cap == 0: {summary}"
    );

    let insp = call(
        &d,
        &auth,
        2,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp["counts"]["due_production"], 0);
    assert_eq!(insp["counts"]["due_vocab"], 0);

    // Next deal must introduce a promptable new item, never hit EarlyConsolidation due to phantom debt.
    let nxt = call(
        &d,
        &auth,
        3,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(nxt["pacing"]["early_consolidation"], false);
    assert_eq!(nxt["deal_mode"], "teach");

    // Also verify live placement with an unstaged-support pack does not mark un-promptable
    // items as track_p_eligible.
    let db_live_plc = tmp.path().join("live_plc.redb");
    let d_plc = RpcDispatcher::new(
        RedbEventStore::open(&db_live_plc).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    );
    let plc_res = call(
        &d_plc,
        &auth,
        10,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "sp" }),
    )
    .result
    .unwrap();
    let prompt_str = plc_res["prompt"]["prompt"].as_str().unwrap_or("");
    assert!(
        !prompt_str.starts_with("BLK_"),
        "placement should prefer promptable items over unstaged-support BLK_* items, got {prompt_str}"
    );
}

#[test]
fn day8_confusable_blocked_due_vocab_never_traps_due_count_or_starves_dealable_due() {
    let mut items = Vec::new();
    let mut utilities = serde_json::Map::new();
    utilities.insert("lp:gram.only".to_owned(), json!(1.0));
    items.push(make_single_slot_item(
        "st:gram.only/probe",
        "lp:gram.only",
        "Only sentence",
        "あ",
        &[],
        &[],
        JlptBand::N5,
    ));
    for (lp, util, surf) in [
        ("lp:lex.house", 0.9, "いえ"),
        ("lp:lex.other", 0.8, "ほん"),
        ("lp:lex.home", 0.7, "うち"),
    ] {
        utilities.insert(lp.to_owned(), json!(util));
        items.push(make_single_slot_item(
            &format!("st:{lp}/probe"),
            lp,
            surf,
            surf,
            &[],
            &[],
            JlptBand::N5,
        ));
    }

    let make_vocab = |id: &str, lp: &str, cue: &str, surf: &str, conf: Value| {
        json!({
            "vocab_item_id": id,
            "lp_id": lp,
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": JlptBand::N5,
            "quiz_kind": "meaning_to_surface",
            "prompt_token": cue,
            "accepted_surfaces": [surf],
            "canonical_display": surf,
            "canonical_reading": surf,
            "accepted_readings": [surf],
            "hint_cues": [],
            "confusables": conf,
            "is_holdout": false,
            "is_root": true
        })
    };

    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": items,
        "vocab_items": [
            make_vocab(
                "vocab:house",
                "lp:lex.house",
                "House",
                "いえ",
                json!([{
                    "sibling_lp_id": "lp:lex.home",
                    "relation": "confusable",
                    "accepted_surfaces": ["うち"]
                }])
            ),
            make_vocab(
                "vocab:home",
                "lp:lex.home",
                "Home",
                "うち",
                json!([{
                    "sibling_lp_id": "lp:lex.house",
                    "relation": "near_synonym",
                    "accepted_surfaces": ["いえ"]
                }])
            ),
            make_vocab("vocab:other", "lp:lex.other", "Book", "ほん", json!([])),
        ],
        "lp_utilities": utilities
    });
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("day8_softlock.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("day8-learner");
    let mut rev = 0u64;
    let mut id = 1u64;

    let mut call_at = |ts: i64, method: &str, mut params: Value| -> Value {
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db_path).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
            FixedClock::new(ts),
        );
        params["request_id"] = json!(Uuid::new_v4());
        params["session_rev"] = json!(rev);
        params["session_id"] = json!("s1");
        let res = call(&d, &auth, id, method, params).result.unwrap();
        id += 1;
        rev += 1;
        res
    };

    // 1. Day 1: Teach & pass all 4 sentence LPs in sentence_production mode.
    call_at(
        t0,
        METHOD_SESSION_SET_MODE,
        json!({ "activity_mode": "sentence_production" }),
    );
    let answer_for_prompt = |prompt_en: &str| -> &'static str {
        match prompt_en {
            "Only sentence" => "あ",
            "いえ" => "いえ",
            "ほん" => "ほん",
            "うち" => "うち",
            other => panic!("unexpected sentence prompt: {other}"),
        }
    };
    for _ in 0..4 {
        let n = call_at(t0, METHOD_SESSION_NEXT, json!({}));
        let p = n["prompt"]["prompt"].as_str().unwrap().to_owned();
        call_at(t0, METHOD_ATTEMPT_SUBMIT, json!({}));
        let ok = call_at(
            t0,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "input": answer_for_prompt(&p) }),
        );
        assert_eq!(ok["completed"], true);
    }

    // 2. t0 + 1.0d: 1st unaided review of all 4 sentences (due ~ t0 + 4.44d).
    let t_mid1 = t0 + DAY_MS;
    for _ in 0..4 {
        let n = call_at(t_mid1, METHOD_SESSION_NEXT, json!({}));
        let p = n["prompt"]["prompt"].as_str().unwrap().to_owned();
        let ok = call_at(
            t_mid1,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "input": answer_for_prompt(&p) }),
        );
        assert_eq!(ok["completed"], true);
    }

    // 3. t0 + 3.5d (60h > 48h after t_mid1): Review lp:lex.house standalone -> due ~ t0 + 7.4..8.3d.
    let t_house = t0 + 3 * DAY_MS + 12 * 3_600_000;
    let v1 = call_at(
        t_house,
        METHOD_SESSION_NEXT,
        json!({ "activity_override": "vocab_standalone" }),
    );
    assert_eq!(v1["prompt"]["cue_code"], "House");
    call_at(t_house, METHOD_ATTEMPT_SUBMIT, json!({ "input": "いえ" }));

    // 4. t0 + 4.5d: 2nd unaided review of all 4 due sentences (pushes Track P due past t0 + 14d;
    //    lp:lex.house contextual suppression expires at ~ t0 + 6.46d).
    let t_mid = t0 + 4 * DAY_MS + 12 * 3_600_000;
    for _ in 0..4 {
        let n = call_at(t_mid, METHOD_SESSION_NEXT, json!({}));
        let p = n["prompt"]["prompt"].as_str().unwrap().to_owned();
        let ok = call_at(
            t_mid,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "input": answer_for_prompt(&p) }),
        );
        assert_eq!(ok["completed"], true);
    }

    // 4. t0 + 6.6d (50.4h > 48h after t_mid so lp:lex.house doesn't block lp:lex.home, and before
    //    lp:lex.house becomes due at ~7.4..8.3d): Review lp:lex.other standalone (due > 10d,
    //    keeping `filtered_active` non-empty) and recall lp:lex.home standalone once ->
    //    lp:lex.home has `status = New` (`delayed_recalls < 2`) and is not due until ~ t0 + 10d,
    //    so 48h confusable spacing blocks lp:lex.house until t0 + 8.6d!
    let t_lapse = t0 + 6 * DAY_MS + 14 * 3_600_000;
    let v2 = call_at(
        t_lapse,
        METHOD_SESSION_NEXT,
        json!({ "activity_override": "vocab_standalone" }),
    );
    assert_eq!(v2["prompt"]["cue_code"], "Book");
    call_at(t_lapse, METHOD_ATTEMPT_SUBMIT, json!({ "input": "ほん" }));
    let v3 = call_at(
        t_lapse + 10_000,
        METHOD_SESSION_NEXT,
        json!({ "activity_override": "vocab_standalone" }),
    );
    assert_eq!(v3["prompt"]["cue_code"], "Home");
    let ok_home = call_at(
        t_lapse + 10_000,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "input": "うち" }),
    );
    assert_eq!(ok_home["completed"], true);

    // Switch to mixed_interleaved at t0 + 8.4d (44h after t_lapse < 48h):
    // lp:lex.house is overdue (> 8.3d) and its Track P suppression expired (> 6.46d),
    // lp:lex.other & lp:lex.home are not due yet (> 10d), all sentences are not due yet (> 14d),
    // yet 48h confusable spacing from t_lapse blocks lp:lex.house!
    let t_day8 = t0 + 8 * DAY_MS + 10 * 3_600_000;
    call_at(
        t_day8,
        METHOD_SESSION_SET_MODE,
        json!({ "activity_mode": "mixed_interleaved" }),
    );

    let d_day8 = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t_day8),
    )
    .with_admin_inspector(true);

    let sum8 = call(&d_day8, &auth, 100, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(sum8["scheduler"]["due_lp_count"], 0);
    assert_eq!(
        sum8["vocab_due_count"], 0,
        "confusable-blocked lp:lex.house must not inflate vocab_due_count: {sum8}"
    );
    assert!(
        sum8["pacing"]["next_due_at_ms"].as_i64().is_some(),
        "next_due_at_ms must point to future cooldown/confusable expiry instead of null: {sum8}"
    );

    let insp8 = call(
        &d_day8,
        &auth,
        101,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp8["counts"]["due_vocab"], 0);

    // Also verify VocabStandalone mode honors last_touched_at + confusable parity in due_vocab.
    call_at(
        t_day8,
        METHOD_SESSION_SET_MODE,
        json!({ "activity_mode": "vocab_standalone" }),
    );
    let insp8_vs = call(
        &d_day8,
        &auth,
        102,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp8_vs["counts"]["due_vocab"], 0);
    call_at(
        t_day8,
        METHOD_SESSION_SET_MODE,
        json!({ "activity_mode": "mixed_interleaved" }),
    );

    // 6. Advance +50h (past 48h confusable spacing from t_day8): BOTH lp:lex.house and
    //    lp:lex.home are dealable due vocab items (`vocab_due_count > 0`), and `session.next`
    //    MUST deal them as `vocab_standalone` `DueReview` rather than `EarlyConsolidation`!
    let t_after_48h = t_day8 + 50 * 3_600_000;
    let d_after = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t_after_48h),
    )
    .with_admin_inspector(true);

    let sum_after = call(&d_after, &auth, 200, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert!(
        sum_after["vocab_due_count"].as_u64().unwrap() > 0,
        "expected dealable due vocab after 48h confusable spacing expires: {sum_after}"
    );

    let deal = call(
        &d_after,
        &auth,
        201,
        METHOD_SESSION_NEXT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1"
        }),
    )
    .result
    .unwrap();
    assert_eq!(
        deal["activity_channel"], "vocab_standalone",
        "session.next must deal due vocab instead of EarlyConsolidation sentence when dealable_due_vocab_count > 0: {deal}"
    );
    assert_eq!(deal["deal_mode"], "review");
    assert_eq!(deal["pacing"]["early_consolidation"], false);
}

#[test]
fn b9_due_counters_include_teach_only_day2_and_introduced_vocab() {
    let pack = serde_json::json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "test",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [
            {
                "id": "st:lex.kaban.bag/intro",
                "target_lp": "lp:lex.kaban.bag",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Bag.",
                "support": [],
                "hint": "h",
                "answer": "鞄。",
                "answer_ruby": [{ "text": "鞄", "reading": "かばん" }, { "text": "。" }],
                "answer_glosses": [{ "surface": "鞄", "reading": "かばん", "gloss": "Bag" }, { "surface": "。" }],
                "lattice": {
                    "lattice_id": "l_kaban",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "。",
                    "slots": [{
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "s0_c",
                            "accepted_surfaces": ["かばん", "鞄"],
                            "canonical_display": "かばん",
                            "probed_lps": ["lp:lex.kaban.bag"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:lex.mizu.water/intro",
                "target_lp": "lp:lex.mizu.water",
                "role": "intro",
                "explanation": "ex",
                "example": "ex",
                "prompt": "Water.",
                "support": [],
                "hint": "h",
                "answer": "水。",
                "answer_ruby": [{ "text": "水", "reading": "みず" }, { "text": "。" }],
                "answer_glosses": [{ "surface": "水", "reading": "みず", "gloss": "Water" }, { "surface": "。" }],
                "lattice": {
                    "lattice_id": "l_mizu",
                    "is_symbolic_fixture": false,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "。",
                    "slots": [{
                        "id": "s0",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [{
                            "id": "s0_c",
                            "accepted_surfaces": ["みず", "水"],
                            "canonical_display": "みず",
                            "probed_lps": ["lp:lex.mizu.water"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }
        ],
        "vocab_items": [
            {
                "vocab_item_id": "vocab:mizu",
                "lp_id": "lp:lex.mizu.water",
                "lp_kind": "lexeme_sense",
                "fixture_kind": "symbolic_fixture",
                "rubric_points_eligible": false,
                "band": JlptBand::N5,
                "quiz_kind": "meaning_to_surface",
                "prompt_token": "Water",
                "accepted_surfaces": ["みず", "水"],
                "canonical_display": "みず",
                "canonical_reading": "みず",
                "accepted_readings": ["みず"],
                "hint_cues": [],
                "confusables": [],
                "is_holdout": false,
                "is_root": true
            }
        ]
    });

    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("db.redb");
    let t_day1 = 1_700_000_000_000i64;
    let auth = AuthContext::new("b9_due");

    let d1 = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t_day1),
    )
    .with_admin_inspector(true);

    call(&d1, &auth, 1, METHOD_SESSION_SET_MODE, json!({ "activity_mode": "mixed_interleaved" }));
    let mut rev = 0u64;
    for id in 2..=3 {
        let next = call(
            &d1,
            &auth,
            id * 10,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = next["session_rev"].as_u64().unwrap();
        if next["deal_mode"] == "teach" {
            let cont = call(
                &d1,
                &auth,
                id * 10 + 1,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
            )
            .result
            .unwrap();
            rev = cont["session_rev"].as_u64().unwrap();
            let ans = if next["prompt"]["prompt"] == "Water." {
                "水"
            } else {
                "鞄"
            };
            let sub = call(
                &d1,
                &auth,
                id * 10 + 2,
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
            rev = sub["session_rev"].as_u64().unwrap();
        } else {
            break;
        }
    }

    // Advance +25h (Day 2): both LPs are teach_only_due (ingestor record None, cooldown <= now)
    // and lp:lex.mizu.water is eligible for first-time Track-L IntroduceNew -> both counters > 0!
    let t_day2 = t_day1 + 25 * 3_600_000;
    let d2 = RpcDispatcher::new(
        RedbEventStore::open(&db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t_day2),
    )
    .with_admin_inspector(true);

    let sum_day2 = call(&d2, &auth, 100, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert!(
        sum_day2["scheduler"]["due_lp_count"].as_u64().unwrap() >= 1,
        "Day 2 teach_only_due LPs must be reflected in due_lp_count: {sum_day2}"
    );
    assert!(
        sum_day2["vocab_due_count"].as_u64().unwrap() >= 1,
        "already-introduced vocab LP eligible for first Track-L IntroduceNew must be counted in vocab_due_count: {sum_day2}"
    );
}

#[test]
fn vocab_introduced_lps_updates_known_mask_and_unlocks_track_p_with_self_prereq() {
    let mut sentence = make_single_slot_item(
        "st:ichido_sim/intro",
        "lp:lex.ichido_sim",
        "not even once",
        "あ",
        &[],
        &[],
        JlptBand::N4,
    );
    sentence["prereq_any_of"] = json!([["lp:gram.missing_forever", "lp:lex.absent_prereq"]]);

    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [sentence],
        "vocab_items": [{
            "vocab_item_id": "vocab:ichido_sim",
            "lp_id": "lp:lex.ichido_sim",
            "lp_kind": "lexeme_sense",
            "fixture_kind": "production",
            "rubric_points_eligible": false,
            "band": JlptBand::N4,
            "quiz_kind": "meaning_to_surface",
            "prompt_token": "not even once",
            "accepted_surfaces": ["あ"],
            "canonical_display": "あ",
            "canonical_reading": "あ",
            "accepted_readings": ["あ"],
            "hint_cues": [],
            "confusables": [],
            "is_holdout": false,
            "is_root": true
        }],
        "lp_utilities": {
            "lp:lex.ichido_sim": 1.0
        }
    });
    let bytes = serde_json::to_vec(&pack).unwrap();
    let tmp = TempDir::new().unwrap();
    let auth = AuthContext::new("learner-vocab-known");
    let t0 = 1_700_000_000_000i64;

    // 1. Abstaining on vocab must NOT mark known_mask or unlock Track P.
    let db_abstain = tmp.path().join("vocab_abstain.redb");
    let d_abs = RpcDispatcher::new(
        RedbEventStore::open(&db_abstain).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    )
    .with_admin_inspector(true);
    call(
        &d_abs,
        &auth,
        1,
        METHOD_SESSION_SET_MODE,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1", "activity_mode": "vocab_standalone" }),
    );
    let abs_deal = call(
        &d_abs,
        &auth,
        2,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let fb = call(
        &d_abs,
        &auth,
        3,
        METHOD_FEEDBACK_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 2,
            "session_id": "s1",
            "turn_id": abs_deal["prompt"]["turn_id"],
            "kind": "unseen_alt_challenge"
        }),
    )
    .result
    .unwrap();
    assert_eq!(fb["abstained"], true);
    let insp_abs = call(
        &d_abs,
        &auth,
        4,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp_abs["counts"]["eligible_prompts"], 0);

    // 2. Completing vocab standalone (!abstained) marks known_mask and unlocks Track P
    //    both live and on cold disk replay.
    let db_ok = tmp.path().join("vocab_known_ok.redb");
    let d_ok = RpcDispatcher::new(
        RedbEventStore::open(&db_ok).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0),
    )
    .with_admin_inspector(true);
    call(
        &d_ok,
        &auth,
        10,
        METHOD_SESSION_SET_MODE,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1", "activity_mode": "vocab_standalone" }),
    );
    let insp_before = call(
        &d_ok,
        &auth,
        11,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp_before["counts"]["eligible_prompts"], 0);

    let v_deal = call(
        &d_ok,
        &auth,
        12,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(v_deal["activity_channel"], "vocab_standalone");
    let v_sub = call(
        &d_ok,
        &auth,
        13,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1", "input": "あ" }),
    )
    .result
    .unwrap();
    assert_eq!(v_sub["completed"], true);

    let insp_live = call(
        &d_ok,
        &auth,
        14,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        insp_live["counts"]["eligible_prompts"], 1,
        "Track P sentence must unlock immediately after Track L vocab completion"
    );

    call(
        &d_ok,
        &auth,
        15,
        METHOD_SESSION_SET_MODE,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1", "activity_mode": "sentence_production" }),
    );
    drop(d_ok);

    let d_cold = RpcDispatcher::new(
        RedbEventStore::open(&db_ok).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&bytes).unwrap(),
        FixedClock::new(t0 + 1_000),
    )
    .with_admin_inspector(true);
    let insp_cold = call(
        &d_cold,
        &auth,
        16,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(
        insp_cold["counts"]["eligible_prompts"], 1,
        "cold replay must also reconstruct vocab_introduced_lps in known_mask"
    );
    let p_deal = call(
        &d_cold,
        &auth,
        17,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 4, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(p_deal["activity_channel"], "sentence_production");
    assert_eq!(p_deal["deal_mode"], "teach");
    assert_eq!(p_deal["prompt"]["prompt"], "not even once");
}

#[test]
fn live_corpus_miss_excludes_pending_lp_and_serves_other_eligible_lp() {
    use std::sync::{Arc, Mutex};

    #[derive(Debug)]
    struct MissFirstHitSecondSelector {
        queried_anchors: Mutex<Vec<String>>,
    }

    impl LiveCorpusSelector for MissFirstHitSecondSelector {
        fn select_or_request(&self, req: &LiveCorpusRequest) -> Result<LiveCorpusOutcome, String> {
            self.queried_anchors
                .lock()
                .unwrap()
                .push(req.anchor_lp.clone());
            if req.anchor_lp == "lp:gram.miss_first" {
                Ok(LiveCorpusOutcome::Miss {
                    ticket_id: "tkt_miss_first".to_owned(),
                    ticket_created: true,
                    demand_count: 1,
                    fallback_sentence_id: Some("st:hit_second/intro".to_owned()),
                })
            } else {
                Ok(LiveCorpusOutcome::Hit {
                    sentence_id: "st:hit_second/intro".to_owned(),
                })
            }
        }
    }

    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": labels_json(),
        "items": [
            make_single_slot_item(
                "st:miss_first/intro",
                "lp:gram.miss_first",
                "Missed first prompt",
                "あ",
                &[],
                &[],
                JlptBand::N5
            ),
            make_single_slot_item(
                "st:hit_second/intro",
                "lp:gram.hit_second",
                "Hit second prompt",
                "い",
                &[],
                &[],
                JlptBand::N5
            )
        ],
        "vocab_items": [],
        "lp_utilities": {
            "lp:gram.miss_first": 1.0,
            "lp:gram.hit_second": 0.5
        }
    });
    let bytes = serde_json::to_vec(&pack).unwrap();
    let selector = Arc::new(MissFirstHitSecondSelector {
        queried_anchors: Mutex::new(Vec::new()),
    });
    let engine = CoreSessionEngine::from_preview_pack_bytes(&bytes)
        .unwrap()
        .with_live_corpus(Arc::clone(&selector) as Arc<dyn LiveCorpusSelector>);
    let d = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        engine,
        FixedClock::new(1_700_000_000_000),
    );
    let auth = AuthContext::new("learner-miss-excl");

    let res = call(
        &d,
        &auth,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(res["corpus_fallback_active"], false);
    assert_eq!(res["corpus_ticket_id"], "tkt_miss_first");
    assert_eq!(res["corpus_ticket_created"], true);
    assert_eq!(res["prompt"]["prompt"], "Hit second prompt");

    let queried = selector.queried_anchors.lock().unwrap();
    assert_eq!(
        queried.as_slice(),
        ["lp:gram.miss_first", "lp:gram.hit_second"]
    );
}
