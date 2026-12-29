use std::collections::BTreeMap;
use std::path::Path;

use kg_contracts::JlptBand;
use kg_rpc::{
    AuthContext, CoreSessionEngine, ERR_INVALID_PARAMS, ERR_NO_ACTIVE_PROMPT,
    ERR_SESSION_REV_CONFLICT, FeedbackKind, FixedClock, JSONRPC_VERSION, JsonRpcRequest,
    JsonRpcResponse, METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT,
    METHOD_FEEDBACK_SUBMIT, METHOD_PLACEMENT_DISMISS_OFFER, METHOD_PLACEMENT_EXIT,
    METHOD_PLACEMENT_START, METHOD_PROFILE_SUMMARY, METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT,
    METHOD_SESSION_NEXT, METHOD_SESSION_RESUME, METHOD_SESSION_SET_MODE, PLACEMENT_METHODS,
    RpcDispatcher, SUPPORTED_METHODS,
};
use kg_store::{CommitInput, EventStore, LearnerEventPayload, RedbEventStore};
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

const DAY_MS: i64 = 86_400_000;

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
    "teaching",
    "support",
    "hint_cues",
    "hint_text",
    "answer_glosses",
    "tried_attempts",
    "attempt_diffs",
    "near_miss_hint",
    "near_miss_hint_ruby",
];

fn assert_placement_pre_close_clean(value: &Value, forbidden_canaries: &[&str], ctx: &str) {
    fn walk_keys(v: &Value, ctx: &str) {
        match v {
            Value::Object(map) => {
                for (k, child) in map {
                    assert!(
                        !FORBIDDEN_PRE_CLOSE_KEYS.contains(&k.as_str()),
                        "{ctx}: forbidden pre-close key '{k}' leaked in {v}"
                    );
                    walk_keys(child, ctx);
                }
            }
            Value::Array(items) => {
                for item in items {
                    walk_keys(item, ctx);
                }
            }
            _ => {}
        }
    }
    walk_keys(value, ctx);
    let serialized = serde_json::to_string(value).unwrap();
    for canary in forbidden_canaries {
        assert!(
            !serialized.contains(canary),
            "{ctx}: canary '{canary}' leaked in pre-close payload: {serialized}"
        );
    }
}

fn open_dispatcher(
    db_path: &Path,
    bytes: &[u8],
    ts_ms: i64,
) -> RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock> {
    RpcDispatcher::new(
        RedbEventStore::open(db_path).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(bytes).unwrap(),
        FixedClock::new(ts_ms),
    )
    .with_admin_inspector(true)
}

fn rpc(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock>,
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

fn build_multi_band_curriculum_pack(
    g_count: usize,
    v_count: usize,
    with_external_refs: bool,
) -> (Vec<u8>, BTreeMap<String, String>) {
    let bands = [
        JlptBand::N5,
        JlptBand::N4,
        JlptBand::N3,
        JlptBand::N2,
        JlptBand::N1,
    ];
    let mut items = Vec::new();
    let mut vocab_items = Vec::new();
    let mut prompt_to_answer = BTreeMap::new();

    for i in 0..g_count {
        let band = bands[(i * bands.len()) / g_count.max(1)];
        let lp_id = format!("lp:gram.g_{i:03}");
        let ans = format!("あ_{i}");
        let prompt_en = format!("PROMPT_G_{i:03}");
        let prereq_any_of = if i >= 4 {
            let mut branches = vec![vec![format!("lp:gram.g_{:03}", i - 3)]];
            if with_external_refs {
                branches.push(vec!["lp:ext.unstaged_prereq".to_owned()]);
            }
            branches
        } else {
            Vec::new()
        };
        let mut support_lps = Vec::new();
        if with_external_refs && i >= 20 {
            support_lps.push("lp:ext.unstaged_support".to_owned());
        }
        if i >= 1 {
            support_lps.push(format!("lp:gram.g_{:03}", i - 1));
        }
        if i >= 20 && i + 5 < g_count {
            support_lps.push(format!("lp:gram.g_{:03}", i + 5));
        }

        for role in ["intro", "probe"] {
            let pid = format!("st:g_{i:03}/{role}");
            if role == "probe" {
                prompt_to_answer.insert(prompt_en.clone(), ans.clone());
            }
            items.push(json!({
                "id": pid,
                "target_lp": lp_id,
                "domain": "grammar",
                "band": band,
                "role": role,
                "explanation": format!("EXP_G_{i:03}"),
                "example": format!("EX_G_{i:03}"),
                "prompt": prompt_en,
                "support": [format!("SUP_G_{i:03}")],
                "support_lps": support_lps,
                "prereq_any_of": prereq_any_of,
                "hint": format!("CANARY_HINT_G_{i:03}"),
                "answer": ans,
                "lattice": {
                    "lattice_id": format!("lat:g_{i:03}_{role}"),
                    "is_symbolic_fixture": true,
                    "register_policy": { "kind": "any" },
                    "terminal_punctuation": "",
                    "slots": [{
                        "id": format!("SLOT_G_{i:03}_{role}"),
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": true,
                        "realizations": [
                            {
                                "id": format!("REAL_G_{i:03}_{role}"),
                                "accepted_surfaces": [ans],
                                "canonical_display": ans,
                                "probed_lps": [lp_id]
                            },
                            {
                                "id": format!("NM_G_{i:03}_{role}"),
                                "accepted_surfaces": [format!("え_{i}")],
                                "canonical_display": format!("え_{i}"),
                                "is_contrast_near_miss": true,
                                "contrast_failed_lps": [lp_id],
                                "contrast_code": "CONTRAST_NM"
                            }
                        ]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }));
        }
    }

    for j in 0..v_count {
        let band = bands[(j * bands.len()) / v_count.max(1)];
        let lp_id = format!("lp:lex.v_{j:03}");
        let ans = format!("か_{j}");
        let prompt_en = format!("PROMPT_V_{j:03}");
        prompt_to_answer.insert(prompt_en.clone(), ans.clone());

        let gram_sup = if j < v_count / 3 {
            "lp:gram.g_000".to_owned()
        } else {
            format!("lp:gram.g_{:03}", g_count.saturating_sub(1))
        };
        let pid = format!("st:v_{j:03}/probe");
        items.push(json!({
            "id": pid,
            "target_lp": lp_id,
            "domain": "vocab",
            "band": band,
            "role": "probe",
            "explanation": format!("EXP_V_{j:03}"),
            "example": format!("EX_V_{j:03}"),
            "prompt": prompt_en,
            "support": [format!("SUP_V_{j:03}")],
            "support_lps": [gram_sup],
            "prereq_any_of": [[format!("lp:gram.g_{:03}", (j * g_count / v_count.max(1)).min(g_count - 1))]],
            "hint": format!("CANARY_HINT_V_{j:03}"),
            "answer": ans,
            "lattice": {
                "lattice_id": format!("lat:v_{j:03}"),
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "",
                "slots": [{
                    "id": format!("SLOT_V_{j:03}"),
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": format!("REAL_V_{j:03}"),
                        "accepted_surfaces": [ans],
                        "canonical_display": ans,
                        "probed_lps": [lp_id]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        }));

        vocab_items.push(json!({
            "vocab_item_id": format!("vocab:v_{j:03}"),
            "lp_id": lp_id,
            "lp_kind": "lexeme_sense",
            "fixture_kind": "symbolic_fixture",
            "rubric_points_eligible": false,
            "band": band,
            "quiz_kind": "meaning_to_surface",
            "prompt_token": prompt_en,
            "accepted_surfaces": [ans],
            "canonical_display": ans,
            "accepted_readings": [ans],
            "hint_cues": [],
            "confusables": [],
            "is_holdout": false,
            "is_root": j == 0
        }));
    }

    let pack_bytes = serde_json::to_vec(&json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
            "preview": "p", "teach": "t", "example": "e", "practice": "pr",
            "so_far": "s", "more_needed": "m", "placed": "pl", "not_placed": "np",
            "duplicate": "d", "bind": "b", "register_mismatch": "rm", "order": "o",
            "complete": "c", "hint": "h", "answer": "a", "challenge": "ch",
            "actions": "ac", "continue": "co", "stop": "st", "again": "ag",
            "saved": "sv", "review": "rv"
        },
        "items": items,
        "vocab_items": vocab_items,
    }))
    .unwrap();

    (pack_bytes, prompt_to_answer)
}

fn prompt_key_from_view(view: &Value) -> String {
    let p = &view["prompt"];
    if let Some(s) = p["prompt"].as_str() {
        return s.to_owned();
    }
    p["cue_code"].as_str().unwrap_or("").to_owned()
}

fn run_placement_session<F>(
    db_path: &Path,
    bytes: &[u8],
    auth: &AuthContext,
    session_id: &str,
    t0_ms: i64,
    mut oracle: F,
) -> (u64, Vec<Value>)
where
    F: FnMut(&str) -> bool,
{
    let d = open_dispatcher(db_path, bytes, t0_ms);
    let mut rev = 0u64;
    let mut id = 1u64;
    let mut cur_view = rpc(
        &d,
        auth,
        id,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": session_id }),
    )
    .result
    .unwrap();
    id += 1;
    rev += 1;

    let mut views = vec![cur_view.clone()];
    let mut safety = 0usize;
    while cur_view["placement"]["active"] == true {
        safety += 1;
        assert!(safety <= 25, "placement exceeded safety turn bound");
        assert_placement_pre_close_clean(
            &cur_view,
            &["CANARY_HINT_", "EXP_G_", "EXP_V_", "SUP_G_", "SUP_V_"],
            "active_placement_prompt",
        );
        assert_eq!(cur_view["deal_mode"], "placement");
        assert_eq!(cur_view["stage"], "placement");

        // Verify hints are strictly disabled during placement (without advancing rev).
        let hint_err = rpc(
            &d,
            auth,
            id,
            METHOD_SESSION_HINT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": session_id }),
        )
        .error
        .expect("hints must be disabled during placement");
        assert_eq!(hint_err.code, ERR_INVALID_PARAMS);
        id += 1;

        let prompt_key = prompt_key_from_view(&cur_view);
        let pass = oracle(&prompt_key);
        let sub_res = if pass {
            let ans = if let Some(num) = prompt_key.strip_prefix("PROMPT_G_") {
                format!("あ_{}", num.parse::<usize>().unwrap())
            } else {
                let num = prompt_key.strip_prefix("PROMPT_V_").unwrap();
                format!("か_{}", num.parse::<usize>().unwrap())
            };
            rpc(
                &d,
                auth,
                id,
                METHOD_ATTEMPT_SUBMIT,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": session_id,
                    "input": ans,
                }),
            )
            .result
            .unwrap()
        } else {
            rpc(
                &d,
                auth,
                id,
                METHOD_SESSION_GIVE_UP,
                json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev,
                    "session_id": session_id,
                }),
            )
            .result
            .unwrap()
        };
        id += 1;
        rev += 1;
        views.push(sub_res.clone());

        if sub_res["placement"]["completed"] == true {
            break;
        }

        cur_view = rpc(
            &d,
            auth,
            id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": session_id }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        views.push(cur_view.clone());
    }

    (rev, views)
}

#[test]
fn true_beginner_exits_in_three_to_four_turns_with_zero_credits_and_clean_day1_handoff() {
    let (bytes, _) = build_multi_band_curriculum_pack(120, 60, true);
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("beginner.redb");
    let auth = AuthContext::new("beginner-user");
    let t0 = 1_700_000_000_000i64;
    let (rev, views) = run_placement_session(&db_path, &bytes, &auth, "s1", t0, |_| false);

    let last = views.last().unwrap();
    assert_eq!(
        last["placement"]["reason"], "true_beginner",
        "unexpected views: {views:#?}"
    );
    assert_eq!(last["placement"]["completed"], true);
    assert_eq!(last["placement"]["placed_count"], 0);
    assert!(
        (3..=4).contains(&last["placement"]["turns_spent"].as_u64().unwrap()),
        "expected 3-4 turns for true_beginner, got {}",
        last["placement"]["turns_spent"]
    );

    let d = open_dispatcher(&db_path, &bytes, t0 + 60_000);
    let insp = rpc(
        &d,
        &auth,
        100,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp["daily_budget"]["new_introduced_today"], 0);
    assert_eq!(insp["daily_budget"]["new_cap"], 5);
    assert!((insp["daily_budget"]["recent_lapse_rate"].as_f64().unwrap() - 0.10).abs() < 1e-9);
    assert_eq!(insp["daily_budget"]["projected_7d_debt_min"], 0.0);
    assert_eq!(insp["counts"]["tracked_production"], 0);
    assert_eq!(insp["counts"]["tracked_vocab"], 0);
    assert_eq!(insp["placement"]["completed"], true);
    assert_eq!(insp["placement"]["placed_count"], 0);

    let next_org = rpc(
        &d,
        &auth,
        101,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(next_org["deal_mode"], "teach");
    assert_eq!(next_org["pacing"]["new_introduced_today"], 0);
    assert_eq!(next_org["pacing"]["daily_new_cap"], 5);
}

#[test]
fn n4_and_spiky_placement_assign_three_tier_staggered_credits_isolated_from_organic_metrics() {
    let (bytes, _) = build_multi_band_curriculum_pack(140, 70, true);
    let tmp = TempDir::new().unwrap();
    let t0 = 1_700_000_000_000i64;

    // 1. N4-like learner: knows G[0..80] and V[0..40].
    let db_n4 = tmp.path().join("n4.redb");
    let auth_n4 = AuthContext::new("n4-user");
    let (rev_n4, views_n4) =
        run_placement_session(&db_n4, &bytes, &auth_n4, "s_n4", t0, |prompt_key| {
            if let Some(num) = prompt_key.strip_prefix("PROMPT_G_") {
                num.parse::<usize>().unwrap() < 80
            } else if let Some(num) = prompt_key.strip_prefix("PROMPT_V_") {
                num.parse::<usize>().unwrap() < 40
            } else {
                false
            }
        });

    let last_n4 = views_n4.last().unwrap();
    assert_eq!(last_n4["placement"]["completed"], true);
    assert!(last_n4["placement"]["turns_spent"].as_u64().unwrap() <= 20);
    let placed_count = last_n4["placement"]["placed_count"].as_u64().unwrap();
    assert!(
        placed_count >= 50,
        "expected substantial placement credits for n4 learner, got {placed_count}"
    );

    let d_n4 = open_dispatcher(&db_n4, &bytes, t0 + 60_000);
    let insp_n4 = rpc(
        &d_n4,
        &auth_n4,
        200,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s_n4" }),
    )
    .result
    .unwrap();
    assert_eq!(insp_n4["daily_budget"]["new_introduced_today"], 0);
    assert_eq!(insp_n4["daily_budget"]["new_cap"], 5);
    assert!(
        (insp_n4["daily_budget"]["recent_lapse_rate"]
            .as_f64()
            .unwrap()
            - 0.10)
            .abs()
            < 1e-9
    );
    assert_eq!(insp_n4["daily_budget"]["projected_7d_debt_min"], 0.0);
    assert!(insp_n4["placement"]["direct_pass_count"].as_u64().unwrap() >= 2);
    assert!(
        insp_n4["placement"]["stratum_credit_count"]
            .as_u64()
            .unwrap()
            > 0
    );

    let summary_n4 = rpc(&d_n4, &auth_n4, 201, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(summary_n4["total_prompts_completed"], 0);
    assert!(summary_n4["lp_evidence"].as_object().unwrap().is_empty());

    // Incremental vs fresh disk rebuild parity!
    drop(d_n4);
    let fresh_d = open_dispatcher(&db_n4, &bytes, t0 + 60_000);
    let fresh_insp = rpc(
        &fresh_d,
        &auth_n4,
        202,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s_n4" }),
    )
    .result
    .unwrap();
    assert_eq!(insp_n4["placement"], fresh_insp["placement"]);
    assert_eq!(insp_n4["counts"], fresh_insp["counts"]);

    let post_next = rpc(
        &fresh_d,
        &auth_n4,
        203,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev_n4, "session_id": "s_n4" }),
    )
    .result
    .unwrap();
    assert_ne!(post_next["deal_mode"], "placement");
    assert_eq!(post_next["pacing"]["new_introduced_today"], 0);

    // 2. Spiky learner: weak Grammar G[0..25], strong Vocab V[0..55] -> decouples via VocabStandalone!
    let db_spiky = tmp.path().join("spiky.redb");
    let auth_spiky = AuthContext::new("spiky-user");
    let (_, _) = run_placement_session(
        &db_spiky,
        &bytes,
        &auth_spiky,
        "s_spiky",
        t0,
        |prompt_key| {
            if let Some(num) = prompt_key.strip_prefix("PROMPT_G_") {
                num.parse::<usize>().unwrap() < 25
            } else if let Some(num) = prompt_key.strip_prefix("PROMPT_V_") {
                num.parse::<usize>().unwrap() < 55
            } else {
                false
            }
        },
    );

    let d_spiky = open_dispatcher(&db_spiky, &bytes, t0 + 60_000);
    let insp_spiky = rpc(
        &d_spiky,
        &auth_spiky,
        300,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s_spiky" }),
    )
    .result
    .unwrap();
    assert!(
        insp_spiky["placement"]["vocab_standalone_count"]
            .as_u64()
            .unwrap()
            >= 1,
        "spiky learner should use standalone vocab fallback: {insp_spiky}"
    );
    assert!(insp_spiky["counts"]["tracked_vocab"].as_u64().unwrap() >= 1);
}

#[test]
fn prs_streak_triggers_offer_with_dismiss_cooldown_and_two_dismiss_suppression() {
    // Organic prompts in this test use only in-pack support so organic SessionNext unlocks cleanly.
    let mut items = Vec::new();
    let mut prompt_to_answer = BTreeMap::new();
    for i in 0..20 {
        let lp_id = format!("lp:gram.prs_{i:02}");
        let ans = format!("さ_{i}");
        let prompt_en = format!("PRS_PROMPT_{i:02}");
        prompt_to_answer.insert(prompt_en.clone(), ans.clone());
        items.push(json!({
            "id": format!("st:prs_{i:02}/probe"),
            "target_lp": lp_id,
            "explanation": "EXP",
            "example": "EX",
            "prompt": prompt_en,
            "support": [],
            "hint": "HINT",
            "answer": ans,
            "lattice": {
                "lattice_id": format!("lat:prs_{i:02}"),
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "",
                "slots": [{
                    "id": format!("SLOT_PRS_{i:02}"),
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": format!("REAL_PRS_{i:02}"),
                        "accepted_surfaces": [ans],
                        "canonical_display": ans,
                        "probed_lps": [lp_id]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        }));
    }
    let bytes = serde_json::to_vec(&json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
            "preview": "p", "teach": "t", "example": "e", "practice": "pr",
            "so_far": "s", "more_needed": "m", "placed": "pl", "not_placed": "np",
            "duplicate": "d", "bind": "b", "register_mismatch": "rm", "order": "o",
            "complete": "c", "hint": "h", "answer": "a", "challenge": "ch",
            "actions": "ac", "continue": "co", "stop": "st", "again": "ag",
            "saved": "sv", "review": "rv"
        },
        "items": items,
    }))
    .unwrap();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("prs.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("prs-user");

    let mut rev = 0u64;
    let mut id = 1u64;
    let mut ts = t0;

    let complete_fast_turn = |ts_now: i64, rev_cur: &mut u64, id_cur: &mut u64| -> Value {
        let d = open_dispatcher(&db_path, &bytes, ts_now);
        let next = rpc(
            &d,
            &auth,
            *id_cur,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": *rev_cur, "session_id": "s1" }),
        )
        .result
        .unwrap();
        *id_cur += 1;
        *rev_cur += 1;

        let p_en = next["prompt"]["prompt"].as_str().unwrap().to_owned();
        let ans = prompt_to_answer[&p_en].clone();
        if next["deal_mode"] == "teach" {
            let _ = rpc(
                &d,
                &auth,
                *id_cur,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": *rev_cur, "session_id": "s1" }),
            )
            .result
            .unwrap();
            *id_cur += 1;
            *rev_cur += 1;
        }
        drop(d);
        let d_done = open_dispatcher(&db_path, &bytes, ts_now + 5_000);
        let res = rpc(
            &d_done,
            &auth,
            *id_cur,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": *rev_cur, "session_id": "s1", "input": ans }),
        )
        .result
        .unwrap();
        *id_cur += 1;
        *rev_cur += 1;
        res
    };

    for _ in 0..6 {
        let _ = complete_fast_turn(ts, &mut rev, &mut id);
        ts += 15_000;
    }

    let d_check = open_dispatcher(&db_path, &bytes, ts);
    let resumed = rpc(
        &d_check,
        &auth,
        id,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    id += 1;
    assert_eq!(resumed["pacing"]["placement_offer"], true);

    let dis1 = rpc(
        &d_check,
        &auth,
        id,
        METHOD_PLACEMENT_DISMISS_OFFER,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    id += 1;
    rev += 1;
    assert_eq!(dis1["pacing"]["placement_offer"], false);
    assert_eq!(dis1["placement"]["dismiss_count"], 1);
    drop(d_check);

    for _ in 0..6 {
        ts += 20_000;
        let _ = complete_fast_turn(ts, &mut rev, &mut id);
    }
    let d_early = open_dispatcher(&db_path, &bytes, ts + DAY_MS);
    let early_res = rpc(
        &d_early,
        &auth,
        id,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    id += 1;
    assert_eq!(early_res["pacing"]["placement_offer"], false);

    let dis2 = rpc(
        &d_early,
        &auth,
        id,
        METHOD_PLACEMENT_DISMISS_OFFER,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(dis2["placement"]["dismiss_count"], 2);
}

#[test]
fn placement_replay_parity_reset_abstain_exit_apply_and_neighbor_recheck() {
    let (bytes, _) = build_multi_band_curriculum_pack(60, 20, false);
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("edge.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("edge-user");
    let d = open_dispatcher(&db_path, &bytes, t0);

    let mut rev = 0u64;
    let start = rpc(
        &d,
        &auth,
        1,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev += 1;
    let turn1_id = start["prompt"]["turn_id"].as_str().unwrap().to_owned();

    // Abstain via UnseenAltChallenge -> zero turn-budget consumption!
    let abst = rpc(
        &d,
        &auth,
        2,
        METHOD_FEEDBACK_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "turn_id": turn1_id,
            "kind": FeedbackKind::UnseenAltChallenge,
        }),
    )
    .result
    .unwrap();
    rev += 1;
    assert_eq!(abst["abstained"], true);
    assert_eq!(abst["placement"]["turns_spent"], 0);

    // Next deals another prompt; test attempt.apply error + attempt.submit miss, then pass, then exit.
    let next1 = rpc(
        &d,
        &auth,
        3,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev += 1;
    let p2 = prompt_key_from_view(&next1);
    let ans2 = format!(
        "あ_{}",
        p2.strip_prefix("PROMPT_G_")
            .unwrap()
            .parse::<usize>()
            .unwrap()
    );
    let app_bad = rpc(
        &d,
        &auth,
        4,
        METHOD_ATTEMPT_APPLY,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "wrong_tok" }),
    )
    .result
    .unwrap();
    rev += 1;
    assert_eq!(app_bad["accepted"], false);
    assert_placement_pre_close_clean(&app_bad, &["CANARY_HINT_"], "placement_attempt_apply");

    let sub_after_err = rpc(
        &d,
        &auth,
        5,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": ans2 }),
    )
    .result
    .unwrap();
    rev += 1;
    // Prior attempt.apply error marks turn as not one-shot clean (PlacementDirectMiss)!
    assert_eq!(sub_after_err["one_shot_complete"], false);
    drop(d);

    // Crash/resume mid-placement: fresh engine resumes identical placement state!
    let fresh_d = open_dispatcher(&db_path, &bytes, t0 + 10_000);
    let resumed_mid = rpc(
        &fresh_d,
        &auth,
        6,
        METHOD_SESSION_RESUME,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(resumed_mid["deal_mode"], "placement");
    assert_eq!(resumed_mid["placement"]["active"], true);
    assert_eq!(resumed_mid["placement"]["turns_spent"], 1);

    // Next turn pass, then exit early.
    let next2 = rpc(
        &fresh_d,
        &auth,
        7,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev += 1;
    let p3 = prompt_key_from_view(&next2);
    let ans3 = format!(
        "あ_{}",
        p3.strip_prefix("PROMPT_G_")
            .unwrap()
            .parse::<usize>()
            .unwrap()
    );
    let sub_ok = rpc(
        &fresh_d,
        &auth,
        8,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": ans3 }),
    )
    .result
    .unwrap();
    rev += 1;
    assert_eq!(sub_ok["one_shot_complete"], true);

    let exited = rpc(
        &fresh_d,
        &auth,
        9,
        METHOD_PLACEMENT_EXIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev += 1;
    assert_eq!(exited["status"], "placement_exited");
    assert_eq!(exited["placement"]["completed"], true);
    assert!(exited["placement"]["placed_count"].as_u64().unwrap() >= 1);

    // ProfileReset wipes all placement state cleanly!
    fresh_d
        .store()
        .commit_command(CommitInput {
            profile_id: auth.profile_id.clone(),
            session_id: "s1".to_owned(),
            request_id: Uuid::new_v4(),
            method: "profile.reset".to_owned(),
            request_hash: "test_reset".to_owned(),
            expected_session_rev: rev,
            server_timestamp_ms: t0 + 20_000,
            content_edition: "unratified".to_owned(),
            events: vec![LearnerEventPayload::ProfileReset {
                reason: "test_reset".to_owned(),
            }],
            response_json: json!({ "reset": true }),
        })
        .unwrap();
    let after_reset_insp = rpc(
        &fresh_d,
        &auth,
        10,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(after_reset_insp["placement"]["completed"], false);
    assert_eq!(after_reset_insp["placement"]["placed_count"], 0);
    assert_eq!(after_reset_insp["counts"]["tracked_production"], 0);
}

#[test]
fn incidental_verification_and_bounded_neighbor_recheck_work_end_to_end_via_rpc() {
    let (bytes, prompt_to_answer) = build_multi_band_curriculum_pack(60, 0, false);
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("recheck.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("recheck-user");

    let (mut rev, views) = run_placement_session(&db_path, &bytes, &auth, "s1", t0, |pk| {
        pk.strip_prefix("PROMPT_G_")
            .is_some_and(|n| n.parse::<usize>().unwrap() < 45)
    });
    assert!(
        views.last().unwrap()["placement"]["placed_count"]
            .as_u64()
            .unwrap()
            >= 10
    );

    // Advance 3 days so incidental support verification (>= 2d) is eligible on organic play.
    let d3 = open_dispatcher(&db_path, &bytes, t0 + 3 * DAY_MS);
    let insp_pre = rpc(
        &d3,
        &auth,
        10,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert!(
        insp_pre["placement"]["stratum_credit_count"]
            .as_u64()
            .unwrap()
            >= 1
    );
    let verified_pre = insp_pre["placement"]["verified_count"].as_u64().unwrap();

    // Complete an organic turn cleanly at +3d (if Teach, begin practice first, then submit answer).
    let next_org = rpc(
        &d3,
        &auth,
        11,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev += 1;
    let p_org = next_org["prompt"]["prompt"].as_str().unwrap().to_owned();
    let ans_org = prompt_to_answer[&p_org].clone();
    if next_org["deal_mode"] == "teach" {
        let _ = rpc(
            &d3,
            &auth,
            12,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev += 1;
    }
    let _ = rpc(
        &d3,
        &auth,
        13,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": ans_org }),
    )
    .result
    .unwrap();
    rev += 1;

    let insp_post_clean = rpc(
        &d3,
        &auth,
        14,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert!(
        insp_post_clean["placement"]["verified_count"]
            .as_u64()
            .unwrap()
            >= verified_pre
    );

    // Advance to +16d when placed StratumCredit items are due, then give up on one DueReview
    // to verify single-LP demotion (`demoted_count == 1`) and bounded neighbor recheck (`<= 3`).
    drop(d3);
    let d16 = open_dispatcher(&db_path, &bytes, t0 + 16 * DAY_MS);
    let insp_d16 = rpc(
        &d16,
        &auth,
        19,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    let mut id = 20u64;
    let mut saw_demotion = false;
    let mut trace = Vec::new();
    for _ in 0..10 {
        let next_due = rpc(
            &d16,
            &auth,
            id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        trace.push(next_due["deal_mode"].clone());
        if next_due["deal_mode"] == "review" {
            let p_k = next_due["prompt"]["prompt"].as_str().unwrap().to_owned();
            let nm_input = format!(
                "え_{}",
                p_k.strip_prefix("PROMPT_G_")
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
            );
            let _ = rpc(
                &d16,
                &auth,
                id,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": nm_input }),
            )
            .result
            .unwrap();
            id += 1;
            rev += 1;
            let _ = rpc(
                &d16,
                &auth,
                id,
                METHOD_SESSION_GIVE_UP,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
            )
            .result
            .unwrap();
            id += 1;
            rev += 1;
            let insp_dem = rpc(
                &d16,
                &auth,
                id,
                METHOD_ADMIN_SRS_INSPECTOR,
                json!({ "session_id": "s1" }),
            )
            .result
            .unwrap();
            id += 1;
            trace.push(insp_dem["recent_deals"][0].clone());
            if insp_dem["placement"]["demoted_count"].as_u64().unwrap() >= 1 {
                let pulled = insp_dem["placement"]["rechecked_neighbors_count"]
                    .as_u64()
                    .unwrap();
                assert!(
                    (1..=3).contains(&pulled),
                    "expected 1..=3 neighbor pulls, got {pulled}"
                );
                saw_demotion = true;
                break;
            }
        } else {
            let p_k = next_due["prompt"]["prompt"].as_str().unwrap().to_owned();
            let ans_k = prompt_to_answer[&p_k].clone();
            if next_due["deal_mode"] == "teach" {
                let _ = rpc(
                    &d16,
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
            let _ = rpc(
                &d16,
                &auth,
                id,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": ans_k }),
            )
            .result
            .unwrap();
            id += 1;
            rev += 1;
        }
    }
    assert!(
        saw_demotion,
        "expected DueReview lapse on placed item by Day 16; insp_d16={insp_d16} trace={trace:?}"
    );
}

#[test]
fn placement_rpc_methods_enforce_zero_client_trust_deny_unknown_fields_and_idempotency() {
    assert!(
        PLACEMENT_METHODS
            .iter()
            .all(|m| SUPPORTED_METHODS.contains(m)),
        "placement methods are part of the learner RPC surface"
    );

    let (bytes, _) = build_multi_band_curriculum_pack(16, 4, false);
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("hardening.redb");
    let d = open_dispatcher(&db_path, &bytes, 1_700_000_000_000);
    let auth = AuthContext::new("hardening-user");

    for method in PLACEMENT_METHODS {
        let req_id = Uuid::new_v4();
        let bad_trust = rpc(
            &d,
            &auth,
            1,
            method,
            json!({
                "request_id": req_id,
                "session_rev": 0,
                "session_id": "s1",
                "grade": "pass",
            }),
        )
        .error
        .unwrap();
        assert_eq!(bad_trust.code, ERR_INVALID_PARAMS);

        let bad_unknown = rpc(
            &d,
            &auth,
            2,
            method,
            json!({
                "request_id": req_id,
                "session_rev": 0,
                "session_id": "s1",
                "unexpected_extra": 123,
            }),
        )
        .error
        .unwrap();
        assert_eq!(bad_unknown.code, ERR_INVALID_PARAMS);
    }

    let start_id = Uuid::new_v4();
    let r1 = rpc(
        &d,
        &auth,
        10,
        METHOD_PLACEMENT_START,
        json!({ "request_id": start_id, "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(r1["idempotent_replay"], false);

    let r1_replay = rpc(
        &d,
        &auth,
        11,
        METHOD_PLACEMENT_START,
        json!({ "request_id": start_id, "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(r1_replay["idempotent_replay"], true);
    assert_eq!(r1_replay["prompt"], r1["prompt"]);

    let conflict = rpc(
        &d,
        &auth,
        12,
        METHOD_PLACEMENT_EXIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .error
    .unwrap();
    assert_eq!(conflict.code, ERR_SESSION_REV_CONFLICT);
}

#[test]
fn n3_advanced_placement_and_rerun_guard_preserve_day1_budget_and_organic_records() {
    let (bytes, _) = build_multi_band_curriculum_pack(140, 70, true);
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("n3.redb");
    let t0 = 1_700_000_000_000i64;
    let auth = AuthContext::new("n3-user");

    let (rev, views) = run_placement_session(&db_path, &bytes, &auth, "s1", t0, |pk| {
        if let Some(num) = pk.strip_prefix("PROMPT_G_") {
            num.parse::<usize>().unwrap() < 115
        } else if let Some(num) = pk.strip_prefix("PROMPT_V_") {
            num.parse::<usize>().unwrap() < 55
        } else {
            false
        }
    });
    let last = views.last().unwrap();
    assert_eq!(last["placement"]["completed"], true);
    assert!(last["placement"]["turns_spent"].as_u64().unwrap() <= 20);
    assert!(last["placement"]["placed_count"].as_u64().unwrap() >= 80);

    let d = open_dispatcher(&db_path, &bytes, t0 + 60_000);
    let insp = rpc(
        &d,
        &auth,
        50,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp["daily_budget"]["new_introduced_today"], 0);
    assert!((insp["daily_budget"]["recent_lapse_rate"].as_f64().unwrap() - 0.10).abs() < 1e-9);
    assert_eq!(insp["daily_budget"]["projected_7d_debt_min"], 0.0);

    // Seed 55 organic AttemptSubmitted events on unplaced LPs to exceed >50 organic active LPs.
    for idx in 115..140 {
        let _ = idx;
    }
    let mut cur_rev = rev;
    for idx in 0..55 {
        let lp_id = format!("lp:gram.org_{idx:03}");
        d.store()
            .commit_command(CommitInput {
                profile_id: auth.profile_id.clone(),
                session_id: "s_org".to_owned(),
                request_id: Uuid::new_v4(),
                method: "attempt.submit".to_owned(),
                request_hash: format!("org_{idx}"),
                expected_session_rev: if idx == 0 { 0 } else { idx as u64 },
                server_timestamp_ms: t0 + 120_000 + (idx as i64) * 1_000,
                content_edition: "unratified".to_owned(),
                events: vec![LearnerEventPayload::AttemptSubmitted {
                    session_id: "s_org".to_owned(),
                    prompt_id: format!("st:org_{idx:03}/probe"),
                    completed: true,
                    display_mask: String::new(),
                    evidence: vec![kg_store::LpEvidenceRecord {
                        lp_id,
                        kind: kg_store::EvidenceKind::UnaidedCorrect,
                    }],
                }],
                response_json: json!({ "ok": true }),
            })
            .unwrap();
    }

    // Without confirm_rerun=true, placement.start must reject when organic_active > 50!
    let rerun_err = rpc(
        &d,
        &auth,
        60,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": cur_rev, "session_id": "s1" }),
    )
    .error
    .expect("rerun > 50 organic active LPs requires confirm_rerun");
    assert_eq!(rerun_err.code, ERR_INVALID_PARAMS);

    // With confirm_rerun=true, placement.start succeeds!
    let rerun_ok = rpc(
        &d,
        &auth,
        61,
        METHOD_PLACEMENT_START,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": cur_rev,
            "session_id": "s1",
            "confirm_rerun": true,
        }),
    )
    .result
    .unwrap();
    cur_rev += 1;
    assert_eq!(rerun_ok["placement"]["active"], true);
    let _ = cur_rev;
}

fn assert_no_active_prompt_after_placement(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock>,
    auth: &AuthContext,
    session_id: &str,
    rev: u64,
    ctx: &str,
) {
    let resume = rpc(
        d,
        auth,
        900,
        METHOD_SESSION_RESUME,
        json!({ "session_id": session_id }),
    )
    .result
    .unwrap();
    assert!(
        resume["active_prompt"].is_null(),
        "{ctx}: expected active_prompt=null on session.resume, got {resume}"
    );

    let sub_err = rpc(
        d,
        auth,
        901,
        METHOD_ATTEMPT_SUBMIT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": session_id,
            "input": "anything",
        }),
    )
    .error
    .expect("attempt.submit must fail with ERR_NO_ACTIVE_PROMPT");
    assert_eq!(sub_err.code, ERR_NO_ACTIVE_PROMPT, "{ctx}: attempt.submit");

    let app_err = rpc(
        d,
        auth,
        902,
        METHOD_ATTEMPT_APPLY,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": session_id,
            "input": "anything",
        }),
    )
    .error
    .expect("attempt.apply must fail with ERR_NO_ACTIVE_PROMPT");
    assert_eq!(app_err.code, ERR_NO_ACTIVE_PROMPT, "{ctx}: attempt.apply");

    let hint_err = rpc(
        d,
        auth,
        903,
        METHOD_SESSION_HINT,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": session_id,
        }),
    )
    .error
    .expect("session.hint must fail with ERR_NO_ACTIVE_PROMPT");
    assert_eq!(hint_err.code, ERR_NO_ACTIVE_PROMPT, "{ctx}: session.hint");

    let give_up_err = rpc(
        d,
        auth,
        904,
        METHOD_SESSION_GIVE_UP,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": session_id,
        }),
    )
    .error
    .expect("session.give_up must fail with ERR_NO_ACTIVE_PROMPT");
    assert_eq!(
        give_up_err.code, ERR_NO_ACTIVE_PROMPT,
        "{ctx}: session.give_up"
    );
}

fn drive_placement_to_completion_on_open_dispatcher(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, FixedClock>,
    auth: &AuthContext,
    session_id: &str,
    mut rev: u64,
    mut id: u64,
) -> u64 {
    let mut cur = rpc(
        d,
        auth,
        id,
        METHOD_PLACEMENT_START,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": session_id,
        }),
    )
    .result
    .unwrap();
    id += 1;
    rev += 1;
    while cur["placement"]["active"] == true {
        let res = rpc(
            d,
            auth,
            id,
            METHOD_SESSION_GIVE_UP,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": session_id,
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        if res["placement"]["completed"] == true {
            break;
        }
        cur = rpc(
            d,
            auth,
            id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": session_id,
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
    }
    rev
}

#[test]
fn placement_clears_pre_placement_sentence_prompt_on_exit_and_completion() {
    let (bytes, _) = build_multi_band_curriculum_pack(30, 10, false);
    let tmp = TempDir::new().unwrap();
    let t0 = 1_700_000_000_000i64;

    // 1. Active sentence prompt -> placement.start -> placement.exit
    let db_exit = tmp.path().join("sentence_exit.redb");
    let auth_exit = AuthContext::new("sentence-exit-user");
    let d_exit = open_dispatcher(&db_exit, &bytes, t0);
    let next_org = rpc(
        &d_exit,
        &auth_exit,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert!(!next_org["prompt"].is_null());
    assert_ne!(next_org["deal_mode"], "placement");

    let _started = rpc(
        &d_exit,
        &auth_exit,
        2,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let exited = rpc(
        &d_exit,
        &auth_exit,
        3,
        METHOD_PLACEMENT_EXIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(exited["status"], "placement_exited");
    assert!(exited["prompt"].is_null());

    assert_no_active_prompt_after_placement(
        &d_exit,
        &auth_exit,
        "s1",
        3,
        "sentence_exit_incremental",
    );
    drop(d_exit);
    let d_exit_fresh = open_dispatcher(&db_exit, &bytes, t0 + 1_000);
    assert_no_active_prompt_after_placement(
        &d_exit_fresh,
        &auth_exit,
        "s1",
        3,
        "sentence_exit_fresh",
    );

    // 2. Active sentence prompt -> placement.start -> placement completion
    let db_comp = tmp.path().join("sentence_comp.redb");
    let auth_comp = AuthContext::new("sentence-comp-user");
    let d_comp = open_dispatcher(&db_comp, &bytes, t0);
    let next_comp = rpc(
        &d_comp,
        &auth_comp,
        1,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert!(!next_comp["prompt"].is_null());

    let rev_comp =
        drive_placement_to_completion_on_open_dispatcher(&d_comp, &auth_comp, "s1", 1, 2);
    assert_no_active_prompt_after_placement(
        &d_comp,
        &auth_comp,
        "s1",
        rev_comp,
        "sentence_comp_incremental",
    );
    drop(d_comp);
    let d_comp_fresh = open_dispatcher(&db_comp, &bytes, t0 + 1_000);
    assert_no_active_prompt_after_placement(
        &d_comp_fresh,
        &auth_comp,
        "s1",
        rev_comp,
        "sentence_comp_fresh",
    );
}

#[test]
fn placement_clears_pre_placement_standalone_vocab_prompt_on_exit_and_completion() {
    let (bytes, _) = build_multi_band_curriculum_pack(30, 10, false);
    let tmp = TempDir::new().unwrap();
    let t0 = 1_700_000_000_000i64;

    // 1. Active standalone vocab prompt -> placement.start -> placement.exit
    let db_exit = tmp.path().join("vocab_exit.redb");
    let auth_exit = AuthContext::new("vocab-exit-user");
    let d_exit = open_dispatcher(&db_exit, &bytes, t0);
    let mode_res = rpc(
        &d_exit,
        &auth_exit,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": "vocab_standalone",
        }),
    )
    .result
    .unwrap();
    assert_eq!(mode_res["activity_mode"], "vocab_standalone");

    let vocab_deal = rpc(
        &d_exit,
        &auth_exit,
        2,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(vocab_deal["activity_channel"], "vocab_standalone");
    assert!(!vocab_deal["prompt"].is_null());

    let _started = rpc(
        &d_exit,
        &auth_exit,
        3,
        METHOD_PLACEMENT_START,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 2, "session_id": "s1" }),
    )
    .result
    .unwrap();
    let exited = rpc(
        &d_exit,
        &auth_exit,
        4,
        METHOD_PLACEMENT_EXIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 3, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(exited["status"], "placement_exited");
    assert!(exited["prompt"].is_null());

    assert_no_active_prompt_after_placement(&d_exit, &auth_exit, "s1", 4, "vocab_exit_incremental");
    drop(d_exit);
    let d_exit_fresh = open_dispatcher(&db_exit, &bytes, t0 + 1_000);
    assert_no_active_prompt_after_placement(&d_exit_fresh, &auth_exit, "s1", 4, "vocab_exit_fresh");

    // 2. Active standalone vocab prompt -> placement.start -> placement completion
    let db_comp = tmp.path().join("vocab_comp.redb");
    let auth_comp = AuthContext::new("vocab-comp-user");
    let d_comp = open_dispatcher(&db_comp, &bytes, t0);
    let _mode_comp = rpc(
        &d_comp,
        &auth_comp,
        1,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": 0,
            "session_id": "s1",
            "activity_mode": "vocab_standalone",
        }),
    )
    .result
    .unwrap();
    let vocab_deal_comp = rpc(
        &d_comp,
        &auth_comp,
        2,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": 1, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(vocab_deal_comp["activity_channel"], "vocab_standalone");

    let rev_comp =
        drive_placement_to_completion_on_open_dispatcher(&d_comp, &auth_comp, "s1", 2, 3);
    assert_no_active_prompt_after_placement(
        &d_comp,
        &auth_comp,
        "s1",
        rev_comp,
        "vocab_comp_incremental",
    );
    drop(d_comp);
    let d_comp_fresh = open_dispatcher(&db_comp, &bytes, t0 + 1_000);
    assert_no_active_prompt_after_placement(
        &d_comp_fresh,
        &auth_comp,
        "s1",
        rev_comp,
        "vocab_comp_fresh",
    );
}

#[test]
fn post_placement_skips_placed_vocab_introduce_new_and_handles_all_placed_vocab_standalone() {
    // All vocab items sit in the early bands so perfect placement places all of them on Track P.
    let (full_bytes, _) = build_multi_band_curriculum_pack(40, 12, false);
    let mut pack_val: Value = serde_json::from_slice(&full_bytes).unwrap();
    pack_val["vocab_items"]
        .as_array_mut()
        .unwrap()
        .retain(|v| v["vocab_item_id"].as_str().unwrap() < "vocab:v_004");
    let bytes = serde_json::to_vec(&pack_val).unwrap();

    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("placed_vocab.redb");
    let auth = AuthContext::new("placed-vocab-user");
    let t0 = 1_700_000_000_000i64;

    let (mut rev, views) = run_placement_session(&db_path, &bytes, &auth, "s1", t0, |_| true);
    let last = views.last().unwrap();
    assert_eq!(last["placement"]["completed"], true);
    assert!(last["placement"]["placed_count"].as_u64().unwrap() >= 20);

    let d = open_dispatcher(&db_path, &bytes, t0 + 60_000);
    let insp0 = rpc(
        &d,
        &auth,
        100,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp0["counts"]["tracked_vocab"], 0);

    // 1. Default MixedInterleaved mode must never deal placed Track-P vocab as IntroduceNew.
    let mut id = 101u64;
    for _ in 0..8 {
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
        assert_ne!(
            next["activity_channel"], "vocab_standalone",
            "placed Track-P vocab must not be dealt as standalone IntroduceNew in MixedInterleaved: {next}"
        );
        let prompt_key = prompt_key_from_view(&next);
        let ans = if let Some(num) = prompt_key.strip_prefix("PROMPT_G_") {
            format!("あ_{}", num.parse::<usize>().unwrap())
        } else {
            let num = prompt_key.strip_prefix("PROMPT_V_").unwrap();
            format!("か_{}", num.parse::<usize>().unwrap())
        };
        let _sub = rpc(
            &d,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": ans,
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
    }

    // 2. Explicit vocab_standalone when all vocab items are placed on Track P:
    //    must handle cleanly without panicking, erroring, dealing IntroduceNew, or double-counting.
    let _mode = rpc(
        &d,
        &auth,
        id,
        METHOD_SESSION_SET_MODE,
        json!({
            "request_id": Uuid::new_v4(),
            "session_rev": rev,
            "session_id": "s1",
            "activity_mode": "vocab_standalone",
        }),
    )
    .result
    .unwrap();
    id += 1;
    rev += 1;

    let mut seen_vocab_lps = Vec::new();
    for _ in 0..3 {
        let vnext = rpc(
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
        assert_eq!(vnext["activity_channel"], "vocab_standalone");
        assert_eq!(vnext["optional_practice"], true);
        assert_eq!(vnext["srs_update_eligible"], false);

        let insp = rpc(
            &d,
            &auth,
            id,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        id += 1;
        assert_eq!(insp["selection"]["reason"], "EarlyConsolidation");
        assert_eq!(insp["counts"]["tracked_vocab"], 0);
        seen_vocab_lps.push(
            insp["selection"]["active_lp_id"]
                .as_str()
                .unwrap()
                .to_owned(),
        );

        let cue = vnext["prompt"]["cue_code"].as_str().unwrap();
        let num = cue
            .strip_prefix("PROMPT_V_")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let _vsub = rpc(
            &d,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": format!("か_{num}"),
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
    }
    let unique_vocab: std::collections::BTreeSet<&str> =
        seen_vocab_lps.iter().map(String::as_str).collect();
    assert_eq!(
        unique_vocab.len(),
        3,
        "expected rotation across placed vocab LPs: {seen_vocab_lps:?}"
    );
}

#[test]
fn post_placement_cooldown_refresh_rotates_across_distinct_placed_lps() {
    let (bytes, _) = build_multi_band_curriculum_pack(16, 0, false);
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("cooldown_rotate.redb");
    let auth = AuthContext::new("cooldown-rotate-user");
    let t0 = 1_700_000_000_000i64;

    let (mut rev, views) = run_placement_session(&db_path, &bytes, &auth, "s1", t0, |_| true);
    assert_eq!(views.last().unwrap()["placement"]["completed"], true);

    let d = open_dispatcher(&db_path, &bytes, t0 + 60_000);
    let mut id = 100u64;
    // Drain any top-stratum unplaced LPs left above PLACEMENT_STRATUM_SAFETY_FACTOR first.
    let mut next = loop {
        let cand = rpc(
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
        if cand["pacing"]["early_consolidation"] == true {
            break cand;
        }
        if cand["deal_mode"] == "teach" {
            let _ = rpc(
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
        let prompt_key = prompt_key_from_view(&cand);
        let num = prompt_key
            .strip_prefix("PROMPT_G_")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let _sub = rpc(
            &d,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": format!("あ_{num}"),
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
    };

    let mut dealt_lps = Vec::new();
    for step in 0..6 {
        if step > 0 {
            next = rpc(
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
        }
        assert_eq!(next["pacing"]["early_consolidation"], true);

        let insp = rpc(
            &d,
            &auth,
            id,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        id += 1;
        assert_eq!(insp["selection"]["reason"], "EarlyConsolidation");
        assert_eq!(
            insp["selection"]["early_consolidation_reason"],
            "cooldown_refresh"
        );
        assert_eq!(insp["selection"]["srs_update_eligible"], false);
        dealt_lps.push(
            insp["selection"]["active_lp_id"]
                .as_str()
                .unwrap()
                .to_owned(),
        );

        let prompt_key = prompt_key_from_view(&next);
        let ans = if let Some(num) = prompt_key.strip_prefix("PROMPT_G_") {
            format!("あ_{}", num.parse::<usize>().unwrap())
        } else {
            let num = prompt_key.strip_prefix("PROMPT_V_").unwrap();
            format!("か_{}", num.parse::<usize>().unwrap())
        };
        let _sub = rpc(
            &d,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "input": ans,
            }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
    }

    let unique: std::collections::BTreeSet<&str> = dealt_lps.iter().map(String::as_str).collect();
    assert_eq!(
        unique.len(),
        dealt_lps.len(),
        "CooldownRefresh must rotate across distinct LPs without repeating: {dealt_lps:?}"
    );
}

#[test]
fn placement_dismiss_offer_preserves_early_consolidation_pacing() {
    let mut items = Vec::new();
    let mut prompt_to_answer = BTreeMap::new();
    for i in 0..15 {
        let lp_id = format!("lp:gram.ec_{i:02}");
        let ans = format!("た_{i}");
        let prompt_en = format!("EC_PROMPT_{i:02}");
        prompt_to_answer.insert(prompt_en.clone(), ans.clone());
        items.push(json!({
            "id": format!("st:ec_{i:02}/probe"),
            "target_lp": lp_id,
            "explanation": "EXP",
            "example": "EX",
            "prompt": prompt_en,
            "support": [],
            "hint": "HINT",
            "answer": ans,
            "lattice": {
                "lattice_id": format!("lat:ec_{i:02}"),
                "is_symbolic_fixture": true,
                "register_policy": { "kind": "any" },
                "terminal_punctuation": "",
                "slots": [{
                    "id": format!("SLOT_EC_{i:02}"),
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": format!("REAL_EC_{i:02}"),
                        "accepted_surfaces": [ans],
                        "canonical_display": ans,
                        "probed_lps": [lp_id]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        }));
    }
    let bytes = serde_json::to_vec(&json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
            "preview": "p", "teach": "t", "example": "e", "practice": "pr",
            "so_far": "s", "more_needed": "m", "placed": "pl", "not_placed": "np",
            "duplicate": "d", "bind": "b", "register_mismatch": "rm", "order": "o",
            "complete": "c", "hint": "h", "answer": "a", "challenge": "ch",
            "actions": "ac", "continue": "co", "stop": "st", "again": "ag",
            "saved": "sv", "review": "rv"
        },
        "items": items,
    }))
    .unwrap();

    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("dismiss_ec.redb");
    let auth = AuthContext::new("dismiss-ec-user");
    let t0 = 1_700_000_000_000i64;
    let mut rev = 0u64;
    let mut id = 1u64;
    let mut ts = t0;

    for _ in 0..15 {
        let d = open_dispatcher(&db_path, &bytes, ts);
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
        let p_en = next["prompt"]["prompt"].as_str().unwrap().to_owned();
        let ans = prompt_to_answer[&p_en].clone();
        if next["deal_mode"] == "teach" {
            let _ = rpc(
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
        drop(d);
        let d_done = open_dispatcher(&db_path, &bytes, ts + 2_000);
        let _ = rpc(
            &d_done,
            &auth,
            id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": ans }),
        )
        .result
        .unwrap();
        id += 1;
        rev += 1;
        ts += 5_000;
    }

    // Daily new cap (15/15) reached -> EarlyConsolidation with placement_offer=true.
    let d_ec = open_dispatcher(&db_path, &bytes, ts);
    let ec_next = rpc(
        &d_ec,
        &auth,
        id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    id += 1;
    rev += 1;
    assert_eq!(
        ec_next["pacing"]["early_consolidation"], true,
        "expected early_consolidation after reaching daily cap: {ec_next}"
    );
    assert_eq!(ec_next["pacing"]["placement_offer"], true, "{ec_next}");

    let dis = rpc(
        &d_ec,
        &auth,
        id,
        METHOD_PLACEMENT_DISMISS_OFFER,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(dis["pacing"]["placement_offer"], false);
    assert_eq!(
        dis["pacing"]["early_consolidation"], true,
        "placement.dismiss_offer must preserve early_consolidation=true: {dis}"
    );
}
