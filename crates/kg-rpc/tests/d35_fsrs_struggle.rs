#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use kg_contracts::JlptBand;
use kg_rpc::{
    AuthContext, Clock, CoreSessionEngine, JSONRPC_VERSION, JsonRpcRequest, JsonRpcResponse,
    METHOD_ADMIN_SRS_INSPECTOR, METHOD_ATTEMPT_APPLY, METHOD_ATTEMPT_SUBMIT,
    METHOD_FEEDBACK_SUBMIT, METHOD_PROFILE_SUMMARY, METHOD_SESSION_GIVE_UP, METHOD_SESSION_HINT,
    METHOD_SESSION_NEXT, PREVIEW_PACK_SCHEMA, RpcDispatcher,
};
use kg_schedule::{
    ClockTick, DEFAULT_DESIRED_RETENTION, EvidenceEvent, EvidenceIngestor, EvidenceKind, Fsrs7,
    IngestionOutcome, Rating,
};
use kg_store::RedbEventStore;
use serde_json::{Value, json};
use tempfile::TempDir;
use uuid::Uuid;

const DAY_MS: i64 = 86_400_000;

#[derive(Clone)]
struct SharedClock(Arc<AtomicI64>);

impl SharedClock {
    fn new(ms: i64) -> Self {
        Self(Arc::new(AtomicI64::new(ms)))
    }

    fn advance_ms(&self, delta_ms: i64) {
        self.0.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl Clock for SharedClock {
    fn now_ms(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
}

fn rpc(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, SharedClock>,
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

fn evidence_kind<'a>(res: &'a Value, lp_id: &str) -> &'a str {
    res["recorded_evidence"]
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .find(|r| r["lp_id"] == lp_id)
                .and_then(|r| r["kind"].as_str())
        })
        .unwrap_or("<missing>")
}

fn closure_kind<'a>(res: &'a Value, lp_id: &str) -> &'a str {
    res["closure_evidence"]
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .find(|r| r["lp_id"] == lp_id)
                .and_then(|r| r["kind"].as_str())
        })
        .unwrap_or("<missing>")
}

fn build_d35_pack(include_support_and_target: bool) -> Vec<u8> {
    let sup_item = json!({
        "id": "st:d35.sup/intro",
        "target_lp": "lp:d35.sup",
        "role": "intro",
        "band": "N5",
        "explanation": "Sup explanation",
        "example": "ともだち。",
        "prompt": "Friend",
        "support": [],
        "hint": "ともだち",
        "answer": "ともだち。",
        "lattice": {
            "lattice_id": "preview:st:d35.sup/intro",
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
                    "id": "r_sup",
                    "accepted_surfaces": ["ともだち"],
                    "canonical_display": "ともだち",
                    "probed_lps": ["lp:d35.sup"]
                }]
            }],
            "ordering": [],
            "lp_bindings": []
        }
    });

    let target_item = json!({
        "id": "st:d35.target/intro",
        "target_lp": "lp:d35.target",
        "role": "intro",
        "band": "N5",
        "explanation": "Target explanation",
        "example": "がっこうで ともだち。",
        "prompt": "Friend (subject)",
        "support": ["ともだち"],
        "support_lps": ["lp:d35.sup"],
        "prereq_lps": ["lp:d35.sup"],
        "hint": "がっこうで ともだち",
        "answer": "がっこうで ともだち。",
        "slot_host_partials": [
            {
                "slot_id": "s0",
                "host_surfaces": ["がっこう"],
                "host_display": "がっこう"
            }
        ],
        "near_miss_hints": {
            "s0": {
                "がっこうは": "Try で instead of は"
            }
        },
        "lattice": {
            "lattice_id": "preview:st:d35.target/intro",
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
                            "id": "r_target",
                            "accepted_surfaces": ["がっこうで"],
                            "canonical_display": "がっこうで",
                            "probed_lps": ["lp:d35.target"]
                        },
                        {
                            "id": "r_off",
                            "accepted_surfaces": ["がっこうなら"],
                            "canonical_display": "がっこうなら",
                            "is_alternate_only": true,
                            "probed_lps": []
                        },
                        {
                            "id": "r_nm",
                            "accepted_surfaces": ["がっこうは"],
                            "canonical_display": "がっこうは",
                            "is_contrast_near_miss": true,
                            "contrast_failed_lps": ["lp:d35.target"],
                            "contrast_code": "contrast_near_miss"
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
                        "id": "r_s1",
                        "accepted_surfaces": ["ともだち"],
                        "canonical_display": "ともだち",
                        "probed_lps": ["lp:d35.sup"]
                    }]
                }
            ],
            "ordering": [{ "before": "s0", "after": "s1" }],
            "lp_bindings": []
        }
    });

    let mut items = vec![sup_item];
    if include_support_and_target {
        items.push(target_item);
    }
    for idx in 1..=3 {
        let lp = format!("lp:d35.extra{idx}");
        let tok = format!(" extra{idx}");
        let surf = format!("あ{idx}");
        items.push(json!({
            "id": format!("st:d35.extra{idx}/intro"),
            "target_lp": lp,
            "role": "intro",
            "band": JlptBand::N5,
            "explanation": format!("Extra {idx}"),
            "example": format!("{surf}。"),
            "prompt": format!("Extra{tok}"),
            "support": [],
            "hint": surf,
            "answer": format!("{surf}。"),
            "lattice": {
                "lattice_id": format!("preview:st:d35.extra{idx}/intro"),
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
                        "id": format!("r_ex_{idx}"),
                        "accepted_surfaces": [surf],
                        "canonical_display": format!("あ{idx}"),
                        "probed_lps": [lp]
                    }]
                }],
                "ordering": [],
                "lp_bindings": []
            }
        }));
    }

    serde_json::to_vec(&json!({
        "schema": PREVIEW_PACK_SCHEMA,
        "author": "d35-test",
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
        "vocab_items": []
    }))
    .unwrap()
}

fn introduce_sup_and_target(
    d: &RpcDispatcher<RedbEventStore, CoreSessionEngine, SharedClock>,
    auth: &AuthContext,
    clock: &SharedClock,
    rpc_id: &mut u64,
    sid: &str,
) -> u64 {
    let mut rev = 0u64;
    // 1. Teach sup -> Practice -> Pass
    *rpc_id += 1;
    let n1 = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    assert_eq!(n1["deal_mode"], "teach");
    assert_eq!(n1["prompt"]["prompt"], "Friend");
    rev = n1["session_rev"].as_u64().unwrap();

    *rpc_id += 1;
    let sub1 = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ともだち" }),
    )
    .result
    .unwrap();
    assert_eq!(sub1["completed"], true);
    rev = sub1["session_rev"].as_u64().unwrap();

    // 2. Clean Practice pass on sup so its FSRS record exists and won't contend with target.
    clock.advance_ms(120_000);
    *rpc_id += 1;
    let n2 = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    rev = n2["session_rev"].as_u64().unwrap();
    if n2["prompt"]["prompt"] == "Friend" {
        *rpc_id += 1;
        let sub2 = rpc(
            d,
            auth,
            *rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "ともだち" }),
        )
        .result
        .unwrap();
        assert_eq!(sub2["completed"], true);
        rev = sub2["session_rev"].as_u64().unwrap();
    }

    // 3. Teach target ("Friend (subject)") -> complete Teach card cleanly.
    clock.advance_ms(120_000);
    *rpc_id += 1;
    let n3 = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid }),
    )
    .result
    .unwrap();
    assert_eq!(n3["deal_mode"], "teach");
    assert_eq!(n3["prompt"]["prompt"], "Friend (subject)");
    rev = n3["session_rev"].as_u64().unwrap();

    *rpc_id += 1;
    let sub3 = rpc(
        d,
        auth,
        *rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": sid, "input": "がっこうで ともだち" }),
    )
    .result
    .unwrap();
    assert_eq!(sub3["completed"], true);
    rev = sub3["session_rev"].as_u64().unwrap();
    rev
}

#[test]
fn lever1_review_give_up_emits_unaided_error_on_target_and_keeps_support_unobserved() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("l1.redb");
    let clock = SharedClock::new(1_700_000_000_000);
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&build_d35_pack(true)).unwrap(),
        clock.clone(),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("l1-user");
    let mut rpc_id = 0u64;
    let mut rev = introduce_sup_and_target(&d, &auth, &clock, &mut rpc_id, "s1");

    // Cooldown elapsed -> target dealt in Review; immediate give_up untouched.
    clock.advance_ms(120_000);
    rpc_id += 1;
    let nx = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(nx["deal_mode"], "review");
    assert_eq!(nx["prompt"]["prompt"], "Friend (subject)");
    rev = nx["session_rev"].as_u64().unwrap();

    rpc_id += 1;
    let gu = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(gu["given_up"], true);
    assert_eq!(evidence_kind(&gu, "lp:d35.target"), "unaided_error");
    assert_eq!(evidence_kind(&gu, "lp:d35.sup"), "unobserved");
    assert_eq!(closure_kind(&gu, "lp:d35.target"), "unaided_error");
    assert_eq!(closure_kind(&gu, "lp:d35.sup"), "unobserved");

    rpc_id += 1;
    let summary = rpc(&d, &auth, rpc_id, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(summary["lp_evidence"]["lp:d35.target"]["unaided_error"], 1);
    assert_eq!(summary["lp_evidence"]["lp:d35.sup"]["unaided_error"], 0);
    assert!(
        summary["lp_evidence"]["lp:d35.sup"]["unobserved"]
            .as_u64()
            .unwrap()
            >= 1
    );
}

#[test]
fn lever1_exempts_fresh_teach_move_on_abstained_and_ineligible_turns() {
    let tmp = TempDir::new().unwrap();
    let clock = SharedClock::new(1_700_000_000_000);
    let pack = build_d35_pack(true);

    // 1. Fresh Teach intro: give_up on teach card AND after begin_practice stay unobserved.
    {
        let db = tmp.path().join("exempt_teach.redb");
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
            clock.clone(),
        );
        let auth = AuthContext::new("teach-exempt");
        let n1 = rpc(
            &d,
            &auth,
            1,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": 0, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n1["deal_mode"], "teach");
        let mut rev = n1["session_rev"].as_u64().unwrap();
        let gu_card = rpc(
            &d,
            &auth,
            2,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(evidence_kind(&gu_card, "lp:d35.sup"), "unobserved");
        rev = gu_card["session_rev"].as_u64().unwrap();

        let n2 = rpc(
            &d,
            &auth,
            3,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(n2["deal_mode"], "teach");
        rev = n2["session_rev"].as_u64().unwrap();
        let bp = rpc(
            &d,
            &auth,
            4,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = bp["session_rev"].as_u64().unwrap();
        let gu_prac = rpc(
            &d,
            &auth,
            5,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        // Since giving up on Teach card must not poison known_mask, st:d35.target/intro
        // remains locked and n2 deals the next fresh Teach card (lp:d35.extra1).
        assert_eq!(evidence_kind(&gu_prac, "lp:d35.extra1"), "unobserved");
        let sum = rpc(&d, &auth, 6, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(sum["lp_evidence"]["lp:d35.sup"]["unaided_error"], 0);
        assert_eq!(sum["lp_evidence"]["lp:d35.extra1"]["unaided_error"], 0);
    }

    // 2. D27 move_on & Abstained stay free of unaided_error.
    {
        let db = tmp.path().join("exempt_move_abstain.redb");
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(&pack).unwrap(),
            clock.clone(),
        );
        let auth = AuthContext::new("move-abstain");
        let mut rpc_id = 0u64;
        let mut rev = introduce_sup_and_target(&d, &auth, &clock, &mut rpc_id, "s1");

        // Review turn for target -> off-target -> move_on: true -> unobserved.
        clock.advance_ms(120_000);
        rpc_id += 1;
        let n_rev = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = n_rev["session_rev"].as_u64().unwrap();
        rpc_id += 1;
        let off = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "がっこうなら" }),
        )
        .result
        .unwrap();
        rev = off["session_rev"].as_u64().unwrap();
        rpc_id += 1;
        let moved = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "move_on": true }),
        )
        .result
        .unwrap();
        assert_eq!(moved["status"], "moved_on");
        assert_eq!(evidence_kind(&moved, "lp:d35.target"), "unobserved");
        rev = moved["session_rev"].as_u64().unwrap();

        // Next turn -> UnseenAltChallenge abstains without unaided_error.
        clock.advance_ms(120_000);
        rpc_id += 1;
        let n_abs = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        let tid = n_abs["prompt"]["turn_id"].as_str().unwrap().to_owned();
        rev = n_abs["session_rev"].as_u64().unwrap();
        rpc_id += 1;
        let fb = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_FEEDBACK_SUBMIT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "turn_id": tid,
                "kind": "unseen_alt_challenge"
            }),
        )
        .result
        .unwrap();
        assert_eq!(fb["abstained"], true);

        rpc_id += 1;
        let sum = rpc(&d, &auth, rpc_id, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(sum["lp_evidence"]["lp:d35.target"]["unaided_error"], 0);
    }

    // 3. srs_update_eligible == false (VoluntaryRefresh < 6h) stays unobserved.
    {
        let db = tmp.path().join("exempt_ineligible.redb");
        let single_pack = build_d35_pack(false);
        let single_item_pack: Value = {
            let mut v: Value = serde_json::from_slice(&single_pack).unwrap();
            v["items"] = json!([v["items"][0]]);
            v
        };
        let d = RpcDispatcher::new(
            RedbEventStore::open(&db).unwrap(),
            CoreSessionEngine::from_preview_pack_bytes(
                &serde_json::to_vec(&single_item_pack).unwrap(),
            )
            .unwrap(),
            clock.clone(),
        )
        .with_admin_inspector(true);
        let auth = AuthContext::new("ineligible");
        let mut rev = 0u64;
        // Teach + Practice pass so only VoluntaryRefresh remains.
        for req_idx in 0..2 {
            let nx = rpc(
                &d,
                &auth,
                1 + req_idx * 2,
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
            )
            .result
            .unwrap();
            rev = nx["session_rev"].as_u64().unwrap();
            let sub = rpc(
                &d,
                &auth,
                2 + req_idx * 2,
                METHOD_ATTEMPT_SUBMIT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "ともだち" }),
            )
            .result
            .unwrap();
            rev = sub["session_rev"].as_u64().unwrap();
            clock.advance_ms(120_000);
        }
        // Now all items are on long interval; advancing 2 min yields VoluntaryRefresh (srs_update_eligible: false).
        let vr = rpc(
            &d,
            &auth,
            10,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = vr["session_rev"].as_u64().unwrap();
        let insp = rpc(
            &d,
            &auth,
            11,
            METHOD_ADMIN_SRS_INSPECTOR,
            json!({ "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(insp["selection"]["srs_update_eligible"], false);

        let gu = rpc(
            &d,
            &auth,
            12,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        assert_eq!(evidence_kind(&gu, "lp:d35.sup"), "unobserved");
        let sum = rpc(&d, &auth, 13, METHOD_PROFILE_SUMMARY, json!({}))
            .result
            .unwrap();
        assert_eq!(sum["lp_evidence"]["lp:d35.sup"]["unaided_error"], 0);
    }
}

#[test]
fn lever1_assisted_or_hint_then_give_up_upgrades_target_to_unaided_error() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("assisted_gu.redb");
    let clock = SharedClock::new(1_700_000_000_000);
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&build_d35_pack(true)).unwrap(),
        clock.clone(),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("assisted-gu");
    let mut rpc_id = 0u64;
    let mut rev = introduce_sup_and_target(&d, &auth, &clock, &mut rpc_id, "s1");

    // Review turn -> hint -> partial apply (emits AssistedOrHint on AttemptApplied) -> give_up -> upgrades to UnaidedError!
    clock.advance_ms(120_000);
    rpc_id += 1;
    let nx = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(nx["deal_mode"], "review");
    rev = nx["session_rev"].as_u64().unwrap();

    rpc_id += 1;
    let hint = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(hint["hint_applied"], true);
    rev = hint["session_rev"].as_u64().unwrap();

    // Fill slot 0 cleanly after hint -> AttemptApplied emits AssistedOrHint for lp:d35.target into EvidenceIngestor.seen,
    // while slot 1 remains unfilled so give_up upgrades lp:d35.target from AssistedOrHint to UnaidedError!
    rpc_id += 1;
    let partial = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_APPLY,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "がっこうで" }),
    )
    .result
    .unwrap();
    assert_eq!(partial["accepted"], true);
    rev = partial["session_rev"].as_u64().unwrap();

    rpc_id += 1;
    let gu = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_GIVE_UP,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(evidence_kind(&gu, "lp:d35.target"), "unaided_error");
    assert_eq!(closure_kind(&gu, "lp:d35.target"), "unaided_error");

    // Verify FSRS scheduler recorded the lapse (and unit ingest_with_policy allows AssistedOrHint -> UnaidedError).
    rpc_id += 1;
    let sum = rpc(&d, &auth, rpc_id, METHOD_PROFILE_SUMMARY, json!({}))
        .result
        .unwrap();
    assert_eq!(sum["lp_evidence"]["lp:d35.target"]["unaided_error"], 1);
    assert_eq!(sum["scheduler"]["tracked_lp_count"], 2);

    // Direct kg-schedule unit check: AssistedOrHint -> UnaidedError upgrades cleanly while UnaidedCorrect stays blocked.
    let f7 = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let mut ing = EvidenceIngestor::new();
    let t0 = ClockTick::from_secs(10_000);
    assert_eq!(
        ing.ingest_with_policy(
            &f7,
            &EvidenceEvent {
                opportunity_id: "opp1".to_owned(),
                lp_id: "lp:a".to_owned(),
                kind: EvidenceKind::AssistedOrHint,
                tick: t0,
            },
            None,
            false,
        )
        .unwrap(),
        IngestionOutcome::IgnoredNonEvidence {
            kind: EvidenceKind::AssistedOrHint
        }
    );
    assert!(matches!(
        ing.ingest_with_policy(
            &f7,
            &EvidenceEvent {
                opportunity_id: "opp1".to_owned(),
                lp_id: "lp:a".to_owned(),
                kind: EvidenceKind::UnaidedError,
                tick: t0.add_secs(5),
            },
            None,
            true,
        )
        .unwrap(),
        IngestionOutcome::Updated {
            rating: Rating::Again,
            ..
        }
    ));
    assert_eq!(ing.record("lp:a").unwrap().unaided_error_count, 1);
}

#[test]
fn lever2_non_teach_assisted_then_unaided_correct_within_24h_grades_as_hard() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("l2_hard.redb");
    let clock = SharedClock::new(1_700_000_000_000);
    let two_item_pack = {
        let mut v: Value = serde_json::from_slice(&build_d35_pack(true)).unwrap();
        let items = v["items"].as_array().unwrap();
        v["items"] = json!([items[0], items[1]]);
        serde_json::to_vec(&v).unwrap()
    };
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&two_item_pack).unwrap(),
        clock.clone(),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("l2-hard");
    let mut rpc_id = 0u64;
    let mut rev = introduce_sup_and_target(&d, &auth, &clock, &mut rpc_id, "s1");

    // 1. Non-Teach turn (Review) completed WITH a hint -> records AssistedOrHint struggle on target_lp.
    clock.advance_ms(120_000);
    rpc_id += 1;
    let nx = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(nx["deal_mode"], "review");
    rev = nx["session_rev"].as_u64().unwrap();

    rpc_id += 1;
    let hint = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_HINT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = hint["session_rev"].as_u64().unwrap();

    rpc_id += 1;
    let assisted_done = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "がっこうで ともだち" }),
    )
    .result
    .unwrap();
    assert_eq!(assisted_done["completed"], true);
    assert_eq!(
        closure_kind(&assisted_done, "lp:d35.target"),
        "assisted_or_hint"
    );
    rev = assisted_done["session_rev"].as_u64().unwrap();

    // 2. Within 24h (1h later), learner passes cleanly -> UnaidedCorrect in projection,
    //    but FSRS grades it as Rating::Hard(2) (~0.1585 d = ~3.80 h at DR=0.92, NOT ~2.45 d Good(3)!).
    clock.advance_ms(3_600_000);
    loop {
        rpc_id += 1;
        let nx2 = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1"
            }),
        )
        .result
        .unwrap();
        rev = nx2["session_rev"].as_u64().unwrap();
        if nx2["prompt"]["prompt"] == "Friend (subject)" {
            break;
        }
        assert_eq!(nx2["prompt"]["prompt"], "Friend");
        rpc_id += 1;
        let pass_sup = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "ともだち" }),
        )
        .result
        .unwrap();
        rev = pass_sup["session_rev"].as_u64().unwrap();
        clock.advance_ms(120_000);
    }

    rpc_id += 1;
    let clean_done = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ATTEMPT_SUBMIT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "がっこうで ともだち" }),
    )
    .result
    .unwrap();
    assert_eq!(clean_done["completed"], true);
    assert_eq!(
        closure_kind(&clean_done, "lp:d35.target"),
        "unaided_correct"
    );
    rev = clean_done["session_rev"].as_u64().unwrap();

    // Check interval via admin.srs_inspector on the next turn dealing target_lp (after 4h so target is due).
    let pass_ts = clock.now_ms();
    clock.advance_ms(4 * 3_600_000);
    loop {
        rpc_id += 1;
        let nx3 = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({
                "request_id": Uuid::new_v4(),
                "session_rev": rev,
                "session_id": "s1",
                "mode": "review"
            }),
        )
        .result
        .unwrap();
        rev = nx3["session_rev"].as_u64().unwrap();
        if nx3["prompt"]["prompt"] == "Friend (subject)" {
            assert_eq!(nx3["deal_mode"], "review");
            break;
        }
        assert_eq!(nx3["prompt"]["prompt"], "Friend");
        rpc_id += 1;
        let pass_sup = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": "ともだち" }),
        )
        .result
        .unwrap();
        rev = pass_sup["session_rev"].as_u64().unwrap();
        clock.advance_ms(120_000);
    }

    rpc_id += 1;
    let insp = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    assert_eq!(insp["active_lp_fsrs"]["lp_id"], "lp:d35.target");
    assert_eq!(insp["active_lp_fsrs"]["reviews"], 1);
    // Hard(2) initial stability is 2.2395 (vs Good(3) 3.9221), and interval at DR=0.92 is ~0.1585 d (~13,694 s).
    let stab = insp["active_lp_fsrs"]["stability"].as_f64().unwrap();
    assert!(
        (stab - 2.2395).abs() < 0.01,
        "expected Hard(2) stability ~2.2395, got {stab}"
    );
    let ivl_ms = insp["active_lp_fsrs"]["next_due_at_ms"].as_i64().unwrap() - pass_ts;
    assert!(
        ivl_ms > 10_000_000 && ivl_ms < 20_000_000,
        "expected ~0.1585 d (~13.7M ms) Hard(2) interval at DR=0.92, got {ivl_ms} ms"
    );
}

#[test]
fn lever3_cold_start_dr_092_and_ewma_lapse_recovery() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("l3.redb");
    let clock = SharedClock::new(1_700_000_000_000);
    let d = RpcDispatcher::new(
        RedbEventStore::open(&db).unwrap(),
        CoreSessionEngine::from_preview_pack_bytes(&build_d35_pack(false)).unwrap(),
        clock.clone(),
    )
    .with_admin_inspector(true);
    let auth = AuthContext::new("l3-user");
    let mut rpc_id = 0u64;
    let mut rev = 0u64;

    // 1. Clean Teach + Practice pass on lp:d35.sup -> initial Good(3) at DR=0.92 gives ~2.4487 d (not ~4.7777 d).
    for _ in 0..2 {
        rpc_id += 1;
        let nx = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = nx["session_rev"].as_u64().unwrap();
        let inp = match nx["prompt"]["prompt"].as_str().unwrap() {
            "Friend" => "ともだち",
            "Extra extra1" => "あ1",
            "Extra extra2" => "あ2",
            "Extra extra3" => "あ3",
            other => panic!("unexpected prompt {other}"),
        };
        rpc_id += 1;
        let sub = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": inp }),
        )
        .result
        .unwrap();
        rev = sub["session_rev"].as_u64().unwrap();
        clock.advance_ms(120_000);
    }

    // Advance 3 days (> 2.45 d, < 4.78 d) -> already DueReview under DR=0.92!
    let pass_ts = clock.now_ms() - 120_000;
    clock.advance_ms(3 * DAY_MS);
    rpc_id += 1;
    let due_nx = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_SESSION_NEXT,
        json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
    )
    .result
    .unwrap();
    rev = due_nx["session_rev"].as_u64().unwrap();
    rpc_id += 1;
    let insp = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    let ivl_days = (insp["active_lp_fsrs"]["next_due_at_ms"].as_i64().unwrap() - pass_ts) as f64
        / DAY_MS as f64;
    assert!(
        (ivl_days - 2.4487).abs() < 0.05,
        "expected cold-start DR=0.92 initial Good interval ~2.4487 d, got {ivl_days:.4} d"
    );

    // 2. Burst of 6 consecutive give-ups spikes EWMA lapse rate > 0.30 -> new_cap == 0;
    //    then 10 clean passes recover EWMA < 0.30 -> new_cap > 0 (whereas lifetime (1+6)/(10+16) = 0.269,
    //    and with 8 misses + 8 passes lifetime = (1+8)/(10+16) = 0.346 would STILL be locked!).
    //    Let's do 8 give-ups followed by 8 clean passes to prove EWMA recovers while lifetime wouldn't!
    let answer_for = |nx: &Value| match nx["prompt"]["prompt"].as_str().unwrap() {
        "Friend" => "ともだち",
        "Extra extra1" => "あ1",
        "Extra extra2" => "あ2",
        "Extra extra3" => "あ3",
        other => panic!("unexpected prompt {other}"),
    };

    // Fail the active turn first, then 7 more Review/Practice give-ups (8 lapses total).
    for i in 0..8 {
        if i > 0 {
            clock.advance_ms(600_000);
            rpc_id += 1;
            let nx = rpc(
                &d,
                &auth,
                rpc_id,
                METHOD_SESSION_NEXT,
                json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
            )
            .result
            .unwrap();
            rev = nx["session_rev"].as_u64().unwrap();
            if nx["deal_mode"] == "teach" {
                // Complete teach card cleanly so we stay in Practice/Review for give_ups.
                rpc_id += 1;
                let sub = rpc(
                    &d,
                    &auth,
                    rpc_id,
                    METHOD_ATTEMPT_SUBMIT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": answer_for(&nx) }),
                )
                .result
                .unwrap();
                rev = sub["session_rev"].as_u64().unwrap();
                clock.advance_ms(600_000);
                rpc_id += 1;
                let nx2 = rpc(
                    &d,
                    &auth,
                    rpc_id,
                    METHOD_SESSION_NEXT,
                    json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
                )
                .result
                .unwrap();
                rev = nx2["session_rev"].as_u64().unwrap();
            }
        }
        rpc_id += 1;
        let gu = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_GIVE_UP,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = gu["session_rev"].as_u64().unwrap();
    }

    rpc_id += 1;
    let burst_insp = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    let burst_lapse = burst_insp["daily_budget"]["recent_lapse_rate"]
        .as_f64()
        .unwrap();
    assert!(
        burst_lapse > 0.30,
        "expected EWMA lapse rate > 0.30 after 8 give-ups, got {burst_lapse}"
    );
    assert_eq!(burst_insp["daily_budget"]["base_new_cap"], 0);

    // Now perform 10 clean passes across subsequent days/cooldowns to let EWMA recover.
    for _ in 0..10 {
        clock.advance_ms(DAY_MS);
        rpc_id += 1;
        let nx = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_SESSION_NEXT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1" }),
        )
        .result
        .unwrap();
        rev = nx["session_rev"].as_u64().unwrap();
        let inp = answer_for(&nx);
        rpc_id += 1;
        let sub = rpc(
            &d,
            &auth,
            rpc_id,
            METHOD_ATTEMPT_SUBMIT,
            json!({ "request_id": Uuid::new_v4(), "session_rev": rev, "session_id": "s1", "input": inp }),
        )
        .result
        .unwrap();
        rev = sub["session_rev"].as_u64().unwrap();
    }

    rpc_id += 1;
    let recovered_insp = rpc(
        &d,
        &auth,
        rpc_id,
        METHOD_ADMIN_SRS_INSPECTOR,
        json!({ "session_id": "s1" }),
    )
    .result
    .unwrap();
    let recovered_lapse = recovered_insp["daily_budget"]["recent_lapse_rate"]
        .as_f64()
        .unwrap();
    assert!(
        recovered_lapse < 0.30,
        "expected EWMA lapse rate < 0.30 after clean recovery passes, got {recovered_lapse}"
    );
    assert!(
        recovered_insp["daily_budget"]["base_new_cap"]
            .as_u64()
            .unwrap()
            > 0,
        "expected base_new_cap > 0 after EWMA recovery"
    );
}
