//! Regression tests for multi-item-per-LP scheduling and sibling support
//! exposure in `PreviewEngine`.
//!
//! Strictly uses inline `symbolic_fixture` synthetic packs (`rubric_points = 0`)
//! with non-lexical kana syllables — zero authored Japanese prose.

use std::cell::Cell;

use kg_cli::preview::{
    parse_and_validate_pack_bytes, DealMode, PreviewClock, PreviewEngine, PreviewStageSnapshot,
};
use kg_schedule::ClockTick;
use kg_store::RedbEventStore;
use serde_json::{json, Value};
use tempfile::TempDir;
use uuid::Uuid;

struct FixedClock {
    now_ms: Cell<i64>,
}

impl FixedClock {
    fn new(secs: i64) -> Self {
        Self {
            now_ms: Cell::new(secs * 1_000),
        }
    }

    fn set_secs(&self, secs: i64) {
        self.now_ms.set(secs * 1_000);
    }
}

impl PreviewClock for FixedClock {
    fn now_ms(&self) -> i64 {
        self.now_ms.get()
    }
}

fn make_item(id: &str, target_lp: &str, surface: &str, support: &[&str]) -> Value {
    json!({
        "id": id,
        "target_lp": target_lp,
        "explanation": format!("EXP_{id}"),
        "example": format!("EX_{id}"),
        "prompt": format!("PROMPT_{id}"),
        "support": support,
        "hint": format!("HINT_{id}"),
        "answer": format!("{surface}\u{3002}"),
        "lattice": {
            "lattice_id": format!("sym:{id}"),
            "is_symbolic_fixture": true,
            "register_policy": {"kind": "any"},
            "terminal_punctuation": "\u{3002}",
            "slots": [
                {
                    "id": format!("SLOT_{id}"),
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [
                        {
                            "id": format!("REAL_{id}"),
                            "accepted_surfaces": [surface],
                            "canonical_display": surface,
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

fn multi_item_pack() -> Value {
    json!({
        "schema": "kotogram-dev-preview/v1",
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
            make_item("alpha/intro", "lp:sym.alpha", "\u{3071}\u{3074}", &[]),
            make_item("alpha/probe", "lp:sym.alpha", "\u{3077}\u{307A}", &["\u{4E00} (\u{3077}\u{307A})"]),
            make_item("alpha/delayed", "lp:sym.alpha", "\u{307D}\u{3071}", &["\u{4E8C} (\u{307D}\u{3071})"]),
            make_item("beta/intro", "lp:sym.beta", "\u{306C}\u{306D}", &[]),
            make_item("beta/probe", "lp:sym.beta", "\u{3074}\u{307D}", &["\u{4E09} (\u{3074}\u{307D})"]),
        ]
    })
}

fn id_gen() -> impl FnMut() -> Uuid {
    let mut seq = 1u128;
    move || {
        let id = Uuid::from_u128(seq);
        seq += 1;
        id
    }
}

fn item_surface(engine: &PreviewEngine, idx: usize) -> String {
    engine.loaded().pack.items[idx].lattice.slots[0].realizations[0].accepted_surfaces[0].clone()
}

fn item_id(engine: &PreviewEngine, idx: usize) -> String {
    engine.loaded().pack.items[idx].id.clone()
}

#[test]
fn multi_item_introduces_unseen_lps_before_siblings_and_teaches_siblings_before_review() {
    let loaded = parse_and_validate_pack_bytes(&serde_json::to_vec(&multi_item_pack()).unwrap())
        .expect("valid multi-item pack");
    let mut engine = PreviewEngine::open(loaded, None).unwrap();
    let clock = FixedClock::new(0);
    let mut next_id = id_gen();

    // t=0: alpha/intro dealt in Teach.
    engine.ensure_started(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Teach { item_idx: i0, .. } = engine.stage_snapshot() else {
        panic!("expected Teach for alpha/intro");
    };
    assert_eq!(item_id(&engine, i0), "alpha/intro");
    engine.begin_practice(&clock, next_id()).unwrap();
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, i0))
        .unwrap();

    // t=60: alpha is in cooldown; must introduce unseen beta/intro (NOT alpha/probe).
    clock.set_secs(60);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Teach { item_idx: i1, .. } = engine.stage_snapshot() else {
        panic!("expected Teach for beta/intro");
    };
    assert_eq!(item_id(&engine, i1), "beta/intro");
    engine.begin_practice(&clock, next_id()).unwrap();
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, i1))
        .unwrap();

    // t=120: alpha/intro is due for its initial delayed Review (not alpha/probe).
    clock.set_secs(120);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Practice {
        item_idx: i2,
        mode: DealMode::Review,
        ..
    } = engine.stage_snapshot()
    else {
        panic!("expected Review for alpha/intro");
    };
    assert_eq!(item_id(&engine, i2), "alpha/intro");
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, i2))
        .unwrap();
    assert_eq!(
        engine
            .ingestor()
            .record("lp:sym.alpha")
            .unwrap()
            .unaided_correct_count,
        1
    );

    // t=180: beta/intro is due for its initial delayed Review.
    clock.set_secs(180);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Practice {
        item_idx: i3,
        mode: DealMode::Review,
        ..
    } = engine.stage_snapshot()
    else {
        panic!("expected Review for beta/intro");
    };
    assert_eq!(item_id(&engine, i3), "beta/intro");
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, i3))
        .unwrap();

    // t=240: all LPs are introduced and none are due -> OfferOptional (does not dump siblings).
    clock.set_secs(240);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::OfferOptional
    ));

    // Advance to alpha's next FSRS due tick: unseen sibling alpha/probe starts in Teach
    // so its support gloss is shown before closed Review.
    let alpha_due = engine
        .ingestor()
        .record("lp:sym.alpha")
        .unwrap()
        .raw_due_at
        .as_secs();
    clock.set_secs(alpha_due);
    engine.ensure_started(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Teach { item_idx: i4, .. } = engine.stage_snapshot() else {
        panic!("expected Teach for unseen sibling alpha/probe");
    };
    assert_eq!(item_id(&engine, i4), "alpha/probe");
    engine.begin_practice(&clock, next_id()).unwrap();
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, i4))
        .unwrap();

    // Within alpha's 120s LP-level cooldown, alpha must NOT immediately re-deal alpha/intro
    // or alpha/delayed; advance to +10s (before beta's due tick at alpha_due + 60s).
    clock.set_secs(alpha_due + 10);
    assert!(!engine.has_due_review((alpha_due + 10) * 1_000));
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::OfferOptional
    ));

    // At +120s, alpha/probe returns in Review (NOT alpha/delayed) and has earlier raw_due_at
    // than beta, completing alpha's second unaided recall.
    clock.set_secs(alpha_due + 120);
    engine.ensure_started(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Practice {
        item_idx: i5,
        mode: DealMode::Review,
        ..
    } = engine.stage_snapshot()
    else {
        panic!("expected Review for alpha/probe after cooldown");
    };
    assert_eq!(item_id(&engine, i5), "alpha/probe");
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, i5))
        .unwrap();
    assert_eq!(
        engine
            .ingestor()
            .record("lp:sym.alpha")
            .unwrap()
            .unaided_correct_count,
        2
    );

    // Clear beta's review cycle (beta/probe Teach -> +120s Review) so alpha is earliest again.
    clock.set_secs(alpha_due + 180);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Teach { item_idx: b1, .. } = engine.stage_snapshot() else {
        panic!("expected Teach for beta/probe");
    };
    assert_eq!(item_id(&engine, b1), "beta/probe");
    engine.begin_practice(&clock, next_id()).unwrap();
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, b1))
        .unwrap();
    clock.set_secs(alpha_due + 300);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Practice {
        item_idx: b2,
        mode: DealMode::Review,
        ..
    } = engine.stage_snapshot()
    else {
        panic!("expected Review for beta/probe");
    };
    assert_eq!(item_id(&engine, b2), "beta/probe");
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, b2))
        .unwrap();

    // Next alpha due cycle surfaces alpha/delayed in Teach -> Review.
    let alpha_due_2 = engine
        .ingestor()
        .record("lp:sym.alpha")
        .unwrap()
        .raw_due_at
        .as_secs();
    clock.set_secs(alpha_due_2);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Teach { item_idx: i6, .. } = engine.stage_snapshot() else {
        panic!("expected Teach for alpha/delayed");
    };
    assert_eq!(item_id(&engine, i6), "alpha/delayed");
    engine.begin_practice(&clock, next_id()).unwrap();
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, i6))
        .unwrap();
    clock.set_secs(alpha_due_2 + 120);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Practice {
        item_idx: i7,
        mode: DealMode::Review,
        ..
    } = engine.stage_snapshot()
    else {
        panic!("expected Review for alpha/delayed");
    };
    assert_eq!(item_id(&engine, i7), "alpha/delayed");
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, i7))
        .unwrap();

    // Once all 3 alpha siblings are introduced, rotation returns to alpha/intro in Review.
    let beta_due_2 = engine
        .ingestor()
        .record("lp:sym.beta")
        .unwrap()
        .raw_due_at
        .as_secs();
    clock.set_secs(beta_due_2);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Practice {
        item_idx: b3,
        mode: DealMode::Review,
        ..
    } = engine.stage_snapshot()
    else {
        panic!("expected Review rotation to beta/intro");
    };
    assert_eq!(item_id(&engine, b3), "beta/intro");
    engine
        .submit_committed(&clock, next_id(), &item_surface(&engine, b3))
        .unwrap();

    let alpha_due_3 = engine
        .ingestor()
        .record("lp:sym.alpha")
        .unwrap()
        .raw_due_at
        .as_secs();
    clock.set_secs(alpha_due_3);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    let PreviewStageSnapshot::Practice {
        item_idx: i8,
        mode: DealMode::Review,
        ..
    } = engine.stage_snapshot()
    else {
        panic!("expected Review rotation to alpha/intro");
    };
    assert_eq!(item_id(&engine, i8), "alpha/intro");
}

#[test]
fn multi_item_pending_sibling_and_leech_backoff_survive_redb_restart() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("multi-item.redb");
    let mut pack = multi_item_pack();
    pack["items"] = json!([pack["items"][0], pack["items"][1]]);
    let loaded = parse_and_validate_pack_bytes(&serde_json::to_vec(&pack).unwrap()).unwrap();
    let reopen = || {
        let store = RedbEventStore::open(&db_path).unwrap();
        PreviewEngine::open(loaded.clone(), Some(Box::new(store))).unwrap()
    };

    let clock = FixedClock::new(1_000);
    let mut next_id = id_gen();
    let mut engine = reopen();

    // Teach + Review alpha/intro so lp:sym.alpha has an FSRS record.
    engine.ensure_started(&clock, next_id()).unwrap();
    engine.begin_practice(&clock, next_id()).unwrap();
    engine
        .submit_committed(&clock, next_id(), "\u{3071}\u{3074}")
        .unwrap();
    clock.set_secs(1_120);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    engine
        .submit_committed(&clock, next_id(), "\u{3071}\u{3074}")
        .unwrap();

    // At due tick, alpha/probe is dealt in Teach -> 1st give-up (120s cooldown).
    let due = engine
        .ingestor()
        .record("lp:sym.alpha")
        .unwrap()
        .raw_due_at
        .as_secs();
    clock.set_secs(due);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Teach { item_idx: 1, .. }
    ));
    engine.begin_practice(&clock, next_id()).unwrap();
    engine.give_up(&clock, next_id()).unwrap();
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(due + 120))
    );

    // Reopen from disk: LP-level cooldown blocks early review of alpha/intro,
    // and at due + 120 alpha/probe returns in Review.
    drop(engine);
    let mut engine = reopen();
    assert!(!engine.has_due_review((due + 60) * 1_000));
    clock.set_secs(due + 120);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Practice {
            item_idx: 1,
            mode: DealMode::Review,
            ..
        }
    ));

    // 2nd consecutive give-up on alpha/probe: 240s LP-level backoff + Teach re-entry.
    engine.give_up(&clock, next_id()).unwrap();
    assert_eq!(
        engine.earliest_next_due_tick(),
        Some(ClockTick::from_secs(due + 360))
    );

    drop(engine);
    let mut engine = reopen();
    assert!(!engine.has_due_review((due + 240) * 1_000));
    clock.set_secs(due + 360);
    engine.advance_after_resolved_id(&clock, next_id()).unwrap();
    assert!(matches!(
        engine.stage_snapshot(),
        PreviewStageSnapshot::Teach { item_idx: 1, .. }
    ));
}
