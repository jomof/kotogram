//! Scale & deadlock-detection regression tests for the `kg-sim` Privileged Coverage Harness.
//!
//! Strictly self-contained offline synthetic `symbolic_fixture` packs (`rubric_points = 0`)
//! using non-lexical hiragana syllables — zero external file dependencies and zero authored prose.

use kg_cli::preview::parse_and_validate_pack_bytes;
use kg_sim::privileged::{
    run_privileged_coverage, scaled_max_steps, PrivilegedConfig, DEFAULT_MAX_STALLED_CYCLES,
    DEFAULT_MIN_MAX_STEPS,
};
use kg_sim::protocol::{
    BlindFeedbackView, BlindPromptView, BlockerDiagnosis, FeedbackKind, LpId, OracleSnapshot,
    OracleStageSnapshot, PrivilegedOracle, ProfileSummaryView, RequestId, RpcError,
    SessionNextResult, SessionRev, SimBackend, SimMode,
};
use kg_sim::real_preview::{run_real_preview_suite_loaded, RealPreviewBackend, RealPreviewConfig};
use serde_json::{json, Value};

const SYLLABLES: &[&str] = &[
    "\u{3071}", // pa
    "\u{3074}", // pi
    "\u{3077}", // pu
    "\u{307A}", // pe
    "\u{307D}", // po
    "\u{306C}", // nu
    "\u{306D}", // ne
    "\u{3070}", // ba
    "\u{3073}", // bi
    "\u{3076}", // bu
    "\u{3079}", // be
    "\u{307C}", // bo
];

fn encode_kana_token(mut code: usize) -> String {
    let base = SYLLABLES.len();
    let mut out = String::new();
    for _ in 0..3 {
        out.push_str(SYLLABLES[code % base]);
        code /= base;
    }
    out
}

fn synthetic_labels() -> Value {
    json!({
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
    })
}

fn make_multi_slot_item(
    id: &str,
    lp: &str,
    token_base: usize,
    slot_count: usize,
    credit_target_lp: bool,
) -> Value {
    let mut slots = Vec::with_capacity(slot_count);
    let mut ordering = Vec::new();
    let mut answer_parts = Vec::with_capacity(slot_count);

    for s in 0..slot_count {
        let surface = encode_kana_token(token_base + s);
        let slot_id = format!("S_{id}_{s}");
        let probed_lps = if s + 1 == slot_count {
            if credit_target_lp {
                vec![lp.to_string()]
            } else {
                vec!["lp:lex.sym_aux_only".to_string()]
            }
        } else {
            vec![format!("lp:lex.sym_scaffold_{s}")]
        };
        if s > 0 {
            ordering.push(json!({
                "before": format!("S_{id}_{}", s - 1),
                "after": slot_id,
            }));
        }
        answer_parts.push(surface.clone());
        slots.push(json!({
            "id": slot_id,
            "display_order": s,
            "optional": false,
            "placeholder": "",
            "requires_bound_host": true,
            "realizations": [{
                "id": format!("R_{id}_{s}"),
                "accepted_surfaces": [surface],
                "canonical_display": surface,
                "probed_lps": probed_lps
            }]
        }));
    }

    let answer = format!("{}\u{3002}", answer_parts.join(" "));
    json!({
        "id": id,
        "target_lp": lp,
        "explanation": format!("SYM_EXP_{id}"),
        "example": format!("SYM_EX_{id}"),
        "prompt": format!("SYM_PROMPT_{id}"),
        "support": [],
        "hint": format!("SYM_HINT_{id}"),
        "answer": answer,
        "lattice": {
            "lattice_id": format!("sym:lat_{id}"),
            "is_symbolic_fixture": true,
            "register_policy": {"kind": "any"},
            "terminal_punctuation": "\u{3002}",
            "slots": slots,
            "ordering": ordering,
            "lp_bindings": []
        }
    })
}

fn synthetic_scale_pack(lp_count: usize, items_per_lp: usize, slots_per_item: usize) -> Vec<u8> {
    let mut items = Vec::with_capacity(lp_count * items_per_lp);
    let mut token_cursor = 1usize;
    let variants = ["intro", "probe", "delayed_1", "delayed_2"];

    for lp_idx in 0..lp_count {
        let prefix = match lp_idx % 3 {
            0 => "lp:gram",
            1 => "lp:lex",
            _ => "lp:disc",
        };
        let lp_id = format!("{prefix}.sym_scale_{lp_idx:04}");
        for v_idx in 0..items_per_lp {
            let suffix = variants.get(v_idx).copied().unwrap_or("extra");
            let item_id = format!("scale_{lp_idx:04}/{suffix}_{v_idx}");
            items.push(make_multi_slot_item(
                &item_id,
                &lp_id,
                token_cursor,
                slots_per_item,
                true,
            ));
            token_cursor += slots_per_item;
        }
    }

    let pack = json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": synthetic_labels(),
        "items": items
    });
    serde_json::to_vec(&pack).unwrap()
}

#[test]
fn scaled_max_steps_preserves_baseline_and_covers_full_edition_scale() {
    // Small fixtures remain on the exact 2_000 baseline.
    assert_eq!(scaled_max_steps(0, 0), DEFAULT_MIN_MAX_STEPS);
    assert_eq!(scaled_max_steps(3, 5), DEFAULT_MIN_MAX_STEPS);
    assert_eq!(scaled_max_steps(20, 40), DEFAULT_MIN_MAX_STEPS);

    // 242-LP / 3,393-slot preview-v4 scale (~4,094 observed steps) gets >4x headroom.
    let v4_budget = scaled_max_steps(242, 3_393);
    assert_eq!(v4_budget, 19_380);
    assert!(v4_budget >= 4_094 * 4);

    // 1,500-LP / 24,000-slot full-edition scale (~30,000 projected steps) gets >4x headroom.
    let full_budget = scaled_max_steps(1_500, 24_000);
    assert_eq!(full_budget, 132_000);
    assert!(full_budget >= 30_000 * 4);

    // Overflow-safe saturating arithmetic.
    assert_eq!(scaled_max_steps(usize::MAX, usize::MAX), usize::MAX);
}

#[test]
fn synthetic_250_lp_pack_completes_under_default_suite_and_default_config() {
    let bytes = synthetic_scale_pack(250, 4, 3);
    let loaded = parse_and_validate_pack_bytes(&bytes).unwrap();

    // Default `run_real_preview_suite_loaded` scales `max_steps` automatically (odd seed exercises
    // deterministic slot-order permutation).
    let report = run_real_preview_suite_loaded(&loaded, &[1], 1, None).unwrap();
    assert!(
        report.summary.privileged_all_completed,
        "250-LP privileged suite failed: {:?}",
        report
            .privileged_runs
            .iter()
            .filter_map(|r| r.deadlock.as_ref())
            .collect::<Vec<_>>()
    );
    assert_eq!(report.summary.deadlock_count, 0);
    assert_eq!(report.summary.total_direct_non_ascii_chars, 0);
    for run in &report.privileged_runs {
        assert!(run.completed);
        assert_eq!(run.total_lps, 250);
        assert_eq!(run.reached_lps, 250);
        assert_eq!(run.durable_lps, 250);
        assert_eq!(run.input_metrics.direct_non_ascii_chars, 0);
        assert_eq!(run.input_metrics.review_clean_ok, 500);
        assert!(
            run.steps_executed > DEFAULT_MIN_MAX_STEPS as u64,
            "expected >{DEFAULT_MIN_MAX_STEPS} steps on 250-LP pack, got {}",
            run.steps_executed
        );
        assert!(run.deadlock.is_none());
    }

    // Direct `run_privileged_coverage` with unmodified `PrivilegedConfig::new` also scales cleanly.
    let mut backend =
        RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::privileged(2)).unwrap();
    let default_cfg = PrivilegedConfig::new("synthetic_250_lp", SimMode::FrozenOffline, 2);
    assert_eq!(default_cfg.max_steps, DEFAULT_MIN_MAX_STEPS);
    let tel = run_privileged_coverage(&mut backend, &default_cfg);
    assert!(
        tel.completed,
        "direct default PrivilegedConfig failed on 250-LP pack: {:?}",
        tel.deadlock
    );
    assert!(tel.deadlock.is_none());
    assert!(tel.steps_executed > DEFAULT_MIN_MAX_STEPS as u64);
    let oracle = backend.oracle_snapshot();
    assert_eq!(oracle.introduced_lps.len(), 250);
    assert_eq!(oracle.durable_lps.len(), 250);
    assert_eq!(backend.bounded_review_progress(), 500);
    assert_eq!(backend.real_metrics().unwrap().direct_non_ascii_chars, 0);
}

#[test]
fn bounded_review_progress_prevents_false_stall_across_consecutive_non_durable_reviews() {
    // 30 LPs (> DEFAULT_MAX_STALLED_CYCLES = 24) with `required_unaided_correct_for_durable = 3`
    // execute 30 consecutive wave-2 reviews (unaided_correct_count: 1 -> 2) with zero change in
    // `(introduced_lps.len(), durable_lps.len())`. Bounded review progress must prevent a false stall.
    let bytes = synthetic_scale_pack(30, 3, 2);
    let mut priv_cfg = RealPreviewConfig::privileged(1);
    priv_cfg.required_unaided_correct_for_durable = 3;
    let mut backend = RealPreviewBackend::from_pack_bytes(&bytes, priv_cfg).unwrap();

    let cfg =
        PrivilegedConfig::for_pack("bounded_review_30_lp", SimMode::FrozenOffline, 1, 30, 180);
    let tel = run_privileged_coverage(&mut backend, &cfg);
    assert!(
        tel.completed,
        "30-LP multi-review wave falsely stalled: {:?}",
        tel.deadlock
    );
    assert!(tel.deadlock.is_none());
    let oracle = backend.oracle_snapshot();
    assert_eq!(oracle.introduced_lps.len(), 30);
    assert_eq!(oracle.durable_lps.len(), 30);
    assert_eq!(backend.bounded_review_progress(), 90);
    assert_eq!(backend.real_metrics().unwrap().direct_non_ascii_chars, 0);
}

#[test]
fn stuck_looping_lp_still_triggers_stalled_no_progress_deadlock() {
    // `lp:gram.healthy` reaches durability quickly and continues getting re-reviewed;
    // `lp:gram.stuck_loop` has `stuck/intro` (credits ONLY an auxiliary non-target LP) plus
    // `stuck/probe` (binds `lp:gram.stuck_loop` so static binding check passes, yet `stuck/intro`
    // stays pinned in `lp_pending_review_item` forever). Bounded review progress stays capped at 2
    // and MUST trigger `stalled_no_progress` rather than looping indefinitely.
    let items = vec![
        make_multi_slot_item("healthy/intro", "lp:gram.healthy", 1, 1, true),
        make_multi_slot_item("stuck/intro", "lp:gram.stuck_loop", 10, 1, false),
        make_multi_slot_item("stuck/probe", "lp:gram.stuck_loop", 20, 1, true),
    ];
    let pack = json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": synthetic_labels(),
        "items": items
    });
    let bytes = serde_json::to_vec(&pack).unwrap();

    let mut backend =
        RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::privileged(1)).unwrap();
    let cfg = PrivilegedConfig::new("stuck_loop_negative_control", SimMode::FrozenOffline, 1);
    let tel = run_privileged_coverage(&mut backend, &cfg);

    assert!(
        !tel.completed,
        "stuck looping LP must NOT complete privileged coverage"
    );
    let repro = tel
        .deadlock
        .expect("expected stalled_no_progress deadlock reproducer");
    assert_eq!(
        repro.reason,
        format!("stalled_no_progress_after_{DEFAULT_MAX_STALLED_CYCLES}_cycles"),
        "expected prompt stall detection rather than max_steps exhaustion"
    );
    assert!(
        repro
            .blocked_lps
            .contains(&LpId("lp:gram.stuck_loop".to_string())),
        "stuck LP missing from blocked_lps: {:?}",
        repro.blocked_lps
    );
    // `lp:gram.healthy` completes its first review (`bounded_review_progress == 1`) before
    // `stuck/intro` loops across 24 cycles crediting only `lp:lex.sym_aux_only`.
    assert_eq!(
        backend.bounded_review_progress(),
        1,
        "aux LP reviews must not advance bounded target-LP review progress"
    );
    let aux_reviews = backend
        .fsrs_summaries()
        .get("lp:lex.sym_aux_only")
        .map_or(0, |r| r.unaided_correct_count);
    assert!(
        aux_reviews >= 10,
        "expected stuck/intro to loop repeatedly crediting aux LP, got {aux_reviews}"
    );
}

#[test]
fn explicit_small_max_steps_override_is_honored_for_timeout_detection() {
    let bytes = synthetic_scale_pack(30, 2, 2);
    let mut backend =
        RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::privileged(1)).unwrap();
    let mut cfg = PrivilegedConfig::new("explicit_timeout", SimMode::FrozenOffline, 1);
    cfg.max_steps = 40;

    let tel = run_privileged_coverage(&mut backend, &cfg);
    assert!(!tel.completed);
    let repro = tel.deadlock.expect("expected max_steps timeout reproducer");
    assert_eq!(repro.reason, "max_steps_exceeded_40");
    assert!(tel.steps_executed >= 40);
}

/// Minimal synthetic backend that always serves a prompt and reports strictly capped review progress
/// without ever reaching durability, proving `stalled_no_progress` still fires when `max_steps` is large.
struct InfiniteLoopMockBackend {
    rev: SessionRev,
    now_secs: u64,
    reviews: usize,
    lp_id: LpId,
}

impl SimBackend for InfiniteLoopMockBackend {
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
        Ok((
            self.rev,
            SessionNextResult::Prompt(BlindPromptView {
                prompt_id: format!("loop-{}", self.rev.0),
                context_signature: "ctx-loop".to_string(),
                is_intro: false,
                intro_examples: Vec::new(),
                slots: Vec::new(),
                required_register: None,
                corpus_fallback_active: false,
                good_stopping_point: false,
                surface: None,
            }),
        ))
    }

    fn attempt_apply(
        &mut self,
        _req_id: &RequestId,
        _expected_rev: SessionRev,
        _input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        Err(RpcError::InvalidRequest("unused".to_string()))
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
        self.reviews += 1;
        Ok((
            self.rev,
            BlindFeedbackView {
                prompt_id: format!("loop-{}", self.rev.0),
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
        Err(RpcError::InvalidRequest("unused".to_string()))
    }

    fn session_give_up(
        &mut self,
        _req_id: &RequestId,
        _expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        Err(RpcError::InvalidRequest("unused".to_string()))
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
        Err(RpcError::InvalidRequest("unused".to_string()))
    }

    fn profile_summary(&self) -> Result<ProfileSummaryView, RpcError> {
        Ok(ProfileSummaryView {
            completed_durable_count: 0,
            introduced_count: 1,
            pending_reviews: 1,
            projected_debt_minutes: 0.0,
            active_seconds_total: self.now_secs,
            new_intros_paused_for_debt: false,
            level_display: 1,
        })
    }

    fn advance_clock(&mut self, new_now_secs: u64) -> Result<(), RpcError> {
        self.now_secs = new_now_secs;
        Ok(())
    }
}

impl PrivilegedOracle for InfiniteLoopMockBackend {
    fn oracle_snapshot(&self) -> OracleSnapshot {
        OracleSnapshot {
            total_lps: 1,
            all_lp_ids: vec![self.lp_id.clone()],
            lp_kinds: Vec::new(),
            introduced_lps: vec![self.lp_id.clone()],
            durable_lps: Vec::new(),
            prereq_bundles: Vec::new(),
            active_optimal_inputs: vec!["papi".to_string()],
            pending_ticket_count: 0,
            next_ready_secs: Some(self.now_secs + 60),
            stage_snapshot: OracleStageSnapshot::default(),
        }
    }

    fn diagnose_blockers(&self) -> Vec<BlockerDiagnosis> {
        vec![BlockerDiagnosis {
            lp_id: self.lp_id.clone(),
            reason: "synthetic_infinite_loop".to_string(),
            related_lps: Vec::new(),
        }]
    }

    fn bounded_review_progress(&self) -> usize {
        // Strictly capped at `1 * 2 = 2` despite infinite review submissions.
        self.reviews.min(2)
    }
}

#[test]
fn capped_review_progress_cannot_mask_infinite_zero_durability_loop() {
    let mut backend = InfiniteLoopMockBackend {
        rev: SessionRev(0),
        now_secs: 0,
        reviews: 0,
        lp_id: LpId("lp:gram.never_durable".to_string()),
    };
    let mut cfg = PrivilegedConfig::new("infinite_loop_mock", SimMode::FrozenOffline, 7);
    cfg.max_steps = 5_000;
    let tel = run_privileged_coverage(&mut backend, &cfg);
    assert!(!tel.completed);
    let repro = tel.deadlock.expect("expected stall deadlock");
    assert_eq!(
        repro.reason,
        format!("stalled_no_progress_after_{DEFAULT_MAX_STALLED_CYCLES}_cycles")
    );
    assert!(repro
        .blocked_lps
        .contains(&LpId("lp:gram.never_durable".to_string())));
    assert!(tel.steps_executed < 100);
}
