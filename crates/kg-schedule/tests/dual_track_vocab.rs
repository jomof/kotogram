use kg_contracts::{EvidenceChannel, JlptBand, LpId, LpKind, VocabEvidenceKind};
use kg_schedule::{
    ActiveLp, CandidateNewLp, ChannelReviewObservation, ClockTick, DEFAULT_DESIRED_RETENTION,
    DEFAULT_VOCAB_EXPECTED_ACTIVE_SECS, DebtBudget, DualTrackIngestor, EvidenceEvent, EvidenceKind,
    Fsrs7, IngestionOutcome, LpMacroKind, MasteryConfig, MasteryObservation, MasteryState,
    MasteryStatus, Rating, ReviewObservation, ScheduledAction, SelectorConfig, StabilitySnapshot,
    TailFairnessCursor, VocabEvidenceEvent, VocabIngestionOutcome, VocabSelectionInput,
    partition_datasets_by_channel, select_vocab_action,
};

const DAY: i64 = 86_400;

#[test]
fn standalone_vocab_never_mutates_track_p_or_grants_durable_mastery() {
    let fsrs = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let mut dual = DualTrackIngestor::new();
    let mut mastery = MasteryState::new();
    let mcfg = MasteryConfig::default();
    let t0 = ClockTick::from_secs(1_700_000_000);
    let lp = "sym.lp.v.n5.lex_01";

    // Seed one contextual Track P review.
    let p_out = dual
        .ingest_production(
            &fsrs,
            &EvidenceEvent {
                opportunity_id: "opp_p_0".to_string(),
                lp_id: lp.to_string(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0,
            },
        )
        .unwrap();
    assert!(matches!(p_out, IngestionOutcome::Updated { .. }));
    let prod_before = dual.production_record(lp).unwrap().clone();
    let prod_bytes_before = serde_json::to_vec(&prod_before).unwrap();

    // Perform 100 standalone recalls over 365 days.
    let mut last_s90 = 0.0_f32;
    for i in 0..100_i64 {
        let tick = t0.add_secs((i + 1) * 3 * DAY);
        let res = dual
            .ingest_vocab(
                &fsrs,
                &VocabEvidenceEvent {
                    opportunity_id: format!("opp_v_{i}"),
                    lp_id: lp.to_string(),
                    kind: VocabEvidenceKind::VocabStandaloneRecall,
                    tick,
                },
            )
            .unwrap();
        match res {
            VocabIngestionOutcome::Updated {
                rating, outcome, ..
            } => {
                assert_eq!(rating, Rating::Good);
                last_s90 = outcome.s90_days;
            }
            other => panic!("expected Updated, got {other:?}"),
        }

        let status = mastery
            .record_for_channel(
                &mcfg,
                EvidenceChannel::VocabStandalone,
                &MasteryObservation {
                    opportunity_id: format!("opp_v_{i}"),
                    context_id: format!("ctx_v_{i}"),
                    is_intro_context: false,
                    kind: EvidenceKind::UnaidedCorrect,
                    tick,
                    delta_t_secs: 30 * DAY,
                },
                StabilitySnapshot::Fsrs {
                    s90_days: last_s90.max(100.0),
                    instantaneous_r: 0.99,
                },
            )
            .unwrap();
        assert_eq!(status, MasteryStatus::Learning);
    }

    // Track L progressed to high stability, while Track P is bit-for-bit identical.
    assert!(last_s90 > 30.0);
    let prod_after = dual.production_record(lp).unwrap();
    assert_eq!(serde_json::to_vec(prod_after).unwrap(), prod_bytes_before);
    assert_eq!(prod_after.raw_due_at, prod_before.raw_due_at);
    assert_eq!(prod_after.last_s90_days, prod_before.last_s90_days);
    assert_eq!(prod_after.review_count, 1);

    // Durable mastery remains strictly untouched.
    assert_eq!(mastery.status, MasteryStatus::Learning);
    assert!(!mastery.ever_achieved_durable);
    assert_eq!(mastery.unaided_correct_count, 0);
    assert!(mastery.distinct_non_intro_contexts.is_empty());
    assert!(mastery.last_snapshot.is_none());

    let vocab_rec = dual.standalone_record(lp).unwrap();
    assert_eq!(vocab_rec.review_count, 100);
    assert_eq!(vocab_rec.unaided_correct_count, 100);
}

#[test]
fn track_l_retry_immutability_channel_disjoint_dedup_and_non_evidence() {
    let fsrs = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let mut dual = DualTrackIngestor::new();
    let t0 = ClockTick::from_secs(1_700_000_000);
    let lp = "sym.lp.v.n5.lex_02";

    // Same opportunity_id in Track P and Track L must NOT collide.
    let p_res = dual
        .ingest_production(
            &fsrs,
            &EvidenceEvent {
                opportunity_id: "shared_opp_1".to_string(),
                lp_id: lp.to_string(),
                kind: EvidenceKind::UnaidedCorrect,
                tick: t0,
            },
        )
        .unwrap();
    assert!(matches!(p_res, IngestionOutcome::Updated { .. }));

    let v_err = dual
        .ingest_vocab(
            &fsrs,
            &VocabEvidenceEvent {
                opportunity_id: "shared_opp_1".to_string(),
                lp_id: lp.to_string(),
                kind: VocabEvidenceKind::VocabStandaloneError,
                tick: t0.add_secs(10),
            },
        )
        .unwrap();
    assert!(matches!(
        v_err,
        VocabIngestionOutcome::Updated {
            rating: Rating::Again,
            ..
        }
    ));

    // Retrying with Recall on same opportunity_id is rejected as Duplicate (no laundering).
    let v_dup = dual
        .ingest_vocab(
            &fsrs,
            &VocabEvidenceEvent {
                opportunity_id: "shared_opp_1".to_string(),
                lp_id: lp.to_string(),
                kind: VocabEvidenceKind::VocabStandaloneRecall,
                tick: t0.add_secs(20),
            },
        )
        .unwrap();
    assert_eq!(
        v_dup,
        VocabIngestionOutcome::Duplicate {
            first_kind: VocabEvidenceKind::VocabStandaloneError,
            ignored_kind: VocabEvidenceKind::VocabStandaloneRecall,
        }
    );
    assert_eq!(
        dual.seen_vocab_kind("shared_opp_1", lp),
        Some(VocabEvidenceKind::VocabStandaloneError)
    );
    assert_eq!(dual.standalone_record(lp).unwrap().unaided_error_count, 1);
    assert_eq!(dual.standalone_record(lp).unwrap().unaided_correct_count, 0);

    // Assisted / exposed / abstain never mutate Track L memory.
    let before = dual.standalone_record(lp).unwrap().clone();
    for (idx, kind) in [
        VocabEvidenceKind::VocabStandaloneAssisted,
        VocabEvidenceKind::VocabStandaloneExposed,
        VocabEvidenceKind::VocabStandaloneAbstain,
    ]
    .into_iter()
    .enumerate()
    {
        let out = dual
            .ingest_vocab(
                &fsrs,
                &VocabEvidenceEvent {
                    opportunity_id: format!("non_ev_{idx}"),
                    lp_id: lp.to_string(),
                    kind,
                    tick: t0.add_secs(100 + idx as i64),
                },
            )
            .unwrap();
        assert_eq!(out, VocabIngestionOutcome::IgnoredNonEvidence { kind });
    }
    assert_eq!(dual.standalone_record(lp).unwrap(), &before);
}

#[test]
fn bounded_coupling_combined_debt_tail_cursor_and_eval_partition() {
    let fsrs = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let cfg = SelectorConfig::default();
    let mut dual = DualTrackIngestor::new();
    let t0 = ClockTick::from_secs(1_700_000_000);
    let lp_a = "sym.lp.v.n5.a";
    let lp_b = "sym.lp.v.n5.b";

    // Two consecutive Track L lapses on lp_a trigger +0.15 * utility reinforcement hint.
    for i in 0..2_i64 {
        dual.ingest_vocab(
            &fsrs,
            &VocabEvidenceEvent {
                opportunity_id: format!("lapse_{i}"),
                lp_id: lp_a.to_string(),
                kind: VocabEvidenceKind::VocabStandaloneError,
                tick: t0.add_secs(i * DAY),
            },
        )
        .unwrap();
    }
    assert_eq!(dual.production_record(lp_a), None);
    assert!((dual.contextual_reinforcement_bonus(lp_a, 2.0) - 0.30).abs() < 1e-12);

    // Recent contextual pass on lp_b suppresses it in MixedInterleaved selection without Track L rating.
    dual.ingest_vocab(
        &fsrs,
        &VocabEvidenceEvent {
            opportunity_id: "vb_0".to_string(),
            lp_id: lp_b.to_string(),
            kind: VocabEvidenceKind::VocabStandaloneError,
            tick: t0,
        },
    )
    .unwrap();
    let vb_count_before = dual.standalone_record(lp_b).unwrap().review_count;
    dual.ingest_production(
        &fsrs,
        &EvidenceEvent {
            opportunity_id: "pb_0".to_string(),
            lp_id: lp_b.to_string(),
            kind: EvidenceKind::UnaidedCorrect,
            tick: t0.add_secs(100),
        },
    )
    .unwrap();
    let now = t0.add_secs(1_000);
    assert!(dual.is_suppressed_by_recent_production(lp_b, now));
    assert_eq!(
        dual.standalone_record(lp_b).unwrap().review_count,
        vb_count_before
    );

    // Combined 7-day debt sums both channels.
    let debt = dual
        .project_combined_7d_debt_minutes(&fsrs, now, 1.0, 12.0, DEFAULT_VOCAB_EXPECTED_ACTIVE_SECS)
        .unwrap();
    assert!(
        (debt.total_minutes - (debt.sentence_minutes + debt.vocab_standalone_minutes)).abs()
            < 1e-12
    );
    assert!(debt.vocab_standalone_minutes > 0.0);

    // Contextual TailFairnessCursor is returned untouched, and grammar candidates are filtered out.
    let cursor = TailFairnessCursor {
        deficit: 0.75,
        last_kind: Some(LpMacroKind::Grammar),
    };
    let rec_a = dual.standalone_record(lp_a).unwrap();
    let rec_b = dual.standalone_record(lp_b).unwrap();
    let active = [
        ActiveLp {
            lp_id: lp_a.to_string(),
            state: rec_a.state,
            last_review_at: rec_a.last_review_at,
            raw_due_at: t0.add_secs(500),
            next_eligible_at: t0.add_secs(500),
            utility: 1.0,
        },
        ActiveLp {
            lp_id: lp_b.to_string(),
            state: rec_b.state,
            last_review_at: rec_b.last_review_at,
            raw_due_at: t0.add_secs(500),
            next_eligible_at: t0.add_secs(500),
            utility: 10.0,
        },
    ];
    let new_cands = [CandidateNewLp {
        lp_id: "sym.lp.g.should_ignore".to_string(),
        macro_kind: LpMacroKind::Grammar,
        utility: 100.0,
        is_tail: true,
        unlocked_at: t0,
    }];
    let sel = select_vocab_action(
        &fsrs,
        &cfg,
        &dual,
        &VocabSelectionInput {
            now: t0.add_secs(2 * DAY),
            approved_vocab_count: 2,
            active_vocab_lps: &active,
            eligible_new_vocab_lps: &new_cands,
            combined_debt_budget: DebtBudget {
                projected_7d_debt_min: debt.total_minutes,
                daily_budget_min: 15.0,
                recent_lapse_rate: 0.1,
                new_base_override: Some(0),
            },
            combined_new_introduced_today: 0,
            suppress_recent_production: true,
            contextual_tail_cursor: cursor,
        },
    )
    .unwrap();
    assert_eq!(sel.contextual_tail_cursor, cursor);
    assert!(matches!(sel.action, ScheduledAction::DueReview { .. }));

    // When lp_b is within 24 h suppression window, lp_b is recorded in suppressed_by_recent_production.
    let sel_suppressed = select_vocab_action(
        &fsrs,
        &cfg,
        &dual,
        &VocabSelectionInput {
            now,
            approved_vocab_count: 2,
            active_vocab_lps: &active[1..],
            eligible_new_vocab_lps: &[],
            combined_debt_budget: DebtBudget {
                projected_7d_debt_min: 0.0,
                daily_budget_min: 15.0,
                recent_lapse_rate: 0.0,
                new_base_override: Some(0),
            },
            combined_new_introduced_today: 0,
            suppress_recent_production: true,
            contextual_tail_cursor: cursor,
        },
    )
    .unwrap();
    assert!(
        sel_suppressed
            .suppressed_by_recent_production
            .contains(lp_b)
    );

    // Offline eval partition cleanly separates Track P and Track L observations.
    let obs = vec![
        ChannelReviewObservation {
            channel: EvidenceChannel::SentenceProduction,
            observation: ReviewObservation {
                event_seq: 1,
                learner_id: "u1".to_string(),
                lp_id: LpId::new(lp_a).unwrap(),
                lp_kind: LpKind::LexemeSense,
                band: JlptBand::N5,
                is_rare_tail: false,
                tick: t0,
                rating: Rating::Again,
            },
        },
        ChannelReviewObservation {
            channel: EvidenceChannel::VocabStandalone,
            observation: ReviewObservation {
                event_seq: 2,
                learner_id: "u1".to_string(),
                lp_id: LpId::new(lp_a).unwrap(),
                lp_kind: LpKind::LexemeSense,
                band: JlptBand::N5,
                is_rare_tail: false,
                tick: t0.add_secs(DAY),
                rating: Rating::Good,
            },
        },
    ];
    let (ds_p, ds_l) = partition_datasets_by_channel(&obs).unwrap();
    assert_eq!(ds_p.prefixes.len(), 1);
    assert_eq!(ds_l.prefixes.len(), 1);
    assert!(!ds_p.metadata[0].recalled);
    assert!(ds_l.metadata[0].recalled);
}

#[test]
fn select_interleaved_vocab_enforces_cadence_turns_confusable_suppression_and_cursor() {
    use std::collections::{BTreeMap, BTreeSet};

    use kg_schedule::{
        ConfusableSiblingState, ConfusableStatus, DEFAULT_CONFUSABLE_SPACING_SECS,
        InterleaveConfig, InterleaveSkipReason, InterleaveVocabInput, VocabCadenceMeta,
        VocabConfusableGuard, select_interleaved_vocab_action,
    };

    let fsrs = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let scfg = SelectorConfig::default();
    let icfg = InterleaveConfig::default();
    let mut dual = DualTrackIngestor::new();
    let t0 = ClockTick::from_secs(1_700_000_000);
    let lp_a = "sym.lp.v.n5.a";
    let lp_b = "sym.lp.v.n5.b";
    let lp_sib = "sym.lp.v.n5.sib";

    let cursor = TailFairnessCursor {
        deficit: 0.65,
        last_kind: Some(LpMacroKind::Vocabulary),
    };
    let budget_ok = DebtBudget {
        projected_7d_debt_min: 1.0,
        daily_budget_min: 15.0,
        recent_lapse_rate: 0.05,
        new_base_override: None,
    };

    let cands = [CandidateNewLp {
        lp_id: lp_a.to_string(),
        macro_kind: LpMacroKind::Vocabulary,
        utility: 1.0,
        is_tail: false,
        unlocked_at: ClockTick::from_secs(0),
    }];
    let empty_cadence = BTreeMap::new();
    let empty_sibs = BTreeMap::new();

    // Turn 1 (0 sentences since last vocab) defers to contextual sentences.
    let turn1 = select_interleaved_vocab_action(
        &fsrs,
        &scfg,
        &icfg,
        &dual,
        &InterleaveVocabInput {
            selection: VocabSelectionInput {
                now: t0,
                approved_vocab_count: 1,
                active_vocab_lps: &[],
                eligible_new_vocab_lps: &cands,
                combined_debt_budget: budget_ok,
                combined_new_introduced_today: 0,
                suppress_recent_production: true,
                contextual_tail_cursor: cursor,
            },
            sentences_since_last_vocab: 0,
            total_turns_in_session: 0,
            last_deal_was_vocab: false,
            sentence_content_available: true,
            sentence_has_active_work: true,
            defer_early_consolidation_to_sentences: true,
            cadence_by_lp: &empty_cadence,
            sibling_states: &empty_sibs,
        },
    )
    .unwrap();
    assert!(!turn1.deal_vocab);
    assert_eq!(turn1.skip_reason, Some(InterleaveSkipReason::CadenceRatio));

    // Back-to-back vocab blocked when last_deal_was_vocab is true.
    let b2b = select_interleaved_vocab_action(
        &fsrs,
        &scfg,
        &icfg,
        &dual,
        &InterleaveVocabInput {
            selection: VocabSelectionInput {
                now: t0,
                approved_vocab_count: 1,
                active_vocab_lps: &[],
                eligible_new_vocab_lps: &cands,
                combined_debt_budget: budget_ok,
                combined_new_introduced_today: 0,
                suppress_recent_production: true,
                contextual_tail_cursor: cursor,
            },
            sentences_since_last_vocab: 2,
            total_turns_in_session: 3,
            last_deal_was_vocab: true,
            sentence_content_available: true,
            sentence_has_active_work: true,
            defer_early_consolidation_to_sentences: true,
            cadence_by_lp: &empty_cadence,
            sibling_states: &empty_sibs,
        },
    )
    .unwrap();
    assert!(!b2b.deal_vocab);
    assert_eq!(b2b.skip_reason, Some(InterleaveSkipReason::CadenceRatio));

    // >= 2 intervening turns required between standalone drills of the same LP.
    let mut cadence_turns = BTreeMap::new();
    cadence_turns.insert(
        lp_a.to_string(),
        VocabCadenceMeta {
            last_standalone_turn: Some(2),
            last_touched_at: Some(t0),
            confusable: VocabConfusableGuard::default(),
        },
    );
    let too_soon_turn = select_interleaved_vocab_action(
        &fsrs,
        &scfg,
        &icfg,
        &dual,
        &InterleaveVocabInput {
            selection: VocabSelectionInput {
                now: t0.add_secs(600),
                approved_vocab_count: 1,
                active_vocab_lps: &[],
                eligible_new_vocab_lps: &cands,
                combined_debt_budget: budget_ok,
                combined_new_introduced_today: 0,
                suppress_recent_production: true,
                contextual_tail_cursor: cursor,
            },
            sentences_since_last_vocab: 1,
            total_turns_in_session: 3, // only 1 intervening turn (turn 3)
            last_deal_was_vocab: false,
            sentence_content_available: true,
            sentence_has_active_work: true,
            defer_early_consolidation_to_sentences: true,
            cadence_by_lp: &cadence_turns,
            sibling_states: &empty_sibs,
        },
    )
    .unwrap();
    assert!(!too_soon_turn.deal_vocab);
    assert!(too_soon_turn.blocked_by_cadence.contains(lp_a));

    // Still blocked inside 120s cooldown even after 2 intervening turns.
    let too_soon_time = select_interleaved_vocab_action(
        &fsrs,
        &scfg,
        &icfg,
        &dual,
        &InterleaveVocabInput {
            selection: VocabSelectionInput {
                now: t0.add_secs(60),
                approved_vocab_count: 1,
                active_vocab_lps: &[],
                eligible_new_vocab_lps: &cands,
                combined_debt_budget: budget_ok,
                combined_new_introduced_today: 0,
                suppress_recent_production: true,
                contextual_tail_cursor: cursor,
            },
            sentences_since_last_vocab: 2,
            total_turns_in_session: 4, // 2 intervening turns (3 and 4)
            last_deal_was_vocab: false,
            sentence_content_available: true,
            sentence_has_active_work: true,
            defer_early_consolidation_to_sentences: true,
            cadence_by_lp: &cadence_turns,
            sibling_states: &empty_sibs,
        },
    )
    .unwrap();
    assert!(!too_soon_time.deal_vocab);
    assert!(too_soon_time.blocked_by_cadence.contains(lp_a));

    // Recent contextual UnaidedCorrect suppresses even newly eligible Track L candidates.
    dual.ingest_production(
        &fsrs,
        &EvidenceEvent {
            opportunity_id: "p_a_1".to_string(),
            lp_id: lp_a.to_string(),
            kind: EvidenceKind::UnaidedCorrect,
            tick: t0,
        },
    )
    .unwrap();
    let suppressed_new = select_interleaved_vocab_action(
        &fsrs,
        &scfg,
        &icfg,
        &dual,
        &InterleaveVocabInput {
            selection: VocabSelectionInput {
                now: t0.add_secs(12 * 3_600),
                approved_vocab_count: 1,
                active_vocab_lps: &[],
                eligible_new_vocab_lps: &cands,
                combined_debt_budget: budget_ok,
                combined_new_introduced_today: 0,
                suppress_recent_production: true,
                contextual_tail_cursor: cursor,
            },
            sentences_since_last_vocab: 2,
            total_turns_in_session: 4,
            last_deal_was_vocab: false,
            sentence_content_available: true,
            sentence_has_active_work: true,
            defer_early_consolidation_to_sentences: true,
            cadence_by_lp: &empty_cadence,
            sibling_states: &empty_sibs,
        },
    )
    .unwrap();
    assert!(!suppressed_new.deal_vocab);
    assert!(
        suppressed_new
            .selection
            .as_ref()
            .unwrap()
            .suppressed_by_recent_production
            .contains(lp_a)
    );
    assert_eq!(
        suppressed_new
            .selection
            .as_ref()
            .unwrap()
            .contextual_tail_cursor,
        cursor
    );

    // 48h ConfusableLink spacing blocks fragile sibling within 48h and allows after 48h.
    let mut cadence_conf = BTreeMap::new();
    cadence_conf.insert(
        lp_b.to_string(),
        VocabCadenceMeta {
            last_standalone_turn: None,
            last_touched_at: None,
            confusable: VocabConfusableGuard {
                sibling_lp_ids: BTreeSet::from([lp_sib.to_string()]),
                is_contrast_disambiguation: false,
                self_delayed_recalls: 0,
            },
        },
    );
    let mut sib_states = BTreeMap::new();
    sib_states.insert(
        lp_sib.to_string(),
        ConfusableSiblingState {
            status: ConfusableStatus::Lapsed,
            last_seen_at: Some(t0),
            delayed_unaided_correct: 0,
        },
    );
    let cands_b = [CandidateNewLp {
        lp_id: lp_b.to_string(),
        macro_kind: LpMacroKind::Vocabulary,
        utility: 1.0,
        is_tail: false,
        unlocked_at: ClockTick::from_secs(0),
    }];
    let conf_blocked = select_interleaved_vocab_action(
        &fsrs,
        &scfg,
        &icfg,
        &dual,
        &InterleaveVocabInput {
            selection: VocabSelectionInput {
                now: t0.add_secs(DEFAULT_CONFUSABLE_SPACING_SECS - 1),
                approved_vocab_count: 1,
                active_vocab_lps: &[],
                eligible_new_vocab_lps: &cands_b,
                combined_debt_budget: budget_ok,
                combined_new_introduced_today: 0,
                suppress_recent_production: true,
                contextual_tail_cursor: cursor,
            },
            sentences_since_last_vocab: 1,
            total_turns_in_session: 1,
            last_deal_was_vocab: false,
            sentence_content_available: true,
            sentence_has_active_work: true,
            defer_early_consolidation_to_sentences: true,
            cadence_by_lp: &cadence_conf,
            sibling_states: &sib_states,
        },
    )
    .unwrap();
    assert!(!conf_blocked.deal_vocab);
    assert!(conf_blocked.blocked_by_confusable.contains(lp_b));

    let conf_clear = select_interleaved_vocab_action(
        &fsrs,
        &scfg,
        &icfg,
        &dual,
        &InterleaveVocabInput {
            selection: VocabSelectionInput {
                now: t0.add_secs(DEFAULT_CONFUSABLE_SPACING_SECS),
                approved_vocab_count: 1,
                active_vocab_lps: &[],
                eligible_new_vocab_lps: &cands_b,
                combined_debt_budget: budget_ok,
                combined_new_introduced_today: 0,
                suppress_recent_production: true,
                contextual_tail_cursor: cursor,
            },
            sentences_since_last_vocab: 1,
            total_turns_in_session: 1,
            last_deal_was_vocab: false,
            sentence_content_available: true,
            sentence_has_active_work: true,
            defer_early_consolidation_to_sentences: true,
            cadence_by_lp: &cadence_conf,
            sibling_states: &sib_states,
        },
    )
    .unwrap();
    assert!(conf_clear.deal_vocab);
    assert_eq!(
        conf_clear.selection.as_ref().unwrap().action,
        ScheduledAction::IntroduceNew {
            lp_id: lp_b.to_string(),
            macro_kind: LpMacroKind::Vocabulary,
            is_tail: false,
            tail_reserved: false,
            stop_cue: false,
        }
    );

    // High debt (`n_new_cap == 0`) blocks new Track L introduction and defers EarlyConsolidation.
    let high_debt = DebtBudget {
        projected_7d_debt_min: 1_000.0,
        daily_budget_min: 15.0,
        recent_lapse_rate: 0.35,
        new_base_override: None,
    };
    let debt_blocked = select_interleaved_vocab_action(
        &fsrs,
        &scfg,
        &icfg,
        &dual,
        &InterleaveVocabInput {
            selection: VocabSelectionInput {
                now: t0.add_secs(DEFAULT_CONFUSABLE_SPACING_SECS),
                approved_vocab_count: 1,
                active_vocab_lps: &[],
                eligible_new_vocab_lps: &cands_b,
                combined_debt_budget: high_debt,
                combined_new_introduced_today: 0,
                suppress_recent_production: true,
                contextual_tail_cursor: cursor,
            },
            sentences_since_last_vocab: 3,
            total_turns_in_session: 5,
            last_deal_was_vocab: false,
            sentence_content_available: true,
            sentence_has_active_work: true,
            defer_early_consolidation_to_sentences: true,
            cadence_by_lp: &empty_cadence,
            sibling_states: &empty_sibs,
        },
    )
    .unwrap();
    assert!(!debt_blocked.deal_vocab);
    assert_eq!(
        debt_blocked.skip_reason,
        Some(InterleaveSkipReason::EarlyConsolidationDeferred)
    );
    assert_eq!(debt_blocked.selection.as_ref().unwrap().damping.new_cap, 0);
}

#[test]
fn early_consolidation_sentences_never_starve_due_vocab_or_bypass_confusable_guard() {
    use std::collections::{BTreeMap, BTreeSet};

    use kg_schedule::{
        ConfusableSiblingState, ConfusableStatus, DEFAULT_CONFUSABLE_SPACING_SECS,
        DEFAULT_T_MIN_SAME_DAY_SECS, InterleaveConfig, InterleaveSkipReason, InterleaveVocabInput,
        VocabCadenceMeta, VocabConfusableGuard, confusable_spacing_until,
        select_interleaved_vocab_action,
    };

    let fsrs = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let scfg = SelectorConfig::default();
    let icfg = InterleaveConfig::default();
    let mut dual = DualTrackIngestor::new();
    let t0 = ClockTick::from_secs(1_700_000_000);
    let lp_due = "sym.lp.v.n5.due";
    let lp_sib = "sym.lp.v.n5.sib";

    dual.ingest_vocab(
        &fsrs,
        &VocabEvidenceEvent {
            opportunity_id: "v_due_0".to_string(),
            lp_id: lp_due.to_string(),
            kind: VocabEvidenceKind::VocabStandaloneRecall,
            tick: t0,
        },
    )
    .unwrap();
    let rec = dual.standalone_record(lp_due).unwrap();
    let now_due = rec.raw_due_at.add_secs(600);
    let active = [ActiveLp {
        lp_id: lp_due.to_string(),
        state: rec.state,
        last_review_at: rec.last_review_at,
        raw_due_at: rec.raw_due_at,
        next_eligible_at: rec.next_eligible_at,
        utility: 1.0,
    }];
    let budget_capped = DebtBudget {
        projected_7d_debt_min: 1.0,
        daily_budget_min: 15.0,
        recent_lapse_rate: 0.05,
        new_base_override: Some(0),
    };
    let cursor = TailFairnessCursor::new();

    // 1. When sentences only have EarlyConsolidation (`sentence_has_active_work = false`),
    //    due vocab must still be dealt even with `last_deal_was_vocab = true` and `< 2`
    //    intervening session turns (once `t_min_same_day_secs` has elapsed).
    let mut cadence_due = BTreeMap::new();
    cadence_due.insert(
        lp_due.to_string(),
        VocabCadenceMeta {
            last_standalone_turn: Some(5),
            last_touched_at: Some(
                now_due.add_secs(-(DEFAULT_T_MIN_SAME_DAY_SECS + 10)),
            ),
            confusable: VocabConfusableGuard::default(),
        },
    );
    let due_decision = select_interleaved_vocab_action(
        &fsrs,
        &scfg,
        &icfg,
        &dual,
        &InterleaveVocabInput {
            selection: VocabSelectionInput {
                now: now_due,
                approved_vocab_count: 1,
                active_vocab_lps: &active,
                eligible_new_vocab_lps: &[],
                combined_debt_budget: budget_capped,
                combined_new_introduced_today: 0,
                suppress_recent_production: true,
                contextual_tail_cursor: cursor,
            },
            sentences_since_last_vocab: 0,
            total_turns_in_session: 5,
            last_deal_was_vocab: true,
            sentence_content_available: true,
            sentence_has_active_work: false,
            defer_early_consolidation_to_sentences: true,
            cadence_by_lp: &cadence_due,
            sibling_states: &BTreeMap::new(),
        },
    )
    .unwrap();
    assert!(due_decision.deal_vocab);
    assert_eq!(
        due_decision.selection.as_ref().unwrap().action,
        ScheduledAction::DueReview {
            lp_id: lp_due.to_string(),
            backlog_recovery: false,
            stop_cue: false,
        }
    );

    // 2. When the only due vocab is blocked by 48h confusable spacing and sentences exist
    //    (`sentence_content_available = true`, even if `sentence_has_active_work = false`),
    //    `confusable_spacing_until` reports the exact unblock tick and interleaving returns
    //    `NoEligibleVocab` instead of bypassing confusable spacing.
    let sib_seen = now_due.add_secs(-3600);
    let guard = VocabConfusableGuard {
        sibling_lp_ids: BTreeSet::from([lp_sib.to_string()]),
        is_contrast_disambiguation: false,
        self_delayed_recalls: 0,
    };
    let mut sib_states = BTreeMap::new();
    sib_states.insert(
        lp_sib.to_string(),
        ConfusableSiblingState {
            status: ConfusableStatus::Lapsed,
            last_seen_at: Some(sib_seen),
            delayed_unaided_correct: 0,
        },
    );
    assert_eq!(
        confusable_spacing_until(&icfg, &guard, &sib_states),
        Some(sib_seen.add_secs(DEFAULT_CONFUSABLE_SPACING_SECS))
    );

    let mut cadence_conf = BTreeMap::new();
    cadence_conf.insert(
        lp_due.to_string(),
        VocabCadenceMeta {
            last_standalone_turn: None,
            last_touched_at: Some(t0),
            confusable: guard,
        },
    );
    let blocked = select_interleaved_vocab_action(
        &fsrs,
        &scfg,
        &icfg,
        &dual,
        &InterleaveVocabInput {
            selection: VocabSelectionInput {
                now: now_due,
                approved_vocab_count: 1,
                active_vocab_lps: &active,
                eligible_new_vocab_lps: &[],
                combined_debt_budget: budget_capped,
                combined_new_introduced_today: 0,
                suppress_recent_production: true,
                contextual_tail_cursor: cursor,
            },
            sentences_since_last_vocab: 2,
            total_turns_in_session: 5,
            last_deal_was_vocab: false,
            sentence_content_available: true,
            sentence_has_active_work: false,
            defer_early_consolidation_to_sentences: true,
            cadence_by_lp: &cadence_conf,
            sibling_states: &sib_states,
        },
    )
    .unwrap();
    assert!(!blocked.deal_vocab);
    assert_eq!(blocked.skip_reason, Some(InterleaveSkipReason::NoEligibleVocab));
    assert!(blocked.blocked_by_confusable.contains(lp_due));
}
