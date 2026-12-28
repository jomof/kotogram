use std::collections::BTreeMap;

use kg_contracts::EvidenceChannel;
use kg_schedule::{
    ClockTick, DEFAULT_DESIRED_RETENTION, DualTrackIngestor, EvidenceEvent, EvidenceKind, Fsrs7,
    MasteryConfig, MasteryObservation, MasteryState, MasteryStatus, NeighborRecheckCandidate,
    PLACEMENT_NEIGHBOR_RECHECK_MAX, PlacementEvidenceKind, PlacementLineageOp, Rating,
    ScheduleEvidenceChannel, Scheduler, StabilitySnapshot, apply_placement_lineage,
    assign_staggered_placement_targets, build_placed_lp_record, select_neighbor_rechecks,
};

const DAY_SECS: i64 = 86_400;

#[test]
fn placement_channel_never_grants_durable_mastery_or_pollutes_organic_records() {
    let cfg = MasteryConfig::default();
    let t0 = ClockTick::from_secs(1_700_000_000);
    let mut mastery = MasteryState::new();
    let snap = StabilitySnapshot::Fsrs {
        s90_days: 35.0,
        instantaneous_r: 0.99,
    };

    for i in 0..5 {
        let obs = MasteryObservation {
            opportunity_id: format!("pl_opp_{i}"),
            context_id: format!("ctx_{i}"),
            is_intro_context: false,
            kind: EvidenceKind::UnaidedCorrect,
            tick: t0.add_secs(i * 7 * DAY_SECS),
            delta_t_secs: i * 7 * DAY_SECS,
        };
        let status = mastery
            .record_for_schedule_channel(&cfg, ScheduleEvidenceChannel::Placement, &obs, snap)
            .unwrap();
        assert_eq!(status, MasteryStatus::Learning);
        assert_eq!(mastery.unaided_correct_count, 0);
        assert!(!mastery.ever_achieved_durable);
    }

    // Confirm organic SentenceProduction still requires >= 3 delayed multi-context events.
    let s1 = MasteryObservation {
        opportunity_id: "org_1".to_owned(),
        context_id: "ctx_a".to_owned(),
        is_intro_context: false,
        kind: EvidenceKind::UnaidedCorrect,
        tick: t0,
        delta_t_secs: 0,
    };
    assert_eq!(
        mastery
            .record_for_channel(&cfg, EvidenceChannel::SentenceProduction, &s1, snap)
            .unwrap(),
        MasteryStatus::Learning
    );
    let s2 = MasteryObservation {
        opportunity_id: "org_2".to_owned(),
        context_id: "ctx_b".to_owned(),
        is_intro_context: false,
        kind: EvidenceKind::UnaidedCorrect,
        tick: t0.add_secs(7 * DAY_SECS),
        delta_t_secs: 7 * DAY_SECS,
    };
    assert_eq!(
        mastery
            .record_for_channel(&cfg, EvidenceChannel::SentenceProduction, &s2, snap)
            .unwrap(),
        MasteryStatus::Learning
    );
    let s3 = MasteryObservation {
        opportunity_id: "org_3".to_owned(),
        context_id: "ctx_b".to_owned(),
        is_intro_context: false,
        kind: EvidenceKind::UnaidedCorrect,
        tick: t0.add_secs(14 * DAY_SECS),
        delta_t_secs: 7 * DAY_SECS,
    };
    assert_eq!(
        mastery
            .record_for_channel(&cfg, EvidenceChannel::SentenceProduction, &s3, snap)
            .unwrap(),
        MasteryStatus::Durable
    );
}

#[test]
fn staggered_fsrs7_records_preserve_r1h_collapse_on_again_and_zero_day1_debt() {
    let sched = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let t0 = ClockTick::from_secs(1_700_000_000);

    let direct = vec![
        (
            "lp:g.direct".to_owned(),
            PlacementEvidenceKind::PlacementDirectPass,
        ),
        (
            "lp:v.direct".to_owned(),
            PlacementEvidenceKind::PlacementVocabPass,
        ),
    ];
    let dag = vec!["lp:g.dag".to_owned()];
    let stratum: Vec<String> = (0..140).map(|i| format!("lp:g.s{i:03}")).collect();

    let targets = assign_staggered_placement_targets(101, &direct, &dag, &stratum);
    assert_eq!(targets.len(), 143);

    let mut dual = DualTrackIngestor::new();
    // Pre-existing organic LP must never be overwritten by placement ("organic wins").
    dual.ingest_production(
        &sched,
        &EvidenceEvent {
            opportunity_id: "org:pre".to_owned(),
            lp_id: "lp:g.s000".to_owned(),
            kind: EvidenceKind::UnaidedCorrect,
            tick: t0,
        },
    )
    .unwrap();
    let pre_org_s90 = dual.production_record("lp:g.s000").unwrap().last_s90_days;

    for target in &targets {
        let rec = build_placed_lp_record(&sched, target.tier, target.target_s90_days, t0).unwrap();
        assert_eq!(rec.review_count, 0);
        assert_eq!(rec.unaided_error_count, 0);
        let r_1h = sched
            .current_retrievability(&rec.state, 1.0 / 24.0)
            .unwrap();
        let min_r_1h = match target.tier {
            PlacementEvidenceKind::PlacementDirectPass
            | PlacementEvidenceKind::PlacementVocabPass => 0.991,
            PlacementEvidenceKind::PlacementDagCredit => 0.989,
            PlacementEvidenceKind::PlacementStratumCredit if target.target_s90_days >= 14.0 => {
                0.985
            }
            _ => 0.980,
        };
        assert!(
            r_1h >= min_r_1h,
            "lp {} (s90={}) r_1h={r_1h} < {min_r_1h}",
            target.lp_id,
            target.target_s90_days
        );

        let again = sched
            .schedule(Some(&rec.state), Rating::Again, 1.0, t0.add_secs(DAY_SECS))
            .unwrap();
        assert!(
            again.s90_days < 0.15,
            "lp {} +Again s90={} should collapse",
            target.lp_id,
            again.s90_days
        );

        let _ = dual.seed_placement_production(&target.lp_id, rec);
    }

    assert_eq!(
        dual.production_record("lp:g.s000").unwrap().last_s90_days,
        pre_org_s90,
        "placement must never overwrite existing organic memory"
    );

    // Day-1 projected 7-day debt from placed items must be 0.0 min (due >= 10d > 7d)
    // except the single pre-existing organic LP (`lp:g.s000`) which had review_count == 1.
    let mut placed_only = DualTrackIngestor::new();
    for target in targets.iter().take(50) {
        let rec = build_placed_lp_record(&sched, target.tier, target.target_s90_days, t0).unwrap();
        assert!(placed_only.seed_placement_production(&target.lp_id, rec));
    }
    let debt = placed_only
        .project_combined_7d_debt_minutes(&sched, t0, 1.0, 24.0, 5.0)
        .unwrap();
    assert_eq!(debt.total_minutes, 0.0);
}

#[test]
fn bounded_neighbor_recheck_pulls_at_most_three_same_domain_band_stratum_items() {
    let t0 = ClockTick::from_secs(1_700_000_000);
    let cands = vec![
        NeighborRecheckCandidate {
            lp_id: "lp:g.a".to_owned(),
            domain_key: 0,
            band_rank: 1,
            tier: PlacementEvidenceKind::PlacementStratumCredit,
            verified: false,
            raw_due_at: t0.add_secs(21 * DAY_SECS),
        },
        NeighborRecheckCandidate {
            lp_id: "lp:g.b".to_owned(),
            domain_key: 0,
            band_rank: 1,
            tier: PlacementEvidenceKind::PlacementStratumCredit,
            verified: true, // skipped: already verified
            raw_due_at: t0.add_secs(21 * DAY_SECS),
        },
        NeighborRecheckCandidate {
            lp_id: "lp:g.c".to_owned(),
            domain_key: 0,
            band_rank: 1,
            tier: PlacementEvidenceKind::PlacementDagCredit, // skipped: not StratumCredit
            verified: false,
            raw_due_at: t0.add_secs(21 * DAY_SECS),
        },
        NeighborRecheckCandidate {
            lp_id: "lp:g.d".to_owned(),
            domain_key: 0,
            band_rank: 2, // skipped: different band
            tier: PlacementEvidenceKind::PlacementStratumCredit,
            verified: false,
            raw_due_at: t0.add_secs(21 * DAY_SECS),
        },
        NeighborRecheckCandidate {
            lp_id: "lp:g.e".to_owned(),
            domain_key: 0,
            band_rank: 1,
            tier: PlacementEvidenceKind::PlacementStratumCredit,
            verified: false,
            raw_due_at: t0.add_secs(15 * DAY_SECS),
        },
        NeighborRecheckCandidate {
            lp_id: "lp:g.f".to_owned(),
            domain_key: 0,
            band_rank: 1,
            tier: PlacementEvidenceKind::PlacementStratumCredit,
            verified: false,
            raw_due_at: t0.add_secs(31 * DAY_SECS),
        },
        NeighborRecheckCandidate {
            lp_id: "lp:g.g".to_owned(),
            domain_key: 0,
            band_rank: 1,
            tier: PlacementEvidenceKind::PlacementStratumCredit,
            verified: false,
            raw_due_at: t0.add_secs(41 * DAY_SECS),
        },
    ];

    let pulls = select_neighbor_rechecks(t0.add_secs(DAY_SECS), 0, 1, &cands);
    assert_eq!(pulls.len(), PLACEMENT_NEIGHBOR_RECHECK_MAX);
    assert_eq!(
        pulls.iter().map(|p| p.lp_id.as_str()).collect::<Vec<_>>(),
        vec!["lp:g.a", "lp:g.e", "lp:g.f"]
    );
    // For lp:g.a: due=21d, now=1d -> remaining=20d -> halfway = 1d + 10d = 11d
    assert_eq!(pulls[0].new_raw_due_at, t0.add_secs(11 * DAY_SECS));
}

#[test]
fn edition_lineage_splits_merges_and_retires_placed_records_conservatively() {
    let sched = Fsrs7::new(DEFAULT_DESIRED_RETENTION).unwrap();
    let t0 = ClockTick::from_secs(1_700_000_000);
    let mut placed = BTreeMap::new();
    placed.insert(
        "lp:split_direct".to_owned(),
        (
            PlacementEvidenceKind::PlacementDirectPass,
            build_placed_lp_record(&sched, PlacementEvidenceKind::PlacementDirectPass, 34.0, t0)
                .unwrap(),
        ),
    );
    placed.insert(
        "lp:split_stratum".to_owned(),
        (
            PlacementEvidenceKind::PlacementStratumCredit,
            build_placed_lp_record(
                &sched,
                PlacementEvidenceKind::PlacementStratumCredit,
                22.0,
                t0,
            )
            .unwrap(),
        ),
    );
    placed.insert(
        "lp:merge_a".to_owned(),
        (
            PlacementEvidenceKind::PlacementDirectPass,
            build_placed_lp_record(&sched, PlacementEvidenceKind::PlacementDirectPass, 38.0, t0)
                .unwrap(),
        ),
    );
    placed.insert(
        "lp:merge_b".to_owned(),
        (
            PlacementEvidenceKind::PlacementDagCredit,
            build_placed_lp_record(&sched, PlacementEvidenceKind::PlacementDagCredit, 20.0, t0)
                .unwrap(),
        ),
    );
    placed.insert(
        "lp:retire".to_owned(),
        (
            PlacementEvidenceKind::PlacementStratumCredit,
            build_placed_lp_record(
                &sched,
                PlacementEvidenceKind::PlacementStratumCredit,
                18.0,
                t0,
            )
            .unwrap(),
        ),
    );

    let migrated = apply_placement_lineage(
        &placed,
        &[
            PlacementLineageOp::Split {
                parent: "lp:split_direct".to_owned(),
                span_matched_child: Some("lp:split_direct_c1".to_owned()),
            },
            PlacementLineageOp::Split {
                parent: "lp:split_stratum".to_owned(),
                span_matched_child: Some("lp:split_stratum_c1".to_owned()),
            },
            PlacementLineageOp::Merge {
                parents: vec!["lp:merge_a".to_owned(), "lp:merge_b".to_owned()],
                target: "lp:merged".to_owned(),
            },
            PlacementLineageOp::Retire {
                lp_id: "lp:retire".to_owned(),
            },
        ],
    );

    assert!(migrated.contains_key("lp:split_direct_c1"));
    assert!(!migrated.contains_key("lp:split_stratum_c1"));
    assert!(!migrated.contains_key("lp:retire"));
    let merged = migrated.get("lp:merged").expect("merged entry");
    assert!((merged.1.last_s90_days - 20.0).abs() < 0.05);
}
