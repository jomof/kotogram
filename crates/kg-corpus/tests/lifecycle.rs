use kg_corpus::{
    AuthorModelClass, ContentOrigin, CorpusError, CorpusHealth, CorpusService, CorpusSnapshot,
    DataRightsTag, DeploymentMode, DraftCandidate, DraftId, DraftState, EditionId, FallbackReason,
    Formality, HoldoutEntry, HoldoutWall, LinguisticValidity, LpId, LpSpanBinding, NoveltyHistory,
    PoolKind, RejectionReason, RelaxationApplied, ReviewChecklist, SelectionOutcome,
    SentenceConstraints, SentenceId, SnapshotPolicy, SpanRole, TextSpan, TicketStatus,
    WeightedDueLp,
};
use std::collections::BTreeSet;

fn edition() -> EditionId {
    EditionId::new("unratified-symbolic-smoke")
}

fn lp(id: &str) -> LpId {
    LpId::new(id)
}

fn set_lps(ids: &[&str]) -> BTreeSet<LpId> {
    ids.iter().map(|s| lp(s)).collect()
}

fn sym_draft(
    draft_id: &str,
    sentence_id: &str,
    ticket_id: Option<kg_corpus::TicketId>,
    surface: &str,
    anchors: &[&str],
    bindings: Vec<LpSpanBinding>,
    formality: Formality,
) -> DraftCandidate {
    DraftCandidate {
        draft_id: DraftId::new(draft_id),
        ticket_id,
        sentence_id: SentenceId::new(sentence_id),
        edition: edition(),
        pool: PoolKind::LiveTraining,
        surface: surface.to_string(),
        anchor_lps: set_lps(anchors),
        lp_bindings: bindings,
        formality,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::SymbolicFixture {
            author_id: "fixture-author".to_string(),
        },
        rights: DataRightsTag::SymbolicFixtureOnly,
    }
}

fn span_of(surface: &str, needle: &str, role: SpanRole) -> TextSpan {
    let start = surface
        .find(needle)
        .unwrap_or_else(|| panic!("needle `{needle}` not found in `{surface}`"));
    TextSpan::new(start, start + needle.len(), role)
}

fn binding(id: &str, spans: Vec<TextSpan>, required: bool) -> LpSpanBinding {
    LpSpanBinding {
        lp_id: lp(id),
        spans,
        required,
    }
}

#[test]
fn lifecycle_empty_miss_ticket_reject_approve_promote_reuse() {
    let snapshot_v0 = CorpusSnapshot::empty(edition(), SnapshotPolicy::AllowSymbolicFixtures);
    let mut service = CorpusService::new(
        snapshot_v0,
        HoldoutWall::new(),
        DeploymentMode::BootstrapGrowth,
    )
    .expect("empty snapshot valid");

    // Hold an immutable reference to v0 to prove staging never mutates it.
    let v0_handle = service.snapshot();
    assert_eq!(v0_handle.version(), 0);
    assert!(v0_handle.is_empty());

    let anchor = lp("lp.grammar.discontinuous_sym");
    let support = set_lps(&["lp.lex.sym_noun", "lp.lex.sym_verb"]);
    let forbidden = set_lps(&["lp.grammar.untaught_n1"]);
    let mut constraints = SentenceConstraints::with_formality(Formality::Formal);
    constraints.require_discontinuous_anchor = true;
    let mut novelty = NoveltyHistory::new();

    // 1. EMPTY -> MISS -> TICKET
    let outcome1 = service
        .select_or_request(&anchor, &[], &support, &forbidden, &constraints, &novelty)
        .expect("select succeeds");
    let ticket_id = match outcome1 {
        SelectionOutcome::Miss {
            ticket,
            ticket_created,
            fallback,
            corpus_health,
        } => {
            assert!(ticket_created);
            assert_eq!(ticket.demand_count, 1);
            assert_eq!(ticket.status, TicketStatus::Open);
            assert!(fallback.is_none());
            assert!(matches!(corpus_health, CorpusHealth::EmptyBootstrap { .. }));
            ticket.id
        }
        other => panic!("expected Miss on empty bootstrap, got {other:?}"),
    };

    // 2. SUBMIT BAD DRAFT -> REJECT -> QUARANTINE (live snapshot remains empty v0)
    let bad_surface = "〔SYM:PART_A〕 〔SYM:NOUN〕";
    let bad_draft = sym_draft(
        "draft-bad-1",
        "sent-bad-1",
        Some(ticket_id.clone()),
        bad_surface,
        &["lp.grammar.discontinuous_sym"],
        vec![
            binding(
                "lp.grammar.discontinuous_sym",
                vec![span_of(
                    bad_surface,
                    "〔SYM:PART_A〕",
                    SpanRole::AnchorPrimary,
                )],
                true,
            ),
            binding(
                "lp.lex.sym_noun",
                vec![span_of(
                    bad_surface,
                    "〔SYM:NOUN〕",
                    SpanRole::RequiredSupport,
                )],
                true,
            ),
        ],
        Formality::Formal,
    );
    let bad_id = service.submit_draft(bad_draft).expect("draft submitted");
    assert_eq!(
        service.ticket_queue().get(&ticket_id).unwrap().status,
        TicketStatus::InStaging {
            draft_ids: vec![bad_id.clone()]
        }
    );

    service
        .reject_draft(
            &bad_id,
            "independent-reviewer-1",
            vec![RejectionReason::ReviewerRejected {
                note: "missing second discontinuous anchor segment".to_string(),
            }],
        )
        .expect("reject succeeds");
    assert_eq!(service.staging_queue().quarantined_count(), 1);
    assert_eq!(
        service.ticket_queue().get(&ticket_id).unwrap().status,
        TicketStatus::Open
    );

    // Promote does nothing because 0 drafts are approved; snapshot stays v0.
    let noop_report = service.promote_staged().expect("noop promote");
    assert_eq!(noop_report.new_version, 0);
    assert!(noop_report.promoted_sentence_ids.is_empty());
    assert_eq!(service.snapshot().digest(), v0_handle.digest());

    // Subsequent miss deduplicates to the exact same open ticket.
    let outcome2 = service
        .select_or_request(&anchor, &[], &support, &forbidden, &constraints, &novelty)
        .expect("select succeeds");
    match outcome2 {
        SelectionOutcome::Miss {
            ticket,
            ticket_created,
            ..
        } => {
            assert_eq!(ticket.id, ticket_id);
            assert!(!ticket_created);
            assert_eq!(ticket.demand_count, 2);
        }
        other => panic!("expected deduplicated Miss, got {other:?}"),
    }

    // 3. SUBMIT VALID DISCONTINUOUS DRAFT -> APPROVE -> PROMOTE -> NEW IMMUTABLE SNAPSHOT v1
    let good_surface = "〔SYM:PART_A〕 〔SYM:NOUN〕 〔SYM:PART_B〕";
    let good_draft = sym_draft(
        "draft-good-2",
        "sent-good-1",
        Some(ticket_id.clone()),
        good_surface,
        &["lp.grammar.discontinuous_sym"],
        vec![
            binding(
                "lp.grammar.discontinuous_sym",
                vec![
                    span_of(
                        good_surface,
                        "〔SYM:PART_A〕",
                        SpanRole::AnchorDiscontinuousPart,
                    ),
                    span_of(
                        good_surface,
                        "〔SYM:PART_B〕",
                        SpanRole::AnchorDiscontinuousPart,
                    ),
                ],
                true,
            ),
            binding(
                "lp.lex.sym_noun",
                vec![span_of(
                    good_surface,
                    "〔SYM:NOUN〕",
                    SpanRole::RequiredSupport,
                )],
                true,
            ),
        ],
        Formality::Formal,
    );
    let good_id = service.submit_draft(good_draft).expect("submit good draft");
    service
        .approve_draft(
            &good_id,
            "independent-reviewer-1",
            ReviewChecklist::all_passed(),
        )
        .expect("approve succeeds");

    // Snapshot is STILL immutable v0 before single-publisher promotion!
    assert_eq!(service.snapshot().version(), 0);
    assert!(service.snapshot().is_empty());

    let promo = service.promote_staged().expect("promote succeeds");
    assert_eq!(promo.previous_version, 0);
    assert_eq!(promo.new_version, 1);
    assert_eq!(
        promo.promoted_sentence_ids,
        vec![SentenceId::new("sent-good-1")]
    );
    assert_eq!(promo.fulfilled_ticket_ids, vec![ticket_id.clone()]);
    assert_ne!(promo.new_digest, *v0_handle.digest());

    // Old v0 handle was NEVER mutated.
    assert_eq!(v0_handle.version(), 0);
    assert!(v0_handle.is_empty());
    assert_eq!(service.snapshot().version(), 1);
    assert_eq!(service.snapshot().len(), 1);
    assert_eq!(
        service.ticket_queue().get(&ticket_id).unwrap().status,
        TicketStatus::Fulfilled {
            sentence_id: SentenceId::new("sent-good-1"),
            promoted_version: 1,
        }
    );

    // 4. HIT + SPAN PROOF + REUSE
    let hit1 = service
        .select_or_request(&anchor, &[], &support, &forbidden, &constraints, &novelty)
        .expect("select succeeds");
    let matched_id = match hit1 {
        SelectionOutcome::Hit {
            matched,
            corpus_health,
        } => {
            assert_eq!(matched.relaxation, RelaxationApplied::None);
            assert_eq!(matched.span_proof.anchor_lp, anchor);
            assert_eq!(matched.span_proof.anchor_spans.len(), 2);
            assert_eq!(
                &matched.sentence.surface[matched.span_proof.anchor_spans[0].start_byte
                    ..matched.span_proof.anchor_spans[0].end_byte],
                "〔SYM:PART_A〕"
            );
            assert_eq!(
                &matched.sentence.surface[matched.span_proof.anchor_spans[1].start_byte
                    ..matched.span_proof.anchor_spans[1].end_byte],
                "〔SYM:PART_B〕"
            );
            assert_eq!(
                matched.span_proof.snapshot_digest,
                *service.snapshot().digest()
            );
            assert_eq!(
                corpus_health,
                CorpusHealth::Healthy {
                    approved_count: 1,
                    snapshot_version: 1
                }
            );
            matched.sentence.id
        }
        other => panic!("expected Hit after promotion, got {other:?}"),
    };

    // Reuse by same learner (recorded in novelty_history) relaxes novelty without issuing a ticket.
    novelty.record_seen(matched_id.clone(), 1);
    let ticket_count_before = service.ticket_queue().len();
    let hit2 = service
        .select_or_request(&anchor, &[], &support, &forbidden, &constraints, &novelty)
        .expect("reuse succeeds");
    match hit2 {
        SelectionOutcome::Hit { matched, .. } => {
            assert_eq!(matched.sentence.id, matched_id);
            assert_eq!(matched.relaxation, RelaxationApplied::NoveltyRelaxed);
        }
        other => panic!("expected Hit reuse with NoveltyRelaxed, got {other:?}"),
    }
    assert_eq!(service.ticket_queue().len(), ticket_count_before);
}

#[test]
fn ticket_dedup_and_privacy_safety_strip_learner_state() {
    let snapshot = CorpusSnapshot::empty(edition(), SnapshotPolicy::AllowSymbolicFixtures);
    let mut service = CorpusService::new(
        snapshot,
        HoldoutWall::new(),
        DeploymentMode::BootstrapGrowth,
    )
    .unwrap();

    let anchor = lp("lp.grammar.target_x");
    let constraints = SentenceConstraints::with_formality(Formality::Polite);

    // Learner A: distinct novelty history, due weights, and accidentally passes a forbidden LP in allowed_support.
    let mut novelty_a = NoveltyHistory::new();
    novelty_a.record_seen(SentenceId::new("learner-alice-private-sent-42"), 7);
    let due_a = vec![WeightedDueLp::new(lp("lp.sup.a"), 0.95)];
    let allowed_a = set_lps(&["lp.sup.a", "lp.sup.b", "lp.forbid.z"]);
    let forbidden_a = set_lps(&["lp.forbid.z"]);

    // Learner B: completely different novelty history, due weights, and clean allowed_support.
    let mut novelty_b = NoveltyHistory::new();
    novelty_b.record_seen(SentenceId::new("learner-bob-private-sent-999"), 101);
    let due_b = vec![WeightedDueLp::new(lp("lp.sup.b"), 0.12)];
    let allowed_b = set_lps(&["lp.sup.b", "lp.sup.a"]);
    let forbidden_b = set_lps(&["lp.forbid.z"]);

    let t1 = match service
        .select_or_request(
            &anchor,
            &due_a,
            &allowed_a,
            &forbidden_a,
            &constraints,
            &novelty_a,
        )
        .unwrap()
    {
        SelectionOutcome::Miss {
            ticket,
            ticket_created,
            ..
        } => {
            assert!(ticket_created);
            assert_eq!(ticket.demand_count, 1);
            ticket
        }
        other => panic!("expected Miss, got {other:?}"),
    };

    let t2 = match service
        .select_or_request(
            &anchor,
            &due_b,
            &allowed_b,
            &forbidden_b,
            &constraints,
            &novelty_b,
        )
        .unwrap()
    {
        SelectionOutcome::Miss {
            ticket,
            ticket_created,
            ..
        } => {
            assert!(!ticket_created);
            assert_eq!(ticket.demand_count, 2);
            ticket
        }
        other => panic!("expected deduplicated Miss, got {other:?}"),
    };

    assert_eq!(t1.id, t2.id);
    assert_eq!(service.ticket_queue().len(), 1);
    assert!(!t1.need.allowed_support.contains(&lp("lp.forbid.z")));

    // Verify serialized ticket JSON contains zero learner history or due weights.
    let serialized = serde_json::to_string(&t2).expect("ticket serializes");
    assert!(!serialized.contains("learner-alice"));
    assert!(!serialized.contains("learner-bob"));
    assert!(!serialized.contains("0.95"));
    assert!(!serialized.contains("0.12"));

    // Distinct hard constraints (Casual vs Polite) MUST produce a distinct ticket ID.
    let casual_constraints = SentenceConstraints::with_formality(Formality::Casual);
    let t3 = match service
        .select_or_request(
            &anchor,
            &due_b,
            &allowed_b,
            &forbidden_b,
            &casual_constraints,
            &novelty_b,
        )
        .unwrap()
    {
        SelectionOutcome::Miss {
            ticket,
            ticket_created,
            ..
        } => {
            assert!(ticket_created);
            ticket
        }
        other => panic!("expected distinct Miss for Casual register, got {other:?}"),
    };
    assert_ne!(t3.id, t1.id);
    assert_eq!(service.ticket_queue().len(), 2);
}

#[test]
fn strict_relaxation_relaxes_due_and_novelty_but_never_prereqs_or_register() {
    let snapshot = CorpusSnapshot::empty(edition(), SnapshotPolicy::AllowSymbolicFixtures);
    let mut service = CorpusService::new(
        snapshot,
        HoldoutWall::new(),
        DeploymentMode::BootstrapGrowth,
    )
    .unwrap();

    // Sentence 1: anchor + due_low + polite
    let s1 = "[SYM:ANCHOR] [SYM:DUE_LOW]";
    // Sentence 2: anchor + due_high + polite
    let s2 = "[SYM:ANCHOR] [SYM:DUE_HIGH]";
    // Sentence 3: anchor + non_due_sup + polite
    let s3 = "[SYM:ANCHOR] [SYM:NON_DUE]";
    // Sentence 4: anchor + forbidden_lp + polite
    let s4 = "[SYM:ANCHOR] [SYM:UNTAUGHT]";
    // Sentence 5: anchor + casual (wrong register when polite is required)
    let s5 = "[SYM:ANCHOR] [SYM:CASUAL_ONLY]";

    let drafts = vec![
        sym_draft(
            "d1",
            "s1",
            None,
            s1,
            &["lp.anchor"],
            vec![
                binding(
                    "lp.anchor",
                    vec![span_of(s1, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
                    true,
                ),
                binding(
                    "lp.due_low",
                    vec![span_of(s1, "[SYM:DUE_LOW]", SpanRole::RequiredSupport)],
                    true,
                ),
            ],
            Formality::Polite,
        ),
        sym_draft(
            "d2",
            "s2",
            None,
            s2,
            &["lp.anchor"],
            vec![
                binding(
                    "lp.anchor",
                    vec![span_of(s2, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
                    true,
                ),
                binding(
                    "lp.due_high",
                    vec![span_of(s2, "[SYM:DUE_HIGH]", SpanRole::RequiredSupport)],
                    true,
                ),
            ],
            Formality::Polite,
        ),
        sym_draft(
            "d3",
            "s3",
            None,
            s3,
            &["lp.anchor"],
            vec![
                binding(
                    "lp.anchor",
                    vec![span_of(s3, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
                    true,
                ),
                binding(
                    "lp.non_due",
                    vec![span_of(s3, "[SYM:NON_DUE]", SpanRole::RequiredSupport)],
                    true,
                ),
            ],
            Formality::Polite,
        ),
        sym_draft(
            "d4",
            "s4",
            None,
            s4,
            &["lp.anchor"],
            vec![
                binding(
                    "lp.anchor",
                    vec![span_of(s4, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
                    true,
                ),
                binding(
                    "lp.untaught",
                    vec![span_of(s4, "[SYM:UNTAUGHT]", SpanRole::RequiredSupport)],
                    true,
                ),
            ],
            Formality::Polite,
        ),
        sym_draft(
            "d5",
            "s5",
            None,
            s5,
            &["lp.anchor"],
            vec![
                binding(
                    "lp.anchor",
                    vec![span_of(s5, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
                    true,
                ),
                binding(
                    "lp.non_due",
                    vec![span_of(s5, "[SYM:CASUAL_ONLY]", SpanRole::RequiredSupport)],
                    true,
                ),
            ],
            Formality::Casual,
        ),
    ];

    for d in drafts {
        let did = service.submit_draft(d).unwrap();
        service
            .approve_draft(&did, "reviewer-1", ReviewChecklist::all_passed())
            .unwrap();
    }
    service.promote_staged().unwrap();
    service.set_deployment_mode(DeploymentMode::ProductionServe);

    let anchor = lp("lp.anchor");
    let due = vec![
        WeightedDueLp::new(lp("lp.due_low"), 0.3),
        WeightedDueLp::new(lp("lp.due_high"), 0.9),
    ];
    let allowed = set_lps(&["lp.due_low", "lp.due_high", "lp.non_due"]);
    let forbidden = set_lps(&["lp.untaught"]);
    let polite = SentenceConstraints::with_formality(Formality::Polite);
    let mut novelty = NoveltyHistory::new();

    // Tier 0: selects s2 (highest due weight, novel).
    match service
        .select_or_request(&anchor, &due, &allowed, &forbidden, &polite, &novelty)
        .unwrap()
    {
        SelectionOutcome::Hit { matched, .. } => {
            assert_eq!(matched.sentence.id, SentenceId::new("s2"));
            assert_eq!(matched.relaxation, RelaxationApplied::None);
            assert_eq!(
                matched.span_proof.matched_optional_due,
                vec![lp("lp.due_high")]
            );
        }
        other => panic!("expected s2 Hit, got {other:?}"),
    }

    // Mark s2 seen -> Tier 0 selects s1 (next due candidate, novel).
    novelty.record_seen(SentenceId::new("s2"), 1);
    match service
        .select_or_request(&anchor, &due, &allowed, &forbidden, &polite, &novelty)
        .unwrap()
    {
        SelectionOutcome::Hit { matched, .. } => {
            assert_eq!(matched.sentence.id, SentenceId::new("s1"));
            assert_eq!(matched.relaxation, RelaxationApplied::None);
        }
        other => panic!("expected s1 Hit, got {other:?}"),
    }

    // Mark s1 seen -> Tier 1 relaxes optional due -> selects novel s3!
    novelty.record_seen(SentenceId::new("s1"), 2);
    match service
        .select_or_request(&anchor, &due, &allowed, &forbidden, &polite, &novelty)
        .unwrap()
    {
        SelectionOutcome::Hit { matched, .. } => {
            assert_eq!(matched.sentence.id, SentenceId::new("s3"));
            assert_eq!(matched.relaxation, RelaxationApplied::OptionalDueRelaxed);
            assert!(matched.span_proof.matched_optional_due.is_empty());
        }
        other => panic!("expected s3 OptionalDueRelaxed Hit, got {other:?}"),
    }

    // Mark s3 seen -> Tier 2 relaxes novelty -> picks oldest seen (s2, turn 1, count 1).
    novelty.record_seen(SentenceId::new("s3"), 3);
    match service
        .select_or_request(&anchor, &due, &allowed, &forbidden, &polite, &novelty)
        .unwrap()
    {
        SelectionOutcome::Hit { matched, .. } => {
            assert_eq!(matched.sentence.id, SentenceId::new("s2"));
            assert_eq!(matched.relaxation, RelaxationApplied::NoveltyRelaxed);
        }
        other => panic!("expected s2 NoveltyRelaxed Hit, got {other:?}"),
    }

    // Hard wall 1: NEVER relax register — request Written when only Polite/Casual exist -> MISS.
    let written = SentenceConstraints::with_formality(Formality::Written);
    match service
        .select_or_request(
            &anchor,
            &due,
            &allowed,
            &forbidden,
            &written,
            &NoveltyHistory::new(),
        )
        .unwrap()
    {
        SelectionOutcome::Miss { ticket, .. } => {
            assert_eq!(
                ticket.need.constraints.required_formality,
                Some(Formality::Written)
            );
        }
        other => panic!("must NEVER relax register to match Polite/Casual, got {other:?}"),
    }

    // Hard wall 2: NEVER relax forbidden_untaught (even if caller erroneously adds lp.untaught to allowed & due).
    let only_untaught_allowed = set_lps(&["lp.untaught"]);
    let poisoned_due = vec![WeightedDueLp::new(lp("lp.untaught"), 1.0)];
    match service
        .select_or_request(
            &anchor,
            &poisoned_due,
            &only_untaught_allowed,
            &forbidden,
            &polite,
            &NoveltyHistory::new(),
        )
        .unwrap()
    {
        SelectionOutcome::Miss { .. } => {}
        other => panic!("must NEVER serve sentence containing forbidden_untaught, got {other:?}"),
    }

    // Hard wall 3: Fail-closed against unlisted/unknown required support LPs (empty allowed, empty forbidden).
    match service
        .select_or_request(
            &anchor,
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &polite,
            &NoveltyHistory::new(),
        )
        .unwrap()
    {
        SelectionOutcome::Miss { .. } => {}
        other => panic!("must fail closed when required support LPs are unlisted, got {other:?}"),
    }

    // Hard wall 4: Anchor in forbidden_untaught returns explicit error.
    let err = service
        .select_or_request(
            &anchor,
            &[],
            &allowed,
            &set_lps(&["lp.anchor"]),
            &polite,
            &NoveltyHistory::new(),
        )
        .unwrap_err();
    assert!(matches!(err, CorpusError::AnchorInForbiddenSet { .. }));
}

#[test]
fn non_blocking_fallback_serves_admissible_due_or_consolidation_lesson() {
    let snapshot = CorpusSnapshot::empty(edition(), SnapshotPolicy::AllowSymbolicFixtures);
    let mut service = CorpusService::new(
        snapshot,
        HoldoutWall::new(),
        DeploymentMode::BootstrapGrowth,
    )
    .unwrap();

    // Populate two approved sentences for support LPs, but ZERO for `lp.missing_target`.
    let s_due = "[SYM:DUE_ANCHOR] [SYM:BASE]";
    let s_consol = "[SYM:CONSOL_ANCHOR] [SYM:BASE]";
    let s_forbid = "[SYM:CONSOL_ANCHOR] [SYM:BAD_UNTAUGHT]";

    for draft in [
        sym_draft(
            "d-due",
            "sent-due",
            None,
            s_due,
            &["lp.due_a"],
            vec![
                binding(
                    "lp.due_a",
                    vec![span_of(s_due, "[SYM:DUE_ANCHOR]", SpanRole::AnchorPrimary)],
                    true,
                ),
                binding(
                    "lp.base",
                    vec![span_of(s_due, "[SYM:BASE]", SpanRole::RequiredSupport)],
                    true,
                ),
            ],
            Formality::Polite,
        ),
        sym_draft(
            "d-consol",
            "sent-consol",
            None,
            s_consol,
            &["lp.consol_b"],
            vec![
                binding(
                    "lp.consol_b",
                    vec![span_of(
                        s_consol,
                        "[SYM:CONSOL_ANCHOR]",
                        SpanRole::AnchorPrimary,
                    )],
                    true,
                ),
                binding(
                    "lp.base",
                    vec![span_of(s_consol, "[SYM:BASE]", SpanRole::RequiredSupport)],
                    true,
                ),
            ],
            Formality::Polite,
        ),
        sym_draft(
            "d-forbid",
            "sent-forbid",
            None,
            s_forbid,
            &["lp.consol_b"],
            vec![
                binding(
                    "lp.consol_b",
                    vec![span_of(
                        s_forbid,
                        "[SYM:CONSOL_ANCHOR]",
                        SpanRole::AnchorPrimary,
                    )],
                    true,
                ),
                binding(
                    "lp.untaught",
                    vec![span_of(
                        s_forbid,
                        "[SYM:BAD_UNTAUGHT]",
                        SpanRole::RequiredSupport,
                    )],
                    true,
                ),
            ],
            Formality::Polite,
        ),
    ] {
        let did = service.submit_draft(draft).unwrap();
        service
            .approve_draft(&did, "reviewer-1", ReviewChecklist::all_passed())
            .unwrap();
    }
    service.promote_staged().unwrap();
    service.set_deployment_mode(DeploymentMode::ProductionServe);

    let missing_anchor = lp("lp.missing_target");
    let allowed = set_lps(&["lp.due_a", "lp.consol_b", "lp.base"]);
    let forbidden = set_lps(&["lp.untaught"]);
    let polite = SentenceConstraints::with_formality(Formality::Polite);

    // Case 1: Due LP available -> fallback serves `sent-due` immediately alongside generation ticket.
    let due = vec![WeightedDueLp::new(lp("lp.due_a"), 0.8)];
    match service
        .select_or_request(
            &missing_anchor,
            &due,
            &allowed,
            &forbidden,
            &polite,
            &NoveltyHistory::new(),
        )
        .unwrap()
    {
        SelectionOutcome::Miss {
            ticket,
            ticket_created,
            fallback,
            corpus_health,
        } => {
            assert!(ticket_created);
            assert_eq!(ticket.need.anchor_lp, missing_anchor);
            assert!(matches!(
                corpus_health,
                CorpusHealth::Healthy {
                    approved_count: 3,
                    ..
                }
            ));
            let fb = fallback.expect("expected immediate non-blocking due fallback");
            assert_eq!(fb.reason, FallbackReason::DueReviewWhileGenerating);
            assert_eq!(fb.approved.sentence.id, SentenceId::new("sent-due"));
            assert_eq!(fb.approved.span_proof.anchor_lp, lp("lp.due_a"));
        }
        other => panic!("expected Miss with due fallback, got {other:?}"),
    }

    // Case 2: No due LP -> fallback serves consolidation lesson `sent-consol` (NOT `sent-forbid`).
    let allowed_no_due = set_lps(&["lp.consol_b", "lp.base"]);
    match service
        .select_or_request(
            &missing_anchor,
            &[],
            &allowed_no_due,
            &forbidden,
            &polite,
            &NoveltyHistory::new(),
        )
        .unwrap()
    {
        SelectionOutcome::Miss { fallback, .. } => {
            let fb = fallback.expect("expected consolidation fallback");
            assert_eq!(fb.reason, FallbackReason::ConsolidationWhileGenerating);
            assert_eq!(fb.approved.sentence.id, SentenceId::new("sent-consol"));
        }
        other => panic!("expected Miss with consolidation fallback, got {other:?}"),
    }

    // Case 3: Fallback STILL obeys register constraints — requesting Formal yields fallback: None.
    let formal = SentenceConstraints::with_formality(Formality::Formal);
    match service
        .select_or_request(
            &missing_anchor,
            &due,
            &allowed,
            &forbidden,
            &formal,
            &NoveltyHistory::new(),
        )
        .unwrap()
    {
        SelectionOutcome::Miss {
            fallback,
            corpus_health,
            ..
        } => {
            assert!(fallback.is_none());
            assert!(matches!(
                corpus_health,
                CorpusHealth::Healthy {
                    approved_count: 3,
                    ..
                }
            ));
        }
        other => panic!("expected Miss with fallback=None, got {other:?}"),
    }
}

#[test]
fn zero_content_misconfiguration_distinct_from_normal_miss_and_bootstrap() {
    // 1. ProductionServe + 0 approved sentences => MisconfiguredZeroContent!
    let empty_prod = CorpusSnapshot::empty(edition(), SnapshotPolicy::ProductionOnly);
    let mut prod_service = CorpusService::new(
        empty_prod,
        HoldoutWall::new(),
        DeploymentMode::ProductionServe,
    )
    .unwrap();

    assert!(matches!(
        prod_service.diagnose_health(),
        CorpusHealth::MisconfiguredZeroContent { .. }
    ));

    let res = prod_service
        .select_or_request(
            &lp("lp.starter"),
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &SentenceConstraints::default(),
            &NoveltyHistory::new(),
        )
        .unwrap();
    assert!(matches!(
        res,
        SelectionOutcome::MisconfiguredZeroContent { .. }
    ));
    // Must not silently create runtime tickets while misconfigured with zero content.
    assert!(prod_service.ticket_queue().is_empty());

    // 2. BootstrapGrowth + 0 approved sentences => EmptyBootstrap + enqueues bootstrap ticket!
    prod_service.set_deployment_mode(DeploymentMode::BootstrapGrowth);
    assert!(matches!(
        prod_service.diagnose_health(),
        CorpusHealth::EmptyBootstrap { .. }
    ));
    let boot = prod_service
        .select_or_request(
            &lp("lp.starter"),
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &SentenceConstraints::default(),
            &NoveltyHistory::new(),
        )
        .unwrap();
    assert!(matches!(
        boot,
        SelectionOutcome::Miss {
            ticket_created: true,
            fallback: None,
            corpus_health: CorpusHealth::EmptyBootstrap { .. },
            ..
        }
    ));
}

#[test]
fn holdout_wall_and_governance_gates_block_leaks_self_approval_and_restricted_rights() {
    let holdout_surface = "[SYM:HOLDOUT_PROMPT_1] [SYM:ANCHOR]";
    let holdout = HoldoutWall::from_entries([HoldoutEntry::new(
        SentenceId::new("holdout-001"),
        edition(),
        holdout_surface,
        set_lps(&["lp.anchor"]),
    )]);

    // ProductionOnly snapshot strictly enforces Opus/Fable authorship & MIT rights.
    let empty_prod = CorpusSnapshot::empty(edition(), SnapshotPolicy::ProductionOnly);
    let mut service =
        CorpusService::new(empty_prod, holdout, DeploymentMode::BootstrapGrowth).unwrap();

    // Gate 1: Holdout content-hash collision (different ID + extra spaces!) is rejected & quarantined.
    let spoofed_holdout = "  [SYM:HOLDOUT_PROMPT_1]   [SYM:ANCHOR]  ";
    let d_leak = DraftCandidate {
        draft_id: DraftId::new("d-leak"),
        ticket_id: None,
        sentence_id: SentenceId::new("live-not-holdout-id"),
        edition: edition(),
        pool: PoolKind::LiveTraining,
        surface: spoofed_holdout.to_string(),
        anchor_lps: set_lps(&["lp.anchor"]),
        lp_bindings: vec![binding(
            "lp.anchor",
            vec![span_of(
                spoofed_holdout,
                "[SYM:ANCHOR]",
                SpanRole::AnchorPrimary,
            )],
            true,
        )],
        formality: Formality::Polite,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::AuthoredProduction {
            author_id: "opus-curator-1".to_string(),
            model_class: AuthorModelClass::ClaudeOpus,
        },
        rights: DataRightsTag::OriginalKotogramMit,
    };
    let did = service.submit_draft(d_leak).unwrap();
    let err = service
        .approve_draft(&did, "verifier-1", ReviewChecklist::all_passed())
        .unwrap_err();
    match err {
        CorpusError::PromotionBlocked { reasons, .. } => {
            assert!(reasons
                .iter()
                .any(|r| matches!(r, RejectionReason::HoldoutWallViolation { .. })));
        }
        other => panic!("expected HoldoutWallViolation, got {other:?}"),
    }

    // Gate 2: Self-approval (reviewer == author) is blocked.
    let ok_surface = "[SYM:PROD_SLOT_1] [SYM:ANCHOR]";
    let d_self = DraftCandidate {
        draft_id: DraftId::new("d-self"),
        ticket_id: None,
        sentence_id: SentenceId::new("sent-self"),
        edition: edition(),
        pool: PoolKind::LiveTraining,
        surface: ok_surface.to_string(),
        anchor_lps: set_lps(&["lp.anchor"]),
        lp_bindings: vec![binding(
            "lp.anchor",
            vec![span_of(ok_surface, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
            true,
        )],
        formality: Formality::Polite,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::AuthoredProduction {
            author_id: "opus-curator-1".to_string(),
            model_class: AuthorModelClass::ClaudeOpus,
        },
        rights: DataRightsTag::OriginalKotogramMit,
    };
    let did_self = service.submit_draft(d_self).unwrap();
    let err_self = service
        .approve_draft(&did_self, "opus-curator-1", ReviewChecklist::all_passed())
        .unwrap_err();
    match err_self {
        CorpusError::PromotionBlocked { reasons, .. } => {
            assert!(reasons
                .iter()
                .any(|r| matches!(r, RejectionReason::SelfApprovalForbidden { .. })));
        }
        other => panic!("expected SelfApprovalForbidden, got {other:?}"),
    }

    // Gate 3: SymbolicFixture is blocked in ProductionOnly snapshots.
    let d_sym = sym_draft(
        "d-sym-in-prod",
        "sent-sym-prod",
        None,
        "[SYM:A] [SYM:ANCHOR]",
        &["lp.anchor"],
        vec![binding(
            "lp.anchor",
            vec![span_of(
                "[SYM:A] [SYM:ANCHOR]",
                "[SYM:ANCHOR]",
                SpanRole::AnchorPrimary,
            )],
            true,
        )],
        Formality::Polite,
    );
    let did_sym = service.submit_draft(d_sym).unwrap();
    let err_sym = service
        .approve_draft(&did_sym, "verifier-1", ReviewChecklist::all_passed())
        .unwrap_err();
    match err_sym {
        CorpusError::PromotionBlocked { reasons, .. } => {
            assert!(reasons
                .iter()
                .any(|r| matches!(r, RejectionReason::UnauthorizedAuthorForProduction)));
        }
        other => panic!("expected UnauthorizedAuthorForProduction, got {other:?}"),
    }

    // Gate 4: Restricted third-party rights (e.g. CEJC/BCCWJ/Irodori) are ALWAYS blocked.
    let d_restricted = DraftCandidate {
        draft_id: DraftId::new("d-restricted"),
        ticket_id: None,
        sentence_id: SentenceId::new("sent-restricted"),
        edition: edition(),
        pool: PoolKind::LiveTraining,
        surface: "[SYM:R] [SYM:ANCHOR]".to_string(),
        anchor_lps: set_lps(&["lp.anchor"]),
        lp_bindings: vec![binding(
            "lp.anchor",
            vec![span_of(
                "[SYM:R] [SYM:ANCHOR]",
                "[SYM:ANCHOR]",
                SpanRole::AnchorPrimary,
            )],
            true,
        )],
        formality: Formality::Polite,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::AuthoredProduction {
            author_id: "opus-curator-1".to_string(),
            model_class: AuthorModelClass::ClaudeOpus,
        },
        rights: DataRightsTag::RestrictedQuarantine {
            source_dataset: "CEJC".to_string(),
            reason: "NINJAL no-redistribution / no-analogs clause".to_string(),
        },
    };
    let did_r = service.submit_draft(d_restricted).unwrap();
    let err_r = service
        .approve_draft(&did_r, "verifier-1", ReviewChecklist::all_passed())
        .unwrap_err();
    match err_r {
        CorpusError::PromotionBlocked { reasons, .. } => {
            assert!(reasons
                .iter()
                .any(|r| matches!(r, RejectionReason::RestrictedDataRights { .. })));
        }
        other => panic!("expected RestrictedDataRights, got {other:?}"),
    }

    // Gate 5: Non-UTF-8 char-boundary span is blocked.
    let utf8_surface = "〔SYM:ANCHOR〕";
    let d_bad_span = DraftCandidate {
        draft_id: DraftId::new("d-bad-utf8"),
        ticket_id: None,
        sentence_id: SentenceId::new("sent-bad-utf8"),
        edition: edition(),
        pool: PoolKind::LiveTraining,
        surface: utf8_surface.to_string(),
        anchor_lps: set_lps(&["lp.anchor"]),
        lp_bindings: vec![binding(
            "lp.anchor",
            vec![TextSpan::new(
                1,
                utf8_surface.len(),
                SpanRole::AnchorPrimary,
            )],
            true,
        )],
        formality: Formality::Polite,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::AuthoredProduction {
            author_id: "opus-curator-1".to_string(),
            model_class: AuthorModelClass::ClaudeOpus,
        },
        rights: DataRightsTag::OriginalKotogramMit,
    };
    let did_utf8 = service.submit_draft(d_bad_span).unwrap();
    let err_utf8 = service
        .approve_draft(&did_utf8, "verifier-1", ReviewChecklist::all_passed())
        .unwrap_err();
    match err_utf8 {
        CorpusError::PromotionBlocked { reasons, .. } => {
            assert!(reasons
                .iter()
                .any(|r| matches!(r, RejectionReason::InvalidSpanProof { .. })));
        }
        other => panic!("expected InvalidSpanProof, got {other:?}"),
    }

    // All 5 invalid drafts are quarantined; snapshot remains empty v0.
    assert_eq!(service.staging_queue().quarantined_count(), 5);
    assert!(matches!(
        service.staging_queue().get(&did).unwrap().state,
        DraftState::RejectedQuarantined { .. }
    ));
    assert_eq!(service.snapshot().len(), 0);

    // Gate 6: Authorized Opus + OriginalKotogramMit + independent reviewer succeeds and promotes!
    let d_valid_prod = DraftCandidate {
        draft_id: DraftId::new("d-valid-prod"),
        ticket_id: None,
        sentence_id: SentenceId::new("sent-prod-001"),
        edition: edition(),
        pool: PoolKind::LiveTraining,
        surface: ok_surface.to_string(),
        anchor_lps: set_lps(&["lp.anchor"]),
        lp_bindings: vec![binding(
            "lp.anchor",
            vec![span_of(ok_surface, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
            true,
        )],
        formality: Formality::Polite,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::AuthoredProduction {
            author_id: "opus-curator-1".to_string(),
            model_class: AuthorModelClass::ClaudeOpus,
        },
        rights: DataRightsTag::OriginalKotogramMit,
    };
    let did_ok = service.submit_draft(d_valid_prod).unwrap();
    service
        .approve_draft(
            &did_ok,
            "independent-verifier-2",
            ReviewChecklist::all_passed(),
        )
        .expect("valid production draft approved");
    let promo = service
        .promote_staged()
        .expect("valid production draft promoted");
    assert_eq!(promo.new_version, 1);
    assert_eq!(service.snapshot().len(), 1);
}

#[test]
fn relaxation_optional_due_and_novelty_both_relaxed_prefers_lowest_exposure_then_oldest() {
    let snapshot = CorpusSnapshot::empty(edition(), SnapshotPolicy::AllowSymbolicFixtures);
    let mut service = CorpusService::new(
        snapshot,
        HoldoutWall::new(),
        DeploymentMode::BootstrapGrowth,
    )
    .unwrap();

    let s_a = "[SYM:ANCHOR] [SYM:BASE_A]";
    let s_b = "[SYM:ANCHOR] [SYM:BASE_B]";
    for (did, sid, surf, sup) in [
        ("da", "sa", s_a, "[SYM:BASE_A]"),
        ("db", "sb", s_b, "[SYM:BASE_B]"),
    ] {
        let d = sym_draft(
            did,
            sid,
            None,
            surf,
            &["lp.anchor"],
            vec![
                binding(
                    "lp.anchor",
                    vec![span_of(surf, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
                    true,
                ),
                binding(
                    "lp.base",
                    vec![span_of(surf, sup, SpanRole::RequiredSupport)],
                    true,
                ),
            ],
            Formality::Polite,
        );
        let id = service.submit_draft(d).unwrap();
        service
            .approve_draft(&id, "reviewer-1", ReviewChecklist::all_passed())
            .unwrap();
    }
    service.promote_staged().unwrap();

    // Neither sentence covers `lp.due_missing`, and both have been seen:
    // `sa` seen twice (turns 1, 5), `sb` seen once (turn 3) -> must pick `sb`!
    let mut novelty = NoveltyHistory::new();
    novelty.record_seen(SentenceId::new("sa"), 1);
    novelty.record_seen(SentenceId::new("sa"), 5);
    novelty.record_seen(SentenceId::new("sb"), 3);

    let outcome = service
        .select_or_request(
            &lp("lp.anchor"),
            &[WeightedDueLp::new(lp("lp.due_missing"), 0.7)],
            &set_lps(&["lp.base", "lp.due_missing"]),
            &BTreeSet::new(),
            &SentenceConstraints::with_formality(Formality::Polite),
            &novelty,
        )
        .unwrap();

    match outcome {
        SelectionOutcome::Hit { matched, .. } => {
            assert_eq!(matched.sentence.id, SentenceId::new("sb"));
            assert_eq!(
                matched.relaxation,
                RelaxationApplied::OptionalDueAndNoveltyRelaxed
            );
        }
        other => panic!("expected OptionalDueAndNoveltyRelaxed Hit, got {other:?}"),
    }
}

#[test]
fn late_holdout_quarantines_staged_draft_and_bidirectional_holdout_blocks_live_overlap() {
    let snapshot = CorpusSnapshot::empty(edition(), SnapshotPolicy::AllowSymbolicFixtures);
    let mut service = CorpusService::new(
        snapshot,
        HoldoutWall::new(),
        DeploymentMode::BootstrapGrowth,
    )
    .unwrap();

    // Approve draft 1 (will be promoted) and draft 2 (will collide with a late holdout before promotion).
    let surf1 = "[SYM:LIVE_OK] [SYM:ANCHOR]";
    let surf2 = "[SYM:LATE_HOLDOUT] [SYM:ANCHOR]";

    let d1 = service
        .submit_draft(sym_draft(
            "d1",
            "s-live-1",
            None,
            surf1,
            &["lp.anchor"],
            vec![binding(
                "lp.anchor",
                vec![span_of(surf1, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
                true,
            )],
            Formality::Polite,
        ))
        .unwrap();
    service
        .approve_draft(&d1, "reviewer-1", ReviewChecklist::all_passed())
        .unwrap();

    let d2 = service
        .submit_draft(sym_draft(
            "d2",
            "s-late-2",
            None,
            surf2,
            &["lp.anchor"],
            vec![binding(
                "lp.anchor",
                vec![span_of(surf2, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
                true,
            )],
            Formality::Polite,
        ))
        .unwrap();
    service
        .approve_draft(&d2, "reviewer-1", ReviewChecklist::all_passed())
        .unwrap();

    // Register holdout matching `surf2` BEFORE promotion!
    service
        .register_holdout(HoldoutEntry::new(
            SentenceId::new("holdout-late"),
            edition(),
            surf2,
            set_lps(&["lp.anchor"]),
        ))
        .expect("holdout registered cleanly before live promotion");

    let promo = service.promote_staged().unwrap();
    assert_eq!(
        promo.promoted_sentence_ids,
        vec![SentenceId::new("s-live-1")]
    );
    assert_eq!(promo.quarantined_during_promotion, vec![d2.clone()]);
    assert_eq!(service.snapshot().len(), 1);
    assert!(matches!(
        service.staging_queue().get(&d2).unwrap().state,
        DraftState::RejectedQuarantined { .. }
    ));

    // Bidirectional guard: registering a holdout that collides with ALREADY-LIVE `s-live-1` fails!
    let err = service
        .register_holdout(HoldoutEntry::new(
            SentenceId::new("holdout-dup-live"),
            edition(),
            surf1,
            set_lps(&["lp.anchor"]),
        ))
        .unwrap_err();
    assert!(matches!(err, CorpusError::HoldoutWallViolation { .. }));
}

#[test]
fn snapshot_json_roundtrip_verifies_and_detects_tampering() {
    let snapshot = CorpusSnapshot::empty(edition(), SnapshotPolicy::AllowSymbolicFixtures);
    let mut service = CorpusService::new(
        snapshot,
        HoldoutWall::new(),
        DeploymentMode::BootstrapGrowth,
    )
    .unwrap();

    let surf = "[SYM:ROUNDTRIP] [SYM:ANCHOR]";
    let did = service
        .submit_draft(sym_draft(
            "d-rt",
            "s-rt",
            None,
            surf,
            &["lp.anchor"],
            vec![binding(
                "lp.anchor",
                vec![span_of(surf, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
                true,
            )],
            Formality::Polite,
        ))
        .unwrap();
    service
        .approve_draft(&did, "reviewer-1", ReviewChecklist::all_passed())
        .unwrap();
    service.promote_staged().unwrap();

    let live = service.snapshot();
    let json = serde_json::to_string(&*live).expect("snapshot serializes");
    let restored: CorpusSnapshot = serde_json::from_str(&json).expect("snapshot deserializes");
    restored
        .verify_integrity(service.holdout_wall())
        .expect("clean roundtrip snapshot passes integrity verification");

    // Tamper with the serialized JSON (change formality or surface without updating digest).
    let tampered_json = json.replace("[SYM:ROUNDTRIP]", "[SYM:TAMPERED!]");
    let tampered: CorpusSnapshot = serde_json::from_str(&tampered_json).expect("tampered parses");
    let err = tampered
        .verify_integrity(service.holdout_wall())
        .unwrap_err();
    assert!(matches!(err, CorpusError::SnapshotIntegrityFailed { .. }));
}

#[test]
fn staging_blocks_invalid_linguistic_validity_incomplete_checklist_edition_mismatch_and_batch_dups()
{
    let snapshot = CorpusSnapshot::empty(edition(), SnapshotPolicy::AllowSymbolicFixtures);
    let mut service = CorpusService::new(
        snapshot,
        HoldoutWall::new(),
        DeploymentMode::BootstrapGrowth,
    )
    .unwrap();

    // 1. Unverified linguistic validity + HoldoutEvaluation pool + edition mismatch + incomplete checklist
    let mut bad = sym_draft(
        "d-multi-fail",
        "s-multi-fail",
        None,
        "[SYM:X] [SYM:ANCHOR]",
        &["lp.anchor"],
        vec![binding(
            "lp.anchor",
            vec![span_of(
                "[SYM:X] [SYM:ANCHOR]",
                "[SYM:ANCHOR]",
                SpanRole::AnchorPrimary,
            )],
            true,
        )],
        Formality::Polite,
    );
    bad.linguistic_validity = LinguisticValidity::Unverified;
    bad.pool = PoolKind::HoldoutEvaluation;
    bad.edition = EditionId::new("wrong-edition");

    let mut incomplete_checklist = ReviewChecklist::all_passed();
    incomplete_checklist.backtranslation_ok = false;

    let id_bad = service.submit_draft(bad).unwrap();
    let err = service
        .approve_draft(&id_bad, "reviewer-1", incomplete_checklist)
        .unwrap_err();
    match err {
        CorpusError::PromotionBlocked { reasons, .. } => {
            assert!(reasons
                .iter()
                .any(|r| matches!(r, RejectionReason::LinguisticValidityFailed { .. })));
            assert!(reasons
                .iter()
                .any(|r| matches!(r, RejectionReason::HoldoutWallViolation { .. })));
            assert!(reasons
                .iter()
                .any(|r| matches!(r, RejectionReason::EditionMismatch { .. })));
            assert!(reasons
                .iter()
                .any(|r| matches!(r, RejectionReason::IncompleteReviewChecklist { .. })));
        }
        other => panic!("expected PromotionBlocked with 4 reasons, got {other:?}"),
    }

    // 2. Intra-batch duplicate content detection
    let surf_dup = "[SYM:DUP_TEXT] [SYM:ANCHOR]";
    let d_a = service
        .submit_draft(sym_draft(
            "d-dup-a",
            "s-dup-a",
            None,
            surf_dup,
            &["lp.anchor"],
            vec![binding(
                "lp.anchor",
                vec![span_of(surf_dup, "[SYM:ANCHOR]", SpanRole::AnchorPrimary)],
                true,
            )],
            Formality::Polite,
        ))
        .unwrap();
    service
        .approve_draft(&d_a, "reviewer-1", ReviewChecklist::all_passed())
        .unwrap();

    let surf_dup_ws = "  [SYM:DUP_TEXT]   [SYM:ANCHOR] ";
    let d_b = service
        .submit_draft(sym_draft(
            "d-dup-b",
            "s-dup-b",
            None,
            surf_dup_ws,
            &["lp.anchor"],
            vec![binding(
                "lp.anchor",
                vec![span_of(
                    surf_dup_ws,
                    "[SYM:ANCHOR]",
                    SpanRole::AnchorPrimary,
                )],
                true,
            )],
            Formality::Polite,
        ))
        .unwrap();
    let err_dup = service
        .approve_draft(&d_b, "reviewer-1", ReviewChecklist::all_passed())
        .unwrap_err();
    match err_dup {
        CorpusError::PromotionBlocked { reasons, .. } => {
            assert!(reasons
                .iter()
                .any(|r| matches!(r, RejectionReason::DuplicateContentInLiveOrStaging { .. })));
        }
        other => panic!("expected DuplicateContentInLiveOrStaging, got {other:?}"),
    }
}

#[test]
fn fallback_clears_anchor_discontinuous_requirement_while_preserving_register() {
    let snapshot = CorpusSnapshot::empty(edition(), SnapshotPolicy::AllowSymbolicFixtures);
    let mut service = CorpusService::new(
        snapshot,
        HoldoutWall::new(),
        DeploymentMode::BootstrapGrowth,
    )
    .unwrap();

    // Approved single-span Formal due sentence for `lp.due_formal`.
    let surf = "[SYM:DUE_FORMAL] [SYM:BASE]";
    let did = service
        .submit_draft(sym_draft(
            "d-formal",
            "s-formal",
            None,
            surf,
            &["lp.due_formal"],
            vec![
                binding(
                    "lp.due_formal",
                    vec![span_of(surf, "[SYM:DUE_FORMAL]", SpanRole::AnchorPrimary)],
                    true,
                ),
                binding(
                    "lp.base",
                    vec![span_of(surf, "[SYM:BASE]", SpanRole::RequiredSupport)],
                    true,
                ),
            ],
            Formality::Formal,
        ))
        .unwrap();
    service
        .approve_draft(&did, "reviewer-1", ReviewChecklist::all_passed())
        .unwrap();
    service.promote_staged().unwrap();
    service.set_deployment_mode(DeploymentMode::ProductionServe);

    // Request a missing discontinuous Formal anchor LP.
    let mut constraints = SentenceConstraints::with_formality(Formality::Formal);
    constraints.require_discontinuous_anchor = true;

    let res = service
        .select_or_request(
            &lp("lp.missing_discontinuous"),
            &[WeightedDueLp::new(lp("lp.due_formal"), 0.9)],
            &set_lps(&["lp.due_formal", "lp.base"]),
            &BTreeSet::new(),
            &constraints,
            &NoveltyHistory::new(),
        )
        .unwrap();

    match res {
        SelectionOutcome::Miss {
            ticket, fallback, ..
        } => {
            // Ticket preserves `require_discontinuous_anchor = true` for the missing anchor.
            assert!(ticket.need.constraints.require_discontinuous_anchor);
            // Fallback immediately serves the valid single-span Formal due sentence!
            let fb = fallback
                .expect("expected Formal due fallback despite discontinuous anchor request");
            assert_eq!(fb.approved.sentence.id, SentenceId::new("s-formal"));
            assert_eq!(fb.reason, FallbackReason::DueReviewWhileGenerating);
        }
        other => panic!("expected Miss with Formal fallback, got {other:?}"),
    }
}
