#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;

use kg_corpus::{
    pick_bounded_co_targets, sanitize_co_target_lps, CanonicalNeed, ContentOrigin, CorpusError,
    CorpusService, CorpusSnapshot, DataRightsTag, DeploymentMode, DraftCandidate, DraftId,
    EditionId, FallbackReason, Formality, HoldoutWall, LinguisticValidity, LpId, LpSpanBinding,
    NoveltyHistory, PoolKind, ReviewChecklist, SelectionOutcome, SentenceConstraints, SentenceId,
    SnapshotPolicy, SpanRole, StarterPackTarget, TextSpan, TicketQueue, TicketReason,
    WeightedDueLp, MAX_CO_TARGET_LPS,
};
use tempfile::TempDir;

const EDITION: &str = "unratified-multi-lp";

fn lp(id: &str) -> LpId {
    LpId::new(id)
}

fn lp_set(ids: &[&str]) -> BTreeSet<LpId> {
    ids.iter().map(|id| lp(id)).collect()
}

fn span_of(surface: &str, needle: &str, role: SpanRole) -> TextSpan {
    let start = surface
        .find(needle)
        .unwrap_or_else(|| panic!("needle `{needle}` not found in `{surface}`"));
    TextSpan::new(start, start + needle.len(), role)
}

fn sym_draft(
    draft_id: &str,
    sentence_id: &str,
    surface: &str,
    anchors: &[&str],
    bindings: Vec<(&str, &str, SpanRole, bool)>,
    formality: Formality,
) -> DraftCandidate {
    DraftCandidate {
        draft_id: DraftId::new(draft_id),
        ticket_id: None,
        sentence_id: SentenceId::new(sentence_id),
        edition: EditionId::new(EDITION),
        pool: PoolKind::LiveTraining,
        surface: surface.to_string(),
        anchor_lps: lp_set(anchors),
        lp_bindings: bindings
            .into_iter()
            .map(|(id, tok, role, required)| LpSpanBinding {
                lp_id: lp(id),
                spans: vec![span_of(surface, tok, role)],
                required,
            })
            .collect(),
        formality,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::SymbolicFixture {
            author_id: "sym-author".to_string(),
        },
        rights: DataRightsTag::SymbolicFixtureOnly,
    }
}

#[test]
fn co_target_lps_are_sorted_bounded_and_sanitized() {
    assert_eq!(MAX_CO_TARGET_LPS, 2);

    let anchor = lp("sym.anchor");
    let raw_co = lp_set(&[
        "sym.anchor",
        "sym.forbid",
        "sym.zeta",
        "sym.alpha",
        "sym.mid",
        "sym.beta",
    ]);
    let allowed = lp_set(&["sym.alpha", "sym.beta", "sym.forbid", "sym.anchor"]);
    let forbidden = lp_set(&["sym.forbid"]);

    let sanitized = sanitize_co_target_lps(&anchor, &raw_co, &forbidden);
    assert_eq!(sanitized, lp_set(&["sym.alpha", "sym.beta"]));
    assert_eq!(sanitized.len(), MAX_CO_TARGET_LPS);

    let need = CanonicalNeed::new_with_co_targets(
        EditionId::new(EDITION),
        anchor.clone(),
        &raw_co,
        &allowed,
        &forbidden,
        SentenceConstraints::with_formality(Formality::Polite),
        TicketReason::AnchorPoolEmpty,
    );
    assert_eq!(need.co_target_lps, lp_set(&["sym.alpha", "sym.beta"]));
    assert!(!need.co_target_lps.contains(&anchor));
    assert!(!need.co_target_lps.contains(&lp("sym.forbid")));
    assert_eq!(
        need.target_lps(),
        lp_set(&["sym.anchor", "sym.alpha", "sym.beta"])
    );
}

#[test]
fn ticket_id_is_deterministic_order_independent_and_distinct_for_co_targets() {
    let base = CanonicalNeed::new(
        EditionId::new(EDITION),
        lp("sym.a"),
        &lp_set(&["sym.b", "sym.c", "sym.d"]),
        &lp_set(&["sym.forbid"]),
        SentenceConstraints::with_formality(Formality::Polite),
        TicketReason::AnchorPoolEmpty,
    );
    let mut co_1 = BTreeSet::new();
    co_1.insert(lp("sym.c"));
    co_1.insert(lp("sym.b"));

    let mut co_2 = BTreeSet::new();
    co_2.insert(lp("sym.b"));
    co_2.insert(lp("sym.c"));
    co_2.insert(lp("sym.a")); // stripped
    co_2.insert(lp("sym.forbid")); // stripped
    co_2.insert(lp("sym.d")); // truncated past MAX_CO_TARGET_LPS

    let multi_1 = base.clone().with_co_target_lps(&co_1);
    let multi_2 = base.clone().with_co_target_lps(&co_2);
    let multi_single = base.clone().with_co_target_lps(&lp_set(&["sym.b"]));

    assert_eq!(multi_1.compute_ticket_id(), multi_2.compute_ticket_id());
    assert_ne!(base.compute_ticket_id(), multi_1.compute_ticket_id());
    assert_ne!(
        multi_1.compute_ticket_id(),
        multi_single.compute_ticket_id()
    );
    assert_eq!(
        multi_1.compute_ticket_id().as_str().len(),
        "tkt_".len() + 24
    );

    // Stripping anchor/forbidden down to empty yields exact same ID as single-LP need.
    let empty_after_strip = base
        .clone()
        .with_co_target_lps(&lp_set(&["sym.a", "sym.forbid"]));
    assert!(empty_after_strip.co_target_lps.is_empty());
    assert_eq!(
        empty_after_strip.compute_ticket_id(),
        base.compute_ticket_id()
    );
}

#[test]
fn backwards_compatible_json_defaults_co_target_lps_to_empty() {
    let legacy_need_json = serde_json::json!({
        "edition": EDITION,
        "anchor_lp": "sym.a",
        "allowed_support": ["sym.b"],
        "forbidden_untaught": ["sym.z"],
        "constraints": {
            "required_formality": "polite",
            "allowed_formalities": [],
            "required_stance_tags": [],
            "forbidden_stance_tags": [],
            "min_char_len": null,
            "max_char_len": null,
            "require_discontinuous_anchor": false
        },
        "reason": "anchor_pool_empty"
    });
    let parsed_need: CanonicalNeed =
        serde_json::from_value(legacy_need_json).expect("legacy CanonicalNeed parses");
    assert!(parsed_need.co_target_lps.is_empty());

    let serialized = serde_json::to_string(&parsed_need).expect("serialize");
    assert!(!serialized.contains("co_target_lps"));

    let legacy_target_json = serde_json::json!({
        "anchor_lp": "sym.a",
        "allowed_support": ["sym.b"],
        "forbidden_untaught": [],
        "constraints": {
            "required_formality": null,
            "allowed_formalities": [],
            "required_stance_tags": [],
            "forbidden_stance_tags": [],
            "min_char_len": null,
            "max_char_len": null,
            "require_discontinuous_anchor": false
        }
    });
    let parsed_target: StarterPackTarget =
        serde_json::from_value(legacy_target_json).expect("legacy StarterPackTarget parses");
    assert!(parsed_target.co_target_lps.is_empty());
}

#[test]
fn contract_roundtrip_preserves_co_target_lps_and_fails_closed_on_invalid() {
    let need = CanonicalNeed::new_with_co_targets(
        EditionId::new(EDITION),
        lp("sym.a"),
        &lp_set(&["sym.b", "sym.c"]),
        &lp_set(&["sym.b", "sym.c", "sym.sup"]),
        &lp_set(&["sym.forbid"]),
        SentenceConstraints::with_formality(Formality::Formal),
        TicketReason::NoHardConstraintMatch,
    );
    let contract_need = need
        .to_contract_need(None, kg_contracts::RelaxationLevel::Strict)
        .expect("to_contract_need");
    assert!(contract_need.optional_weighted_due.is_empty());
    assert!(contract_need.constraints.contains_key("kg.co_target_lps"));

    let single_need = CanonicalNeed::new(
        EditionId::new(EDITION),
        lp("sym.a"),
        &lp_set(&["sym.b", "sym.c", "sym.sup"]),
        &lp_set(&["sym.forbid"]),
        SentenceConstraints::with_formality(Formality::Formal),
        TicketReason::NoHardConstraintMatch,
    );
    let single_contract = single_need
        .to_contract_need(None, kg_contracts::RelaxationLevel::Strict)
        .expect("single to_contract_need");
    assert_ne!(
        contract_need.canonical_dedup_key().unwrap(),
        single_contract.canonical_dedup_key().unwrap()
    );
    assert!(!single_contract.constraints.contains_key("kg.co_target_lps"));

    let roundtripped =
        CanonicalNeed::from_contract_need(&contract_need).expect("from_contract_need");
    assert_eq!(roundtripped, need);

    // Over-bound co_target_lps fails closed on import.
    let mut too_many = contract_need.clone();
    too_many.constraints.insert(
        "kg.co_target_lps".to_string(),
        r#"["sym.b","sym.c","sym.d"]"#.to_string(),
    );
    assert!(matches!(
        CanonicalNeed::from_contract_need(&too_many),
        Err(CorpusError::ContractMappingFailed {
            field: "kg.co_target_lps",
            ..
        })
    ));

    // Blank LP fails closed on export.
    let bad_need = CanonicalNeed::new_with_co_targets(
        EditionId::new(EDITION),
        lp("sym.a"),
        &lp_set(&["   "]),
        &BTreeSet::new(),
        &BTreeSet::new(),
        SentenceConstraints::default(),
        TicketReason::AnchorPoolEmpty,
    );
    assert!(matches!(
        bad_need.to_contract_need(None, kg_contracts::RelaxationLevel::Strict),
        Err(CorpusError::ContractMappingFailed {
            field: "co_target_lps",
            ..
        })
    ));
}

#[test]
fn select_or_request_with_co_targets_hits_or_emits_deduped_ticket_with_fallback() {
    let mut service = CorpusService::new(
        CorpusSnapshot::empty(
            EditionId::new(EDITION),
            SnapshotPolicy::AllowSymbolicFixtures,
        ),
        HoldoutWall::new(),
        DeploymentMode::BootstrapGrowth,
    )
    .unwrap();

    // Seed an anchor-only sentence for `sym.a` and a separate sentence for `sym.b`.
    let d_a = sym_draft(
        "d-a",
        "s-a",
        "[SYM:A] [SYM:FRAME]",
        &["sym.a"],
        vec![("sym.a", "[SYM:A]", SpanRole::AnchorPrimary, true)],
        Formality::Polite,
    );
    let d_b = sym_draft(
        "d-b",
        "s-b",
        "[SYM:B] [SYM:FRAME]",
        &["sym.b"],
        vec![("sym.b", "[SYM:B]", SpanRole::AnchorPrimary, true)],
        Formality::Polite,
    );
    for d in [d_a, d_b] {
        let id = service.submit_draft(d).unwrap();
        service
            .approve_draft(&id, "rev-1", ReviewChecklist::all_passed())
            .unwrap();
    }
    service.promote_staged().unwrap();
    service.set_deployment_mode(DeploymentMode::ProductionServe);

    let allowed = lp_set(&["sym.a", "sym.b", "sym.c"]);
    let forbidden = lp_set(&["sym.forbid"]);
    let polite = SentenceConstraints::with_formality(Formality::Polite);

    // Request anchor `sym.a` + co-target `sym.b` + `sym.c` (no combined sentence exists yet).
    let mut nov_1 = NoveltyHistory::new();
    nov_1.record_seen(SentenceId::new("learner-alice-secret"), 1);
    let due_1 = vec![
        WeightedDueLp::new(lp("sym.b"), 0.88),
        WeightedDueLp::new(lp("sym.c"), 0.77),
    ];
    let t1 = match service
        .select_or_request_with_co_targets(
            &lp("sym.a"),
            &lp_set(&["sym.b", "sym.c", "sym.forbid"]),
            &due_1,
            &allowed,
            &forbidden,
            &polite,
            &nov_1,
        )
        .unwrap()
    {
        SelectionOutcome::Miss {
            ticket,
            ticket_created,
            fallback,
            ..
        } => {
            assert!(ticket_created);
            assert!(ticket.is_multi_lp());
            assert_eq!(ticket.co_target_lps(), &lp_set(&["sym.b", "sym.c"]));
            let fb = fallback.expect("expected immediate non-blocking fallback");
            assert_eq!(fb.reason, FallbackReason::DueReviewWhileGenerating);
            assert_eq!(fb.approved.sentence.id, SentenceId::new("s-b"));
            ticket
        }
        other => panic!("expected Miss, got {other:?}"),
    };

    // Second learner with different novelty/weights deduplicates onto the exact same ticket.
    let mut nov_2 = NoveltyHistory::new();
    nov_2.record_seen(SentenceId::new("learner-bob-secret"), 99);
    let t2 = match service
        .select_or_request_with_co_targets(
            &lp("sym.a"),
            &lp_set(&["sym.c", "sym.b", "sym.a"]),
            &[WeightedDueLp::new(lp("sym.c"), 0.11)],
            &allowed,
            &forbidden,
            &polite,
            &nov_2,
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

    let json = serde_json::to_string(&t2).unwrap();
    for secret in ["learner-alice", "learner-bob", "0.88", "0.77", "0.11"] {
        assert!(!json.contains(secret), "leaked {secret} in {json}");
    }

    // Anchor-only fallback works when no other anchor is eligible.
    match service
        .select_or_request_with_co_targets(
            &lp("sym.a"),
            &lp_set(&["sym.c"]),
            &[],
            &BTreeSet::new(),
            &forbidden,
            &polite,
            &NoveltyHistory::new(),
        )
        .unwrap()
    {
        SelectionOutcome::Miss { fallback, .. } => {
            let fb = fallback.expect("expected anchor-only consolidation fallback");
            assert_eq!(fb.reason, FallbackReason::ConsolidationWhileGenerating);
            assert_eq!(fb.approved.sentence.id, SentenceId::new("s-a"));
        }
        other => panic!("expected Miss with anchor fallback, got {other:?}"),
    }

    // Promote a 3-LP sentence covering `sym.a` + `sym.b` + `sym.c`.
    let d_abc = sym_draft(
        "d-abc",
        "s-abc",
        "[SYM:A] [SYM:B] [SYM:C]",
        &["sym.a", "sym.b"],
        vec![
            ("sym.a", "[SYM:A]", SpanRole::AnchorPrimary, true),
            ("sym.b", "[SYM:B]", SpanRole::AnchorPrimary, true),
            ("sym.c", "[SYM:C]", SpanRole::RequiredSupport, true),
        ],
        Formality::Polite,
    );
    let id = service.submit_draft(d_abc).unwrap();
    service
        .approve_draft(&id, "rev-1", ReviewChecklist::all_passed())
        .unwrap();
    service.promote_staged().unwrap();

    match service
        .select_or_request_with_co_targets(
            &lp("sym.a"),
            &lp_set(&["sym.b", "sym.c"]),
            &[],
            &allowed,
            &forbidden,
            &polite,
            &NoveltyHistory::new(),
        )
        .unwrap()
    {
        SelectionOutcome::Hit { matched, .. } => {
            assert_eq!(matched.sentence.id, SentenceId::new("s-abc"));
        }
        other => panic!("expected Hit after promoting 3-LP sentence, got {other:?}"),
    }
}

#[test]
fn starter_pack_and_persistence_roundtrip_multi_lp_tickets() {
    let mut service = CorpusService::bootstrap_empty(
        EditionId::new(EDITION),
        SnapshotPolicy::AllowSymbolicFixtures,
        HoldoutWall::new(),
    )
    .unwrap();

    let targets = vec![
        StarterPackTarget::new(
            lp("sym.a"),
            lp_set(&["sym.b", "sym.c"]),
            lp_set(&["sym.forbid"]),
            SentenceConstraints::with_formality(Formality::Polite),
        )
        .with_co_target_lps(lp_set(&["sym.b", "sym.c", "sym.forbid"])),
        StarterPackTarget::new(
            lp("sym.a"),
            lp_set(&["sym.b", "sym.c"]),
            lp_set(&["sym.forbid"]),
            SentenceConstraints::with_formality(Formality::Polite),
        )
        .with_co_target_lps(lp_set(&["sym.c", "sym.b"])),
    ];
    let batch = service.request_starter_pack(&targets).unwrap();
    assert_eq!(batch.newly_created, 1);
    assert_eq!(batch.deduplicated, 1);
    assert_eq!(
        batch.tickets[0].co_target_lps(),
        &lp_set(&["sym.b", "sym.c"])
    );

    let tmp = TempDir::new().unwrap();
    service.save_to_dir(tmp.path()).unwrap();
    let reloaded =
        CorpusService::load_from_dir(tmp.path(), DeploymentMode::BootstrapGrowth).unwrap();
    let loaded_ticket = reloaded.ticket_queue().get(&batch.tickets[0].id).unwrap();
    assert_eq!(loaded_ticket.co_target_lps(), &lp_set(&["sym.b", "sym.c"]));

    // Tampering with serialized co_target_lps fails digest verification on load.
    let queue_path = tmp.path().join(kg_corpus::persistence::TICKET_QUEUE_FILE);
    let raw = fs::read_to_string(&queue_path).unwrap();
    fs::write(&queue_path, raw.replace("sym.c", "sym.x")).unwrap();
    assert!(CorpusService::load_from_dir(tmp.path(), DeploymentMode::BootstrapGrowth).is_err());

    // Direct queue integrity rejects over-bound co_target_lps even with recomputed ticket_id.
    let mut dirty_queue = TicketQueue::new();
    let dirty_need = CanonicalNeed {
        edition: EditionId::new(EDITION),
        anchor_lp: lp("sym.a"),
        co_target_lps: lp_set(&["sym.b", "sym.c", "sym.d", "sym.e"]),
        allowed_support: BTreeSet::new(),
        forbidden_untaught: BTreeSet::new(),
        constraints: SentenceConstraints::default(),
        reason: TicketReason::AnchorPoolEmpty,
    };
    let (enqueued, _) = dirty_queue.enqueue_or_dedup(dirty_need);
    assert_eq!(enqueued.co_target_lps().len(), MAX_CO_TARGET_LPS);
    dirty_queue.verify_integrity().unwrap();
}

#[test]
fn pick_bounded_co_targets_ranks_deterministically_without_leaking_weights() {
    let picked = pick_bounded_co_targets(
        &lp("sym.anchor"),
        &[
            WeightedDueLp::new(lp("sym.anchor"), 1.0),
            WeightedDueLp::new(lp("sym.forbid"), 1.0),
            WeightedDueLp::new(lp("sym.unlisted"), 0.99),
            WeightedDueLp::new(lp("sym.low"), 0.2),
            WeightedDueLp::new(lp("sym.tie_b"), 0.9),
            WeightedDueLp::new(lp("sym.tie_a"), 0.9),
            WeightedDueLp::new(lp("sym.top"), 0.95),
            WeightedDueLp::new(lp("sym.nan"), f64::NAN),
            WeightedDueLp::new(lp("sym.neg"), -0.5),
        ],
        &lp_set(&["sym.low", "sym.tie_a", "sym.tie_b", "sym.top", "sym.forbid"]),
        &lp_set(&["sym.forbid"]),
        5, // clamped to MAX_CO_TARGET_LPS = 2
    );
    assert_eq!(picked, lp_set(&["sym.top", "sym.tie_a"]));

    let zero = pick_bounded_co_targets(
        &lp("sym.anchor"),
        &[WeightedDueLp::new(lp("sym.top"), 0.95)],
        &lp_set(&["sym.top"]),
        &BTreeSet::new(),
        0,
    );
    assert!(zero.is_empty());

    // Sanity check unused import avoidance: empty contract map.
    let _map: BTreeMap<String, String> = BTreeMap::new();
}
