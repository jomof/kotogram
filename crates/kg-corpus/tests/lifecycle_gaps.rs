use kg_corpus::persistence::{
    load_holdout_wall, load_snapshot, load_staging_queue, load_ticket_queue, save_snapshot,
    save_ticket_queue, HOLDOUT_WALL_FILE, SNAPSHOT_FILE, STAGING_QUEUE_FILE, TICKET_QUEUE_FILE,
    TICKET_QUEUE_SCHEMA,
};
use kg_corpus::{
    AuthorModelClass, CanonicalNeed, ContentOrigin, CorpusError, CorpusHealth, CorpusService,
    CorpusSnapshot, DataRightsTag, DeploymentMode, DraftCandidate, DraftId, EditionId, Formality,
    HoldoutEntry, HoldoutWall, LinguisticValidity, LpId, LpSpanBinding, NoveltyHistory, PoolKind,
    RejectionReason, RelaxationApplied, ReviewChecklist, SelectionOutcome, SentenceConstraints,
    SentenceId, SnapshotPolicy, SpanRole, StarterPackReview, StarterPackTarget, TextSpan,
    TicketReason, TicketStatus, WeightedDueLp,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;

const CHILD_DIR_ENV: &str = "KG_CORPUS_RELOAD_CHILD_DIR";
const CHILD_DIGEST_ENV: &str = "KG_CORPUS_RELOAD_CHILD_DIGEST";
const CHILD_TICKET_A_ENV: &str = "KG_CORPUS_RELOAD_CHILD_TICKET_A";
const CHILD_TICKET_B_ENV: &str = "KG_CORPUS_RELOAD_CHILD_TICKET_B";
const CHILD_TICKET_C_ENV: &str = "KG_CORPUS_RELOAD_CHILD_TICKET_C";
const CHILD_MAX_SEQ_ENV: &str = "KG_CORPUS_RELOAD_CHILD_MAX_SEQ";

fn edition() -> EditionId {
    EditionId::new("unratified-symbolic-smoke")
}

fn lp(id: &str) -> LpId {
    LpId::new(id)
}

fn set_lps(ids: &[&str]) -> BTreeSet<LpId> {
    ids.iter().map(|s| lp(s)).collect()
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

fn single_anchor_draft(
    draft_id: &str,
    sentence_id: &str,
    ticket_id: Option<kg_corpus::TicketId>,
    surface: &str,
    token: &str,
    anchor_lp: &str,
    formality: Formality,
) -> DraftCandidate {
    sym_draft(
        draft_id,
        sentence_id,
        ticket_id,
        surface,
        &[anchor_lp],
        vec![binding(
            anchor_lp,
            vec![span_of(surface, token, SpanRole::AnchorPrimary)],
            true,
        )],
        formality,
    )
}

#[test]
fn r4_lc_12_starter_pack_bootstrap_from_zero_to_production_serve() {
    let mut prod_empty = CorpusService::new(
        CorpusSnapshot::empty(edition(), SnapshotPolicy::AllowSymbolicFixtures),
        HoldoutWall::new(),
        DeploymentMode::ProductionServe,
    )
    .expect("empty production snapshot constructs");
    let prod_err = prod_empty
        .request_starter_pack(&[])
        .expect_err("production mode must reject bootstrap planning");
    assert_eq!(
        prod_err,
        CorpusError::InvalidDeploymentMode {
            expected: "bootstrap_growth",
            actual: "production_serve",
        }
    );
    let prod_outcome = prod_empty
        .select_or_request(
            &lp("sym.alpha"),
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &SentenceConstraints::with_formality(Formality::Polite),
            &NoveltyHistory::new(),
        )
        .expect("select reports misconfiguration");
    assert!(matches!(
        prod_outcome,
        SelectionOutcome::MisconfiguredZeroContent { .. }
    ));

    let holdout = HoldoutWall::from_entries([HoldoutEntry::new(
        SentenceId::new("holdout-01"),
        edition(),
        "[SYM:HOLDOUT_ALPHA] [SYM:FRAME]",
        set_lps(&["sym.alpha"]),
    )]);
    let mut service =
        CorpusService::bootstrap_empty(edition(), SnapshotPolicy::AllowSymbolicFixtures, holdout)
            .expect("bootstrap_empty succeeds");
    let v0_handle = service.snapshot();
    assert_eq!(v0_handle.version(), 0);
    assert!(v0_handle.is_empty());
    assert!(matches!(
        service.diagnose_health(),
        CorpusHealth::EmptyBootstrap { .. }
    ));

    let empty_finalize = service
        .finalize_bootstrap_to_production()
        .expect_err("cannot enter production while empty");
    assert_eq!(empty_finalize, CorpusError::CannotServeEmptyCorpus);
    assert_eq!(service.deployment_mode(), DeploymentMode::BootstrapGrowth);

    let target_alpha = StarterPackTarget::new(
        lp("sym.alpha"),
        set_lps(&["sym.base", "sym.untaught"]),
        set_lps(&["sym.untaught"]),
        SentenceConstraints::with_formality(Formality::Polite),
    );
    let target_alpha_dup = StarterPackTarget::new(
        lp("sym.alpha"),
        set_lps(&["sym.base"]),
        set_lps(&["sym.untaught"]),
        SentenceConstraints::with_formality(Formality::Polite),
    );
    let target_beta = StarterPackTarget::new(
        lp("sym.beta"),
        set_lps(&["sym.base"]),
        set_lps(&["sym.untaught"]),
        SentenceConstraints::with_formality(Formality::Casual),
    );

    let batch = service
        .request_starter_pack(&[target_alpha.clone(), target_alpha_dup, target_beta.clone()])
        .expect("bootstrap planning succeeds");
    assert_eq!(batch.newly_created, 2);
    assert_eq!(batch.deduplicated, 1);
    assert_eq!(batch.already_covered, 0);
    assert_eq!(batch.tickets.len(), 2);

    let ticket_alpha = &batch.tickets[0];
    let ticket_beta = &batch.tickets[1];
    assert_eq!(ticket_alpha.need.anchor_lp, lp("sym.alpha"));
    assert_eq!(ticket_alpha.demand_count, 2);
    assert!(!ticket_alpha
        .need
        .allowed_support
        .contains(&lp("sym.untaught")));
    assert_eq!(ticket_beta.need.anchor_lp, lp("sym.beta"));
    assert_eq!(ticket_beta.demand_count, 1);

    let empty_reviewer_err = service
        .ingest_starter_pack_drafts(vec![StarterPackReview {
            candidate: single_anchor_draft(
                "d-empty-rev",
                "s-empty-rev",
                None,
                "[SYM:ALPHA_X] [SYM:FRAME]",
                "[SYM:ALPHA_X]",
                "sym.alpha",
                Formality::Polite,
            ),
            reviewer_id: "   ".to_string(),
            checklist: ReviewChecklist::all_passed(),
        }])
        .expect_err("blank reviewer must fail");
    assert_eq!(empty_reviewer_err, CorpusError::EmptyReviewerId);
    assert!(
        service.staging_queue().is_empty(),
        "blank reviewer error must not leave stray pending draft"
    );

    let holdout_leak = single_anchor_draft(
        "d-leak",
        "s-leak",
        Some(ticket_alpha.id.clone()),
        "  [SYM:HOLDOUT_ALPHA]   [SYM:FRAME] ",
        "[SYM:HOLDOUT_ALPHA]",
        "sym.alpha",
        Formality::Polite,
    );
    let self_approved = single_anchor_draft(
        "d-self",
        "s-self",
        Some(ticket_alpha.id.clone()),
        "[SYM:SELF_ALPHA] [SYM:FRAME]",
        "[SYM:SELF_ALPHA]",
        "sym.alpha",
        Formality::Polite,
    );
    let mut restricted = single_anchor_draft(
        "d-restricted",
        "s-restricted",
        Some(ticket_beta.id.clone()),
        "[SYM:RESTRICTED_BETA] [SYM:FRAME]",
        "[SYM:RESTRICTED_BETA]",
        "sym.beta",
        Formality::Casual,
    );
    restricted.rights = DataRightsTag::RestrictedQuarantine {
        source_dataset: "CEJC".to_string(),
        reason: "restricted license".to_string(),
    };
    let valid_alpha = single_anchor_draft(
        "d-alpha-ok",
        "s-alpha-ok",
        Some(ticket_alpha.id.clone()),
        "[SYM:ALPHA_OK] [SYM:BASE]",
        "[SYM:ALPHA_OK]",
        "sym.alpha",
        Formality::Polite,
    );
    let valid_beta = single_anchor_draft(
        "d-beta-ok",
        "s-beta-ok",
        Some(ticket_beta.id.clone()),
        "[SYM:BETA_OK] [SYM:BASE]",
        "[SYM:BETA_OK]",
        "sym.beta",
        Formality::Casual,
    );

    let ingest = service
        .ingest_starter_pack_drafts(vec![
            StarterPackReview {
                candidate: holdout_leak,
                reviewer_id: "reviewer-1".to_string(),
                checklist: ReviewChecklist::all_passed(),
            },
            StarterPackReview {
                candidate: self_approved,
                reviewer_id: "fixture-author".to_string(),
                checklist: ReviewChecklist::all_passed(),
            },
            StarterPackReview {
                candidate: restricted,
                reviewer_id: "reviewer-1".to_string(),
                checklist: ReviewChecklist::all_passed(),
            },
            StarterPackReview {
                candidate: valid_alpha,
                reviewer_id: "reviewer-1".to_string(),
                checklist: ReviewChecklist::all_passed(),
            },
            StarterPackReview {
                candidate: valid_beta,
                reviewer_id: "reviewer-2".to_string(),
                checklist: ReviewChecklist::all_passed(),
            },
        ])
        .expect("batch ingestion separates gate rejections from valid drafts");

    assert_eq!(ingest.submitted, 5);
    assert_eq!(
        ingest.approved,
        vec![DraftId::new("d-alpha-ok"), DraftId::new("d-beta-ok")]
    );
    assert_eq!(ingest.quarantined.len(), 3);
    assert!(ingest.quarantined[0]
        .1
        .iter()
        .any(|r| matches!(r, RejectionReason::HoldoutWallViolation { .. })));
    assert!(ingest.quarantined[1]
        .1
        .iter()
        .any(|r| matches!(r, RejectionReason::SelfApprovalForbidden { .. })));
    assert!(ingest.quarantined[2]
        .1
        .iter()
        .any(|r| matches!(r, RejectionReason::RestrictedDataRights { .. })));
    assert!(v0_handle.is_empty());

    let (report, health) = service
        .finalize_bootstrap_to_production()
        .expect("finalize promotes approved drafts and enters production");
    assert_eq!(report.previous_version, 0);
    assert_eq!(report.new_version, 1);
    assert_eq!(report.promoted_sentence_ids.len(), 2);
    assert_eq!(report.fulfilled_ticket_ids.len(), 2);
    assert_eq!(
        health,
        CorpusHealth::Healthy {
            approved_count: 2,
            snapshot_version: 1,
        }
    );
    assert_eq!(service.deployment_mode(), DeploymentMode::ProductionServe);
    assert_eq!(service.staging_queue().quarantined_count(), 3);
    assert!(v0_handle.is_empty());

    let live_digest = service.snapshot().digest().clone();
    assert_eq!(report.new_digest, live_digest);

    for (target, expected_sentence) in [(&target_alpha, "s-alpha-ok"), (&target_beta, "s-beta-ok")]
    {
        let outcome = service
            .select_or_request(
                &target.anchor_lp,
                &[],
                &target.allowed_support,
                &target.forbidden_untaught,
                &target.constraints,
                &NoveltyHistory::new(),
            )
            .expect("production select succeeds");
        match outcome {
            SelectionOutcome::Hit { matched, .. } => {
                assert_eq!(matched.sentence.id, SentenceId::new(expected_sentence));
                assert_eq!(matched.relaxation, RelaxationApplied::None);
                assert_eq!(matched.span_proof.snapshot_digest, live_digest);
            }
            other => panic!("expected Hit for {}, got {other:?}", target.anchor_lp),
        }
    }
}

#[test]
fn r4_lc_12_production_only_bootstrap_blocks_symbolic_fixtures_and_promotes_authored() {
    let mut service = CorpusService::bootstrap_empty(
        edition(),
        SnapshotPolicy::ProductionOnly,
        HoldoutWall::new(),
    )
    .expect("bootstrap_empty succeeds");

    let target = StarterPackTarget::new(
        lp("sym.prod_anchor"),
        BTreeSet::new(),
        BTreeSet::new(),
        SentenceConstraints::with_formality(Formality::Formal),
    );
    let batch = service
        .request_starter_pack(std::slice::from_ref(&target))
        .expect("plan succeeds");
    let ticket_id = batch.tickets[0].id.clone();

    let sym = single_anchor_draft(
        "d-sym",
        "s-sym",
        Some(ticket_id.clone()),
        "[SYM:PROD_ANCHOR] [SYM:ONE]",
        "[SYM:PROD_ANCHOR]",
        "sym.prod_anchor",
        Formality::Formal,
    );
    let ingest_sym = service
        .ingest_starter_pack_drafts(vec![StarterPackReview {
            candidate: sym,
            reviewer_id: "reviewer-1".to_string(),
            checklist: ReviewChecklist::all_passed(),
        }])
        .expect("ingest returns quarantine record");
    assert!(ingest_sym.approved.is_empty());
    assert!(ingest_sym.quarantined[0]
        .1
        .contains(&RejectionReason::UnauthorizedAuthorForProduction));
    assert_eq!(
        service.finalize_bootstrap_to_production().unwrap_err(),
        CorpusError::CannotServeEmptyCorpus
    );
    assert_eq!(service.deployment_mode(), DeploymentMode::BootstrapGrowth);

    let mut authored = single_anchor_draft(
        "d-authored",
        "s-authored",
        Some(ticket_id.clone()),
        "[SYM:PROD_ANCHOR] [SYM:TWO]",
        "[SYM:PROD_ANCHOR]",
        "sym.prod_anchor",
        Formality::Formal,
    );
    authored.origin = ContentOrigin::AuthoredProduction {
        author_id: "opus-author".to_string(),
        model_class: AuthorModelClass::ClaudeOpus,
    };
    authored.rights = DataRightsTag::OriginalKotogramMit;

    let ingest_ok = service
        .ingest_starter_pack_drafts(vec![StarterPackReview {
            candidate: authored,
            reviewer_id: "independent-reviewer".to_string(),
            checklist: ReviewChecklist::all_passed(),
        }])
        .expect("authored draft approved");
    assert_eq!(ingest_ok.approved, vec![DraftId::new("d-authored")]);
    assert!(ingest_ok.quarantined.is_empty());

    let (report, health) = service
        .finalize_bootstrap_to_production()
        .expect("production-only bootstrap finalizes");
    assert_eq!(report.new_version, 1);
    assert_eq!(
        health,
        CorpusHealth::Healthy {
            approved_count: 1,
            snapshot_version: 1,
        }
    );
    assert!(matches!(
        service.ticket_queue().get(&ticket_id).unwrap().status,
        TicketStatus::Fulfilled {
            promoted_version: 1,
            ..
        }
    ));
}

fn verify_reloaded_child(dir: &Path) {
    let expected_digest = std::env::var(CHILD_DIGEST_ENV).expect("expected digest env");
    let ticket_a = kg_corpus::TicketId(std::env::var(CHILD_TICKET_A_ENV).expect("ticket a env"));
    let ticket_b = kg_corpus::TicketId(std::env::var(CHILD_TICKET_B_ENV).expect("ticket b env"));
    let ticket_c = kg_corpus::TicketId(std::env::var(CHILD_TICKET_C_ENV).expect("ticket c env"));
    let max_seq: u64 = std::env::var(CHILD_MAX_SEQ_ENV)
        .expect("max seq env")
        .parse()
        .expect("parse max seq");

    let mut reloaded = CorpusService::load_from_dir(dir, DeploymentMode::ProductionServe)
        .expect("child reloads persisted corpus cleanly");
    assert_eq!(reloaded.snapshot().version(), 1);
    assert_eq!(reloaded.snapshot().digest().as_str(), expected_digest);
    assert_eq!(reloaded.snapshot().len(), 1);
    assert_eq!(reloaded.holdout_wall().len(), 1);
    assert_eq!(reloaded.ticket_queue().len(), 3);
    assert_eq!(reloaded.staging_queue().pending_count(), 1);
    assert_eq!(reloaded.staging_queue().quarantined_count(), 1);

    assert!(matches!(
        reloaded.ticket_queue().get(&ticket_a).unwrap().status,
        TicketStatus::Fulfilled {
            promoted_version: 1,
            ..
        }
    ));
    let tb = reloaded.ticket_queue().get(&ticket_b).unwrap();
    assert_eq!(tb.status, TicketStatus::Open);
    assert_eq!(tb.demand_count, 2);
    assert!(matches!(
        reloaded.ticket_queue().get(&ticket_c).unwrap().status,
        TicketStatus::InStaging { .. }
    ));

    let hit = reloaded
        .select_or_request(
            &lp("sym.live_a"),
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &SentenceConstraints::with_formality(Formality::Polite),
            &NoveltyHistory::new(),
        )
        .expect("select live anchor");
    match hit {
        SelectionOutcome::Hit { matched, .. } => {
            assert_eq!(matched.sentence.id, SentenceId::new("s-live-a"));
            assert_eq!(matched.span_proof.snapshot_digest.as_str(), expected_digest);
        }
        other => panic!("expected Hit after restart, got {other:?}"),
    }

    let miss = reloaded
        .select_or_request(
            &lp("sym.brand_new_d"),
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &SentenceConstraints::with_formality(Formality::Polite),
            &NoveltyHistory::new(),
        )
        .expect("select new anchor emits ticket");
    match miss {
        SelectionOutcome::Miss {
            ticket,
            ticket_created,
            ..
        } => {
            assert!(ticket_created);
            assert!(
                ticket.created_seq > max_seq,
                "expected created_seq > {max_seq}, got {}",
                ticket.created_seq
            );
        }
        other => panic!("expected Miss for brand new LP, got {other:?}"),
    }

    let leak_id = reloaded
        .submit_draft(single_anchor_draft(
            "d-child-leak",
            "s-child-leak",
            None,
            "[SYM:PERSIST_HOLDOUT] [SYM:END]",
            "[SYM:PERSIST_HOLDOUT]",
            "sym.live_a",
            Formality::Polite,
        ))
        .expect("submit draft");
    let leak_err = reloaded
        .approve_draft(&leak_id, "reviewer-child", ReviewChecklist::all_passed())
        .expect_err("reloaded holdout wall must reject leak");
    assert!(matches!(leak_err, CorpusError::PromotionBlocked { .. }));
}

#[test]
fn r4_lc_13_disk_persistence_roundtrip_across_process_restart() {
    if let Some(child_dir) = std::env::var_os(CHILD_DIR_ENV) {
        verify_reloaded_child(Path::new(&child_dir));
        return;
    }

    let tmp = tempfile::tempdir().expect("create tempdir");
    let state_dir = tmp.path().join("corpus-state");

    let holdout = HoldoutWall::from_entries([HoldoutEntry::new(
        SentenceId::new("h-persist-1"),
        edition(),
        "[SYM:PERSIST_HOLDOUT] [SYM:END]",
        set_lps(&["sym.live_a"]),
    )]);
    let mut service =
        CorpusService::bootstrap_empty(edition(), SnapshotPolicy::AllowSymbolicFixtures, holdout)
            .expect("bootstrap_empty");

    let batch = service
        .request_starter_pack(&[
            StarterPackTarget::new(
                lp("sym.live_a"),
                BTreeSet::new(),
                BTreeSet::new(),
                SentenceConstraints::with_formality(Formality::Polite),
            ),
            StarterPackTarget::new(
                lp("sym.open_b"),
                BTreeSet::new(),
                BTreeSet::new(),
                SentenceConstraints::with_formality(Formality::Polite),
            ),
            StarterPackTarget::new(
                lp("sym.open_b"),
                BTreeSet::new(),
                BTreeSet::new(),
                SentenceConstraints::with_formality(Formality::Polite),
            ),
            StarterPackTarget::new(
                lp("sym.staged_c"),
                BTreeSet::new(),
                BTreeSet::new(),
                SentenceConstraints::with_formality(Formality::Casual),
            ),
        ])
        .expect("plan targets");
    let ticket_a = batch.tickets[0].id.clone();
    let ticket_b = batch.tickets[1].id.clone();
    let ticket_c = batch.tickets[2].id.clone();
    let max_seq = batch
        .tickets
        .iter()
        .map(|t| t.created_seq)
        .max()
        .expect("non-empty batch");

    let d_a = service
        .submit_draft(single_anchor_draft(
            "d-live-a",
            "s-live-a",
            Some(ticket_a.clone()),
            "[SYM:LIVE_A] [SYM:FRAME]",
            "[SYM:LIVE_A]",
            "sym.live_a",
            Formality::Polite,
        ))
        .expect("submit a");
    service
        .approve_draft(&d_a, "reviewer-1", ReviewChecklist::all_passed())
        .expect("approve a");
    service.promote_staged().expect("promote a");

    service
        .submit_draft(single_anchor_draft(
            "d-pending-c",
            "s-pending-c",
            Some(ticket_c.clone()),
            "[SYM:PENDING_C] [SYM:FRAME]",
            "[SYM:PENDING_C]",
            "sym.staged_c",
            Formality::Casual,
        ))
        .expect("submit pending c");

    let d_rej = service
        .submit_draft(single_anchor_draft(
            "d-rej",
            "s-rej",
            None,
            "[SYM:REJ] [SYM:FRAME]",
            "[SYM:REJ]",
            "sym.open_b",
            Formality::Polite,
        ))
        .expect("submit rejected");
    service
        .reject_draft(&d_rej, "reviewer-2", Vec::new())
        .expect("reject draft");

    let expected_digest = service.snapshot().digest().as_str().to_string();
    let standalone_snap = tmp.path().join("standalone-snap.json");
    save_snapshot(&standalone_snap, &service.snapshot()).expect("save standalone snapshot");
    let loaded_snap =
        load_snapshot(&standalone_snap, service.holdout_wall()).expect("load standalone snapshot");
    assert_eq!(loaded_snap, *service.snapshot());

    let standalone_queue = tmp.path().join("standalone-queue.json");
    let queue_digest = save_ticket_queue(&standalone_queue, service.ticket_queue())
        .expect("save standalone ticket queue");
    assert_eq!(queue_digest.len(), 64);
    let loaded_queue = load_ticket_queue(&standalone_queue).expect("load standalone ticket queue");
    assert_eq!(&loaded_queue, service.ticket_queue());

    service.save_to_dir(&state_dir).expect("save corpus dir");
    for entry in fs::read_dir(&state_dir).expect("read state dir") {
        let name = entry.expect("dir entry").file_name();
        let name = name.to_string_lossy();
        assert!(
            !name.ends_with(".tmp"),
            "atomic write left temporary file `{name}` behind"
        );
    }

    drop(service);

    let exe = std::env::current_exe().expect("current test binary path");
    let output = Command::new(exe)
        .args([
            "--exact",
            "r4_lc_13_disk_persistence_roundtrip_across_process_restart",
        ])
        .env(CHILD_DIR_ENV, &state_dir)
        .env(CHILD_DIGEST_ENV, &expected_digest)
        .env(CHILD_TICKET_A_ENV, ticket_a.as_str())
        .env(CHILD_TICKET_B_ENV, ticket_b.as_str())
        .env(CHILD_TICKET_C_ENV, ticket_c.as_str())
        .env(CHILD_MAX_SEQ_ENV, max_seq.to_string())
        .output()
        .expect("spawn child reload process");

    assert!(
        output.status.success(),
        "child process reload failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn r4_lc_13_multi_step_bootstrap_persists_across_restarts() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let dir = tmp.path().join("staged-bootstrap");

    let target = StarterPackTarget::new(
        lp("sym.step_anchor"),
        BTreeSet::new(),
        BTreeSet::new(),
        SentenceConstraints::with_formality(Formality::Polite),
    );
    let ticket_id = {
        let mut init = CorpusService::bootstrap_empty(
            edition(),
            SnapshotPolicy::AllowSymbolicFixtures,
            HoldoutWall::new(),
        )
        .expect("init");
        let batch = init
            .request_starter_pack(std::slice::from_ref(&target))
            .expect("plan");
        init.save_to_dir(&dir).expect("save after plan");
        batch.tickets[0].id.clone()
    };

    {
        let mut ingest_svc =
            CorpusService::load_from_dir(&dir, DeploymentMode::BootstrapGrowth).expect("reload");
        let report = ingest_svc
            .ingest_starter_pack_drafts(vec![StarterPackReview {
                candidate: single_anchor_draft(
                    "d-step",
                    "s-step",
                    Some(ticket_id.clone()),
                    "[SYM:STEP_ANCHOR] [SYM:OK]",
                    "[SYM:STEP_ANCHOR]",
                    "sym.step_anchor",
                    Formality::Polite,
                ),
                reviewer_id: "reviewer-1".to_string(),
                checklist: ReviewChecklist::all_passed(),
            }])
            .expect("ingest");
        assert_eq!(report.approved.len(), 1);
        ingest_svc.save_to_dir(&dir).expect("save after ingest");
    }

    let promoted_digest = {
        let mut promote_svc =
            CorpusService::load_from_dir(&dir, DeploymentMode::BootstrapGrowth).expect("reload");
        let (report, health) = promote_svc
            .finalize_bootstrap_to_production()
            .expect("finalize");
        assert_eq!(report.new_version, 1);
        assert!(matches!(health, CorpusHealth::Healthy { .. }));
        promote_svc.save_to_dir(&dir).expect("save after promote");
        report.new_digest
    };

    let mut serve_svc = CorpusService::load_from_dir(&dir, DeploymentMode::ProductionServe)
        .expect("reload in production");
    assert_eq!(serve_svc.snapshot().digest(), &promoted_digest);
    assert!(matches!(
        serve_svc.ticket_queue().get(&ticket_id).unwrap().status,
        TicketStatus::Fulfilled { .. }
    ));
    let outcome = serve_svc
        .select_or_request(
            &target.anchor_lp,
            &[],
            &BTreeSet::new(),
            &BTreeSet::new(),
            &target.constraints,
            &NoveltyHistory::new(),
        )
        .expect("serve");
    assert!(matches!(outcome, SelectionOutcome::Hit { .. }));
}

#[test]
fn r4_lc_13_disk_reload_rejects_tampered_snapshot_indexes_and_ticket_queue() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let dir = tmp.path().join("tamper");

    let mut service = CorpusService::bootstrap_empty(
        edition(),
        SnapshotPolicy::AllowSymbolicFixtures,
        HoldoutWall::from_entries([HoldoutEntry::new(
            SentenceId::new("h-1"),
            edition(),
            "[SYM:HOLDOUT]",
            set_lps(&["sym.h"]),
        )]),
    )
    .expect("bootstrap_empty");
    let batch = service
        .request_starter_pack(&[StarterPackTarget::new(
            lp("sym.a"),
            BTreeSet::new(),
            BTreeSet::new(),
            SentenceConstraints::with_formality(Formality::Polite),
        )])
        .expect("plan");
    let did = service
        .submit_draft(single_anchor_draft(
            "d-a",
            "s-a",
            Some(batch.tickets[0].id.clone()),
            "[SYM:A] [SYM:BODY]",
            "[SYM:A]",
            "sym.a",
            Formality::Polite,
        ))
        .expect("submit");
    service
        .approve_draft(&did, "reviewer-1", ReviewChecklist::all_passed())
        .expect("approve");
    service.promote_staged().expect("promote");
    service.save_to_dir(&dir).expect("save dir");

    let snap_path = dir.join(SNAPSHOT_FILE);
    let snap_raw = fs::read_to_string(&snap_path).expect("read snapshot");

    let surface_tampered = tmp.path().join("snap-surface.json");
    fs::write(
        &surface_tampered,
        snap_raw.replace("[SYM:BODY]", "[SYM:EVIL]"),
    )
    .unwrap();
    assert!(matches!(
        load_snapshot(&surface_tampered, service.holdout_wall()),
        Err(CorpusError::SnapshotIntegrityFailed { .. })
    ));

    let formality_tampered = tmp.path().join("snap-formality.json");
    fs::write(
        &formality_tampered,
        snap_raw.replace("\"formality\": \"polite\"", "\"formality\": \"formal\""),
    )
    .unwrap();
    assert!(matches!(
        load_snapshot(&formality_tampered, service.holdout_wall()),
        Err(CorpusError::SnapshotIntegrityFailed { .. })
    ));

    let mut snap_json: serde_json::Value = serde_json::from_str(&snap_raw).unwrap();
    snap_json["by_anchor"] = serde_json::json!({});
    let index_tampered = tmp.path().join("snap-index.json");
    fs::write(&index_tampered, serde_json::to_vec(&snap_json).unwrap()).unwrap();
    assert!(matches!(
        load_snapshot(&index_tampered, service.holdout_wall()),
        Err(CorpusError::SnapshotIntegrityFailed { .. })
    ));

    let colliding_holdout = HoldoutWall::from_entries([HoldoutEntry::new(
        SentenceId::new("h-collide"),
        edition(),
        "[SYM:A] [SYM:BODY]",
        set_lps(&["sym.a"]),
    )]);
    assert!(matches!(
        load_snapshot(&snap_path, &colliding_holdout),
        Err(CorpusError::HoldoutWallViolation { .. })
    ));

    let queue_path = dir.join(TICKET_QUEUE_FILE);
    let queue_raw = fs::read_to_string(&queue_path).expect("read ticket queue");

    let demand_tampered = tmp.path().join("queue-demand.json");
    fs::write(
        &demand_tampered,
        queue_raw.replace("\"demand_count\": 1", "\"demand_count\": 99"),
    )
    .unwrap();
    assert!(matches!(
        load_ticket_queue(&demand_tampered),
        Err(CorpusError::PersistenceIntegrityFailed {
            artifact: "ticket_queue",
            ..
        })
    ));

    let schema_tampered = tmp.path().join("queue-schema.json");
    fs::write(
        &schema_tampered,
        queue_raw.replace(TICKET_QUEUE_SCHEMA, "kotogram-ticket-queue/v999"),
    )
    .unwrap();
    assert!(matches!(
        load_ticket_queue(&schema_tampered),
        Err(CorpusError::PersistenceIntegrityFailed {
            artifact: "ticket_queue",
            ..
        })
    ));

    let mut queue_json: serde_json::Value = serde_json::from_str(&queue_raw).unwrap();
    queue_json["payload"]["next_seq"] = serde_json::json!(0);
    let forged_compact = serde_json::to_vec(&queue_json["payload"]).unwrap();
    let mut hasher = Sha256::new();
    hasher.update(TICKET_QUEUE_SCHEMA.as_bytes());
    hasher.update(b"\0");
    hasher.update((forged_compact.len() as u64).to_be_bytes());
    hasher.update(&forged_compact);
    queue_json["digest"] = serde_json::json!(hex::encode(hasher.finalize()));
    let forged_path = tmp.path().join("queue-forged-seq.json");
    fs::write(&forged_path, serde_json::to_vec(&queue_json).unwrap()).unwrap();
    assert!(matches!(
        load_ticket_queue(&forged_path),
        Err(CorpusError::PersistenceIntegrityFailed {
            artifact: "ticket_queue",
            ..
        })
    ));

    let holdout_path = dir.join(HOLDOUT_WALL_FILE);
    let holdout_raw = fs::read_to_string(&holdout_path).unwrap();
    let holdout_tampered = tmp.path().join("holdout-tampered.json");
    fs::write(
        &holdout_tampered,
        holdout_raw.replace("[SYM:HOLDOUT]", "[SYM:OTHER]"),
    )
    .unwrap();
    assert!(matches!(
        load_holdout_wall(&holdout_tampered),
        Err(CorpusError::PersistenceIntegrityFailed {
            artifact: "holdout_wall",
            ..
        })
    ));

    let staging_path = dir.join(STAGING_QUEUE_FILE);
    let staging_raw = fs::read_to_string(&staging_path).unwrap();
    let staging_tampered_str = staging_raw.replace("fixture-author", "fixture-evil");
    assert_ne!(staging_tampered_str, staging_raw);
    let staging_tampered = tmp.path().join("staging-tampered.json");
    fs::write(&staging_tampered, staging_tampered_str).unwrap();
    assert!(matches!(
        load_staging_queue(&staging_tampered),
        Err(CorpusError::PersistenceIntegrityFailed {
            artifact: "staging_queue",
            ..
        })
    ));

    let corrupt = tmp.path().join("corrupt.json");
    fs::write(&corrupt, "{not valid json").unwrap();
    assert!(matches!(
        load_snapshot(&corrupt, &HoldoutWall::new()),
        Err(CorpusError::SnapshotIntegrityFailed { .. })
    ));
    assert!(matches!(
        load_ticket_queue(&corrupt),
        Err(CorpusError::PersistenceIntegrityFailed { .. })
    ));
    assert!(matches!(
        load_snapshot(&tmp.path().join("missing.json"), &HoldoutWall::new()),
        Err(CorpusError::PersistenceIo { .. })
    ));
}

#[test]
fn r4_lc_14_contracts_need_ticket_and_relaxation_parity() {
    let formalities = [
        (Formality::Casual, kg_contracts::RegisterFormality::Casual),
        (Formality::Polite, kg_contracts::RegisterFormality::Polite),
        (Formality::Formal, kg_contracts::RegisterFormality::Formal),
        (Formality::Written, kg_contracts::RegisterFormality::Written),
        (
            Formality::Kenjougo,
            kg_contracts::RegisterFormality::Kenjougo,
        ),
        (
            Formality::Sonkeigo,
            kg_contracts::RegisterFormality::Sonkeigo,
        ),
    ];
    for (local, contract) in formalities {
        assert_eq!(kg_contracts::RegisterFormality::from(local), contract);
        assert_eq!(Formality::from(contract), local);
        assert_eq!(
            serde_json::to_string(&local).unwrap(),
            serde_json::to_string(&contract).unwrap()
        );
    }

    assert_eq!(
        kg_contracts::RelaxationLevel::try_from(RelaxationApplied::None).unwrap(),
        kg_contracts::RelaxationLevel::Strict
    );
    assert_eq!(
        kg_contracts::RelaxationLevel::try_from(RelaxationApplied::OptionalDueRelaxed).unwrap(),
        kg_contracts::RelaxationLevel::RelaxedOptionalDue
    );
    assert_eq!(
        kg_contracts::RelaxationLevel::try_from(RelaxationApplied::NoveltyRelaxed).unwrap(),
        kg_contracts::RelaxationLevel::RelaxedNovelty
    );
    assert_eq!(
        RelaxationApplied::from(kg_contracts::RelaxationLevel::Strict),
        RelaxationApplied::None
    );
    assert_eq!(
        RelaxationApplied::from(kg_contracts::RelaxationLevel::RelaxedOptionalDue),
        RelaxationApplied::OptionalDueRelaxed
    );
    assert_eq!(
        RelaxationApplied::from(kg_contracts::RelaxationLevel::RelaxedNovelty),
        RelaxationApplied::NoveltyRelaxed
    );
    let combined_err =
        kg_contracts::RelaxationLevel::try_from(RelaxationApplied::OptionalDueAndNoveltyRelaxed)
            .expect_err(
                "kg-contracts lacks OptionalDueAndNoveltyRelaxed and must not silently truncate",
            );
    assert!(matches!(
        combined_err,
        CorpusError::ContractMappingFailed {
            field: "relaxation_level",
            ..
        }
    ));

    assert_eq!(
        kg_contracts::FixtureKind::from(&ContentOrigin::AuthoredProduction {
            author_id: "opus".to_string(),
            model_class: AuthorModelClass::ClaudeOpus,
        }),
        kg_contracts::FixtureKind::Production
    );
    assert_eq!(
        kg_contracts::FixtureKind::from(&ContentOrigin::SymbolicFixture {
            author_id: "fixture".to_string(),
        }),
        kg_contracts::FixtureKind::SymbolicFixture
    );

    assert_eq!(
        TicketStatus::Open.to_contract_status(),
        kg_contracts::CorpusTicketStatus::Queued
    );
    assert_eq!(
        TicketStatus::InStaging {
            draft_ids: vec![DraftId::new("d-1")],
        }
        .to_contract_status(),
        kg_contracts::CorpusTicketStatus::Drafted
    );
    assert_eq!(
        TicketStatus::Fulfilled {
            sentence_id: SentenceId::new("s-1"),
            promoted_version: 2,
        }
        .to_contract_status(),
        kg_contracts::CorpusTicketStatus::Approved
    );
    assert_eq!(
        TicketStatus::Closed.to_contract_status(),
        kg_contracts::CorpusTicketStatus::Superseded
    );

    let full_constraints = SentenceConstraints {
        required_formality: Some(Formality::Formal),
        allowed_formalities: BTreeSet::from([Formality::Formal, Formality::Written]),
        required_stance_tags: BTreeSet::from(["neutral,spoken".to_string(), "work".to_string()]),
        forbidden_stance_tags: BTreeSet::from(["slang".to_string()]),
        min_char_len: Some(6),
        max_char_len: Some(40),
        require_discontinuous_anchor: true,
    };
    for reason in [
        TicketReason::AnchorPoolEmpty,
        TicketReason::NoHardConstraintMatch,
        TicketReason::LowDiversitySupply,
    ] {
        let mut need = CanonicalNeed {
            edition: edition(),
            anchor_lp: lp("sym.anchor"),
            co_target_lps: BTreeSet::new(),
            allowed_support: set_lps(&["sym.anchor", "sym.sup", "sym.forbid"]),
            forbidden_untaught: set_lps(&["sym.forbid"]),
            constraints: full_constraints.clone(),
            reason,
        };
        let contract_need = need
            .to_contract_need(Some("sha256:abc123"), kg_contracts::RelaxationLevel::Strict)
            .expect("convert to contract need");
        assert!(contract_need.optional_weighted_due.is_empty());
        assert_eq!(contract_need.allowed_support.len(), 1);
        assert!(contract_need
            .allowed_support
            .contains(&kg_contracts::LpId::new("sym.sup").unwrap()));
        assert_eq!(
            need.contract_dedup_key(Some("sha256:abc123"), kg_contracts::RelaxationLevel::Strict)
                .unwrap(),
            contract_need.canonical_dedup_key().unwrap()
        );

        need = CanonicalNeed::new(
            need.edition,
            need.anchor_lp,
            &need.allowed_support,
            &need.forbidden_untaught,
            need.constraints,
            need.reason,
        );
        let roundtripped =
            CanonicalNeed::from_contract_need(&contract_need).expect("roundtrip contract need");
        assert_eq!(roundtripped, need);
    }

    let mut service = CorpusService::bootstrap_empty(
        edition(),
        SnapshotPolicy::AllowSymbolicFixtures,
        HoldoutWall::new(),
    )
    .expect("bootstrap_empty");
    let mut novelty_a = NoveltyHistory::new();
    novelty_a.record_seen(SentenceId::new("alice-private-1"), 3);
    let mut novelty_b = NoveltyHistory::new();
    novelty_b.record_seen(SentenceId::new("bob-private-9"), 55);

    let t_a = match service
        .select_or_request(
            &lp("sym.target"),
            &[WeightedDueLp::new(lp("sym.sup"), 0.91)],
            &set_lps(&["sym.sup", "sym.forbid"]),
            &set_lps(&["sym.forbid"]),
            &SentenceConstraints::with_formality(Formality::Polite),
            &novelty_a,
        )
        .unwrap()
    {
        SelectionOutcome::Miss { ticket, .. } => *ticket,
        other => panic!("expected Miss, got {other:?}"),
    };
    let t_b = match service
        .select_or_request(
            &lp("sym.target"),
            &[WeightedDueLp::new(lp("sym.sup"), 0.14)],
            &set_lps(&["sym.sup"]),
            &set_lps(&["sym.forbid"]),
            &SentenceConstraints::with_formality(Formality::Polite),
            &novelty_b,
        )
        .unwrap()
    {
        SelectionOutcome::Miss { ticket, .. } => *ticket,
        other => panic!("expected Miss, got {other:?}"),
    };

    let ct_a = t_a
        .to_contract_ticket(
            None,
            kg_contracts::FixtureKind::SymbolicFixture,
            1_700_000_000,
        )
        .expect("contract ticket a");
    let ct_b = t_b
        .to_contract_ticket(
            None,
            kg_contracts::FixtureKind::SymbolicFixture,
            1_700_000_000,
        )
        .expect("contract ticket b");
    assert_eq!(ct_a, ct_b);
    assert_eq!(ct_a.schema, kg_contracts::CORPUS_TICKET_SCHEMA);
    assert_eq!(ct_a.dedup_key, ct_a.need.canonical_dedup_key().unwrap());
    assert_eq!(
        ct_a.ticket_id.as_str(),
        format!("tkt_{}", &ct_a.dedup_key[..16])
    );
    assert_eq!(t_a.id.as_str().len(), "tkt_".len() + 24);
    assert_ne!(t_a.id.as_str(), ct_a.ticket_id.as_str());
    ct_a.validate().expect("contract ticket validates");

    let wire_json = serde_json::to_string(&ct_a).expect("serialize contract ticket");
    assert!(!wire_json.contains("alice-private"));
    assert!(!wire_json.contains("bob-private"));
    assert!(!wire_json.contains("0.91"));
    assert!(!wire_json.contains("0.14"));
    let parsed: kg_contracts::CorpusTicket =
        serde_json::from_str(&wire_json).expect("deserialize contract ticket");
    parsed.validate().expect("deserialized ticket validates");
    assert_eq!(
        CanonicalNeed::from_contract_need(&parsed.need).unwrap(),
        t_a.need
    );

    let blank_edition = CanonicalNeed::new(
        EditionId::new("  "),
        lp("sym.target"),
        &BTreeSet::new(),
        &BTreeSet::new(),
        SentenceConstraints::default(),
        TicketReason::AnchorPoolEmpty,
    );
    assert!(matches!(
        blank_edition.to_contract_need(None, kg_contracts::RelaxationLevel::Strict),
        Err(CorpusError::ContractMappingFailed {
            field: "edition",
            ..
        })
    ));

    let mut unknown_constraint = parsed.need.clone();
    unknown_constraint
        .constraints
        .insert("kg.future_hard_rule".to_string(), "1".to_string());
    assert!(matches!(
        CanonicalNeed::from_contract_need(&unknown_constraint),
        Err(CorpusError::ContractMappingFailed {
            field: "constraints",
            ..
        })
    ));

    let mut bad_bool = parsed.need.clone();
    bad_bool.constraints.insert(
        "kg.require_discontinuous_anchor".to_string(),
        "maybe".to_string(),
    );
    assert!(matches!(
        CanonicalNeed::from_contract_need(&bad_bool),
        Err(CorpusError::ContractMappingFailed { .. })
    ));

    let hand_built = kg_contracts::CorpusNeed {
        edition: kg_contracts::EditionRef::unratified(),
        anchor_lp: kg_contracts::LpId::new("sym.hand").unwrap(),
        optional_weighted_due: BTreeMap::from([(
            kg_contracts::LpId::new("sym.due").unwrap(),
            5000,
        )]),
        allowed_support: BTreeSet::from([kg_contracts::LpId::new("sym.sup").unwrap()]),
        forbidden_untaught: BTreeSet::new(),
        required_register: Some(kg_contracts::RegisterFormality::Casual),
        constraints: BTreeMap::new(),
        relaxation_level: kg_contracts::RelaxationLevel::RelaxedOptionalDue,
    };
    let imported = CanonicalNeed::from_contract_need(&hand_built).expect("import hand-built need");
    assert_eq!(imported.reason, TicketReason::NoHardConstraintMatch);
    assert_eq!(
        imported.constraints.required_formality,
        Some(Formality::Casual)
    );
}
