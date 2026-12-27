#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use kg_contracts::{CorpusTicket, CorpusTicketStatus, FixtureKind};
use kg_corpus::{
    AuthorModelClass, ContentOrigin, CorpusError, CorpusService, DataRightsTag, DeploymentMode,
    DraftCandidate, DraftId, EditionId, Formality, HoldoutEntry, LinguisticValidity, LpId,
    LpSpanBinding, PoolKind, ReviewChecklist, SentenceConstraints, SentenceId, SpanRole,
    StarterPackReview, StarterPackTarget, TextSpan, TicketId,
};
use serde::Serialize;
use serde_json::Value;
use tempfile::TempDir;

const EDITION: &str = "unratified-sym-cli";

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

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

fn write_json<T: Serialize>(dir: &Path, name: &str, value: &T) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
    path
}

fn run_corpus_raw(args: &[&str]) -> Output {
    Command::new(kg_bin())
        .arg("corpus")
        .args(args)
        .output()
        .expect("run kg corpus")
}

fn run_corpus_json(args: &[&str]) -> Value {
    let out = run_corpus_raw(args);
    assert!(
        out.status.success(),
        "kg corpus {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("parse kg corpus JSON stdout")
}

fn sym_draft(
    draft_id: &str,
    sentence_id: &str,
    ticket_id: Option<TicketId>,
    surface: &str,
    token: &str,
    anchor_lp: &str,
    formality: Formality,
) -> DraftCandidate {
    DraftCandidate {
        draft_id: DraftId::new(draft_id),
        ticket_id,
        sentence_id: SentenceId::new(sentence_id),
        edition: EditionId::new(EDITION),
        pool: PoolKind::LiveTraining,
        surface: surface.to_string(),
        anchor_lps: lp_set(&[anchor_lp]),
        lp_bindings: vec![LpSpanBinding {
            lp_id: lp(anchor_lp),
            spans: vec![span_of(surface, token, SpanRole::AnchorPrimary)],
            required: true,
        }],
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
fn corpus_cli_bootstrap_plan_reject_approve_promote_and_production_reuse() {
    let tmp = TempDir::new().unwrap();
    let corpus_dir = tmp.path().join("corpus");
    let corpus_arg = corpus_dir.to_str().unwrap();

    let holdouts = vec![HoldoutEntry::new(
        SentenceId::new("holdout-cli-01"),
        EditionId::new(EDITION),
        "[SYM:HOLDOUT_ALPHA] [SYM:FRAME]",
        lp_set(&["sym.alpha"]),
    )];
    let holdout_path = write_json(tmp.path(), "holdout.json", &holdouts);

    // 1. Init from zero in bootstrap_growth with symbolic fixtures enabled.
    let init_val = run_corpus_json(&[
        "init",
        "--dir",
        corpus_arg,
        "--edition",
        EDITION,
        "--allow-symbolic-fixtures",
        "--holdout",
        holdout_path.to_str().unwrap(),
    ]);
    assert_eq!(init_val["edition"], EDITION);
    assert_eq!(init_val["policy"], "allow_symbolic_fixtures");
    assert_eq!(init_val["deployment_mode"], "bootstrap_growth");
    assert_eq!(init_val["snapshot_version"], 0);
    assert_eq!(init_val["approved_count"], 0);
    assert_eq!(init_val["holdout_count"], 1);
    assert_eq!(init_val["health"]["status"], "empty_bootstrap");

    // Empty corpus refuses transition to production_serve.
    let empty_promote = run_corpus_raw(&["promote", "--dir", corpus_arg, "--enter-production"]);
    assert!(!empty_promote.status.success());

    let target_alpha = StarterPackTarget::new(
        lp("sym.alpha"),
        lp_set(&["sym.base", "sym.untaught"]),
        lp_set(&["sym.untaught"]),
        SentenceConstraints::with_formality(Formality::Polite),
    );
    let target_alpha_dup = StarterPackTarget::new(
        lp("sym.alpha"),
        lp_set(&["sym.base"]),
        lp_set(&["sym.untaught"]),
        SentenceConstraints::with_formality(Formality::Polite),
    );
    let target_beta = StarterPackTarget::new(
        lp("sym.beta"),
        lp_set(&["sym.base"]),
        lp_set(&["sym.untaught"]),
        SentenceConstraints::with_formality(Formality::Casual),
    );
    let target_alpha_path = write_json(tmp.path(), "target_alpha.json", &target_alpha);
    let targets_path = write_json(
        tmp.path(),
        "targets.json",
        &vec![target_alpha.clone(), target_alpha_dup, target_beta],
    );

    // ProductionServe query against empty snapshot reports MisconfiguredZeroContent.
    let empty_select = run_corpus_json(&[
        "select",
        "--dir",
        corpus_arg,
        "--target",
        target_alpha_path.to_str().unwrap(),
        "--mode",
        "production-serve",
    ]);
    assert_eq!(empty_select["outcome"], "misconfigured_zero_content");

    // 2. Plan starter-pack targets (deduplicates alpha, emits kg-contracts tickets).
    let plan_val = run_corpus_json(&[
        "plan",
        "--dir",
        corpus_arg,
        "--targets",
        targets_path.to_str().unwrap(),
        "--created-at-ms",
        "1700000000000",
    ]);
    assert_eq!(plan_val["newly_created"], 2);
    assert_eq!(plan_val["deduplicated"], 1);
    assert_eq!(plan_val["already_covered"], 0);
    let tickets = plan_val["tickets"].as_array().unwrap();
    assert_eq!(tickets.len(), 2);
    let ticket_alpha_id: TicketId = serde_json::from_value(tickets[0]["id"].clone()).unwrap();
    let ticket_beta_id: TicketId = serde_json::from_value(tickets[1]["id"].clone()).unwrap();

    let contract_tickets: Vec<CorpusTicket> =
        serde_json::from_value(plan_val["contract_tickets"].clone()).unwrap();
    assert_eq!(contract_tickets.len(), 2);
    for ct in &contract_tickets {
        ct.validate().expect("contract ticket must validate");
        assert_eq!(ct.fixture_kind, FixtureKind::SymbolicFixture);
        assert_eq!(ct.status, CorpusTicketStatus::Queued);
        assert_eq!(ct.created_at_ms, 1_700_000_000_000);
        assert!(ct.need.optional_weighted_due.is_empty());
    }

    // 3. Ingest mixed batch: reject holdout leak, self-approval, and restricted rights; approve 2.
    let mut restricted = sym_draft(
        "d-restricted",
        "s-restricted",
        Some(ticket_beta_id.clone()),
        "[SYM:RESTRICTED_BETA] [SYM:FRAME]",
        "[SYM:RESTRICTED_BETA]",
        "sym.beta",
        Formality::Casual,
    );
    restricted.rights = DataRightsTag::RestrictedQuarantine {
        source_dataset: "RESTRICTED_REF".to_string(),
        reason: "restricted license".to_string(),
    };

    let reviews = vec![
        StarterPackReview {
            candidate: sym_draft(
                "d-leak",
                "s-leak",
                Some(ticket_alpha_id.clone()),
                "  [SYM:HOLDOUT_ALPHA]   [SYM:FRAME] ",
                "[SYM:HOLDOUT_ALPHA]",
                "sym.alpha",
                Formality::Polite,
            ),
            reviewer_id: "sym-reviewer".to_string(),
            checklist: ReviewChecklist::all_passed(),
        },
        StarterPackReview {
            candidate: sym_draft(
                "d-self",
                "s-self",
                Some(ticket_alpha_id.clone()),
                "[SYM:SELF_ALPHA] [SYM:FRAME]",
                "[SYM:SELF_ALPHA]",
                "sym.alpha",
                Formality::Polite,
            ),
            reviewer_id: "sym-author".to_string(),
            checklist: ReviewChecklist::all_passed(),
        },
        StarterPackReview {
            candidate: restricted,
            reviewer_id: "sym-reviewer".to_string(),
            checklist: ReviewChecklist::all_passed(),
        },
        StarterPackReview {
            candidate: sym_draft(
                "d-alpha-ok",
                "s-alpha-ok",
                Some(ticket_alpha_id.clone()),
                "[SYM:ALPHA_OK] [SYM:FRAME]",
                "[SYM:ALPHA_OK]",
                "sym.alpha",
                Formality::Polite,
            ),
            reviewer_id: "sym-reviewer".to_string(),
            checklist: ReviewChecklist::all_passed(),
        },
        StarterPackReview {
            candidate: sym_draft(
                "d-beta-ok",
                "s-beta-ok",
                Some(ticket_beta_id.clone()),
                "[SYM:BETA_OK] [SYM:FRAME]",
                "[SYM:BETA_OK]",
                "sym.beta",
                Formality::Casual,
            ),
            reviewer_id: "sym-reviewer".to_string(),
            checklist: ReviewChecklist::all_passed(),
        },
    ];
    let reviews_path = write_json(tmp.path(), "reviews.json", &reviews);
    let ingest_val = run_corpus_json(&[
        "ingest",
        "--dir",
        corpus_arg,
        "--reviews",
        reviews_path.to_str().unwrap(),
    ]);
    assert_eq!(ingest_val["submitted"], 5);
    assert_eq!(ingest_val["approved"].as_array().unwrap().len(), 2);
    assert_eq!(ingest_val["quarantined"].as_array().unwrap().len(), 3);

    // 4. Promote approved drafts and finalize into ProductionServe.
    let promote_val = run_corpus_json(&["promote", "--dir", corpus_arg, "--enter-production"]);
    assert_eq!(promote_val["deployment_mode"], "production_serve");
    assert_eq!(promote_val["health"]["status"], "healthy");
    assert_eq!(promote_val["snapshot_version"], 1);
    assert_eq!(promote_val["approved_count"], 2);
    let promoted_ids = promote_val["promotion"]["promoted_sentence_ids"]
        .as_array()
        .unwrap();
    assert_eq!(promoted_ids.len(), 2);
    let fulfilled_ids = promote_val["promotion"]["fulfilled_ticket_ids"]
        .as_array()
        .unwrap();
    assert_eq!(fulfilled_ids.len(), 2);

    // 5. Verify ProductionServe reuse across a fresh subprocess.
    let select_val = run_corpus_json(&[
        "select",
        "--dir",
        corpus_arg,
        "--target",
        target_alpha_path.to_str().unwrap(),
        "--mode",
        "production-serve",
    ]);
    assert_eq!(select_val["outcome"], "hit");
    assert_eq!(select_val["matched"]["sentence"]["id"], "s-alpha-ok");
    assert_eq!(select_val["corpus_health"]["status"], "healthy");

    // Re-planning the same targets now reuses all promoted entries without minting tickets.
    let replan_val = run_corpus_json(&[
        "plan",
        "--dir",
        corpus_arg,
        "--targets",
        targets_path.to_str().unwrap(),
    ]);
    assert_eq!(replan_val["newly_created"], 0);
    assert_eq!(replan_val["deduplicated"], 0);
    assert_eq!(replan_val["already_covered"], 3);

    // Direct library reload in ProductionServe verifies persisted digest and mode guard.
    let mut reloaded =
        CorpusService::load_from_dir(&corpus_dir, DeploymentMode::ProductionServe).unwrap();
    assert_eq!(reloaded.snapshot().version(), 1);
    assert_eq!(reloaded.snapshot().len(), 2);
    assert_eq!(
        reloaded.request_starter_pack(&[]),
        Err(CorpusError::InvalidDeploymentMode {
            expected: "bootstrap_growth",
            actual: "production_serve",
        })
    );
}

#[test]
fn corpus_cli_production_only_blocks_symbolic_fixtures_and_detects_tampering() {
    let tmp = TempDir::new().unwrap();
    let corpus_dir = tmp.path().join("prod-corpus");
    let corpus_arg = corpus_dir.to_str().unwrap();

    let init_val = run_corpus_json(&["init", "--dir", corpus_arg, "--edition", "v1.0.0"]);
    assert_eq!(init_val["policy"], "production_only");

    let mut sym_candidate = sym_draft(
        "d-sym",
        "s-sym",
        None,
        "[SYM:BLOCKED] [SYM:FRAME]",
        "[SYM:BLOCKED]",
        "sym.gamma",
        Formality::Polite,
    );
    sym_candidate.edition = EditionId::new("v1.0.0");

    let sym_reviews_path = write_json(
        tmp.path(),
        "sym_reviews.json",
        &vec![StarterPackReview {
            candidate: sym_candidate,
            reviewer_id: "independent-reviewer".to_string(),
            checklist: ReviewChecklist::all_passed(),
        }],
    );
    let sym_ingest = run_corpus_json(&[
        "ingest",
        "--dir",
        corpus_arg,
        "--reviews",
        sym_reviews_path.to_str().unwrap(),
    ]);
    assert_eq!(sym_ingest["approved"].as_array().unwrap().len(), 0);
    assert_eq!(sym_ingest["quarantined"].as_array().unwrap().len(), 1);

    let still_empty = run_corpus_raw(&["promote", "--dir", corpus_arg, "--enter-production"]);
    assert!(!still_empty.status.success());

    let authored_candidate = DraftCandidate {
        draft_id: DraftId::new("d-authored"),
        ticket_id: None,
        sentence_id: SentenceId::new("s-authored"),
        edition: EditionId::new("v1.0.0"),
        pool: PoolKind::LiveTraining,
        surface: "[SYM:GAMMA_TOKEN] [SYM:FRAME]".to_string(),
        anchor_lps: lp_set(&["sym.gamma"]),
        lp_bindings: vec![LpSpanBinding {
            lp_id: lp("sym.gamma"),
            spans: vec![span_of(
                "[SYM:GAMMA_TOKEN] [SYM:FRAME]",
                "[SYM:GAMMA_TOKEN]",
                SpanRole::AnchorPrimary,
            )],
            required: true,
        }],
        formality: Formality::Polite,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::AuthoredProduction {
            author_id: "curator-test".to_string(),
            model_class: AuthorModelClass::ClaudeOpus,
        },
        rights: DataRightsTag::OriginalKotogramMit,
    };
    let authored_path = write_json(
        tmp.path(),
        "authored_reviews.json",
        &vec![StarterPackReview {
            candidate: authored_candidate,
            reviewer_id: "reviewer-test".to_string(),
            checklist: ReviewChecklist::all_passed(),
        }],
    );
    let authored_ingest = run_corpus_json(&[
        "ingest",
        "--dir",
        corpus_arg,
        "--reviews",
        authored_path.to_str().unwrap(),
    ]);
    assert_eq!(authored_ingest["approved"].as_array().unwrap().len(), 1);

    let promoted = run_corpus_json(&["promote", "--dir", corpus_arg, "--enter-production"]);
    assert_eq!(promoted["snapshot_version"], 1);
    assert_eq!(promoted["approved_count"], 1);

    // Tampering with the persisted snapshot must fail closed on subsequent CLI load.
    let snapshot_path = corpus_dir.join(kg_corpus::persistence::SNAPSHOT_FILE);
    let raw = fs::read_to_string(&snapshot_path).unwrap();
    fs::write(
        &snapshot_path,
        raw.replace("[SYM:GAMMA_TOKEN]", "[SYM:TAMPERED_X!]"),
    )
    .unwrap();

    let target = StarterPackTarget::new(
        lp("sym.gamma"),
        BTreeSet::new(),
        BTreeSet::new(),
        SentenceConstraints::with_formality(Formality::Polite),
    );
    let target_path = write_json(tmp.path(), "target_gamma.json", &target);
    let tampered = run_corpus_raw(&[
        "select",
        "--dir",
        corpus_arg,
        "--target",
        target_path.to_str().unwrap(),
        "--mode",
        "production-serve",
    ]);
    assert!(!tampered.status.success());
}

#[test]
fn corpus_cli_rejects_invalid_edition_and_missing_dir() {
    let tmp = TempDir::new().unwrap();
    let bad_init = run_corpus_raw(&[
        "init",
        "--dir",
        tmp.path().join("bad").to_str().unwrap(),
        "--edition",
        "   ",
    ]);
    assert!(!bad_init.status.success());

    let targets_path = write_json(tmp.path(), "empty.json", &Vec::<StarterPackTarget>::new());
    let missing_plan = run_corpus_raw(&[
        "plan",
        "--dir",
        tmp.path().join("missing").to_str().unwrap(),
        "--targets",
        targets_path.to_str().unwrap(),
    ]);
    assert!(!missing_plan.status.success());
}
