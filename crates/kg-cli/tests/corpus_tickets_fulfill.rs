#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

use kg_cli::corpus_wire::CorpusServiceSelector;
use kg_contracts::{EditionRef, Seed};
use kg_core::symbolic_smoke_catalog;
use kg_corpus::{
    ContentOrigin, CorpusService, DataRightsTag, DeploymentMode, DraftCandidate, DraftId,
    EditionId, Formality, HoldoutWall, LinguisticValidity, LpId, LpSpanBinding, PoolKind,
    ReviewChecklist, SentenceConstraints, SentenceId, SnapshotPolicy, SpanRole, StarterPackTarget,
    TextSpan, TicketId, TicketStatus,
};
use kg_grade::{
    LpId as GradeLpId, Realization, RealizationId, RealizationLattice, Register, RegisterPolicy,
    SlotId, SlotSpec,
};
use kg_rpc::{
    AuthContext, CoreSessionEngine, FixedClock, JsonRpcRequest, LiveCorpusOutcome,
    LiveCorpusRequest, LiveCorpusSelector, RpcDispatcher, JSONRPC_VERSION, METHOD_ATTEMPT_SUBMIT,
    METHOD_SESSION_NEXT, PREVIEW_PACK_SCHEMA,
};
use kg_store::RedbEventStore;
use serde::Serialize;
use serde_json::{json, Value};
use tempfile::TempDir;
use uuid::Uuid;

const EDITION: &str = "unratified-fulfill-cli";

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

fn multi_draft(draft_id: &str, sentence_id: &str, ticket_id: Option<TicketId>) -> DraftCandidate {
    let surface = "[SYM:A_TOK] [SYM:B_TOK] [SYM:C_TOK]";
    DraftCandidate {
        draft_id: DraftId::new(draft_id),
        ticket_id,
        sentence_id: SentenceId::new(sentence_id),
        edition: EditionId::new(EDITION),
        pool: PoolKind::LiveTraining,
        surface: surface.to_owned(),
        anchor_lps: lp_set(&["sym.a", "sym.b"]),
        lp_bindings: vec![
            LpSpanBinding {
                lp_id: lp("sym.a"),
                spans: vec![span_of(surface, "[SYM:A_TOK]", SpanRole::AnchorPrimary)],
                required: true,
            },
            LpSpanBinding {
                lp_id: lp("sym.b"),
                spans: vec![span_of(surface, "[SYM:B_TOK]", SpanRole::AnchorPrimary)],
                required: true,
            },
            LpSpanBinding {
                lp_id: lp("sym.c"),
                spans: vec![span_of(surface, "[SYM:C_TOK]", SpanRole::RequiredSupport)],
                required: true,
            },
        ],
        formality: Formality::Polite,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::SymbolicFixture {
            author_id: "author-1".to_owned(),
        },
        rights: DataRightsTag::SymbolicFixtureOnly,
    }
}

#[test]
fn corpus_tickets_export_and_fulfill_roundtrip_and_guards() {
    let tmp = TempDir::new().unwrap();
    let corpus_dir = tmp.path().join("corpus");
    let dir_arg = corpus_dir.to_str().unwrap();

    run_corpus_json(&[
        "init",
        "--dir",
        dir_arg,
        "--edition",
        EDITION,
        "--allow-symbolic-fixtures",
    ]);

    // Plan 2 distinct tickets: multi-LP `sym.a + {sym.b, sym.c}` (demand 2) and single-LP `sym.d` (demand 1).
    let t_multi = StarterPackTarget::new(
        lp("sym.a"),
        lp_set(&["sym.b", "sym.c"]),
        lp_set(&["sym.forbid"]),
        SentenceConstraints::with_formality(Formality::Polite),
    )
    .with_co_target_lps(lp_set(&["sym.b", "sym.c"]));
    let t_single = StarterPackTarget::new(
        lp("sym.d"),
        BTreeSet::new(),
        lp_set(&["sym.forbid"]),
        SentenceConstraints::with_formality(Formality::Casual),
    );
    let targets_path = write_json(
        tmp.path(),
        "targets.json",
        &vec![t_multi.clone(), t_multi, t_single],
    );
    let plan = run_corpus_json(&[
        "plan",
        "--dir",
        dir_arg,
        "--targets",
        targets_path.to_str().unwrap(),
    ]);
    assert_eq!(plan["newly_created"], 2);
    assert_eq!(plan["deduplicated"], 1);

    // Export open tickets sorted by demand desc; verify zero PII and refuses `.redb`.
    let redb_out = tmp.path().join("bad.redb");
    let bad_export = run_corpus_raw(&[
        "tickets",
        "--dir",
        dir_arg,
        "--out",
        redb_out.to_str().unwrap(),
    ]);
    assert!(!bad_export.status.success());

    let tickets_out = tmp.path().join("author_tickets.json");
    let exported = run_corpus_json(&[
        "tickets",
        "--dir",
        dir_arg,
        "--out",
        tickets_out.to_str().unwrap(),
    ]);
    assert_eq!(exported["schema"], "kotogram-author-tickets/v1");
    assert_eq!(exported["total_open_tickets"], 2);
    assert_eq!(exported["exported_count"], 2);
    let arr = exported["tickets"].as_array().unwrap();
    assert_eq!(arr[0]["anchor_lp"], "sym.a");
    assert_eq!(arr[0]["demand_count"], 2);
    assert_eq!(arr[0]["co_target_lps"], json!(["sym.b", "sym.c"]));
    assert_eq!(arr[0]["target_lps"], json!(["sym.a", "sym.b", "sym.c"]));
    assert_eq!(arr[1]["anchor_lp"], "sym.d");
    assert_eq!(arr[1]["demand_count"], 1);
    let raw_export = fs::read_to_string(&tickets_out).unwrap();
    for forbidden in ["profile_id", "user_id", "session_id", "novelty_history"] {
        assert!(!raw_export.contains(forbidden));
    }

    // `--limit 1` returns only the highest-demand ticket.
    let limited = run_corpus_json(&["tickets", "--dir", dir_arg, "--limit", "1"]);
    assert_eq!(limited["exported_count"], 1);
    assert_eq!(limited["total_open_tickets"], 2);
    let multi_tid = arr[0]["ticket_id"].as_str().unwrap().to_owned();
    let single_tid = arr[1]["ticket_id"].as_str().unwrap().to_owned();

    // Write exported single ticket prompt to test `--ticket-file`.
    let ticket_file = write_json(tmp.path(), "single_ticket.json", &arr[0]);

    let draft = multi_draft("d-multi-1", "s-multi-1", None);
    let draft_path = write_json(tmp.path(), "draft.json", &draft);
    let good_review = json!({
        "reviewer_id": "reviewer-1",
        "checklist": ReviewChecklist::all_passed(),
    });
    let good_review_path = write_json(tmp.path(), "review_ok.json", &good_review);

    // Guard 1: self-approval (`reviewer_id == author_id`) fails closed and leaves snapshot v0.
    let self_review_path = write_json(
        tmp.path(),
        "review_self.json",
        &json!({
            "reviewer_id": "author-1",
            "checklist": ReviewChecklist::all_passed(),
        }),
    );
    let self_res = run_corpus_raw(&[
        "fulfill",
        "--dir",
        dir_arg,
        "--ticket",
        &multi_tid,
        "--draft",
        draft_path.to_str().unwrap(),
        "--review",
        self_review_path.to_str().unwrap(),
    ]);
    assert!(!self_res.status.success());

    // Guard 2: missing co_target_lp fails closed.
    let mut missing_co = multi_draft("d-missing-co", "s-missing-co", None);
    missing_co.lp_bindings.retain(|b| b.lp_id != lp("sym.c"));
    let missing_co_path = write_json(tmp.path(), "draft_missing_co.json", &missing_co);
    let missing_co_res = run_corpus_raw(&[
        "fulfill",
        "--dir",
        dir_arg,
        "--ticket",
        &multi_tid,
        "--draft",
        missing_co_path.to_str().unwrap(),
        "--review",
        good_review_path.to_str().unwrap(),
    ]);
    assert!(!missing_co_res.status.success());

    // Guard 3: forbidden LP fails closed.
    let mut forbid_draft = multi_draft("d-forbid", "s-forbid", None);
    forbid_draft.surface = "[SYM:A_TOK] [SYM:B_TOK] [SYM:C_TOK] [SYM:Z]".to_owned();
    forbid_draft.lp_bindings.push(LpSpanBinding {
        lp_id: lp("sym.forbid"),
        spans: vec![span_of(
            &forbid_draft.surface,
            "[SYM:Z]",
            SpanRole::RequiredSupport,
        )],
        required: true,
    });
    let forbid_path = write_json(tmp.path(), "draft_forbid.json", &forbid_draft);
    let forbid_res = run_corpus_raw(&[
        "fulfill",
        "--dir",
        dir_arg,
        "--ticket",
        &multi_tid,
        "--draft",
        forbid_path.to_str().unwrap(),
        "--review",
        good_review_path.to_str().unwrap(),
    ]);
    assert!(!forbid_res.status.success());

    // Guard 4: `kg-grade` canonical verification fails when explicit lattice rejects input.
    let bad_lattice = RealizationLattice {
        lattice_id: "s-multi-1".to_owned(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![GradeLpId::new("sym.a".to_owned())],
        },
        terminal_punctuation: String::new(),
        slots: vec![SlotSpec {
            id: SlotId::new("slot_0".to_owned()),
            display_order: 0,
            optional: false,
            placeholder: "[___]".to_owned(),
            requires_bound_host: false,
            realizations: vec![Realization {
                id: RealizationId::new("r0".to_owned()),
                accepted_surfaces: vec!["WRONG_SURFACE".to_owned()],
                canonical_display: "WRONG_SURFACE".to_owned(),
                register: Some(Register::Polite),
                branch_constraints: BTreeMap::new(),
                is_alternate_only: false,
                probed_lps: vec![GradeLpId::new("sym.a".to_owned())],
                exposed_lps: Vec::new(),
                is_contrast_near_miss: false,
                contrast_failed_lps: Vec::new(),
                contrast_code: None,
            }],
        }],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    };
    let bad_lattice_path = write_json(tmp.path(), "bad_lattice.json", &bad_lattice);
    let bad_grade_res = run_corpus_raw(&[
        "fulfill",
        "--dir",
        dir_arg,
        "--ticket",
        &multi_tid,
        "--draft",
        draft_path.to_str().unwrap(),
        "--review",
        good_review_path.to_str().unwrap(),
        "--lattice",
        bad_lattice_path.to_str().unwrap(),
    ]);
    assert!(!bad_grade_res.status.success());

    // Guard 4b (MF-4): explicit lattice omitting a required `co_target_lp` (`sym.c`) fails closed.
    let mut omit_co_lattice = bad_lattice.clone();
    omit_co_lattice.slots[0].realizations[0].accepted_surfaces = vec![draft.surface.clone()];
    omit_co_lattice.slots[0].realizations[0].canonical_display = draft.surface.clone();
    omit_co_lattice.slots[0].realizations[0].probed_lps = vec![
        GradeLpId::new("sym.a".to_owned()),
        GradeLpId::new("sym.b".to_owned()),
    ];
    let omit_co_path = write_json(tmp.path(), "omit_co_lattice.json", &omit_co_lattice);
    let omit_co_res = run_corpus_raw(&[
        "fulfill",
        "--dir",
        dir_arg,
        "--ticket",
        &multi_tid,
        "--draft",
        draft_path.to_str().unwrap(),
        "--review",
        good_review_path.to_str().unwrap(),
        "--lattice",
        omit_co_path.to_str().unwrap(),
    ]);
    assert!(!omit_co_res.status.success());
    assert!(String::from_utf8_lossy(&omit_co_res.stderr).contains("omits required co_target_lp"));

    // Guard 4c (MF-4): explicit lattice with mismatched `is_symbolic_fixture` fails closed.
    let mut wrong_sym_lattice = omit_co_lattice.clone();
    wrong_sym_lattice.slots[0].realizations[0]
        .probed_lps
        .push(GradeLpId::new("sym.c".to_owned()));
    wrong_sym_lattice.is_symbolic_fixture = false;
    let wrong_sym_path = write_json(tmp.path(), "wrong_sym_lattice.json", &wrong_sym_lattice);
    let wrong_sym_res = run_corpus_raw(&[
        "fulfill",
        "--dir",
        dir_arg,
        "--ticket",
        &multi_tid,
        "--draft",
        draft_path.to_str().unwrap(),
        "--review",
        good_review_path.to_str().unwrap(),
        "--lattice",
        wrong_sym_path.to_str().unwrap(),
    ]);
    assert!(!wrong_sym_res.status.success());
    assert!(String::from_utf8_lossy(&wrong_sym_res.stderr).contains("is_symbolic_fixture"));

    // Guard 4d (MF-4): explicit lattice with mismatched `lattice_id` fails closed.
    let mut wrong_id_lattice = wrong_sym_lattice.clone();
    wrong_id_lattice.is_symbolic_fixture = true;
    wrong_id_lattice.lattice_id = "unrelated-sentence-id".to_owned();
    let wrong_id_path = write_json(tmp.path(), "wrong_id_lattice.json", &wrong_id_lattice);
    let wrong_id_res = run_corpus_raw(&[
        "fulfill",
        "--dir",
        dir_arg,
        "--ticket",
        &multi_tid,
        "--draft",
        draft_path.to_str().unwrap(),
        "--review",
        good_review_path.to_str().unwrap(),
        "--lattice",
        wrong_id_path.to_str().unwrap(),
    ]);
    assert!(!wrong_id_res.status.success());
    assert!(String::from_utf8_lossy(&wrong_id_res.stderr).contains("lattice_id"));

    // Guard 4e (MF-4): valid explicit multi-LP lattice matching id, fixture flag, and all co-targets.
    let mut valid_multi_lattice = wrong_id_lattice;
    valid_multi_lattice.lattice_id = draft.sentence_id.as_str().to_owned();
    let valid_multi_lattice_path =
        write_json(tmp.path(), "valid_multi_lattice.json", &valid_multi_lattice);
    let _ = valid_multi_lattice_path;

    // Snapshot must still be empty v0 after all failed attempts.
    let before =
        CorpusService::load_from_dir(&corpus_dir, DeploymentMode::BootstrapGrowth).unwrap();
    assert_eq!(before.snapshot().version(), 0);
    assert_eq!(before.snapshot().len(), 0);

    // Happy path 1: fulfill multi-LP ticket via `--ticket-file` with derived `kg-grade` lattice.
    let report_path = tmp.path().join("fulfill_report.json");
    let report = run_corpus_json(&[
        "fulfill",
        "--dir",
        dir_arg,
        "--ticket-file",
        ticket_file.to_str().unwrap(),
        "--draft",
        draft_path.to_str().unwrap(),
        "--review",
        good_review_path.to_str().unwrap(),
        "--out",
        report_path.to_str().unwrap(),
    ]);
    assert_eq!(report["schema"], "kotogram-fulfill-report/v1");
    assert_eq!(report["fulfilled"], true);
    assert_eq!(report["ticket_id"], multi_tid);
    assert_eq!(report["author_id"], "author-1");
    assert_eq!(report["reviewer_id"], "reviewer-1");
    assert_eq!(report["co_target_lps"], json!(["sym.b", "sym.c"]));
    assert_eq!(report["grade_verification"]["verified"], true);
    assert_eq!(
        report["grade_verification"]["lattice_source"],
        "derived_from_draft"
    );
    assert_eq!(report["grade_verification"]["one_shot_complete"], true);
    assert_eq!(report["snapshot_version"], 1);
    assert_eq!(report["approved_count"], 1);

    // Re-fulfilling an already-fulfilled ticket fails closed.
    let dup_fulfill = run_corpus_raw(&[
        "fulfill",
        "--dir",
        dir_arg,
        "--ticket",
        &multi_tid,
        "--draft",
        draft_path.to_str().unwrap(),
        "--review",
        good_review_path.to_str().unwrap(),
    ]);
    assert!(!dup_fulfill.status.success());

    // Happy path 2: fulfill single-LP ticket with wrapped draft + explicit lattice + `--enter-production`.
    let d_single = DraftCandidate {
        draft_id: DraftId::new("d-single-1"),
        ticket_id: Some(TicketId(single_tid.clone())),
        sentence_id: SentenceId::new("s-single-1"),
        edition: EditionId::new(EDITION),
        pool: PoolKind::LiveTraining,
        surface: "[SYM:D_TOK]".to_owned(),
        anchor_lps: lp_set(&["sym.d"]),
        lp_bindings: vec![LpSpanBinding {
            lp_id: lp("sym.d"),
            spans: vec![span_of(
                "[SYM:D_TOK]",
                "[SYM:D_TOK]",
                SpanRole::AnchorPrimary,
            )],
            required: true,
        }],
        formality: Formality::Casual,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::SymbolicFixture {
            author_id: "author-2".to_owned(),
        },
        rights: DataRightsTag::SymbolicFixtureOnly,
    };
    let explicit_lattice = RealizationLattice {
        lattice_id: "s-single-1".to_owned(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Casual,
            required_target_lps: vec![GradeLpId::new("sym.d".to_owned())],
        },
        terminal_punctuation: String::new(),
        slots: vec![SlotSpec {
            id: SlotId::new("slot_d".to_owned()),
            display_order: 0,
            optional: false,
            placeholder: "[___]".to_owned(),
            requires_bound_host: false,
            realizations: vec![Realization {
                id: RealizationId::new("rd".to_owned()),
                accepted_surfaces: vec!["tok_d_canon".to_owned()],
                canonical_display: "tok_d_canon".to_owned(),
                register: Some(Register::Casual),
                branch_constraints: BTreeMap::new(),
                is_alternate_only: false,
                probed_lps: vec![GradeLpId::new("sym.d".to_owned())],
                exposed_lps: Vec::new(),
                is_contrast_near_miss: false,
                contrast_failed_lps: Vec::new(),
                contrast_code: None,
            }],
        }],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    };
    let wrapped_path = write_json(
        tmp.path(),
        "wrapped_single.json",
        &json!({
            "candidate": d_single,
            "lattice": explicit_lattice,
            "canonical_input": "tok_d_canon",
        }),
    );
    let report2 = run_corpus_json(&[
        "fulfill",
        "--dir",
        dir_arg,
        "--ticket",
        &single_tid,
        "--draft",
        wrapped_path.to_str().unwrap(),
        "--review",
        good_review_path.to_str().unwrap(),
        "--enter-production",
    ]);
    assert_eq!(report2["grade_verification"]["lattice_source"], "explicit");
    assert_eq!(report2["deployment_mode"], "production_serve");
    assert_eq!(report2["snapshot_version"], 2);
    assert_eq!(report2["approved_count"], 2);

    // Zero open tickets remain.
    let remaining = run_corpus_json(&["tickets", "--dir", dir_arg]);
    assert_eq!(remaining["total_open_tickets"], 0);
    assert_eq!(remaining["exported_count"], 0);

    let reloaded =
        CorpusService::load_from_dir(&corpus_dir, DeploymentMode::ProductionServe).unwrap();
    assert!(matches!(
        reloaded
            .ticket_queue()
            .get(&TicketId(multi_tid))
            .unwrap()
            .status,
        TicketStatus::Fulfilled {
            promoted_version: 1,
            ..
        }
    ));
}

#[test]
fn core_session_engine_opt_in_live_corpus_emits_deduped_ticket_and_fallback() {
    let catalog = symbolic_smoke_catalog();
    assert!(catalog.prompts.len() >= 2);
    let p0 = &catalog.prompts[0];
    let p1 = &catalog.prompts[1];

    // Seed ONLY `p0` into a real `CorpusService`, leaving `p1` missing from the live snapshot.
    let edition = EditionId::new("unratified-rpc-live");
    let mut service = CorpusService::bootstrap_empty(
        edition.clone(),
        SnapshotPolicy::AllowSymbolicFixtures,
        HoldoutWall::new(),
    )
    .unwrap();
    let surface0 = format!("[SYM:{}]", p0.anchor_lp.as_str());
    let draft0 = DraftCandidate {
        draft_id: DraftId::new("d-p0"),
        ticket_id: None,
        sentence_id: SentenceId::new(p0.prompt_id.as_str()),
        edition,
        pool: PoolKind::LiveTraining,
        surface: surface0.clone(),
        anchor_lps: lp_set(&[p0.anchor_lp.as_str()]),
        lp_bindings: vec![LpSpanBinding {
            lp_id: lp(p0.anchor_lp.as_str()),
            spans: vec![span_of(&surface0, &surface0, SpanRole::AnchorPrimary)],
            required: true,
        }],
        formality: p0
            .required_register
            .map(Formality::from)
            .unwrap_or(Formality::Polite),
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::SymbolicFixture {
            author_id: "seed-author".to_owned(),
        },
        rights: DataRightsTag::SymbolicFixtureOnly,
    };
    let did = service.submit_draft(draft0).unwrap();
    service
        .approve_draft(&did, "seed-reviewer", ReviewChecklist::all_passed())
        .unwrap();
    service.promote_staged().unwrap();
    service.set_deployment_mode(DeploymentMode::ProductionServe);

    let shared = Arc::new(Mutex::new(service));
    let selector = Arc::new(CorpusServiceSelector::from_shared(Arc::clone(&shared)));

    // Seed = 1 rotates `p1` (missing from snapshot) to first pick in `CoreSessionEngine`.
    let engine = CoreSessionEngine::new(catalog.clone(), EditionRef::unratified(), Seed(1))
        .unwrap()
        .with_live_corpus(selector);
    assert!(engine.has_live_corpus());

    let dispatcher = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        engine,
        FixedClock::new(1_700_000_000_000),
    );

    // Learner A misses `p1`, gets a newly created ticket AND an immediate non-blocking fallback (`p0`).
    let r1 = dispatcher
        .handle_request(
            &AuthContext::new("learner-alpha"),
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(1)),
                method: METHOD_SESSION_NEXT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": 0,
                    "session_id": "s1",
                })),
            },
        )
        .result
        .unwrap();

    // Learner B hits the exact same miss -> deduplicated ticket (`demand = 2`, `created = false`).
    let r2 = dispatcher
        .handle_request(
            &AuthContext::new("learner-beta"),
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(2)),
                method: METHOD_SESSION_NEXT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": 0,
                    "session_id": "s1",
                })),
            },
        )
        .result
        .unwrap();

    let guard = shared.lock().unwrap();
    let open = guard.ticket_queue().open_tickets();
    assert_ne!(p0.anchor_lp, p1.anchor_lp);
    assert_eq!(r1["corpus_fallback_active"], true, "r1={r1}");
    assert_eq!(open.len(), 1);
    assert_eq!(r1["corpus_ticket_id"], r2["corpus_ticket_id"]);
    assert!(r1["corpus_ticket_id"].as_str().unwrap().starts_with("tkt_"));
    assert_eq!(r1["corpus_ticket_created"], true);
    assert_eq!(r2["corpus_ticket_created"], false);
    assert_eq!(r2["corpus_ticket_demand"], 2);
    assert!(r1["prompt"].is_object());
    // Zero pre-close leakage of `prompt_id` or `lp_id`.
    let raw = serde_json::to_string(&r1).unwrap();
    assert!(!raw.contains(p0.prompt_id.as_str()));
    assert!(!raw.contains(p1.prompt_id.as_str()));
    assert!(!raw.contains(p1.anchor_lp.as_str()));
}

#[derive(Debug)]
struct ScriptedHitSelector {
    hit_id: Mutex<String>,
}

impl LiveCorpusSelector for ScriptedHitSelector {
    fn select_or_request(&self, _req: &LiveCorpusRequest) -> Result<LiveCorpusOutcome, String> {
        let id = self.hit_id.lock().unwrap().clone();
        Ok(LiveCorpusOutcome::Hit { sentence_id: id })
    }
}

fn minimal_two_item_pack_bytes() -> Vec<u8> {
    let pack = json!({
        "schema": PREVIEW_PACK_SCHEMA,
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
            {
                "id": "st:sym.a/01",
                "target_lp": "lp:sym.a",
                "explanation": "EXP_A",
                "example": "EX_A",
                "prompt": "PROMPT_A",
                "support": ["SUP_A"],
                "hint": "HINT_A",
                "answer": "tok_a",
                "lattice": {
                    "lattice_id": "st:sym.a/01",
                    "is_symbolic_fixture": true,
                    "register_policy": {
                        "kind": "required",
                        "required": "polite",
                        "required_target_lps": ["lp:sym.a"]
                    },
                    "terminal_punctuation": "",
                    "slots": [{
                        "id": "slot_a",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": false,
                        "realizations": [{
                            "id": "ra",
                            "accepted_surfaces": ["tok_a"],
                            "canonical_display": "tok_a",
                            "register": "polite",
                            "probed_lps": ["lp:sym.a"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "st:sym.b/01",
                "target_lp": "lp:sym.b",
                "explanation": "EXP_B",
                "example": "EX_B",
                "prompt": "PROMPT_B",
                "support": ["SUP_B"],
                "hint": "HINT_B",
                "answer": "tok_b",
                "lattice": {
                    "lattice_id": "st:sym.b/01",
                    "is_symbolic_fixture": true,
                    "register_policy": {
                        "kind": "required",
                        "required": "polite",
                        "required_target_lps": ["lp:sym.b"]
                    },
                    "terminal_punctuation": "",
                    "slots": [{
                        "id": "slot_b",
                        "display_order": 0,
                        "optional": false,
                        "placeholder": "",
                        "requires_bound_host": false,
                        "realizations": [{
                            "id": "rb",
                            "accepted_surfaces": ["tok_b"],
                            "canonical_display": "tok_b",
                            "register": "polite",
                            "probed_lps": ["lp:sym.b"]
                        }]
                    }],
                    "ordering": [],
                    "lp_bindings": []
                }
            }
        ]
    });
    serde_json::to_vec(&pack).unwrap()
}

#[test]
fn core_session_engine_hit_missing_from_catalog_fails_closed_without_leak() {
    let secret_id = "st:unloaded.secret.999";
    let selector = Arc::new(ScriptedHitSelector {
        hit_id: Mutex::new(secret_id.to_owned()),
    });
    let engine = CoreSessionEngine::from_preview_pack_bytes(&minimal_two_item_pack_bytes())
        .unwrap()
        .with_live_corpus(selector);
    let dispatcher = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        engine,
        FixedClock::new(1_000),
    );
    let resp = dispatcher.handle_request(
        &AuthContext::new("learner-mf5"),
        JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(json!(1)),
            method: METHOD_SESSION_NEXT.to_owned(),
            params: Some(json!({
                "request_id": Uuid::new_v4(),
                "session_rev": 0,
                "session_id": "s1",
            })),
        },
    );
    assert!(
        resp.result.is_none(),
        "expected fail-closed error, got {:?}",
        resp.result
    );
    let err = resp.error.expect("expected RPC error on catalog miss");
    assert!(
        !err.message.contains(secret_id),
        "leaked {secret_id} in {}",
        err.message
    );
}

#[test]
fn core_session_engine_hit_switch_recomputes_pack_deal_mode() {
    let selector = Arc::new(ScriptedHitSelector {
        hit_id: Mutex::new("st:sym.a/01".to_owned()),
    });
    let engine = CoreSessionEngine::from_preview_pack_bytes(&minimal_two_item_pack_bytes())
        .unwrap()
        .with_live_corpus(Arc::clone(&selector) as Arc<dyn LiveCorpusSelector>);
    let dispatcher = RpcDispatcher::new(
        RedbEventStore::in_memory().unwrap(),
        engine,
        FixedClock::new(1_000),
    );
    let auth = AuthContext::new("learner-mf5-mode");

    // 1. Deal and complete `st:sym.a/01` so `lp:sym.a` is introduced.
    let next1 = dispatcher
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(1)),
                method: METHOD_SESSION_NEXT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": 0,
                    "session_id": "s1",
                })),
            },
        )
        .result
        .unwrap();
    assert_eq!(next1["deal_mode"], "teach");
    let rev1 = next1["session_rev"].as_u64().unwrap();

    let sub1 = dispatcher
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(2)),
                method: METHOD_ATTEMPT_SUBMIT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev1,
                    "session_id": "s1",
                    "input": "tok_a",
                })),
            },
        )
        .result
        .unwrap();
    assert_eq!(sub1["completed"], true);
    let rev2 = sub1["session_rev"].as_u64().unwrap();

    // 2. Scheduler now wants unintroduced `lp:sym.b` (Teach), but live Hit switches back to
    // already-introduced `st:sym.a/01` -> deal_mode must recompute to `practice` (not `teach`).
    let next2 = dispatcher
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(3)),
                method: METHOD_SESSION_NEXT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev2,
                    "session_id": "s1",
                    "mode": "practice",
                })),
            },
        )
        .result
        .unwrap();
    assert_eq!(next2["corpus_fallback_active"], false);
    assert_eq!(next2["deal_mode"], "practice");
    assert_eq!(next2["stage"], "practice");
    let rev3 = next2["session_rev"].as_u64().unwrap();

    let sub2 = dispatcher
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(4)),
                method: METHOD_ATTEMPT_SUBMIT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev3,
                    "session_id": "s1",
                    "input": "tok_a",
                })),
            },
        )
        .result
        .unwrap();
    assert_eq!(sub2["completed"], true);
    let rev4 = sub2["session_rev"].as_u64().unwrap();

    // 3. In `review` mode, scheduler would pick `lp:sym.a` (Review), but live Hit redirects
    // to unintroduced `st:sym.b/01` -> deal_mode must recompute to `teach` (not `review`).
    *selector.hit_id.lock().unwrap() = "st:sym.b/01".to_owned();
    let next3 = dispatcher
        .handle_request(
            &auth,
            JsonRpcRequest {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(json!(5)),
                method: METHOD_SESSION_NEXT.to_owned(),
                params: Some(json!({
                    "request_id": Uuid::new_v4(),
                    "session_rev": rev4,
                    "session_id": "s1",
                    "mode": "review",
                })),
            },
        )
        .result
        .unwrap();
    assert_eq!(next3["corpus_fallback_active"], false);
    assert_eq!(next3["deal_mode"], "teach");
    assert_eq!(next3["stage"], "teaching");
}
