//! Integration tests for `RealPreviewBackend` and `run_blind_preview_learner`.
//!
//! Strictly uses inline `symbolic_fixture` synthetic packs (`rubric_points = 0`)
//! with non-lexical kana syllables — zero authored Japanese prose.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::process::Command;
use std::rc::Rc;

use kg_cli::preview::parse_and_validate_pack_bytes;
use kg_sim::blind_learner::BlindLearnerParams;
use kg_sim::blind_preview::run_blind_preview_learner;
use kg_sim::clock::AttendanceRegime;
use kg_sim::privileged::{run_privileged_coverage, PrivilegedConfig};
use kg_sim::protocol::{
    BlindFeedbackView, BlindPromptView, PreviewDealMode, PrivilegedOracle, ProfileSummaryView,
    RequestId, RequestIdGen, RpcError, SessionNextResult, SessionRev, SimBackend, SimMode,
};
use kg_sim::real_preview::{
    run_real_preview_suite_loaded, RealPreviewBackend, RealPreviewConfig,
    PREVIEW_EPISTEMIC_DISCLAIMER,
};
use serde_json::{json, Value};
use tempfile::TempDir;

fn kg_sim_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg-sim")
}

/// Synthetic 3-item `kotogram-dev-preview/v1` pack covering:
/// - `s01`: 2-slot required `polite` register + plain distractor
/// - `s02`: `n'` nasal disambiguation (`ぷんに`) + sokuon gemination (`ぱっぷ`)
/// - `s03`: yoon (`ぴゃぴゅ`) + `lp_bindings` requiring a specific branch value
fn synthetic_preview_pack() -> Value {
    json!({
        "schema": "kotogram-dev-preview/v1",
        "author": "symbolic_fixture",
        "rubric_points": 0,
        "labels": {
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
        },
        "items": [
            {
                "id": "SECRET_ITEM_S01",
                "target_lp": "lp:gram.sym_reg_secret",
                "explanation": "SYM_EXP_01",
                "example": "SYM_EX_01",
                "prompt": "SYM_PROMPT_01",
                "support": ["SYM_SUP_01"],
                "hint": "SYM_HINT_01",
                "answer": "\u{3071}\u{3074} \u{307D}\u{3071}\u{3002}",
                "lattice": {
                    "lattice_id": "sym:lat_01_secret",
                    "is_symbolic_fixture": true,
                    "register_policy": {
                        "kind": "required",
                        "required": "polite",
                        "required_target_lps": ["lp:gram.sym_reg_secret"]
                    },
                    "terminal_punctuation": "\u{3002}",
                    "slots": [
                        {
                            "id": "SECRET_SLOT_A",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "SECRET_REAL_A1",
                                    "accepted_surfaces": ["\u{3071}\u{3074}"],
                                    "canonical_display": "\u{3071}\u{3074}",
                                    "probed_lps": ["lp:lex.sym_a_aux"]
                                }
                            ]
                        },
                        {
                            "id": "SECRET_SLOT_B",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "SECRET_REAL_B_PLAIN",
                                    "accepted_surfaces": ["\u{3077}\u{307A}"],
                                    "canonical_display": "\u{3077}\u{307A}",
                                    "register": "plain",
                                    "probed_lps": ["lp:gram.sym_plain_distractor"]
                                },
                                {
                                    "id": "SECRET_REAL_B_POLITE",
                                    "accepted_surfaces": ["\u{307D}\u{3071}"],
                                    "canonical_display": "\u{307D}\u{3071}",
                                    "register": "polite",
                                    "probed_lps": ["lp:gram.sym_reg_secret"]
                                }
                            ]
                        }
                    ],
                    "ordering": [
                        {"before": "SECRET_SLOT_A", "after": "SECRET_SLOT_B"}
                    ],
                    "lp_bindings": []
                }
            },
            {
                "id": "SECRET_ITEM_S02",
                "target_lp": "lp:lex.sym_nasal_secret",
                "explanation": "SYM_EXP_02",
                "example": "SYM_EX_02",
                "prompt": "SYM_PROMPT_02",
                "support": ["SYM_SUP_02"],
                "hint": "SYM_HINT_02",
                "answer": "\u{3077}\u{3093}\u{306B}\u{3071}\u{3063}\u{3077}\u{3002}",
                "lattice": {
                    "lattice_id": "sym:lat_02_secret",
                    "is_symbolic_fixture": true,
                    "register_policy": {"kind": "any"},
                    "terminal_punctuation": "\u{3002}",
                    "slots": [
                        {
                            "id": "SECRET_SLOT_C",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "SECRET_REAL_C1",
                                    "accepted_surfaces": ["\u{3077}\u{3093}\u{306B}\u{3071}\u{3063}\u{3077}"],
                                    "canonical_display": "\u{3077}\u{3093}\u{306B}\u{3071}\u{3063}\u{3077}",
                                    "probed_lps": ["lp:lex.sym_nasal_secret"]
                                }
                            ]
                        }
                    ],
                    "ordering": [],
                    "lp_bindings": []
                }
            },
            {
                "id": "SECRET_ITEM_S03",
                "target_lp": "lp:disc.sym_branch_secret",
                "explanation": "SYM_EXP_03",
                "example": "SYM_EX_03",
                "prompt": "SYM_PROMPT_03",
                "support": ["SYM_SUP_03"],
                "hint": "SYM_HINT_03",
                "answer": "\u{3074}\u{3083}\u{3074}\u{3085} \u{306C}\u{306D}\u{3002}",
                "lattice": {
                    "lattice_id": "sym:lat_03_secret",
                    "is_symbolic_fixture": true,
                    "register_policy": {"kind": "any"},
                    "terminal_punctuation": "\u{3002}",
                    "slots": [
                        {
                            "id": "SECRET_SLOT_D",
                            "display_order": 0,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "SECRET_REAL_D_ALT",
                                    "accepted_surfaces": ["\u{3074}\u{3083}\u{3074}\u{3087}"],
                                    "canonical_display": "\u{3074}\u{3083}\u{3074}\u{3087}",
                                    "branch_constraints": {"marker": "alt"}
                                },
                                {
                                    "id": "SECRET_REAL_D_TARGET",
                                    "accepted_surfaces": ["\u{3074}\u{3083}\u{3074}\u{3085}"],
                                    "canonical_display": "\u{3074}\u{3083}\u{3074}\u{3085}",
                                    "branch_constraints": {"marker": "target"}
                                }
                            ]
                        },
                        {
                            "id": "SECRET_SLOT_E",
                            "display_order": 1,
                            "optional": false,
                            "placeholder": "",
                            "requires_bound_host": true,
                            "realizations": [
                                {
                                    "id": "SECRET_REAL_E1",
                                    "accepted_surfaces": ["\u{306C}\u{306D}"],
                                    "canonical_display": "\u{306C}\u{306D}"
                                }
                            ]
                        }
                    ],
                    "ordering": [
                        {"before": "SECRET_SLOT_D", "after": "SECRET_SLOT_E"}
                    ],
                    "lp_bindings": [
                        {
                            "lp_id": "lp:disc.sym_branch_secret",
                            "required_slots": ["SECRET_SLOT_D", "SECRET_SLOT_E"],
                            "required_branch": {"marker": "target"}
                        }
                    ]
                }
            }
        ]
    })
}

fn synthetic_bytes() -> Vec<u8> {
    serde_json::to_vec(&synthetic_preview_pack()).unwrap()
}

#[test]
fn privileged_coverage_reaches_all_target_lps_via_romaji_keystrokes() {
    let bytes = synthetic_bytes();
    for seed in [1u64, 2u64] {
        let mut backend =
            RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::privileged(seed))
                .unwrap();
        let cfg = PrivilegedConfig::new("synthetic_preview", SimMode::FrozenOffline, seed);
        let tel = run_privileged_coverage(&mut backend, &cfg);
        assert!(
            tel.completed,
            "seed {seed} failed to complete: {:?}",
            tel.deadlock
        );
        assert!(tel.deadlock.is_none());
        let oracle = backend.oracle_snapshot();
        assert_eq!(oracle.total_lps, 3);
        assert_eq!(oracle.introduced_lps.len(), 3);
        assert_eq!(oracle.durable_lps.len(), 3);

        let metrics = backend.real_metrics().unwrap();
        assert!(metrics.romaji_keystrokes > 0);
        assert_eq!(metrics.direct_non_ascii_chars, 0);
        assert!(metrics.input_submissions >= 9);
        assert!(metrics.persisted_events > 0);

        let fsrs = backend.fsrs_summaries();
        for lp in &oracle.all_lp_ids {
            let rec = fsrs.get(&lp.0).expect("missing FSRS record for target LP");
            assert!(rec.unaided_correct_count >= 2);
            assert!(rec.last_interval_days > 0.0);
        }
        // Must have advanced across multiple days for FSRS-7 second review.
        assert!(tel.final_clock_secs > 86_400);
    }
}

struct LeakAuditState {
    forbidden_always: Vec<String>,
    forbidden_answers: Vec<String>,
    violations: Vec<String>,
    prompts_seen: usize,
    feedbacks_seen: usize,
    reviews_seen: usize,
}

impl LeakAuditState {
    fn from_pack(pack: &kg_cli::preview::PreviewPack) -> Self {
        let mut always = BTreeSet::new();
        let mut answers = BTreeSet::new();
        for item in &pack.items {
            always.insert(item.id.clone());
            always.insert(item.target_lp.clone());
            always.insert(item.lattice.lattice_id.clone());
            answers.insert(item.answer.clone());
            for slot in &item.lattice.slots {
                always.insert(slot.id.as_str().to_string());
                for real in &slot.realizations {
                    always.insert(real.id.0.clone());
                    for surf in &real.accepted_surfaces {
                        if !surf.is_empty() {
                            answers.insert(surf.clone());
                        }
                    }
                }
            }
        }
        Self {
            forbidden_always: always.into_iter().collect(),
            forbidden_answers: answers.into_iter().collect(),
            violations: Vec::new(),
            prompts_seen: 0,
            feedbacks_seen: 0,
            reviews_seen: 0,
        }
    }

    fn check_text(&mut self, ctx: &str, text: &str, check_answers: bool) {
        for secret in &self.forbidden_always {
            if text.contains(secret) {
                self.violations
                    .push(format!("{ctx}: leaked internal id {secret:?} in {text:?}"));
            }
        }
        if check_answers {
            for ans in &self.forbidden_answers {
                if text.contains(ans) {
                    self.violations
                        .push(format!("{ctx}: leaked hidden answer {ans:?} in {text:?}"));
                }
            }
        }
    }

    fn audit_prompt(&mut self, view: &BlindPromptView) {
        self.prompts_seen += 1;
        if !view.slots.is_empty() {
            self.violations
                .push("BlindPromptView.slots must be empty for RealPreviewBackend".to_string());
        }
        if !view.intro_examples.is_empty() {
            self.violations
                .push("BlindPromptView.intro_examples must be empty".to_string());
        }
        self.check_text("prompt.prompt_id", &view.prompt_id, true);
        self.check_text("prompt.context_signature", &view.context_signature, true);
        if let Some(reg) = &view.required_register {
            self.check_text("prompt.required_register", reg, true);
        }
        if let Some(s) = &view.surface {
            if s.mode == PreviewDealMode::Review {
                self.reviews_seen += 1;
                if !s.support.is_empty() {
                    self.violations
                        .push("Review prompt leaked support glosses".to_string());
                }
            }
            if !view.is_intro && (s.explanation.is_some() || s.example.is_some()) {
                self.violations
                    .push("Non-intro prompt leaked explanation/example".to_string());
            }
            self.check_text("prompt.prompt", &s.prompt, true);
            if let Some(exp) = &s.explanation {
                self.check_text("prompt.explanation", exp, true);
            }
            if let Some(ex) = &s.example {
                self.check_text("prompt.example", ex, true);
            }
            for sup in &s.support {
                self.check_text("prompt.support", sup, true);
            }
            if let Some(ht) = &s.hint_text {
                if !s.hint_shown {
                    self.violations
                        .push("prompt.hint_text populated while hint_shown=false".to_string());
                }
                self.check_text("prompt.hint_text", ht, true);
            }
            for placed in &s.placed_fragments {
                self.check_text("prompt.placed_fragments", placed, false);
            }
        }
    }

    fn audit_feedback(&mut self, method: &str, fb: &BlindFeedbackView) {
        self.feedbacks_seen += 1;
        if !fb.evidence_recorded.is_empty() {
            self.violations
                .push(format!("{method}: leaked internal evidence_recorded"));
        }
        if fb.hint_reveal.is_some() || !fb.repair_reveal.is_empty() {
            self.violations
                .push(format!("{method}: leaked structured oracle reveal tuples"));
        }
        self.check_text(method, &fb.prompt_id, true);
        if let Some(s) = &fb.surface {
            self.check_text(method, &s.feedback_code, true);
            self.check_text(method, &s.status, true);
            if let Some(reg) = &s.required_register {
                self.check_text(method, reg, true);
            }
            if let Some(ht) = &s.hint_text {
                if method != "session_hint" {
                    self.violations
                        .push(format!("{method}: leaked hint_text outside session_hint"));
                }
                self.check_text(method, ht, true);
            }
            if let Some(ans) = &s.revealed_answer {
                if method != "session_give_up" {
                    self.violations.push(format!(
                        "{method}: leaked revealed_answer outside session_give_up"
                    ));
                }
                self.check_text(method, ans, false);
            }
            if let Some(done) = &s.completed_sentence {
                if !fb.completed || s.status != "completed" {
                    self.violations.push(format!(
                        "{method}: leaked completed_sentence before completion"
                    ));
                }
                self.check_text(method, done, false);
            }
            for placed in &s.placed_fragments {
                self.check_text(method, placed, false);
            }
        }
    }
}

/// Intentionally implements ONLY `SimBackend` (NOT `PrivilegedOracle`) to enforce
/// the compile-time barrier while auditing every delivered view at runtime.
struct StrictZeroLeakProxy<B> {
    inner: B,
    audit: Rc<RefCell<LeakAuditState>>,
}

impl<B: SimBackend> SimBackend for StrictZeroLeakProxy<B> {
    fn session_next(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        let out = self.inner.session_next(req_id, expected_rev)?;
        if let SessionNextResult::Prompt(ref view) = out.1 {
            self.audit.borrow_mut().audit_prompt(view);
        }
        Ok(out)
    }

    fn attempt_apply(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let out = self
            .inner
            .attempt_apply(req_id, expected_rev, input_romaji)?;
        self.audit
            .borrow_mut()
            .audit_feedback("attempt_apply", &out.1);
        Ok(out)
    }

    fn attempt_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let out = self
            .inner
            .attempt_submit(req_id, expected_rev, input_romaji)?;
        self.audit
            .borrow_mut()
            .audit_feedback("attempt_submit", &out.1);
        Ok(out)
    }

    fn session_hint(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let out = self.inner.session_hint(req_id, expected_rev)?;
        self.audit
            .borrow_mut()
            .audit_feedback("session_hint", &out.1);
        Ok(out)
    }

    fn session_give_up(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let out = self.inner.session_give_up(req_id, expected_rev)?;
        self.audit
            .borrow_mut()
            .audit_feedback("session_give_up", &out.1);
        Ok(out)
    }

    fn session_resume(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        let out = self.inner.session_resume(req_id, expected_rev)?;
        if let SessionNextResult::Prompt(ref view) = out.1 {
            self.audit.borrow_mut().audit_prompt(view);
        }
        Ok(out)
    }

    fn feedback_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        kind: kg_sim::protocol::FeedbackKind,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        let out = self.inner.feedback_submit(req_id, expected_rev, kind)?;
        self.audit
            .borrow_mut()
            .audit_feedback("feedback_submit", &out.1);
        Ok(out)
    }

    fn profile_summary(&self) -> Result<ProfileSummaryView, RpcError> {
        self.inner.profile_summary()
    }

    fn advance_clock(&mut self, new_now_secs: u64) -> Result<(), RpcError> {
        self.inner.advance_clock(new_now_secs)
    }
}

#[test]
fn blind_preview_learner_models_imperfections_with_zero_leaks() {
    let bytes = synthetic_bytes();
    let loaded = parse_and_validate_pack_bytes(&bytes).unwrap();
    let audit = Rc::new(RefCell::new(LeakAuditState::from_pack(&loaded.pack)));

    let regimes = [
        AttendanceRegime::Regular5m,
        AttendanceRegime::WeekendHeavy,
        AttendanceRegime::MarathonCram,
        AttendanceRegime::Dropout {
            gap_start_day: 6,
            gap_days: 7,
        },
        AttendanceRegime::MixedRealistic,
    ];

    let mut total_typos = 0;
    let mut total_swaps = 0;
    let mut total_forgets = 0;
    let mut total_hints = 0;
    let mut total_give_ups = 0;
    let mut total_challenges = 0;
    let mut total_delayed_ok = 0;
    let mut total_keystrokes = 0;

    for (idx, regime) in regimes.iter().enumerate() {
        let seed = 10 + idx as u64;
        let backend =
            RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::blind(seed)).unwrap();
        let mut proxy = StrictZeroLeakProxy {
            inner: backend,
            audit: Rc::clone(&audit),
        };
        let params = BlindLearnerParams {
            regime: *regime,
            total_days: 40,
            typo_rate: 0.16,
            confusable_swap_rate: 0.14,
            challenge_unseen_alt_rate: 0.10,
            ..BlindLearnerParams::default()
        };
        let out = run_blind_preview_learner(&mut proxy, seed, &params);
        assert!(
            out.completed,
            "blind preview failed for {regime:?}: {:?}",
            out.error_or_deadlock
        );
        total_typos += out.behavior.typos_injected;
        total_swaps += out.behavior.confusable_swaps_injected;
        total_forgets += out.behavior.forgetting_lapses;
        total_hints += out.behavior.hints_requested;
        total_give_ups += out.behavior.give_ups;
        total_challenges += out.behavior.challenge_unseen_alt_sent;

        let oracle = proxy.inner.oracle_snapshot();
        assert_eq!(oracle.stage_snapshot.idle_cues, 0);
        total_delayed_ok += oracle.stage_snapshot.grammar.unaided_delayed_transfer_ok
            + oracle.stage_snapshot.vocab.unaided_delayed_transfer_ok
            + oracle.stage_snapshot.tail.unaided_delayed_transfer_ok;
        let metrics = proxy.inner.real_metrics().unwrap();
        total_keystrokes += metrics.romaji_keystrokes;
        assert_eq!(metrics.direct_non_ascii_chars, 0);
    }

    let state = audit.borrow();
    assert!(
        state.violations.is_empty(),
        "zero-leak assertion failed:\n{}",
        state.violations.join("\n")
    );
    assert!(state.prompts_seen > 0);
    assert!(state.feedbacks_seen > 0);
    assert!(state.reviews_seen > 0);

    assert!(total_typos > 0, "expected typos");
    assert!(total_swaps > 0, "expected confusable swaps");
    assert!(total_forgets > 0, "expected forgetting lapses");
    assert!(total_hints > 0, "expected hints");
    assert!(total_give_ups > 0, "expected give-ups");
    assert!(total_challenges > 0, "expected challenges");
    assert!(total_delayed_ok > 0, "expected delayed unaided recalls");
    assert!(total_keystrokes > 0, "expected romaji keystrokes");
}

#[test]
fn real_preview_suite_is_byte_identical_and_cli_emits_report() {
    let bytes = synthetic_bytes();
    let loaded = parse_and_validate_pack_bytes(&bytes).unwrap();
    let seeds = [1, 2, 3, 4, 5];

    let r1 = run_real_preview_suite_loaded(&loaded, &seeds, 35, None).unwrap();
    let r2 = run_real_preview_suite_loaded(&loaded, &seeds, 35, None).unwrap();
    let j1 = serde_json::to_string_pretty(&r1).unwrap();
    let j2 = serde_json::to_string_pretty(&r2).unwrap();
    assert_eq!(j1, j2, "seeded preview report must be byte-identical");
    assert_eq!(r1.schema, "kg-sim-preview-report/v1");
    assert_eq!(r1.rubric_points, 0);
    assert_eq!(r1.epistemic_disclaimer, PREVIEW_EPISTEMIC_DISCLAIMER);
    assert_eq!(r1.summary.deadlock_count, 0);
    assert!(r1.summary.privileged_all_completed);
    assert!(r1.summary.blind_all_completed);
    assert!(r1.summary.blind_all_no_idle);

    let tmp = TempDir::new().unwrap();
    let pack_path = tmp.path().join("synthetic.json");
    let out_path = tmp.path().join("report.json");
    let out_path2 = tmp.path().join("report2.json");
    std::fs::write(&pack_path, &bytes).unwrap();

    for target in [&out_path, &out_path2] {
        let output = Command::new(kg_sim_bin())
            .arg("--preview-pack")
            .arg(&pack_path)
            .args(["--seeds", "1,2,3"])
            .arg("--out")
            .arg(target)
            .output()
            .expect("run kg-sim CLI");
        assert!(
            output.status.success(),
            "kg-sim failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let b1 = std::fs::read(&out_path).unwrap();
    let b2 = std::fs::read(&out_path2).unwrap();
    assert_eq!(b1, b2, "CLI report must be byte-identical across runs");
    let parsed: Value = serde_json::from_slice(&b1).unwrap();
    assert_eq!(parsed["schema"], "kg-sim-preview-report/v1");
    assert_eq!(parsed["rubric_points"], 0);
    assert_eq!(parsed["seeds"], json!([1, 2, 3]));
    assert_eq!(parsed["summary"]["privileged_all_completed"], true);
    assert_eq!(parsed["summary"]["deadlock_count"], 0);
}

#[test]
fn real_preview_redb_file_backed_outside_git_and_refuses_inside_git() {
    let tmp = TempDir::new().unwrap();
    let pack_path = tmp.path().join("pack.json");
    std::fs::write(&pack_path, synthetic_bytes()).unwrap();

    // Refuse inside a Git repo.
    let fake_repo = tmp.path().join("repo");
    std::fs::create_dir_all(fake_repo.join(".git")).unwrap();
    let bad_db = fake_repo.join("sim.redb");
    assert!(RealPreviewBackend::from_pack_path_with_db(
        &pack_path,
        &bad_db,
        RealPreviewConfig::privileged(1)
    )
    .is_err());
    assert!(!bad_db.exists());

    // Succeed in tempdir outside any Git repo and replay persisted state cleanly.
    let db_path = tmp.path().join("sim-state.redb");
    let mut b1 = RealPreviewBackend::from_pack_path_with_db(
        &pack_path,
        &db_path,
        RealPreviewConfig::privileged(1),
    )
    .unwrap();
    let mut ids = RequestIdGen::new(42);
    let (rev1, next1) = b1.session_next(&ids.next_id(), SessionRev(0)).unwrap();
    assert!(matches!(next1, SessionNextResult::Prompt(_)));
    let (_rev2, fb) = b1.attempt_submit(&ids.next_id(), rev1, "papi").unwrap();
    assert!(fb.accepted_this_turn && !fb.completed);
    let events_after_b1 = b1.real_metrics().unwrap().persisted_events;
    assert_eq!(events_after_b1, 3);
    drop(b1);

    let mut b2 = RealPreviewBackend::from_pack_path_with_db(
        &pack_path,
        &db_path,
        RealPreviewConfig::privileged(1),
    )
    .unwrap();
    let (rev_r, resumed) = b2.session_resume(&ids.next_id(), SessionRev(0)).unwrap();
    let SessionNextResult::Prompt(p) = resumed else {
        panic!("expected resumed in-progress prompt");
    };
    assert_eq!(
        p.surface.unwrap().placed_fragments,
        vec!["\u{3071}\u{3074}"]
    );
    let (_rev_done, fb_done) = b2.attempt_submit(&ids.next_id(), rev_r, "popa").unwrap();
    assert!(fb_done.completed);
}

#[test]
fn real_preview_detects_unreachable_target_lp_and_unsatisfiable_register_deadlock() {
    // 1. target_lp never mentioned in probed_lps or lp_bindings.
    let mut unbound = synthetic_preview_pack();
    unbound["items"][1]["target_lp"] = json!("lp:lex.never_bound");
    let bytes = serde_json::to_vec(&unbound).unwrap();
    let mut b1 =
        RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::privileged(1)).unwrap();
    let t1 = run_privileged_coverage(
        &mut b1,
        &PrivilegedConfig::new("unbound", SimMode::FrozenOffline, 1),
    );
    assert!(!t1.completed);
    let repro = t1.deadlock.expect("expected deadlock reproducer");
    assert!(repro
        .diagnoses
        .iter()
        .any(|d| d.reason == "target_lp_not_bound_in_lattice"));
    assert!(!repro.minimal_commands.is_empty());

    // 2. Required polite register when only plain realization exists.
    let mut unsat = synthetic_preview_pack();
    unsat["items"][0]["lattice"]["slots"][1]["realizations"]
        .as_array_mut()
        .unwrap()
        .pop();
    let bytes2 = serde_json::to_vec(&unsat).unwrap();
    let mut b2 =
        RealPreviewBackend::from_pack_bytes(&bytes2, RealPreviewConfig::privileged(1)).unwrap();
    let t2 = run_privileged_coverage(
        &mut b2,
        &PrivilegedConfig::new("unsat_reg", SimMode::FrozenOffline, 1),
    );
    assert!(!t2.completed);
    let repro2 = t2
        .deadlock
        .expect("expected unsatisfiable register deadlock");
    assert!(repro2
        .diagnoses
        .iter()
        .any(|d| d.reason == "no_satisfiable_target_realization"));
}

#[test]
fn real_preview_enforces_idempotency_and_stale_rev() {
    let bytes = synthetic_bytes();
    let mut b =
        RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::privileged(2)).unwrap();
    let mut ids = RequestIdGen::new(9);

    let r_next = ids.next_id();
    let (rev1, p1) = b.session_next(&r_next, SessionRev(0)).unwrap();
    let (rev1_replay, p1_replay) = b.session_next(&r_next, SessionRev(0)).unwrap();
    assert_eq!(rev1, rev1_replay);
    assert_eq!(p1, p1_replay);

    let r_sub = ids.next_id();
    let (rev2, fb1) = b.attempt_submit(&r_sub, rev1, "papi").unwrap();
    let (rev2_replay, fb1_replay) = b.attempt_submit(&r_sub, rev1, "papi").unwrap();
    assert_eq!(rev2, rev2_replay);
    assert_eq!(fb1, fb1_replay);
    assert_eq!(b.oracle_snapshot().stage_snapshot.duplicate_req_replays, 2);

    assert!(matches!(
        b.attempt_submit(&r_sub, rev1, "different"),
        Err(RpcError::IdempotencyConflict { .. })
    ));
    assert!(matches!(
        b.session_next(&ids.next_id(), rev1),
        Err(RpcError::StaleSessionRev { .. })
    ));
}

fn synthetic_multi_item_pack() -> Value {
    let make_item = |id: &str, lp: &str, kana: &str, display: &str, support: &[&str]| {
        let surfaces = if kana == display {
            json!([kana])
        } else {
            json!([kana, display])
        };
        json!({
            "id": id,
            "target_lp": lp,
            "explanation": format!("SYM_EXP_{id}"),
            "example": format!("SYM_EX_{id}"),
            "prompt": format!("SYM_PROMPT_{id}"),
            "support": support,
            "hint": format!("SYM_HINT_{id}"),
            "answer": format!("{display}\u{3002}"),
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
                                "accepted_surfaces": surfaces,
                                "canonical_display": display,
                                "probed_lps": [lp]
                            }
                        ]
                    }
                ],
                "ordering": [],
                "lp_bindings": []
            }
        })
    };

    let mut base = synthetic_preview_pack();
    base["items"] = json!([
        make_item(
            "a/intro",
            "lp:gram.a",
            "\u{3071}\u{3074}",
            "\u{3071}\u{3074}",
            &[]
        ),
        make_item(
            "a/probe",
            "lp:gram.a",
            "\u{3077}\u{307A}",
            "\u{4E00}",
            &["\u{4E00} (\u{3077}\u{307A})"],
        ),
        make_item(
            "a/delayed_1",
            "lp:gram.a",
            "\u{307D}\u{3071}",
            "\u{4E8C}",
            &["\u{4E8C} (\u{307D}\u{3071})"],
        ),
        make_item(
            "a/delayed_2",
            "lp:gram.a",
            "\u{3074}\u{307D}",
            "\u{4E09}",
            &["\u{4E09} (\u{3074}\u{307D})"],
        ),
        make_item(
            "b/intro",
            "lp:lex.b",
            "\u{306C}\u{306D}",
            "\u{306C}\u{306D}",
            &[]
        ),
        make_item(
            "b/probe",
            "lp:lex.b",
            "\u{306D}\u{306C}",
            "\u{56DB}",
            &["\u{56DB} (\u{306D}\u{306C})"],
        ),
        make_item(
            "b/delayed_1",
            "lp:lex.b",
            "\u{3071}\u{307A}",
            "\u{4E94}",
            &["\u{4E94} (\u{3071}\u{307A})"],
        ),
        make_item(
            "b/delayed_2",
            "lp:lex.b",
            "\u{3077}\u{3071}",
            "\u{516D}",
            &["\u{516D} (\u{3077}\u{3071})"],
        ),
        make_item(
            "c/intro",
            "lp:disc.c",
            "\u{307A}\u{3071}",
            "\u{307A}\u{3071}",
            &[]
        ),
        make_item(
            "c/probe",
            "lp:disc.c",
            "\u{307D}\u{3077}",
            "\u{4E03}",
            &["\u{4E03} (\u{307D}\u{3077})"],
        ),
        make_item(
            "c/delayed_1",
            "lp:disc.c",
            "\u{306C}\u{3071}",
            "\u{516B}",
            &["\u{516B} (\u{306C}\u{3071})"],
        ),
        make_item(
            "c/delayed_2",
            "lp:disc.c",
            "\u{306D}\u{3074}",
            "\u{4E5D}",
            &["\u{4E5D} (\u{306D}\u{3074})"],
        ),
    ]);
    base
}

#[test]
fn multi_item_privileged_coverage_reaches_all_lps_without_starvation() {
    let bytes = serde_json::to_vec(&synthetic_multi_item_pack()).unwrap();
    for seed in [1u64, 2u64] {
        let mut backend =
            RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::privileged(seed))
                .unwrap();
        let cfg = PrivilegedConfig::new("multi_item_synthetic", SimMode::FrozenOffline, seed);
        let tel = run_privileged_coverage(&mut backend, &cfg);
        assert!(
            tel.completed,
            "seed {seed} stalled on multi-item pack: {:?}",
            tel.deadlock
        );
        assert!(tel.deadlock.is_none());
        let oracle = backend.oracle_snapshot();
        assert_eq!(oracle.total_lps, 3);
        assert_eq!(oracle.introduced_lps.len(), 3);
        assert_eq!(oracle.durable_lps.len(), 3);
        let metrics = backend.real_metrics().unwrap();
        assert_eq!(metrics.direct_non_ascii_chars, 0);
        assert!(tel.final_clock_secs > 86_400);
        let fsrs = backend.fsrs_summaries();
        for lp in &oracle.all_lp_ids {
            assert!(fsrs[&lp.0].unaided_correct_count >= 2);
        }
    }
}

struct SupportExposureAudit {
    introduced_sigs: BTreeSet<String>,
    violations: Vec<String>,
    reviews_seen: usize,
    siblings_taught_with_support: usize,
}

struct SupportExposureProxy<B> {
    inner: B,
    audit: Rc<RefCell<SupportExposureAudit>>,
}

impl<B: SimBackend> SimBackend for SupportExposureProxy<B> {
    fn session_next(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        let out = self.inner.session_next(req_id, expected_rev)?;
        if let SessionNextResult::Prompt(ref view) = out.1 {
            if let Some(s) = &view.surface {
                let mut audit = self.audit.borrow_mut();
                match s.mode {
                    PreviewDealMode::Teach | PreviewDealMode::Optional => {
                        if audit.introduced_sigs.insert(view.context_signature.clone())
                            && !s.support.is_empty()
                        {
                            audit.siblings_taught_with_support += 1;
                        }
                    }
                    PreviewDealMode::Review => {
                        audit.reviews_seen += 1;
                        if !s.support.is_empty() {
                            audit.violations.push(format!(
                                "review prompt {} leaked support",
                                view.context_signature
                            ));
                        }
                        if !audit.introduced_sigs.contains(&view.context_signature) {
                            audit.violations.push(format!(
                                "prompt {} entered Review before Teach/Optional",
                                view.context_signature
                            ));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn attempt_apply(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        self.inner.attempt_apply(req_id, expected_rev, input_romaji)
    }

    fn attempt_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        input_romaji: &str,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        self.inner
            .attempt_submit(req_id, expected_rev, input_romaji)
    }

    fn session_hint(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        self.inner.session_hint(req_id, expected_rev)
    }

    fn session_give_up(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        self.inner.session_give_up(req_id, expected_rev)
    }

    fn session_resume(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
    ) -> Result<(SessionRev, SessionNextResult), RpcError> {
        self.inner.session_resume(req_id, expected_rev)
    }

    fn feedback_submit(
        &mut self,
        req_id: &RequestId,
        expected_rev: SessionRev,
        kind: kg_sim::protocol::FeedbackKind,
    ) -> Result<(SessionRev, BlindFeedbackView), RpcError> {
        self.inner.feedback_submit(req_id, expected_rev, kind)
    }

    fn profile_summary(&self) -> Result<ProfileSummaryView, RpcError> {
        self.inner.profile_summary()
    }

    fn advance_clock(&mut self, new_now_secs: u64) -> Result<(), RpcError> {
        self.inner.advance_clock(new_now_secs)
    }
}

#[test]
fn multi_item_blind_learner_surfaces_sibling_support_before_review_with_zero_non_ascii() {
    let bytes = serde_json::to_vec(&synthetic_multi_item_pack()).unwrap();
    let regimes = [
        AttendanceRegime::Regular5m,
        AttendanceRegime::WeekendHeavy,
        AttendanceRegime::MarathonCram,
        AttendanceRegime::Dropout {
            gap_start_day: 7,
            gap_days: 7,
        },
        AttendanceRegime::MixedRealistic,
    ];

    let mut total_siblings_with_support = 0;
    let mut total_reviews = 0;
    for (idx, regime) in regimes.iter().enumerate() {
        let seed = 1 + idx as u64;
        let backend =
            RealPreviewBackend::from_pack_bytes(&bytes, RealPreviewConfig::blind(seed)).unwrap();
        let audit = Rc::new(RefCell::new(SupportExposureAudit {
            introduced_sigs: BTreeSet::new(),
            violations: Vec::new(),
            reviews_seen: 0,
            siblings_taught_with_support: 0,
        }));
        let mut proxy = SupportExposureProxy {
            inner: backend,
            audit: Rc::clone(&audit),
        };
        let params = BlindLearnerParams {
            regime: *regime,
            total_days: 90,
            ..BlindLearnerParams::default()
        };
        let out = run_blind_preview_learner(&mut proxy, seed, &params);
        assert!(
            out.completed,
            "seed {seed} failed: {:?}",
            out.error_or_deadlock
        );
        let metrics = proxy.inner.real_metrics().unwrap();
        assert_eq!(
            metrics.direct_non_ascii_chars, 0,
            "seed {seed} ({regime:?}) leaked non-ASCII chars"
        );
        let st = audit.borrow();
        assert!(
            st.violations.is_empty(),
            "seed {seed} violations: {:?}",
            st.violations
        );
        total_siblings_with_support += st.siblings_taught_with_support;
        total_reviews += st.reviews_seen;
    }
    assert!(total_siblings_with_support > 0);
    assert!(total_reviews > 0);
}

fn make_symbolic_gloss_item(
    id: &str,
    lp: &str,
    example: &str,
    support: &[&str],
    answer: &str,
    slots: Value,
) -> Value {
    json!({
        "id": id,
        "target_lp": lp,
        "explanation": format!("SYM_EXP_{id}"),
        "example": example,
        "prompt": format!("SYM_PROMPT_{id}"),
        "support": support,
        "hint": format!("SYM_HINT_{id}"),
        "answer": answer,
        "lattice": {
            "lattice_id": format!("sym:{id}"),
            "is_symbolic_fixture": true,
            "register_policy": {"kind": "any"},
            "terminal_punctuation": "\u{3002}",
            "slots": slots,
            "ordering": [],
            "lp_bindings": []
        }
    })
}

fn run_blind_with_support_audit(bytes: &[u8], seed: u64, total_days: u64) -> RealPreviewBackend {
    let backend =
        RealPreviewBackend::from_pack_bytes(bytes, RealPreviewConfig::blind(seed)).unwrap();
    let audit = Rc::new(RefCell::new(SupportExposureAudit {
        introduced_sigs: BTreeSet::new(),
        violations: Vec::new(),
        reviews_seen: 0,
        siblings_taught_with_support: 0,
    }));
    let mut proxy = SupportExposureProxy {
        inner: backend,
        audit: Rc::clone(&audit),
    };
    let params = BlindLearnerParams {
        regime: AttendanceRegime::Regular5m,
        total_days,
        ..BlindLearnerParams::default()
    };
    let out = run_blind_preview_learner(&mut proxy, seed, &params);
    assert!(
        out.completed,
        "seed {seed} failed: {:?}",
        out.error_or_deadlock
    );
    let st = audit.borrow();
    assert!(
        st.violations.is_empty(),
        "seed {seed} support-exposure violations: {:?}",
        st.violations
    );
    assert!(st.reviews_seen > 0, "seed {seed} never reached Review");
    drop(st);
    let metrics = proxy.inner.real_metrics().unwrap();
    assert_eq!(
        metrics.direct_non_ascii_chars, 0,
        "seed {seed} emitted non-ASCII chars directly"
    );
    proxy.inner
}

/// Regression for BUG-SIM-01 (2-way reading collision on one ideograph, mirroring
/// `lp:lex.nani.what` vs `lp:gram.to-iu.called` using symbolic non-lexical tokens).
#[test]
fn blind_learner_handles_two_way_kanji_reading_collision_without_poisoning() {
    let mut pack = synthetic_preview_pack();
    pack["items"] = json!([
        make_symbolic_gloss_item(
            "k1_a/intro",
            "lp:lex.sym_k1_a",
            "SYM_EX_K1_A_INTRO",
            &["\u{4E00}\u{3077} (\u{3071}\u{3074}\u{3077})"],
            "\u{4E00}\u{3077}\u{3002}",
            json!([{
                "id": "S_K1_A0",
                "display_order": 0,
                "optional": false,
                "placeholder": "",
                "requires_bound_host": true,
                "realizations": [{
                    "id": "R_K1_A0",
                    "accepted_surfaces": ["\u{3071}\u{3074}\u{3077}", "\u{4E00}\u{3077}"],
                    "canonical_display": "\u{4E00}\u{3077}",
                    "probed_lps": ["lp:lex.sym_k1_a"]
                }]
            }]),
        ),
        make_symbolic_gloss_item(
            "k1_a/probe",
            "lp:lex.sym_k1_a",
            "SYM_EX_K1_A_PROBE",
            &["\u{4E00} (\u{3071}\u{3093})"],
            "\u{4E00}\u{306D}\u{3002}",
            json!([{
                "id": "S_K1_A1",
                "display_order": 0,
                "optional": false,
                "placeholder": "",
                "requires_bound_host": true,
                "realizations": [{
                    "id": "R_K1_A1",
                    "accepted_surfaces": ["\u{3071}\u{3093}\u{306D}", "\u{4E00}\u{306D}"],
                    "canonical_display": "\u{4E00}\u{306D}",
                    "probed_lps": ["lp:lex.sym_k1_a"]
                }]
            }]),
        ),
        make_symbolic_gloss_item(
            "k1_b/intro",
            "lp:gram.sym_k1_b",
            "SYM_EX_K1_B_INTRO",
            &["\u{4E00} (\u{3071}\u{3093})"],
            "\u{4E00}\u{306C}\u{3002}",
            json!([
                {
                    "id": "S_K1_B0",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "R_K1_B0",
                        "accepted_surfaces": ["\u{3071}\u{3093}", "\u{4E00}"],
                        "canonical_display": "\u{4E00}",
                        "probed_lps": []
                    }]
                },
                {
                    "id": "S_K1_B1",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "R_K1_B1",
                        "accepted_surfaces": ["\u{306C}"],
                        "canonical_display": "\u{306C}",
                        "probed_lps": ["lp:gram.sym_k1_b"]
                    }]
                }
            ]),
        ),
        make_symbolic_gloss_item(
            "k1_b/probe",
            "lp:gram.sym_k1_b",
            "SYM_EX_K1_B_PROBE",
            &["\u{4E00} (\u{3071}\u{3093})"],
            "\u{4E00}\u{307A}\u{3002}",
            json!([
                {
                    "id": "S_K1_B2",
                    "display_order": 0,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "R_K1_B2",
                        "accepted_surfaces": ["\u{3071}\u{3093}", "\u{4E00}"],
                        "canonical_display": "\u{4E00}",
                        "probed_lps": []
                    }]
                },
                {
                    "id": "S_K1_B3",
                    "display_order": 1,
                    "optional": false,
                    "placeholder": "",
                    "requires_bound_host": true,
                    "realizations": [{
                        "id": "R_K1_B3",
                        "accepted_surfaces": ["\u{307A}"],
                        "canonical_display": "\u{307A}",
                        "probed_lps": ["lp:gram.sym_k1_b"]
                    }]
                }
            ]),
        ),
    ]);
    let bytes = serde_json::to_vec(&pack).unwrap();

    for seed in [1u64, 2u64] {
        let backend = run_blind_with_support_audit(&bytes, seed, 90);
        let oracle = backend.oracle_snapshot();
        assert_eq!(oracle.durable_lps.len(), 2, "seed {seed} durable mismatch");
        let fsrs = backend.fsrs_summaries();
        for lp in ["lp:lex.sym_k1_a", "lp:gram.sym_k1_b"] {
            let rec = fsrs
                .get(lp)
                .unwrap_or_else(|| panic!("seed {seed} missing FSRS record for {lp}"));
            assert!(
                rec.unaided_correct_count >= 2,
                "seed {seed} {lp} stuck at unaided_correct={}",
                rec.unaided_correct_count
            );
        }
    }
}

/// Regression for BUG-SIM-01 (3-way stem collision with contrast near-misses on the
/// poisoned readings, mirroring `lp:morph.te-form.godan-nu-bu-mu` +
/// `lp:morph.irreg-kuru.core` using symbolic non-lexical tokens).
#[test]
fn blind_learner_handles_three_way_stem_collision_with_contrast_near_miss() {
    let mut pack = synthetic_preview_pack();
    pack["items"] = json!([
        make_symbolic_gloss_item(
            "k2_a/intro",
            "lp:morph.sym_k2_a",
            "SYM_EX_K2_A_INTRO",
            &["\u{4E8C}\u{3071}\u{3074} (\u{307D}\u{3071}\u{3074})"],
            "\u{4E8C}\u{3071}\u{3074}\u{3002}",
            json!([{
                "id": "S_K2_A0",
                "display_order": 0,
                "optional": false,
                "placeholder": "",
                "requires_bound_host": true,
                "realizations": [{
                    "id": "R_K2_A0",
                    "accepted_surfaces": ["\u{307D}\u{3071}\u{3074}", "\u{4E8C}\u{3071}\u{3074}"],
                    "canonical_display": "\u{4E8C}\u{3071}\u{3074}",
                    "probed_lps": ["lp:morph.sym_k2_a"]
                }]
            }]),
        ),
        make_symbolic_gloss_item(
            "k2_b/intro",
            "lp:morph.sym_k2_b",
            "SYM_EX_K2_B_INTRO",
            &["\u{4E8C}\u{3077} (\u{306C}\u{3077})"],
            "\u{4E8C}\u{3077}\u{3002}",
            json!([{
                "id": "S_K2_B0",
                "display_order": 0,
                "optional": false,
                "placeholder": "",
                "requires_bound_host": true,
                "realizations": [{
                    "id": "R_K2_B0",
                    "accepted_surfaces": ["\u{306C}\u{3077}", "\u{4E8C}\u{3077}"],
                    "canonical_display": "\u{4E8C}\u{3077}",
                    "probed_lps": ["lp:morph.sym_k2_b"]
                }]
            }]),
        ),
        make_symbolic_gloss_item(
            "k2_b/probe",
            "lp:morph.sym_k2_b",
            "\u{4E8C}\u{3077} (\u{306C}\u{3077})",
            &["\u{4E8C} (\u{3074})"],
            "\u{4E8C}\u{307A}\u{3071}\u{3002}",
            json!([{
                "id": "S_K2_B1",
                "display_order": 0,
                "optional": false,
                "placeholder": "",
                "requires_bound_host": true,
                "realizations": [
                    {
                        "id": "R_K2_B1_CANON",
                        "accepted_surfaces": ["\u{3074}\u{307A}\u{3071}", "\u{4E8C}\u{307A}\u{3071}"],
                        "canonical_display": "\u{4E8C}\u{307A}\u{3071}",
                        "probed_lps": ["lp:morph.sym_k2_b"]
                    },
                    {
                        "id": "R_K2_B1_NM_A",
                        "accepted_surfaces": ["\u{307D}\u{307A}\u{3071}"],
                        "canonical_display": "\u{307D}\u{307A}\u{3071}",
                        "is_contrast_near_miss": true,
                        "contrast_failed_lps": ["lp:morph.sym_k2_b"],
                        "contrast_code": "negative_invalid",
                        "probed_lps": []
                    },
                    {
                        "id": "R_K2_B1_NM_B",
                        "accepted_surfaces": ["\u{306C}\u{307A}\u{3071}"],
                        "canonical_display": "\u{306C}\u{307A}\u{3071}",
                        "is_contrast_near_miss": true,
                        "contrast_failed_lps": ["lp:morph.sym_k2_b"],
                        "contrast_code": "negative_invalid",
                        "probed_lps": []
                    }
                ]
            }]),
        ),
        make_symbolic_gloss_item(
            "k2_b/delayed_1",
            "lp:morph.sym_k2_b",
            "SYM_EX_K2_B_D1",
            &["\u{4E8C}\u{307A} (\u{306C}\u{307A})"],
            "\u{4E8C}\u{307A}\u{3002}",
            json!([{
                "id": "S_K2_B2",
                "display_order": 0,
                "optional": false,
                "placeholder": "",
                "requires_bound_host": true,
                "realizations": [{
                    "id": "R_K2_B2",
                    "accepted_surfaces": ["\u{306C}\u{307A}", "\u{4E8C}\u{307A}"],
                    "canonical_display": "\u{4E8C}\u{307A}",
                    "probed_lps": ["lp:morph.sym_k2_b"]
                }]
            }]),
        ),
    ]);
    let bytes = serde_json::to_vec(&pack).unwrap();

    for seed in [1u64, 2u64] {
        let backend = run_blind_with_support_audit(&bytes, seed, 90);
        let oracle = backend.oracle_snapshot();
        assert_eq!(oracle.durable_lps.len(), 2, "seed {seed} durable mismatch");
        let fsrs = backend.fsrs_summaries();
        for lp in ["lp:morph.sym_k2_a", "lp:morph.sym_k2_b"] {
            let rec = fsrs
                .get(lp)
                .unwrap_or_else(|| panic!("seed {seed} missing FSRS record for {lp}"));
            assert!(
                rec.unaided_correct_count >= 2,
                "seed {seed} {lp} stuck at unaided_correct={}, unaided_error={}",
                rec.unaided_correct_count,
                rec.unaided_error_count
            );
            assert!(
                rec.unaided_error_count < 10,
                "seed {seed} {lp} collapsed with unaided_error={}",
                rec.unaided_error_count
            );
        }
    }
}
