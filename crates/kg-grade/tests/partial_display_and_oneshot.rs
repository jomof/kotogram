//! Dedicated Principal Ruling D9 tests for:
//! 1. Collapsed `___` partial-fill display (zero spaces around `___`, zero
//!    slot-count leak, optional unfilled slots emit no `___`).
//! 2. One-shot full credit vs. iterative multi-turn and assisted partial credit
//!    (`one_shot_complete`, `iterative_partial_credit`, `credit_tier`,
//!    `credit_bps`, `effective_score`, and `damped_srs_evidence`).
//!
//! SYMBOLIC_FIXTURE: Technical engine fixtures only (`is_symbolic_fixture = true`,
//! 0 rubric points, zero authored learner-facing prose).

use std::collections::BTreeMap;

use kg_grade::{
    CreditTier, EvidenceKind, GradeSession, LpId, LpSpanBinding, OrderingConstraint, Realization,
    RealizationId, RealizationLattice, Register, RegisterPolicy, SessionStatus, SlotId, SlotSpec,
    ASSISTED_PARTIAL_CREDIT_BPS, FULL_ONE_SHOT_CREDIT_BPS, ITERATIVE_PARTIAL_CREDIT_BPS,
};

fn slot(id: &str, order: usize, optional: bool, surf: &str, lp: &str) -> SlotSpec {
    SlotSpec {
        id: SlotId::new(id),
        display_order: order,
        optional,
        placeholder: "＿＿".to_string(),
        requires_bound_host: false,
        realizations: vec![Realization {
            id: RealizationId::new(format!("r_{id}")),
            accepted_surfaces: vec![surf.to_string()],
            canonical_display: surf.to_string(),
            register: None,
            branch_constraints: BTreeMap::new(),
            is_alternate_only: false,
            probed_lps: vec![LpId::new(lp)],
            exposed_lps: Vec::new(),
            is_contrast_near_miss: false,
            contrast_failed_lps: Vec::new(),
            contrast_code: None,
        }],
    }
}

fn five_slot_lattice() -> RealizationLattice {
    RealizationLattice {
        lattice_id: "symbolic_fixture:five_slot_collapsed".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            slot("s0", 0, false, "ぱぴ", "lp:s0"),
            slot("s1", 1, false, "ぷぺ", "lp:s1"),
            slot("s2", 2, false, "ぽぱ", "lp:s2"),
            slot("s3", 3, false, "ぬね", "lp:s3"),
            slot("s4", 4, false, "まみ", "lp:s4"),
        ],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    }
}

fn three_slot_register_lattice() -> RealizationLattice {
    RealizationLattice {
        lattice_id: "symbolic_fixture:three_slot_oneshot".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:reg_polite")],
        },
        terminal_punctuation: "。".to_string(),
        slots: vec![
            slot("time", 0, false, "きのう", "lp:time"),
            slot("obj", 1, false, "みずを", "lp:obj"),
            SlotSpec {
                id: SlotId::new("pred"),
                display_order: 2,
                optional: false,
                placeholder: "＿＿".to_string(),
                requires_bound_host: true,
                realizations: vec![
                    Realization {
                        id: RealizationId::new("pred_pol"),
                        accepted_surfaces: vec!["のみました".to_string()],
                        canonical_display: "のみました".to_string(),
                        register: Some(Register::Polite),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![LpId::new("lp:pred"), LpId::new("lp:reg_polite")],
                        exposed_lps: Vec::new(),
                        is_contrast_near_miss: false,
                        contrast_failed_lps: Vec::new(),
                        contrast_code: None,
                    },
                    Realization {
                        id: RealizationId::new("pred_pln"),
                        accepted_surfaces: vec!["のんだ".to_string()],
                        canonical_display: "のんだ".to_string(),
                        register: Some(Register::Plain),
                        branch_constraints: BTreeMap::new(),
                        is_alternate_only: false,
                        probed_lps: vec![LpId::new("lp:pred")],
                        exposed_lps: Vec::new(),
                        is_contrast_near_miss: false,
                        contrast_failed_lps: Vec::new(),
                        contrast_code: None,
                    },
                ],
            },
        ],
        ordering: vec![
            OrderingConstraint {
                before: SlotId::new("time"),
                after: SlotId::new("pred"),
            },
            OrderingConstraint {
                before: SlotId::new("obj"),
                after: SlotId::new("pred"),
            },
        ],
        lp_bindings: Vec::new(),
    }
}

#[test]
fn collapsed_partial_collapses_contiguous_runs_with_zero_spaces_and_zero_slot_count_leak() {
    // 1. Pre-fill display is identical `___` across 1, 2, 3, and 5 required slots.
    let one = RealizationLattice {
        lattice_id: "symbolic_fixture:one".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![slot("s0", 0, false, "ぱぴ", "lp:s0")],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    };
    let two = RealizationLattice {
        lattice_id: "symbolic_fixture:two".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            slot("s0", 0, false, "ぱぴ", "lp:s0"),
            slot("s1", 1, false, "ぽぱ", "lp:s1"),
        ],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    };
    let s1 = GradeSession::new(one).unwrap();
    let s2 = GradeSession::new(two.clone()).unwrap();
    let s3 = GradeSession::new(three_slot_register_lattice()).unwrap();
    let mut s5 = GradeSession::new(five_slot_lattice()).unwrap();

    assert_eq!(s1.render_collapsed_partial(), "___");
    assert_eq!(s2.render_collapsed_partial(), "___");
    assert_eq!(s3.render_collapsed_partial(), "___");
    assert_eq!(s5.render_collapsed_partial(), "___");
    assert_eq!(s5.learner_view().collapsed_partial, "___");
    // Legacy `render_partial_display()` remains preserved for frozen tests.
    assert_eq!(s3.render_partial_display(), "＿＿ ＿＿ ＿＿");

    // 2. Leading partial filled, trailing missing (1 vs 4 missing slots collapse identically to `[partial]___`).
    let mut lead2 = GradeSession::new(two).unwrap();
    let r_lead2 = lead2.submit("ぱぴ");
    assert_eq!(r_lead2.learner_view.collapsed_partial, "ぱぴ___");

    let mut lead5 = GradeSession::new(five_slot_lattice()).unwrap();
    let r_lead5 = lead5.submit("ぱぴ");
    assert_eq!(r_lead5.learner_view.collapsed_partial, "ぱぴ___");
    assert_eq!(
        r_lead2.learner_view.collapsed_partial,
        r_lead5.learner_view.collapsed_partial
    );

    // 3. Leading missing, middle filled, trailing missing: `___[partial]___` (1+1 vs 2+2 identical).
    let mut mid3 = GradeSession::new(three_slot_register_lattice()).unwrap();
    let r_mid3 = mid3.submit("みずを");
    assert_eq!(r_mid3.learner_view.collapsed_partial, "___みずを___");

    let r_mid5 = s5.submit("ぽぱ");
    assert_eq!(r_mid5.learner_view.collapsed_partial, "___ぽぱ___");
    assert!(!r_mid5.learner_view.collapsed_partial.contains(' '));

    // 4. Multiple placed islands separated by missing runs: `___[partial1]___[partial2]___`.
    let mut islands = GradeSession::new(five_slot_lattice()).unwrap();
    let r_i1 = islands.submit("ぷぺ");
    assert_eq!(r_i1.learner_view.collapsed_partial, "___ぷぺ___");
    let r_i2 = islands.submit("ぬね");
    assert_eq!(r_i2.learner_view.collapsed_partial, "___ぷぺ___ぬね___");

    // Adjacent filled slots join unspaced without extra blanks: fill s2 between s1 and s3.
    let r_i3 = islands.submit("ぽぱ");
    assert_eq!(r_i3.learner_view.collapsed_partial, "___ぷぺぽぱぬね___");

    // Leading + trailing filled with interior missing run: `[partial1]___[partial2]`.
    let mut edges = GradeSession::new(five_slot_lattice()).unwrap();
    edges.submit("ぱぴ");
    let r_edges = edges.submit("まみ");
    assert_eq!(r_edges.learner_view.collapsed_partial, "ぱぴ___まみ");

    // Trailing filled only: `___[partial]`.
    let mut tail = GradeSession::new(five_slot_lattice()).unwrap();
    let r_tail = tail.submit("まみ");
    assert_eq!(r_tail.learner_view.collapsed_partial, "___まみ");

    // Completion removes all `___` and appends terminal punctuation.
    edges.submit("ぷぺ ぽぱ");
    let r_done = edges.submit("ぬね");
    assert_eq!(r_done.status, SessionStatus::Completed);
    assert_eq!(
        r_done.learner_view.collapsed_partial,
        "ぱぴぷぺぽぱぬねまみ。"
    );
    assert!(!r_done.learner_view.collapsed_partial.contains("___"));
}

#[test]
fn collapsed_partial_never_emits_blanks_for_optional_unfilled_slots() {
    let lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:optional_slots".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            slot("opt_lead", 0, true, "きのう", "lp:opt_lead"),
            slot("req_mid1", 1, false, "みずを", "lp:req_mid1"),
            slot("opt_mid", 2, true, "たくさん", "lp:opt_mid"),
            slot("req_mid2", 3, false, "のみました", "lp:req_mid2"),
            slot("opt_tail", 4, true, "よ", "lp:opt_tail"),
        ],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    };

    // Initial state: only required slots drive `___`.
    let mut s = GradeSession::new(lattice.clone()).unwrap();
    assert_eq!(s.render_collapsed_partial(), "___");

    // Fill req_mid1: opt_lead is optional (NO leading `___`!), opt_mid is optional, req_mid2 is missing -> `みずを___`.
    let r1 = s.submit("みずを");
    assert_eq!(r1.learner_view.collapsed_partial, "みずを___");

    // Fill req_mid2 -> completed with opt_lead, opt_mid, opt_tail all omitted: ZERO `___` anywhere!
    let r2 = s.submit("のみました");
    assert_eq!(r2.status, SessionStatus::Completed);
    assert_eq!(r2.learner_view.collapsed_partial, "みずをのみました。");
    assert!(!r2.learner_view.collapsed_partial.contains("___"));

    // Filling optional leading slot first while required slots remain missing: `きのう___`.
    let mut s_opt = GradeSession::new(lattice).unwrap();
    let ro1 = s_opt.submit("きのう");
    assert_eq!(ro1.status, SessionStatus::InProgress);
    assert_eq!(ro1.learner_view.collapsed_partial, "きのう___");
    // Now fill req_mid2 -> opt_mid is optional, req_mid1 is missing -> `きのう___のみました`.
    let ro2 = s_opt.submit("のみました");
    assert_eq!(ro2.learner_view.collapsed_partial, "きのう___のみました");
}

#[test]
fn one_shot_full_credit_vs_iterative_partial_credit_and_srs_damping() {
    let lattice = three_slot_register_lattice();

    // A. Clean one-shot full sentence -> full credit (10_000 bps, full effective_score, all UnaidedCorrect).
    let mut one_shot = GradeSession::new(lattice.clone()).unwrap();
    // Empty Enter no-op must not forfeit one-shot full credit.
    let r_empty = one_shot.submit("   ");
    assert_eq!(r_empty.metrics.credit_tier, CreditTier::None);
    assert_eq!(r_empty.metrics.credit_bps, 0);
    assert_eq!(r_empty.metrics.effective_score, 0);

    let r_full = one_shot.submit("きのう みずを のみました。");
    assert_eq!(r_full.status, SessionStatus::Completed);
    assert!(r_full.metrics.one_shot_complete);
    assert!(one_shot.one_shot_complete());
    assert!(!r_full.metrics.iterative_partial_credit);
    assert_eq!(r_full.metrics.partial_fill_turns, 0);
    assert_eq!(r_full.metrics.credit_tier, CreditTier::FullOneShot);
    assert_eq!(r_full.metrics.credit_bps, FULL_ONE_SHOT_CREDIT_BPS);
    assert_eq!(r_full.metrics.total_score, 30);
    assert_eq!(r_full.metrics.effective_score, 30);
    let damped_full = one_shot.damped_srs_evidence();
    assert_eq!(
        damped_full.get(&LpId::new("lp:time")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        damped_full.get(&LpId::new("lp:obj")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        damped_full.get(&LpId::new("lp:pred")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        damped_full.get(&LpId::new("lp:reg_polite")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    // B. Clean multi-turn iterative completion after partial-fill display -> iterative partial credit.
    let mut iter = GradeSession::new(lattice.clone()).unwrap();
    let ri1 = iter.submit("きのう");
    assert_eq!(ri1.learner_view.collapsed_partial, "きのう___");
    assert_eq!(ri1.metrics.partial_fill_turns, 1);
    assert!(!ri1.metrics.one_shot_complete);
    assert_eq!(ri1.metrics.credit_tier, CreditTier::None);

    let ri2 = iter.submit("みずを のみました");
    assert_eq!(ri2.status, SessionStatus::Completed);
    assert!(!ri2.metrics.one_shot_complete);
    assert!(!iter.one_shot_complete());
    assert!(ri2.metrics.iterative_partial_credit);
    assert_eq!(ri2.metrics.partial_fill_turns, 1);
    assert_eq!(ri2.metrics.credit_tier, CreditTier::IterativePartial);
    assert_eq!(ri2.metrics.credit_bps, ITERATIVE_PARTIAL_CREDIT_BPS);
    assert_eq!(ri2.metrics.total_score, 30);
    assert_eq!(ri2.metrics.effective_score, 21);
    assert!(ri2.metrics.effective_score < r_full.metrics.effective_score);

    // Turn-1 unaided slot (`lp:time`) keeps UnaidedCorrect; Turn-2 post-partial slots damp to AssistedOrHint.
    let damped_iter = iter.damped_srs_evidence();
    assert_eq!(
        damped_iter.get(&LpId::new("lp:time")),
        Some(&EvidenceKind::UnaidedCorrect)
    );
    assert_eq!(
        damped_iter.get(&LpId::new("lp:obj")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        damped_iter.get(&LpId::new("lp:pred")),
        Some(&EvidenceKind::AssistedOrHint)
    );
    assert_eq!(
        damped_iter.get(&LpId::new("lp:reg_polite")),
        Some(&EvidenceKind::AssistedOrHint)
    );

    // C. Completion after register error -> AssistedPartial (5_000 bps, sticky UnaidedError).
    let mut err_sess = GradeSession::new(lattice.clone()).unwrap();
    let _ = err_sess.submit("のんだ");
    let r_err_done = err_sess.submit("きのう みずを のみました");
    assert_eq!(r_err_done.status, SessionStatus::Completed);
    assert!(!r_err_done.metrics.one_shot_complete);
    assert!(r_err_done.metrics.iterative_partial_credit);
    assert_eq!(r_err_done.metrics.credit_tier, CreditTier::AssistedPartial);
    assert_eq!(r_err_done.metrics.credit_bps, ASSISTED_PARTIAL_CREDIT_BPS);
    assert_eq!(r_err_done.metrics.effective_score, 15);
    assert_eq!(
        err_sess
            .damped_srs_evidence()
            .get(&LpId::new("lp:reg_polite")),
        Some(&EvidenceKind::UnaidedError)
    );

    // D. Completion after hint -> AssistedPartial (5_000 bps), even if answered in 1 submit.
    let mut hint_sess = GradeSession::new(lattice.clone()).unwrap();
    hint_sess.apply_hint(&SlotId::new("obj"));
    let r_hint_done = hint_sess.submit("きのう みずを のみました");
    assert_eq!(r_hint_done.status, SessionStatus::Completed);
    assert!(!r_hint_done.metrics.one_shot_complete);
    assert_eq!(r_hint_done.metrics.credit_tier, CreditTier::AssistedPartial);
    assert_eq!(r_hint_done.metrics.credit_bps, ASSISTED_PARTIAL_CREDIT_BPS);
    assert_eq!(r_hint_done.metrics.effective_score, 15);

    // E. Give-up / abstain -> CreditTier::None, credit_bps == 0, effective_score == 0.
    let mut gu_sess = GradeSession::new(lattice).unwrap();
    gu_sess.submit("きのう");
    gu_sess.give_up();
    assert!(!gu_sess.one_shot_complete());
    assert_eq!(gu_sess.credit_tier(), CreditTier::None);
    assert_eq!(gu_sess.metrics().credit_bps, 0);
    assert_eq!(gu_sess.metrics().effective_score, 0);
}

#[test]
fn discontinuous_lp_binding_earns_unaided_only_on_one_shot_and_damps_when_split_across_turns() {
    let lattice = RealizationLattice {
        lattice_id: "symbolic_fixture:discont_oneshot".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            slot("left", 0, false, "ぱぴ", "lp:left"),
            slot("right", 1, false, "ぽぱ", "lp:right"),
        ],
        ordering: vec![OrderingConstraint {
            before: SlotId::new("left"),
            after: SlotId::new("right"),
        }],
        lp_bindings: vec![LpSpanBinding {
            lp_id: LpId::new("lp:discont_target"),
            required_slots: vec![SlotId::new("left"), SlotId::new("right")],
            required_branch: BTreeMap::new(),
        }],
    };

    let mut one_shot = GradeSession::new(lattice.clone()).unwrap();
    let r1 = one_shot.submit("ぱぴ ぽぱ");
    assert!(r1.metrics.one_shot_complete);
    assert_eq!(
        one_shot
            .damped_srs_evidence()
            .get(&LpId::new("lp:discont_target")),
        Some(&EvidenceKind::UnaidedCorrect)
    );

    let mut split = GradeSession::new(lattice).unwrap();
    let rs1 = split.submit("ぱぴ");
    assert_eq!(rs1.learner_view.collapsed_partial, "ぱぴ___");
    let rs2 = split.submit("ぽぱ");
    assert!(!rs2.metrics.one_shot_complete);
    assert!(rs2.metrics.iterative_partial_credit);
    assert_eq!(
        split
            .damped_srs_evidence()
            .get(&LpId::new("lp:discont_target")),
        Some(&EvidenceKind::AssistedOrHint)
    );
}
