#![forbid(unsafe_code)]

//! Deterministic CLI == WASM execution parity harness for `kg-grade` (`R6-LAT-21`).
//!
//! Runs a comprehensive multi-slot, out-of-order, DAG ordering, lone-fragment,
//! discontinuous-binding, register-lock, contrast near-miss, hint, abstain,
//! anti-laundering, internal-punctuation, and give-up corpus through
//! `kg_grade::wasm::WasmGradeSession` and `kg_grade::GradeSession`, asserting
//! identical outputs on every step and emitting canonical sorted JSON to stdout.
//!
//! SYMBOLIC_FIXTURE: Technical engine fixtures only (0 rubric pts; zero
//! learner-facing prose).

#[cfg(all(any(feature = "wasm", target_arch = "wasm32"), feature = "serde"))]
mod parity {
    use std::collections::BTreeMap;

    use kg_grade::wasm::WasmGradeSession;
    use kg_grade::{
        normalize_surface, AdjudicationTicket, EvidenceKind, FeedbackCode, GradeSession,
        LatticeValidationError, LpId, LpSpanBinding, OrderingConstraint, Realization,
        RealizationId, RealizationLattice, Register, RegisterPolicy, SessionStatus, SlotId,
        SlotSpec, TurnOutcome, TurnResult,
    };
    use kg_input::{InputEngine, InputEvent};
    use serde_json::{json, Value};

    struct DualGradeRunner {
        native: GradeSession,
        wasm: WasmGradeSession,
        turn_count: u64,
    }

    impl DualGradeRunner {
        fn new(lattice: RealizationLattice) -> Result<Self, LatticeValidationError> {
            let native_res = GradeSession::new(lattice.clone());
            let wasm_res = WasmGradeSession::new(lattice);
            match (native_res, wasm_res) {
                (Ok(native), Ok(wasm)) => {
                    assert_eq!(wasm.partial_display(), native.render_partial_display());
                    Ok(Self {
                        native,
                        wasm,
                        turn_count: 0,
                    })
                }
                (Err(ne), Err(we)) => {
                    assert_eq!(we, ne);
                    Err(ne)
                }
                (Ok(_), Err(we)) => panic!("WasmGradeSession rejected valid lattice: {we:?}"),
                (Err(ne), Ok(_)) => panic!("WasmGradeSession accepted invalid lattice: {ne:?}"),
            }
        }

        fn submit(&mut self, input: &str) -> TurnResult {
            let native_res = self.native.submit(input);
            let wasm_res = self.wasm.submit(input);
            assert_eq!(
                wasm_res, native_res,
                "WasmGradeSession::submit diverged from GradeSession::submit on `{input}`"
            );
            assert_eq!(
                self.wasm.partial_display(),
                self.native.render_partial_display(),
                "partial_display mismatch after `{input}`"
            );
            self.turn_count += 1;
            native_res
        }

        fn apply_hint(&mut self, slot_id: &str) -> Option<FeedbackCode> {
            let native_fb = self.native.apply_hint(&SlotId::new(slot_id));
            let wasm_fb = self.wasm.apply_hint(slot_id);
            assert_eq!(
                wasm_fb, native_fb,
                "WasmGradeSession::apply_hint diverged on `{slot_id}`"
            );
            assert_eq!(
                self.wasm.partial_display(),
                self.native.render_partial_display()
            );
            native_fb
        }

        fn challenge_unseen_alt(&mut self, candidate: Option<&str>) -> Option<AdjudicationTicket> {
            let native_ticket = self.native.challenge_unseen_alt(candidate);
            let wasm_ticket = self.wasm.challenge_unseen_alt(candidate);
            assert_eq!(
                wasm_ticket, native_ticket,
                "WasmGradeSession::challenge_unseen_alt diverged on {candidate:?}"
            );
            assert_eq!(
                self.wasm.partial_display(),
                self.native.render_partial_display()
            );
            native_ticket
        }

        fn partial_display(&self) -> String {
            let native = self.native.render_partial_display();
            let wasm = self.wasm.partial_display();
            assert_eq!(wasm, native);
            native
        }
    }

    fn type_and_enter(input: &mut InputEngine, romaji: &str) -> String {
        for ch in romaji.chars() {
            input.apply(InputEvent::Key { ch });
        }
        input
            .apply(InputEvent::Enter)
            .submitted
            .expect("Enter outside OS IME composition must submit")
    }

    fn make_realization(
        id: &str,
        surfaces: &[&str],
        canonical_display: &str,
        probed_lps: &[&str],
    ) -> Realization {
        Realization {
            id: RealizationId::new(id),
            accepted_surfaces: surfaces.iter().map(|s| (*s).to_string()).collect(),
            canonical_display: canonical_display.to_string(),
            register: None,
            branch_constraints: BTreeMap::new(),
            is_alternate_only: false,
            probed_lps: probed_lps.iter().map(|lp| LpId::new(*lp)).collect(),
            exposed_lps: Vec::new(),
            is_contrast_near_miss: false,
            contrast_failed_lps: Vec::new(),
            contrast_code: None,
        }
    }

    fn make_contrast_near_miss(
        id: &str,
        surfaces: &[&str],
        failed_lps: &[&str],
        contrast_code: &str,
    ) -> Realization {
        let mut real = make_realization(id, surfaces, surfaces[0], &[]);
        real.is_contrast_near_miss = true;
        real.contrast_failed_lps = failed_lps.iter().map(|lp| LpId::new(*lp)).collect();
        real.contrast_code = Some(contrast_code.to_string());
        real
    }

    fn make_slot(
        id: &str,
        display_order: usize,
        requires_bound_host: bool,
        realizations: Vec<Realization>,
    ) -> SlotSpec {
        SlotSpec {
            id: SlotId::new(id),
            display_order,
            optional: false,
            placeholder: "＿＿".to_string(),
            requires_bound_host,
            realizations,
        }
    }

    fn build_drink_water_fixture(register_policy: RegisterPolicy) -> RealizationLattice {
        let mut pred_polite = make_realization(
            "pred_nomimashita",
            &["のみました", "飲みました"],
            "のみました",
            &["lp:verb:nomu_godan_mu", "lp:form:polite_past"],
        );
        pred_polite.register = Some(Register::Polite);

        let mut pred_plain = make_realization(
            "pred_nonda",
            &["のんだ", "飲んだ"],
            "のんだ",
            &["lp:verb:nomu_godan_mu", "lp:form:plain_past"],
        );
        pred_plain.register = Some(Register::Plain);

        RealizationLattice {
            lattice_id: "symbolic_fixture:drink_water_past".to_string(),
            is_symbolic_fixture: true,
            register_policy,
            terminal_punctuation: "。".to_string(),
            slots: vec![
                make_slot(
                    "time",
                    0,
                    false,
                    vec![make_realization(
                        "time_kinou",
                        &["きのう", "昨日"],
                        "きのう",
                        &["lp:lex:kinou"],
                    )],
                ),
                make_slot(
                    "obj",
                    1,
                    true,
                    vec![make_realization(
                        "obj_mizu_wo",
                        &["みずを", "水を"],
                        "みずを",
                        &["lp:lex:mizu", "lp:part:wo_object"],
                    )],
                ),
                make_slot("pred", 2, true, vec![pred_polite, pred_plain]),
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

    fn build_cross_slot_register_fixture() -> RealizationLattice {
        let mut c1_polite =
            make_realization("c1_polite", &["あめですが"], "あめですが", &["lp:c1:desu"]);
        c1_polite.register = Some(Register::Polite);
        let mut c1_plain = make_realization("c1_plain", &["あめだが"], "あめだが", &["lp:c1:da"]);
        c1_plain.register = Some(Register::Plain);

        let mut c2_polite =
            make_realization("c2_polite", &["いきます"], "いきます", &["lp:c2:polite"]);
        c2_polite.register = Some(Register::Polite);
        let mut c2_plain = make_realization("c2_plain", &["いく"], "いく", &["lp:c2:plain"]);
        c2_plain.register = Some(Register::Plain);

        RealizationLattice {
            lattice_id: "symbolic_fixture:cross_slot_register_lock".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Any,
            terminal_punctuation: "。".to_string(),
            slots: vec![
                make_slot("clause1", 0, true, vec![c1_polite, c1_plain]),
                make_slot("clause2", 1, true, vec![c2_polite, c2_plain]),
            ],
            ordering: vec![OrderingConstraint {
                before: SlotId::new("clause1"),
                after: SlotId::new("clause2"),
            }],
            lp_bindings: Vec::new(),
        }
    }

    fn build_discontinuous_n1_fixture() -> RealizationLattice {
        RealizationLattice {
            lattice_id: "symbolic_fixture:n1_discontinuous_kagon".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Any,
            terminal_punctuation: "。".to_string(),
            slots: vec![
                make_slot(
                    "span_a",
                    0,
                    true,
                    vec![make_realization(
                        "r_to_ittemo",
                        &["といっても", "と言っても"],
                        "と言っても",
                        &[],
                    )],
                ),
                make_slot(
                    "span_b",
                    1,
                    true,
                    vec![make_realization(
                        "r_kagon",
                        &["かごんではない", "過言ではない"],
                        "過言ではない",
                        &[],
                    )],
                ),
            ],
            ordering: vec![OrderingConstraint {
                before: SlotId::new("span_a"),
                after: SlotId::new("span_b"),
            }],
            lp_bindings: vec![LpSpanBinding {
                lp_id: LpId::new("lp:n1:to_ittemo_kagon_de_wa_nai"),
                required_slots: vec![SlotId::new("span_a"), SlotId::new("span_b")],
                required_branch: BTreeMap::new(),
            }],
        }
    }

    fn build_binding_isolation_fixture() -> RealizationLattice {
        RealizationLattice {
            lattice_id: "symbolic_fixture:binding_taint_isolation".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Any,
            terminal_punctuation: "。".to_string(),
            slots: vec![
                make_slot(
                    "span_a",
                    0,
                    true,
                    vec![
                        make_realization("ra_ok", &["あめが"], "あめが", &["lp:a"]),
                        make_contrast_near_miss("ra_miss", &["あめは"], &["lp:ab"], "wa_vs_ga"),
                    ],
                ),
                make_slot(
                    "span_b",
                    1,
                    true,
                    vec![make_realization(
                        "rb_ok",
                        &["ふっても"],
                        "ふっても",
                        &["lp:b"],
                    )],
                ),
                make_slot(
                    "tail",
                    2,
                    true,
                    vec![make_realization("rc_ok", &["いく"], "いく", &["lp:c"])],
                ),
            ],
            ordering: Vec::new(),
            lp_bindings: vec![LpSpanBinding {
                lp_id: LpId::new("lp:ab"),
                required_slots: vec![SlotId::new("span_a"), SlotId::new("span_b")],
                required_branch: BTreeMap::new(),
            }],
        }
    }

    fn build_p02_contrast_fixture() -> RealizationLattice {
        let mut lattice = build_drink_water_fixture(RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:form:polite_past")],
        });
        lattice.lattice_id = "symbolic_fixture:p02_contrast".to_string();
        let mut subj = make_slot(
            "subj",
            0,
            true,
            vec![make_realization(
                "subj_watashi",
                &["わたしは", "わたしは、"],
                "わたしは",
                &[],
            )],
        );
        subj.optional = true;
        lattice.slots.insert(0, subj);
        for slot in &mut lattice.slots[1..] {
            slot.display_order += 1;
        }
        let time = lattice
            .slots
            .iter_mut()
            .find(|s| s.id == SlotId::new("time"))
            .expect("time slot");
        time.realizations[0].accepted_surfaces = vec![
            "きのう".to_string(),
            "きのう、".to_string(),
            "昨日".to_string(),
            "昨日、".to_string(),
        ];
        let pred = lattice
            .slots
            .iter_mut()
            .find(|s| s.id == SlotId::new("pred"))
            .expect("pred slot");
        let mut nm = make_contrast_near_miss(
            "pred_nomimasu",
            &["のみます", "飲みます"],
            &["lp:form:polite_past"],
            "non_past",
        );
        nm.register = Some(Register::Polite);
        pred.realizations.push(nm);
        lattice.ordering.push(OrderingConstraint {
            before: SlotId::new("subj"),
            after: SlotId::new("pred"),
        });
        lattice
    }

    fn build_internal_punct_douzo_fixture() -> RealizationLattice {
        let mut c1 = make_realization(
            "r_c1",
            &["冷たい麦茶です", "冷たい麦茶です。", "つめたいむぎちゃです"],
            "冷たい麦茶です。",
            &["lp:gram.desu.polite-copula"],
        );
        c1.register = Some(Register::Polite);

        let mut douzo_alt = make_realization(
            "r_douzo_alt",
            &["どうぞ飲んでください"],
            "どうぞ飲んでください",
            &["lp:lex.douzo.please"],
        );
        douzo_alt.register = Some(Register::Polite);

        RealizationLattice {
            lattice_id: "sym:internal_punct:douzo_intro".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Required {
                required: Register::Polite,
                required_target_lps: vec![LpId::new("lp:gram.desu.polite-copula")],
            },
            terminal_punctuation: "。".to_string(),
            slots: vec![
                make_slot("clause1", 0, true, vec![c1]),
                make_slot(
                    "douzo",
                    1,
                    false,
                    vec![
                        make_realization(
                            "r_douzo",
                            &["どうぞ"],
                            "どうぞ",
                            &["lp:lex.douzo.please"],
                        ),
                        douzo_alt,
                        make_contrast_near_miss(
                            "nm_kudasai",
                            &["ください"],
                            &["lp:lex.douzo.please"],
                            "wrong_lp_kudasai",
                        ),
                    ],
                ),
            ],
            ordering: vec![OrderingConstraint {
                before: SlotId::new("clause1"),
                after: SlotId::new("douzo"),
            }],
            lp_bindings: Vec::new(),
        }
    }

    fn build_quoted_and_phonemic_fixture() -> RealizationLattice {
        RealizationLattice {
            lattice_id: "sym:internal_punct:quoted_and_phonemic".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Any,
            terminal_punctuation: "。".to_string(),
            slots: vec![
                make_slot(
                    "quote",
                    0,
                    true,
                    vec![make_realization(
                        "r_quote",
                        &["「ありがとう」と", "ありがとうと"],
                        "「ありがとう」と",
                        &["lp:part:to_quote"],
                    )],
                ),
                make_slot(
                    "drink",
                    1,
                    false,
                    vec![make_realization(
                        "r_coffee",
                        &["コーヒー・ティー〜"],
                        "コーヒー・ティー〜",
                        &["lp:lex:coffee"],
                    )],
                ),
            ],
            ordering: vec![OrderingConstraint {
                before: SlotId::new("quote"),
                after: SlotId::new("drink"),
            }],
            lp_bindings: Vec::new(),
        }
    }

    fn scenario_multi_slot_out_of_order_and_repeat_noop() -> (Value, u64) {
        let lattice = build_drink_water_fixture(RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:form:polite_past")],
        });
        let mut input = InputEngine::default();
        let mut runner = DualGradeRunner::new(lattice).expect("valid lattice");
        let initial_display = runner.partial_display();
        assert_eq!(initial_display, "＿＿ ＿＿ ＿＿");

        let t1 = type_and_enter(&mut input, "kinou");
        let r1 = runner.submit(&t1);
        let t2 = type_and_enter(&mut input, "nomimashita");
        let r2 = runner.submit(&t2);
        let r_rep1 = runner.submit(&type_and_enter(&mut input, "kinou"));
        let r_rep2 = runner.submit("きのう のみました");
        let r_empty = runner.submit("   ");
        let t3 = type_and_enter(&mut input, "mizuwo");
        let r3 = runner.submit(&t3);
        let r_after = runner.submit("きのう");

        assert_eq!(r3.status, SessionStatus::Completed);
        assert_eq!(r3.metrics.total_score, 30);
        assert!(r3.metrics.independent_first_attempt);
        assert_eq!(r_rep1.score_delta, 0);
        assert_eq!(r_rep2.score_delta, 0);
        assert_eq!(r_empty.outcome, TurnOutcome::EmptyInputNoOp);
        assert_eq!(
            r_after.outcome,
            TurnOutcome::SessionAlreadyFinalized {
                status: SessionStatus::Completed
            }
        );

        (
            json!({
                "name": "multi_slot_out_of_order_and_repeat_noop",
                "initial_display": initial_display,
                "turns": serde_json::to_value(&[r1, r2, r_rep1, r_rep2, r_empty, r3, r_after])
                    .expect("serialize turns"),
            }),
            runner.turn_count,
        )
    }

    fn scenario_one_shot_nfd_scrambling_and_dag_ordering() -> (Value, u64) {
        let lattice = build_drink_water_fixture(RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:form:polite_past")],
        });

        let mut s_nfd = DualGradeRunner::new(lattice.clone()).expect("valid");
        let r_nfd = s_nfd.submit("きのうみす\u{3099}をのみました。");
        assert_eq!(r_nfd.status, SessionStatus::Completed);
        assert!(r_nfd.metrics.one_shot_sentence_fluency);

        let mut s_scr = DualGradeRunner::new(lattice.clone()).expect("valid");
        let r_scr = s_scr.submit("みずを きのう のみました");
        assert_eq!(r_scr.status, SessionStatus::Completed);

        let mut s_bad = DualGradeRunner::new(lattice).expect("valid");
        let r_bad = s_bad.submit("のみました みずを");
        assert_eq!(
            r_bad.outcome,
            TurnOutcome::RejectedOrderingViolation {
                before: SlotId::new("obj"),
                after: SlotId::new("pred"),
            }
        );

        let chain = RealizationLattice {
            lattice_id: "symbolic_fixture:transitive_dag".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Any,
            terminal_punctuation: "。".to_string(),
            slots: vec![
                make_slot(
                    "a",
                    0,
                    false,
                    vec![make_realization("ra", &["あさ"], "あさ", &["lp:a"])],
                ),
                make_slot(
                    "b",
                    1,
                    false,
                    vec![make_realization("rb", &["ぱんを"], "ぱんを", &["lp:b"])],
                ),
                make_slot(
                    "c",
                    2,
                    false,
                    vec![make_realization("rc", &["たべた"], "たべた", &["lp:c"])],
                ),
            ],
            ordering: vec![
                OrderingConstraint {
                    before: SlotId::new("a"),
                    after: SlotId::new("b"),
                },
                OrderingConstraint {
                    before: SlotId::new("b"),
                    after: SlotId::new("c"),
                },
            ],
            lp_bindings: Vec::new(),
        };
        let mut s_chain = DualGradeRunner::new(chain).expect("valid");
        let r_mid = s_chain.submit("ぱんを");
        let r_trans = s_chain.submit("たべた あさ");
        assert_eq!(
            r_trans.outcome,
            TurnOutcome::RejectedOrderingViolation {
                before: SlotId::new("a"),
                after: SlotId::new("c"),
            }
        );

        let total = s_nfd.turn_count + s_scr.turn_count + s_bad.turn_count + s_chain.turn_count;
        (
            json!({
                "name": "one_shot_nfd_scrambling_and_dag_ordering",
                "turns": serde_json::to_value(&[r_nfd, r_scr, r_bad, r_mid, r_trans])
                    .expect("serialize turns"),
            }),
            total,
        )
    }

    fn scenario_register_policies_and_cross_slot_lock() -> (Value, u64) {
        let alt_lattice = build_drink_water_fixture(RegisterPolicy::PreferredAllowAlternate {
            preferred: Register::Polite,
            allowed_alternates: vec![Register::Plain],
            preferred_target_lps: vec![LpId::new("lp:form:polite_past")],
        });
        let mut s_alt = DualGradeRunner::new(alt_lattice).expect("valid");
        let a1 = s_alt.submit("きのう");
        let a2 = s_alt.submit("のんだ");
        let a3 = s_alt.submit("みずを");
        assert_eq!(a3.status, SessionStatus::Completed);
        assert_eq!(
            a3.cumulative_evidence
                .get(&LpId::new("lp:form:polite_past")),
            Some(&EvidenceKind::Unobserved)
        );

        let req_lattice = build_drink_water_fixture(RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:form:polite_past")],
        });
        let mut s_req = DualGradeRunner::new(req_lattice).expect("valid");
        let q1 = s_req.submit("きのう");
        let q2 = s_req.submit("のんだ");
        let q3 = s_req.submit("のみました");
        let q4 = s_req.submit("みずを");
        assert_eq!(
            q4.cumulative_evidence
                .get(&LpId::new("lp:form:polite_past")),
            Some(&EvidenceKind::UnaidedError)
        );

        let cross = build_cross_slot_register_fixture();
        let mut s_mixed = DualGradeRunner::new(cross.clone()).expect("valid");
        let m1 = s_mixed.submit("あめですが いく");
        assert!(matches!(
            m1.outcome,
            TurnOutcome::RejectedBranchConflict { .. }
        ));

        let mut s_lock = DualGradeRunner::new(cross).expect("valid");
        let l1 = s_lock.submit("あめですが");
        let l2 = s_lock.submit("いく");
        let l3 = s_lock.submit("いきます");
        assert_eq!(l3.status, SessionStatus::Completed);

        let total = s_alt.turn_count + s_req.turn_count + s_mixed.turn_count + s_lock.turn_count;
        (
            json!({
                "name": "register_policies_and_cross_slot_lock",
                "preferred_allow_alternate": serde_json::to_value(&[a1, a2, a3])
                    .expect("serialize"),
                "required_mismatch_sticky_error": serde_json::to_value(&[q1, q2, q3, q4])
                    .expect("serialize"),
                "cross_slot_lock": serde_json::to_value(&[m1, l1, l2, l3]).expect("serialize"),
            }),
            total,
        )
    }

    fn scenario_discontinuous_binding_and_taint_isolation() -> (Value, u64) {
        let n1 = build_discontinuous_n1_fixture();
        let mut s1 = DualGradeRunner::new(n1).expect("valid");
        let r1 = s1.submit("といっても");
        let r_frag = s1.submit("ない");
        let r2 = s1.submit("過言ではない");
        assert_eq!(
            r2.cumulative_evidence
                .get(&LpId::new("lp:n1:to_ittemo_kagon_de_wa_nai")),
            Some(&EvidenceKind::UnaidedCorrect)
        );

        let iso = build_binding_isolation_fixture();
        let mut s_mid = DualGradeRunner::new(iso.clone()).expect("valid");
        let m1 = s_mid.submit("あめが");
        let m2 = s_mid.submit("ふるても");
        let m3 = s_mid.submit("ふっても");
        assert_eq!(
            m3.cumulative_evidence.get(&LpId::new("lp:ab")),
            Some(&EvidenceKind::AssistedOrHint)
        );

        let mut s_after = DualGradeRunner::new(iso).expect("valid");
        let k1 = s_after.submit("あめが");
        let k2 = s_after.submit("ふっても");
        let k3 = s_after.submit("いぐ");
        let k4 = s_after.submit("いく");
        assert_eq!(
            k4.cumulative_evidence.get(&LpId::new("lp:ab")),
            Some(&EvidenceKind::UnaidedCorrect)
        );
        assert_eq!(
            k4.cumulative_evidence.get(&LpId::new("lp:c")),
            Some(&EvidenceKind::AssistedOrHint)
        );

        let total = s1.turn_count + s_mid.turn_count + s_after.turn_count;
        (
            json!({
                "name": "discontinuous_binding_and_taint_isolation",
                "n1_clean": serde_json::to_value(&[r1, r_frag, r2]).expect("serialize"),
                "mid_binding_taint": serde_json::to_value(&[m1, m2, m3]).expect("serialize"),
                "settled_binding_isolation": serde_json::to_value(&[k1, k2, k3, k4])
                    .expect("serialize"),
            }),
            total,
        )
    }

    fn scenario_contrast_near_miss_and_retype() -> (Value, u64) {
        let p02 = build_p02_contrast_fixture();
        let mut s_atomic = DualGradeRunner::new(p02.clone()).expect("valid");
        let r_miss = s_atomic.submit("きのう みずを のみます");
        let r_fix = s_atomic.submit("きのう みずを のみました");
        assert_eq!(
            r_fix
                .cumulative_evidence
                .get(&LpId::new("lp:form:polite_past")),
            Some(&EvidenceKind::UnaidedError)
        );
        assert_eq!(
            r_fix.cumulative_evidence.get(&LpId::new("lp:lex:mizu")),
            Some(&EvidenceKind::UnaidedCorrect)
        );

        let mut s_retype = DualGradeRunner::new(p02).expect("valid");
        let rt1 = s_retype.submit("きのう");
        let rt2 = s_retype.submit("きのう、みずをのみました");
        assert_eq!(rt2.score_delta, 20);
        assert_eq!(rt2.status, SessionStatus::Completed);

        let mut s_taint =
            DualGradeRunner::new(build_drink_water_fixture(RegisterPolicy::Required {
                required: Register::Polite,
                required_target_lps: vec![LpId::new("lp:form:polite_past")],
            }))
            .expect("valid");
        let u1 = s_taint.submit("たべました");
        let u2 = s_taint.submit("のむました");
        let u3 = s_taint.submit("のみました");
        let u4 = s_taint.submit("きのう");
        let u5 = s_taint.submit("みずを");
        assert!(u5
            .cumulative_evidence
            .values()
            .all(|&e| e == EvidenceKind::AssistedOrHint));

        let total = s_atomic.turn_count + s_retype.turn_count + s_taint.turn_count;
        (
            json!({
                "name": "contrast_near_miss_retype_and_anti_laundering",
                "atomic_contrast": serde_json::to_value(&[r_miss, r_fix]).expect("serialize"),
                "partial_retype": serde_json::to_value(&[rt1, rt2]).expect("serialize"),
                "anti_laundering": serde_json::to_value(&[u1, u2, u3, u4, u5]).expect("serialize"),
            }),
            total,
        )
    }

    fn scenario_hints_and_abstain() -> (Value, u64) {
        let n1 = build_discontinuous_n1_fixture();
        let mut s_hint_n1 = DualGradeRunner::new(n1).expect("valid");
        let h_open = s_hint_n1.apply_hint("span_a");
        let h_unknown = s_hint_n1.apply_hint("does_not_exist");
        let hn1 = s_hint_n1.submit("といっても");
        let h_filled = s_hint_n1.apply_hint("span_a");
        let hn2 = s_hint_n1.submit("かごんではない");
        let h_finalized = s_hint_n1.apply_hint("span_b");
        assert_eq!(
            hn2.cumulative_evidence
                .get(&LpId::new("lp:n1:to_ittemo_kagon_de_wa_nai")),
            Some(&EvidenceKind::AssistedOrHint)
        );

        let req = build_drink_water_fixture(RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:form:polite_past")],
        });
        let mut s_hint_err = DualGradeRunner::new(req.clone()).expect("valid");
        let he1 = s_hint_err.submit("きのう");
        let he2 = s_hint_err.submit("のんだ");
        let he_hint = s_hint_err.apply_hint("pred");
        let he3 = s_hint_err.submit("のみました");
        assert_eq!(
            he3.cumulative_evidence
                .get(&LpId::new("lp:form:polite_past")),
            Some(&EvidenceKind::UnaidedError)
        );
        assert_eq!(
            he3.cumulative_evidence
                .get(&LpId::new("lp:verb:nomu_godan_mu")),
            Some(&EvidenceKind::AssistedOrHint)
        );

        let mut s_abstain_clean = DualGradeRunner::new(req.clone()).expect("valid");
        let ac1 = s_abstain_clean.submit("きのう");
        let ac2 = s_abstain_clean.submit("のみました");
        let ac3 = s_abstain_clean.submit("おみずを");
        let ticket_clean = s_abstain_clean.challenge_unseen_alt(None);
        let ac_post = s_abstain_clean.submit("");
        assert_eq!(ac_post.status, SessionStatus::Abstained);
        assert_eq!(
            ac_post.cumulative_evidence.get(&LpId::new("lp:lex:mizu")),
            Some(&EvidenceKind::AbstainUnseenAlt)
        );
        assert!(!ac_post
            .cumulative_evidence
            .values()
            .any(|&e| e == EvidenceKind::UnaidedError));

        let mut s_abstain_err = DualGradeRunner::new(req).expect("valid");
        let ae1 = s_abstain_err.submit("のんだ");
        let ae2 = s_abstain_err.submit("さくじつ");
        let ticket_err_1 = s_abstain_err.challenge_unseen_alt(None);
        let ticket_err_2 = s_abstain_err.challenge_unseen_alt(Some("ほかの候補"));
        assert_eq!(ticket_err_1, ticket_err_2);
        let ae_post = s_abstain_err.submit("");
        assert_eq!(
            ae_post
                .cumulative_evidence
                .get(&LpId::new("lp:form:polite_past")),
            Some(&EvidenceKind::UnaidedError)
        );

        let total = s_hint_n1.turn_count
            + s_hint_err.turn_count
            + s_abstain_clean.turn_count
            + s_abstain_err.turn_count;
        (
            json!({
                "name": "hints_and_neutral_abstain",
                "hint_discontinuous": {
                    "feedbacks": serde_json::to_value(&[h_open, h_unknown, h_filled, h_finalized])
                        .expect("serialize"),
                    "turns": serde_json::to_value(&[hn1, hn2]).expect("serialize"),
                },
                "hint_after_unaided_error": {
                    "hint": serde_json::to_value(&he_hint).expect("serialize"),
                    "turns": serde_json::to_value(&[he1, he2, he3]).expect("serialize"),
                },
                "abstain_clean": {
                    "ticket": serde_json::to_value(&ticket_clean).expect("serialize"),
                    "turns": serde_json::to_value(&[ac1, ac2, ac3, ac_post]).expect("serialize"),
                },
                "abstain_preserves_prior_error": {
                    "ticket": serde_json::to_value(&ticket_err_1).expect("serialize"),
                    "turns": serde_json::to_value(&[ae1, ae2, ae_post]).expect("serialize"),
                },
            }),
            total,
        )
    }

    fn scenario_internal_punctuation_and_lone_fragments() -> (Value, u64) {
        let douzo = build_internal_punct_douzo_fixture();
        let mut s_p1 = DualGradeRunner::new(douzo.clone()).expect("valid");
        let p1 = s_p1.submit("冷たい麦茶です。どうぞ");
        assert_eq!(p1.status, SessionStatus::Completed);

        let mut s_p2 = DualGradeRunner::new(douzo.clone()).expect("valid");
        let p2 = s_p2.submit("冷たい麦茶ですどうぞ");
        assert_eq!(p2.status, SessionStatus::Completed);

        let mut s_p3 = DualGradeRunner::new(douzo).expect("valid");
        let p3_nm = s_p3.submit("冷たい麦茶です。ください");
        let p3_fix = s_p3.submit("冷たい麦茶です、どうぞ");
        assert_eq!(
            p3_nm
                .cumulative_evidence
                .get(&LpId::new("lp:lex.douzo.please")),
            Some(&EvidenceKind::UnaidedError)
        );
        assert_eq!(p3_fix.status, SessionStatus::Completed);

        let qp = build_quoted_and_phonemic_fixture();
        let mut s_qp = DualGradeRunner::new(qp).expect("valid");
        let q_bare = s_qp.submit("「を」");
        let q_bare2 = s_qp.submit("を。");
        let q_punct_only = s_qp.submit("。「」、");
        let q_empty = s_qp.submit("。！？");
        assert_eq!(normalize_surface("。！？"), "");
        let q_missing_chouon = s_qp.submit("コヒ・ティ");
        let q_ok = s_qp.submit("ありがとうと コーヒー・ティー〜");
        assert!(matches!(
            q_bare.outcome,
            TurnOutcome::RejectedLoneFragment { .. }
        ));
        assert!(matches!(
            q_bare2.outcome,
            TurnOutcome::RejectedLoneFragment { .. }
        ));
        assert!(matches!(
            q_punct_only.outcome,
            TurnOutcome::Unrecognized { .. }
        ));
        assert_eq!(q_empty.outcome, TurnOutcome::EmptyInputNoOp);
        assert!(matches!(
            q_missing_chouon.outcome,
            TurnOutcome::Unrecognized { .. }
        ));
        assert_eq!(q_ok.status, SessionStatus::Completed);

        let total = s_p1.turn_count + s_p2.turn_count + s_p3.turn_count + s_qp.turn_count;
        (
            json!({
                "name": "internal_punctuation_quotes_and_lone_fragments",
                "douzo_punct": serde_json::to_value(&[p1, p2, p3_nm, p3_fix]).expect("serialize"),
                "quoted_phonemic_and_bare": serde_json::to_value(&[
                    q_bare,
                    q_bare2,
                    q_punct_only,
                    q_empty,
                    q_missing_chouon,
                    q_ok,
                ])
                .expect("serialize"),
            }),
            total,
        )
    }

    fn run_validation_error_parity() -> Vec<Value> {
        let bare_particle_lattice = RealizationLattice {
            lattice_id: "symbolic_fixture:invalid_bare_particle".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Any,
            terminal_punctuation: "。".to_string(),
            slots: vec![make_slot(
                "part_only",
                0,
                true,
                vec![make_realization("r_wo", &["を"], "を", &["lp:wo"])],
            )],
            ordering: Vec::new(),
            lp_bindings: Vec::new(),
        };
        let e1 = DualGradeRunner::new(bare_particle_lattice)
            .err()
            .expect("must reject bare particle");

        let mut cyclic = build_drink_water_fixture(RegisterPolicy::Any);
        cyclic.ordering.push(OrderingConstraint {
            before: SlotId::new("pred"),
            after: SlotId::new("time"),
        });
        let e2 = DualGradeRunner::new(cyclic)
            .err()
            .expect("must reject ordering cycle");

        let mut opt_slot = make_slot(
            "opt",
            0,
            false,
            vec![make_realization("r_opt", &["きのう"], "きのう", &[])],
        );
        opt_slot.optional = true;
        let opt_binding = RealizationLattice {
            lattice_id: "symbolic_fixture:invalid_opt_binding".to_string(),
            is_symbolic_fixture: true,
            register_policy: RegisterPolicy::Any,
            terminal_punctuation: "。".to_string(),
            slots: vec![opt_slot],
            ordering: Vec::new(),
            lp_bindings: vec![LpSpanBinding {
                lp_id: LpId::new("lp:opt"),
                required_slots: vec![SlotId::new("opt")],
                required_branch: BTreeMap::new(),
            }],
        };
        let e3 = DualGradeRunner::new(opt_binding)
            .err()
            .expect("must reject optional slot in lp_binding");

        vec![
            serde_json::to_value(&e1).expect("serialize err"),
            serde_json::to_value(&e2).expect("serialize err"),
            serde_json::to_value(&e3).expect("serialize err"),
        ]
    }

    /// Give-up and answer-reveal scenarios executed through `GradeSession` on both
    /// native host and `wasm32-wasip1` (`WasmGradeSession` does not expose `give_up`).
    fn run_give_up_grade_session_scenarios() -> Vec<Value> {
        let req = build_drink_water_fixture(RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:form:polite_past")],
        });

        let mut s_cold = GradeSession::new(req.clone()).expect("valid");
        let ev_cold = s_cold.give_up();
        assert_eq!(s_cold.status(), SessionStatus::GivenUp);

        let mut s_mix = GradeSession::new(req.clone()).expect("valid");
        s_mix.submit("きのう");
        s_mix.submit("のんだ");
        s_mix.submit("みすを");
        let ev_mix = s_mix.give_up();
        let ev_mix_repeat = s_mix.give_up_with_reveal(true);
        assert_eq!(ev_mix, ev_mix_repeat);

        let mut s_rev = GradeSession::new(req).expect("valid");
        s_rev.submit("きのう");
        s_rev.apply_hint(&SlotId::new("obj"));
        s_rev.submit("みずを");
        s_rev.submit("のんだ");
        let ev_rev = s_rev.give_up_with_reveal(true);

        let n1 = build_discontinuous_n1_fixture();
        let mut s_n1_unobs = GradeSession::new(n1.clone()).expect("valid");
        s_n1_unobs.submit("といっても");
        let ev_n1_unobs = s_n1_unobs.give_up();

        let mut s_n1_rev = GradeSession::new(n1).expect("valid");
        s_n1_rev.submit("といっても");
        let ev_n1_rev = s_n1_rev.give_up_with_reveal(true);

        vec![
            json!({
                "name": "cold_give_up",
                "status": serde_json::to_value(s_cold.status()).expect("serialize"),
                "evidence": serde_json::to_value(&ev_cold).expect("serialize"),
            }),
            json!({
                "name": "partial_with_error_and_typo_give_up",
                "status": serde_json::to_value(s_mix.status()).expect("serialize"),
                "evidence": serde_json::to_value(&ev_mix).expect("serialize"),
            }),
            json!({
                "name": "explicit_reveal_give_up",
                "status": serde_json::to_value(s_rev.status()).expect("serialize"),
                "evidence": serde_json::to_value(&ev_rev).expect("serialize"),
            }),
            json!({
                "name": "discontinuous_n1_give_up_unobserved",
                "status": serde_json::to_value(s_n1_unobs.status()).expect("serialize"),
                "evidence": serde_json::to_value(&ev_n1_unobs).expect("serialize"),
            }),
            json!({
                "name": "discontinuous_n1_give_up_revealed",
                "status": serde_json::to_value(s_n1_rev.status()).expect("serialize"),
                "evidence": serde_json::to_value(&ev_n1_rev).expect("serialize"),
            }),
        ]
    }

    pub fn run() {
        let scenario_builders: [fn() -> (Value, u64); 7] = [
            scenario_multi_slot_out_of_order_and_repeat_noop,
            scenario_one_shot_nfd_scrambling_and_dag_ordering,
            scenario_register_policies_and_cross_slot_lock,
            scenario_discontinuous_binding_and_taint_isolation,
            scenario_contrast_near_miss_and_retype,
            scenario_hints_and_abstain,
            scenario_internal_punctuation_and_lone_fragments,
        ];

        let mut dual_scenarios = Vec::with_capacity(scenario_builders.len());
        let mut total_dual_turns = 0u64;
        for builder in scenario_builders {
            let (entry, turns) = builder();
            dual_scenarios.push(entry);
            total_dual_turns += turns;
        }

        let validation_errors = run_validation_error_parity();
        let give_up_scenarios = run_give_up_grade_session_scenarios();

        let report = json!({
            "schema": "kg-grade.wasm-parity.v1",
            "suite": "R6-LAT-21",
            "dual_scenarios": dual_scenarios,
            "validation_error_parity": validation_errors,
            "give_up_grade_session_scenarios": give_up_scenarios,
            "totals": {
                "dual_scenario_count": scenario_builders.len() as u64,
                "total_dual_turns": total_dual_turns,
                "validation_error_checks": 3u64,
                "give_up_scenario_count": 5u64,
            }
        });

        let canonical = serde_json::to_string(&report).expect("serialize canonical parity JSON");
        println!("{canonical}");
    }
}

#[cfg(all(any(feature = "wasm", target_arch = "wasm32"), feature = "serde"))]
fn main() {
    parity::run();
}

#[cfg(not(all(any(feature = "wasm", target_arch = "wasm32"), feature = "serde")))]
fn main() -> std::process::ExitCode {
    eprintln!(
        "wasm_grade_parity requires default `serde` feature and `--features wasm` (or wasm32)"
    );
    std::process::ExitCode::FAILURE
}
