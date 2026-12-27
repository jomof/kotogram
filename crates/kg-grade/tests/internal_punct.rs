//! Regression tests for internal sentence punctuation, commas, and corner quotes
//! in `kg-grade` (`NOTE-GRADE-01`, Opt B `compact_for_match`).
//!
//! Runs under both `--all-features` and `--no-default-features`.
//! SYMBOLIC_FIXTURE: Technical engine fixtures only (0 rubric points; zero learner prose).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kg_grade::{
    normalize_surface, EvidenceKind, FeedbackCode, GradeSession, LpId, OrderingConstraint,
    Realization, RealizationId, RealizationLattice, Register, RegisterPolicy, SessionStatus,
    SlotId, SlotSpec, TurnOutcome,
};
use serde_json::Value;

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

fn linear_ordering(slot_ids: &[&str]) -> Vec<OrderingConstraint> {
    slot_ids
        .windows(2)
        .map(|pair| OrderingConstraint {
            before: SlotId::new(pair[0]),
            after: SlotId::new(pair[1]),
        })
        .collect()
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

fn assert_completes_cleanly(lattice: &RealizationLattice, input: &str, expected_lp: &str) {
    let mut session = GradeSession::new(lattice.clone()).expect("valid lattice");
    let res = session.submit(input);
    assert_eq!(
        res.status,
        SessionStatus::Completed,
        "expected Completed for input `{input}` on lattice `{}` (got {:?})",
        lattice.lattice_id,
        res.outcome
    );
    assert_eq!(
        res.cumulative_evidence.get(&LpId::new(expected_lp)),
        Some(&EvidenceKind::UnaidedCorrect),
        "expected UnaidedCorrect on `{expected_lp}` for input `{input}`"
    );
    assert!(res.metrics.independent_first_attempt);
    assert!(res.metrics.one_shot_sentence_fluency);
}

fn build_douzo_intro_lattice() -> RealizationLattice {
    let mut douzo_alt = make_realization(
        "r_douzo_alt",
        &["どうぞ飲んでください"],
        "どうぞ飲んでください",
        &["lp:lex.douzo.please"],
    );
    douzo_alt.register = Some(Register::Polite);

    let mut c1 = make_realization(
        "r_c1",
        &["冷たい麦茶です", "冷たい麦茶です。", "つめたいむぎちゃです"],
        "冷たい麦茶です。",
        &["lp:gram.desu.polite-copula"],
    );
    c1.register = Some(Register::Polite);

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
                    make_realization("r_douzo", &["どうぞ"], "どうぞ", &["lp:lex.douzo.please"]),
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
        ordering: linear_ordering(&["clause1", "douzo"]),
        lp_bindings: Vec::new(),
    }
}

fn build_saa_delayed1_lattice() -> RealizationLattice {
    RealizationLattice {
        lattice_id: "sym:internal_punct:saa_delayed1".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            make_slot(
                "saa",
                0,
                false,
                vec![make_realization(
                    "r_saa",
                    &["さあ", "さあ。"],
                    "さあ。",
                    &["lp:disc.saa.no-idea"],
                )],
            ),
            make_slot(
                "unsure",
                1,
                true,
                vec![make_realization(
                    "r_unsure",
                    &["犬に聞いて", "いぬにきいて"],
                    "犬に聞いて",
                    &["lp:lex.inu.dog"],
                )],
            ),
        ],
        ordering: linear_ordering(&["saa", "unsure"]),
        lp_bindings: Vec::new(),
    }
}

fn build_dake_no_koto_wa_aru_intro_lattice() -> RealizationLattice {
    RealizationLattice {
        lattice_id: "sym:internal_punct:dake_no_koto_wa_aru_intro".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            make_slot(
                "clause1",
                0,
                true,
                vec![make_realization(
                    "r_c1",
                    &["眺めがいいね", "眺めがいいね。", "ながめがいいね"],
                    "眺めがいいね。",
                    &["lp:lex.nagame.view"],
                )],
            ),
            make_slot(
                "basis",
                1,
                true,
                vec![make_realization(
                    "r_basis",
                    &["頂上まで登った", "ちょうじょうまでのぼった"],
                    "頂上まで登った",
                    &["lp:lex.noboru.climb"],
                )],
            ),
            make_slot(
                "verdict",
                2,
                true,
                vec![
                    make_realization(
                        "r_verdict",
                        &["だけのことはある"],
                        "だけのことはある",
                        &["lp:gram.dake-no-koto-wa-aru.lives-up-to"],
                    ),
                    make_contrast_near_miss(
                        "nm_missing_no",
                        &["だけことはある"],
                        &["lp:gram.dake-no-koto-wa-aru.lives-up-to"],
                        "malformed_missing_no",
                    ),
                ],
            ),
        ],
        ordering: linear_ordering(&["clause1", "basis", "verdict"]),
        lp_bindings: Vec::new(),
    }
}

fn build_hatashite_delayed1_lattice(merged_setup_group: bool) -> RealizationLattice {
    let mut slots = if merged_setup_group {
        vec![make_slot(
            "setup",
            0,
            true,
            vec![make_realization(
                "r_setup",
                &["箱は軽かった。開けてみると"],
                "箱は軽かった。開けてみると",
                &["lp:lex.hako.box"],
            )],
        )]
    } else {
        vec![
            make_slot(
                "setup_1",
                0,
                true,
                vec![make_realization(
                    "r_setup_1",
                    &["箱は軽かった", "箱は軽かった。"],
                    "箱は軽かった。",
                    &["lp:lex.hako.box"],
                )],
            ),
            make_slot(
                "setup_2",
                1,
                true,
                vec![make_realization(
                    "r_setup_2",
                    &["開けてみると", "開けてみると、"],
                    "開けてみると、",
                    &["lp:gram.te-miru.attempt"],
                )],
            ),
        ]
    };

    let base = slots.len();
    slots.push(make_slot(
        "hatashite",
        base,
        false,
        vec![make_realization(
            "r_hatashite",
            &["はたして"],
            "はたして",
            &["lp:lex.hatashite.just-as-expected"],
        )],
    ));
    slots.push(make_slot(
        "outcome",
        base + 1,
        true,
        vec![
            make_realization(
                "r_outcome",
                &["中は空だった", "なかはからだった"],
                "中は空だった",
                &["lp:lex.kara.empty"],
            ),
            make_contrast_near_miss(
                "nm_darou_ka",
                &["中は空だろうか"],
                &["lp:lex.hatashite.just-as-expected"],
                "wrong_lp_hatashite_really",
            ),
        ],
    ));

    let ordering = if merged_setup_group {
        linear_ordering(&["setup", "hatashite", "outcome"])
    } else {
        linear_ordering(&["setup_1", "setup_2", "hatashite", "outcome"])
    };

    RealizationLattice {
        lattice_id: if merged_setup_group {
            "sym:internal_punct:hatashite_delayed1_merged".to_string()
        } else {
            "sym:internal_punct:hatashite_delayed1_split".to_string()
        },
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots,
        ordering,
        lp_bindings: Vec::new(),
    }
}

fn build_soretomo_probe_lattice() -> RealizationLattice {
    RealizationLattice {
        lattice_id: "sym:internal_punct:soretomo_probe".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "？".to_string(),
        slots: vec![
            make_slot(
                "topic",
                0,
                false,
                vec![make_realization(
                    "r_topic",
                    &["映画", "えいが"],
                    "映画",
                    &["lp:lex.eiga.film"],
                )],
            ),
            make_slot(
                "first",
                1,
                true,
                vec![make_realization(
                    "r_first",
                    &["字幕で見る", "字幕で見る？", "じまくでみる"],
                    "字幕で見る？",
                    &["lp:lex.jimaku.subtitles"],
                )],
            ),
            make_slot(
                "soretomo",
                2,
                false,
                vec![
                    make_realization(
                        "r_soretomo",
                        &["それとも"],
                        "それとも",
                        &["lp:gram.soretomo.or-question"],
                    ),
                    make_contrast_near_miss(
                        "nm_soredemo",
                        &["それでも"],
                        &["lp:gram.soretomo.or-question"],
                        "wrong_lp_soredemo",
                    ),
                ],
            ),
            make_slot(
                "second",
                3,
                false,
                vec![make_realization(
                    "r_second",
                    &["吹き替え", "ふきかえ"],
                    "吹き替え",
                    &["lp:lex.fukikae.dubbing"],
                )],
            ),
        ],
        ordering: linear_ordering(&["topic", "first", "soretomo", "second"]),
        lp_bindings: Vec::new(),
    }
}

#[test]
fn internal_sentence_punctuation_matches_symmetrically_across_all_five_patterns() {
    let douzo = build_douzo_intro_lattice();
    for input in [
        "冷たい麦茶です。どうぞ。",
        "冷たい麦茶です、どうぞ。",
        "冷たい麦茶です,どうぞ",
        "冷たい麦茶です.どうぞ.",
        "冷たい麦茶です どうぞ",
        "冷たい麦茶ですどうぞ",
        "冷たい麦茶です！どうぞ！",
        "冷たい麦茶です!どうぞ!",
        "冷たい麦茶です。どうぞ飲んでください。",
        "冷たい麦茶て\u{3099}す。と\u{3099}うそ\u{3099}。",
    ] {
        assert_completes_cleanly(&douzo, input, "lp:lex.douzo.please");
    }

    // Incremental single-slot + repeat-Enter punctuation symmetry (no duplicate credit).
    let mut inc = GradeSession::new(douzo.clone()).expect("valid lattice");
    let r1 = inc.submit("冷たい麦茶です。");
    assert!(matches!(r1.outcome, TurnOutcome::Filled { .. }));
    assert_eq!(r1.score_delta, 10);
    for repeat in ["冷たい麦茶です", "冷たい麦茶です、", "冷たい麦茶です."] {
        let rep = inc.submit(repeat);
        assert_eq!(
            rep.outcome,
            TurnOutcome::AlreadyFilledNoOp {
                slot_id: SlotId::new("clause1"),
            },
            "expected AlreadyFilledNoOp for repeat `{repeat}`"
        );
        assert_eq!(rep.score_delta, 0);
        assert!(rep.turn_evidence.is_empty());
    }
    let r2 = inc.submit("冷たい麦茶です、どうぞ。");
    assert_eq!(r2.status, SessionStatus::Completed);
    assert_eq!(r2.score_delta, 10);

    let saa = build_saa_delayed1_lattice();
    for input in [
        "さあ。犬に聞いて。",
        "さあ、犬に聞いて。",
        "さあ.犬に聞いて.",
        "さあ 犬に聞いて",
        "さあ犬に聞いて",
    ] {
        assert_completes_cleanly(&saa, input, "lp:disc.saa.no-idea");
    }

    let dake = build_dake_no_koto_wa_aru_intro_lattice();
    for input in [
        "眺めがいいね。頂上まで登っただけのことはある。",
        "眺めがいいね、頂上まで登っただけのことはある。",
        "眺めがいいね.頂上まで登っただけのことはある.",
        "眺めがいいね 頂上まで登っただけのことはある",
        "眺めがいいね頂上まで登っただけのことはある",
    ] {
        assert_completes_cleanly(&dake, input, "lp:gram.dake-no-koto-wa-aru.lives-up-to");
    }

    for merged in [false, true] {
        let hatashite = build_hatashite_delayed1_lattice(merged);
        for input in [
            "箱は軽かった。開けてみると、はたして中は空だった。",
            "箱は軽かった、開けてみると、はたして中は空だった。",
            "箱は軽かった.開けてみると,はたして中は空だった.",
            "箱は軽かった 開けてみると はたして中は空だった",
            "箱は軽かった開けてみるとはたして中は空だった",
        ] {
            assert_completes_cleanly(&hatashite, input, "lp:lex.hatashite.just-as-expected");
        }
    }

    let soretomo = build_soretomo_probe_lattice();
    for input in [
        "映画、字幕で見る？それとも吹き替え？",
        "映画、字幕で見る、それとも吹き替え？",
        "映画,字幕で見る?それとも吹き替え?",
        "映画 字幕で見る それとも吹き替え",
        "映画字幕で見るそれとも吹き替え",
    ] {
        assert_completes_cleanly(&soretomo, input, "lp:gram.soretomo.or-question");
    }

    // Multi-slot repeat-Enter on already-filled prefix (`filled_specs.len() >= 2`)
    // remains `AlreadyFilledNoOp` across internal punctuation variants.
    let mut partial_soretomo = GradeSession::new(soretomo).expect("valid lattice");
    assert!(matches!(
        partial_soretomo.submit("映画").outcome,
        TurnOutcome::Filled { .. }
    ));
    assert!(matches!(
        partial_soretomo.submit("字幕で見る").outcome,
        TurnOutcome::Filled { .. }
    ));
    for repeat_prefix in ["映画、字幕で見る？", "映画,字幕で見る?", "映画字幕で見る"]
    {
        let rep = partial_soretomo.submit(repeat_prefix);
        assert!(
            matches!(rep.outcome, TurnOutcome::AlreadyFilledNoOp { .. }),
            "expected AlreadyFilledNoOp for filled multi-slot repeat `{repeat_prefix}` (got {:?})",
            rep.outcome
        );
        assert_eq!(rep.score_delta, 0);
        assert!(rep.turn_evidence.is_empty());
    }
}

#[test]
fn quote_wrapped_bound_slots_and_multi_slot_spans_match_symmetrically() {
    let mut tte_alt = make_realization(
        "r_quote_tte",
        &["こんにちはって"],
        "「こんにちは」って",
        &["lp:disc.konnichiwa"],
    );
    tte_alt.is_alternate_only = true;

    let quotative = RealizationLattice {
        lattice_id: "sym:internal_punct:to_quotative_delayed2".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Required {
            required: Register::Polite,
            required_target_lps: vec![LpId::new("lp:morph.polite-past.mashita")],
        },
        terminal_punctuation: "。".to_string(),
        slots: vec![
            make_slot(
                "quote_bound",
                0,
                true,
                vec![
                    make_realization(
                        "r_quote_to",
                        &["「こんにちは」と", "こんにちはと"],
                        "「こんにちは」と",
                        &["lp:disc.konnichiwa", "lp:gram.to.quotative"],
                    ),
                    tte_alt,
                ],
            ),
            make_slot("pred", 1, true, {
                let mut r = make_realization(
                    "r_iimashita",
                    &["言いました", "いいました"],
                    "言いました",
                    &["lp:lex.iu.say", "lp:morph.polite-past.mashita"],
                );
                r.register = Some(Register::Polite);
                vec![r]
            }),
        ],
        ordering: linear_ordering(&["quote_bound", "pred"]),
        lp_bindings: Vec::new(),
    };

    // Canonical with single or double corner quotes, or bare.
    for input in [
        "「こんにちは」と言いました。",
        "『こんにちは』と言いました。",
        "こんにちはと言いました。",
    ] {
        assert_completes_cleanly(&quotative, input, "lp:gram.to.quotative");
    }

    // Alt whose accepted_surfaces omits `「」` still matches quote-wrapped input.
    for alt_input in [
        "「こんにちは」って言いました。",
        "『こんにちは』って言いました。",
        "こんにちはって言いました。",
    ] {
        let mut session = GradeSession::new(quotative.clone()).expect("valid lattice");
        let res = session.submit(alt_input);
        assert_eq!(
            res.status,
            SessionStatus::Completed,
            "expected alt `{alt_input}` to complete"
        );
        assert_eq!(
            res.cumulative_evidence
                .get(&LpId::new("lp:gram.to.quotative")),
            Some(&EvidenceKind::Unobserved)
        );
        assert_eq!(
            res.cumulative_evidence
                .get(&LpId::new("lp:disc.konnichiwa")),
            Some(&EvidenceKind::UnaidedCorrect)
        );
    }

    // Single-slot quote-wrapped bound input.
    let mut single_turn = GradeSession::new(quotative.clone()).expect("valid lattice");
    let r_slot = single_turn.submit("「こんにちは」って");
    assert!(matches!(
        r_slot.outcome,
        TurnOutcome::Filled {
            is_alternate_meaning: true,
            ..
        }
    ));

    // Multi-slot quote-spanning fixture (`「雨の日」という本を読みました。`) with zero quotes in slot surfaces.
    let to_iu = RealizationLattice {
        lattice_id: "sym:internal_punct:to_iu_delayed1".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            make_slot(
                "owner",
                0,
                true,
                vec![make_realization(
                    "r_owner",
                    &["雨の", "あめの"],
                    "雨の",
                    &["lp:lex.ame.rain"],
                )],
            ),
            make_slot(
                "name",
                1,
                false,
                vec![make_realization(
                    "r_name",
                    &["日", "ひ"],
                    "日",
                    &["lp:lex.hi.day"],
                )],
            ),
            make_slot(
                "called",
                2,
                true,
                vec![make_realization(
                    "r_called",
                    &["という"],
                    "という",
                    &["lp:gram.to-iu.called"],
                )],
            ),
            make_slot(
                "obj",
                3,
                true,
                vec![make_realization(
                    "r_obj",
                    &["本を", "ほんを"],
                    "本を",
                    &["lp:lex.hon.book"],
                )],
            ),
            make_slot(
                "pred",
                4,
                true,
                vec![make_realization(
                    "r_pred",
                    &["読みました", "よみました"],
                    "読みました",
                    &["lp:lex.yomu.read"],
                )],
            ),
        ],
        ordering: linear_ordering(&["owner", "name", "called", "obj", "pred"]),
        lp_bindings: Vec::new(),
    };

    for input in [
        "「雨の日」という本を読みました。",
        "『雨の日』という本を読みました。",
        "雨の日という本を読みました。",
        "「雨の日」、という本を読みました。",
    ] {
        assert_completes_cleanly(&to_iu, input, "lp:gram.to-iu.called");
    }

    // Single bound slot wrapped in double corner quotes (`『雨の日』`).
    let single_quote_slot = RealizationLattice {
        lattice_id: "sym:internal_punct:title_slot".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![make_slot(
            "title",
            0,
            true,
            vec![make_realization(
                "r_title",
                &["雨の日", "あめのひ"],
                "「雨の日」",
                &["lp:lex.ame.rain"],
            )],
        )],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    };
    for input in ["『雨の日』", "「雨の日」", "雨の日"] {
        assert_completes_cleanly(&single_quote_slot, input, "lp:lex.ame.rain");
    }
}

#[test]
fn contrast_near_misses_with_internal_punct_diagnose_unaided_error_with_zero_false_accepts() {
    let cases: Vec<(RealizationLattice, &[&str], &str, &str)> = vec![
        (
            build_douzo_intro_lattice(),
            &[
                "冷たい麦茶です。ください。",
                "冷たい麦茶です、ください。",
                "冷たい麦茶です.ください.",
                "冷たい麦茶です ください",
            ],
            "lp:lex.douzo.please",
            "冷たい麦茶です。どうぞ。",
        ),
        (
            build_dake_no_koto_wa_aru_intro_lattice(),
            &[
                "眺めがいいね。頂上まで登っただけことはある。",
                "眺めがいいね、頂上まで登っただけことはある。",
            ],
            "lp:gram.dake-no-koto-wa-aru.lives-up-to",
            "眺めがいいね。頂上まで登っただけのことはある。",
        ),
        (
            build_hatashite_delayed1_lattice(false),
            &[
                "箱は軽かった。開けてみると、はたして中は空だろうか。",
                "箱は軽かった、開けてみるとはたして中は空だろうか",
            ],
            "lp:lex.hatashite.just-as-expected",
            "箱は軽かった。開けてみると、はたして中は空だった。",
        ),
        (
            build_soretomo_probe_lattice(),
            &[
                "映画、字幕で見る？それでも吹き替え？",
                "映画、字幕で見る、それでも吹き替え？",
                "映画,字幕で見る?それでも吹き替え?",
            ],
            "lp:gram.soretomo.or-question",
            "映画、字幕で見る？それとも吹き替え？",
        ),
    ];

    for (lattice, near_misses, failed_lp, valid_repair) in cases {
        for nm in near_misses {
            let mut session = GradeSession::new(lattice.clone()).expect("valid lattice");
            let res = session.submit(nm);
            assert!(
                matches!(res.outcome, TurnOutcome::RejectedContrastNearMiss { .. }),
                "expected RejectedContrastNearMiss for `{nm}` on `{}` (got {:?})",
                lattice.lattice_id,
                res.outcome
            );
            assert_eq!(res.status, SessionStatus::InProgress);
            assert_eq!(res.score_delta, 0);
            assert!(session.filled_slots().is_empty());
            assert_eq!(
                res.cumulative_evidence.get(&LpId::new(failed_lp)),
                Some(&EvidenceKind::UnaidedError),
                "expected UnaidedError on `{failed_lp}` for `{nm}`"
            );

            // Subsequent repair completes the sentence while UnaidedError stays sticky.
            let repair = session.submit(valid_repair);
            assert_eq!(repair.status, SessionStatus::Completed);
            assert_eq!(
                repair.cumulative_evidence.get(&LpId::new(failed_lp)),
                Some(&EvidenceKind::UnaidedError),
                "retry must never erase UnaidedError on `{failed_lp}`"
            );
        }
    }

    // Comma-bearing contrast near-miss (`batch3` `izen/probe#nm[1]` pattern) and
    // internal-period contrast near-miss (`batch5` `chotto/delayed_2#nm[3]` pattern).
    let izen_lattice = RealizationLattice {
        lattice_id: "sym:internal_punct:izen_probe".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            make_slot(
                "clause1",
                0,
                true,
                vec![
                    make_realization(
                        "r_izen",
                        &["才能以前の問題だよ"],
                        "才能以前の問題だよ",
                        &["lp:gram.izen.more-basic-problem"],
                    ),
                    make_contrast_near_miss(
                        "nm_igai",
                        &["才能以外に"],
                        &["lp:gram.izen.more-basic-problem"],
                        "wrong_lp_igai",
                    ),
                ],
            ),
            make_slot(
                "clause2",
                1,
                true,
                vec![make_realization(
                    "r_renshuu",
                    &["練習が足りないよ"],
                    "練習が足りないよ",
                    &["lp:lex.renshuu.practice"],
                )],
            ),
        ],
        ordering: linear_ordering(&["clause1", "clause2"]),
        lp_bindings: Vec::new(),
    };
    let mut izen_session = GradeSession::new(izen_lattice).expect("valid lattice");
    let izen_nm = izen_session.submit("才能以外に、練習が足りないよ。");
    assert!(matches!(
        izen_nm.outcome,
        TurnOutcome::RejectedContrastNearMiss { .. }
    ));
    assert_eq!(
        izen_nm
            .cumulative_evidence
            .get(&LpId::new("lp:gram.izen.more-basic-problem")),
        Some(&EvidenceKind::UnaidedError)
    );

    let chotto_lattice = RealizationLattice {
        lattice_id: "sym:internal_punct:chotto_delayed2".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            make_slot(
                "time",
                0,
                true,
                vec![
                    make_realization("r_kinou", &["昨日"], "昨日", &["lp:lex.kinou.yesterday"]),
                    make_contrast_near_miss(
                        "nm_kinou_wa",
                        &["昨日は"],
                        &["lp:lex.chotto.a-bit"],
                        "wrong_sense_soft_refusal",
                    ),
                ],
            ),
            make_slot(
                "chotto",
                1,
                false,
                vec![make_realization(
                    "r_chotto",
                    &["ちょっと"],
                    "ちょっと",
                    &["lp:lex.chotto.a-bit"],
                )],
            ),
            make_slot(
                "pred",
                2,
                true,
                vec![make_realization(
                    "r_netsu",
                    &["熱がありました"],
                    "熱がありました",
                    &["lp:lex.netsu.fever"],
                )],
            ),
        ],
        ordering: linear_ordering(&["time", "chotto", "pred"]),
        lp_bindings: Vec::new(),
    };
    let mut chotto_session = GradeSession::new(chotto_lattice).expect("valid lattice");
    let chotto_nm = chotto_session.submit("昨日は、ちょっと。熱がありました。");
    assert!(matches!(
        chotto_nm.outcome,
        TurnOutcome::RejectedContrastNearMiss { .. }
    ));
    assert_eq!(
        chotto_nm
            .cumulative_evidence
            .get(&LpId::new("lp:lex.chotto.a-bit")),
        Some(&EvidenceKind::UnaidedError)
    );
}

#[test]
fn punctuation_only_input_fails_closed_and_preserves_normalize_surface_and_empty_noop() {
    // Public `normalize_surface` contract remains unchanged.
    assert_eq!(
        normalize_surface("冷たい麦茶です。どうぞ。"),
        "冷たい麦茶です。どうぞ"
    );
    assert_eq!(normalize_surface("   "), "");
    assert_eq!(normalize_surface("。"), "");
    assert_eq!(normalize_surface("？"), "");
    assert_eq!(normalize_surface("、"), "、");
    assert_eq!(normalize_surface("「」"), "「」");
    assert_eq!(
        normalize_surface("「こんにちは」と言いました。"),
        "「こんにちは」と言いました"
    );

    let lattice = build_soretomo_probe_lattice();

    // Inputs reduced to empty by `normalize_surface` keep `EmptyInputNoOp`.
    for empty_raw in [
        "",
        "   ",
        "\u{3000}",
        "。",
        "？",
        "！",
        ".",
        "!",
        "?",
        "。！？",
    ] {
        let mut session = GradeSession::new(lattice.clone()).expect("valid lattice");
        let res = session.submit(empty_raw);
        assert_eq!(
            res.outcome,
            TurnOutcome::EmptyInputNoOp,
            "expected EmptyInputNoOp for `{empty_raw}`"
        );
        assert_eq!(res.score_delta, 0);
        assert!(res.turn_evidence.is_empty());
        assert!(session.filled_slots().is_empty());
    }

    // Soft-punctuation-only inputs that survive `normalize_surface` must fail closed
    // (Unrecognized, never Filled / AlreadyFilledNoOp / RejectedContrastNearMiss).
    let soft_punct_only = [
        "、",
        ",",
        "、、、",
        "「」",
        "『』",
        "「。、」",
        "『？！』",
        "、。？",
        "「  」",
        ".,!?、。「」『』",
    ];
    for raw in soft_punct_only {
        let mut fresh = GradeSession::new(lattice.clone()).expect("valid lattice");
        let res = fresh.submit(raw);
        assert!(
            matches!(res.outcome, TurnOutcome::Unrecognized { .. }),
            "expected fail-closed Unrecognized for `{raw}` on fresh session (got {:?})",
            res.outcome
        );
        assert_eq!(res.score_delta, 0);
        assert!(fresh.filled_slots().is_empty());
        assert!(res.cumulative_evidence.is_empty());

        // Also fail closed when 2 slots are already filled (exercises `try_filled_slot_match`).
        let mut partial = GradeSession::new(lattice.clone()).expect("valid lattice");
        partial.submit("映画");
        partial.submit("字幕で見る");
        assert_eq!(partial.filled_slots().len(), 2);
        let res_partial = partial.submit(raw);
        assert!(
            matches!(res_partial.outcome, TurnOutcome::Unrecognized { .. }),
            "expected fail-closed Unrecognized for `{raw}` on partially-filled session (got {:?})",
            res_partial.outcome
        );
        assert_eq!(res_partial.score_delta, 0);
        assert_eq!(partial.filled_slots().len(), 2);
    }

    // Even if a lattice somehow declares a punctuation-only surface, matching fails closed.
    let degenerate = RealizationLattice {
        lattice_id: "sym:internal_punct:degenerate_punct_surface".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            make_slot(
                "s0",
                0,
                false,
                vec![make_realization(
                    "r0",
                    &["、", "はい"],
                    "はい",
                    &["sym:lp.a"],
                )],
            ),
            make_slot(
                "s1",
                1,
                false,
                vec![make_realization(
                    "r1",
                    &["「」", "どうぞ"],
                    "どうぞ",
                    &["sym:lp.b"],
                )],
            ),
        ],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    };
    let mut degen_session = GradeSession::new(degenerate).expect("valid lattice");
    for raw in ["、", "「」", "、「」"] {
        let res = degen_session.submit(raw);
        assert!(
            matches!(res.outcome, TurnOutcome::Unrecognized { .. }),
            "degenerate punct surface must never match `{raw}` (got {:?})",
            res.outcome
        );
    }
}

#[test]
fn punctuated_and_quoted_bare_particles_stay_rejected_lone_fragment() {
    let lattice = build_douzo_intro_lattice();
    let mut session = GradeSession::new(lattice).expect("valid lattice");

    for raw in [
        "を、",
        "「を」",
        "『を』",
        "、を、",
        "「が、」",
        "ました、",
        "「ない」",
    ] {
        let res = session.submit(raw);
        assert_eq!(
            res.outcome,
            TurnOutcome::RejectedLoneFragment {
                fragment: raw.to_string(),
            },
            "expected RejectedLoneFragment for `{raw}`"
        );
        assert_eq!(
            res.feedback,
            vec![FeedbackCode::LoneFragmentRejected {
                fragment: raw.to_string(),
            }]
        );
        assert_eq!(res.score_delta, 0);
        assert!(res.turn_evidence.is_empty());
        assert!(session.filled_slots().is_empty());
    }

    // Lone-fragment rejections must stay non-penalizing and leave clean completion untainted.
    let done = session.submit("冷たい麦茶です。どうぞ。");
    assert_eq!(done.status, SessionStatus::Completed);
    assert!(done.metrics.independent_first_attempt);
    assert!(done
        .cumulative_evidence
        .values()
        .all(|&e| e == EvidenceKind::UnaidedCorrect));
}

#[test]
fn phonemic_chouonpu_middle_dot_and_wave_dash_are_not_stripped() {
    let coffee_lattice = RealizationLattice {
        lattice_id: "sym:internal_punct:chouonpu_guard".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            make_slot(
                "obj",
                0,
                true,
                vec![
                    make_realization(
                        "r_coffee",
                        &["コーヒーを", "こーひーを"],
                        "コーヒーを",
                        &["lp:lex.koohii.coffee"],
                    ),
                    make_contrast_near_miss(
                        "nm_kohi",
                        &["コヒを"],
                        &["lp:lex.koohii.coffee"],
                        "dropped_chouonpu",
                    ),
                ],
            ),
            make_slot(
                "pred",
                1,
                true,
                vec![make_realization(
                    "r_nomimashita",
                    &["飲みました", "のみました"],
                    "飲みました",
                    &["lp:lex.nomu.drink"],
                )],
            ),
        ],
        ordering: linear_ordering(&["obj", "pred"]),
        lp_bindings: Vec::new(),
    };

    // Valid coffee forms with soft punctuation succeed.
    assert_completes_cleanly(
        &coffee_lattice,
        "「コーヒーを」飲みました。",
        "lp:lex.koohii.coffee",
    );
    assert_completes_cleanly(
        &coffee_lattice,
        "コーヒーを、飲みました。",
        "lp:lex.koohii.coffee",
    );

    // Dropping `ー` (`コーヒー` -> `コヒ`) must NOT match `コーヒー` and triggers the near-miss.
    let mut single_miss = GradeSession::new(coffee_lattice.clone()).expect("valid lattice");
    let r_single = single_miss.submit("コヒを");
    assert!(matches!(
        r_single.outcome,
        TurnOutcome::RejectedContrastNearMiss { .. }
    ));
    let mut multi_miss = GradeSession::new(coffee_lattice).expect("valid lattice");
    let r_multi = multi_miss.submit("コヒを飲みました。");
    assert!(matches!(
        r_multi.outcome,
        TurnOutcome::RejectedContrastNearMiss { .. }
    ));

    // Separate single-slot check without contrast near-miss: `コヒ` != `コーヒー`,
    // middle dot `・` and wave dash `〜` are also preserved as significant characters.
    let punct_preserved = RealizationLattice {
        lattice_id: "sym:internal_punct:non_stripped_marks".to_string(),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_string(),
        slots: vec![
            make_slot(
                "coffee",
                0,
                false,
                vec![make_realization(
                    "r_c",
                    &["コーヒー"],
                    "コーヒー",
                    &["sym:lp.c"],
                )],
            ),
            make_slot(
                "mid_dot",
                1,
                false,
                vec![make_realization(
                    "r_dot",
                    &["ペン・ケース"],
                    "ペン・ケース",
                    &["sym:lp.dot"],
                )],
            ),
            make_slot(
                "wave",
                2,
                false,
                vec![make_realization(
                    "r_wave",
                    &["一〜三日"],
                    "一〜三日",
                    &["sym:lp.wave"],
                )],
            ),
        ],
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    };
    let mut s = GradeSession::new(punct_preserved).expect("valid lattice");
    for wrong in ["コヒ", "ペンケース", "一三日"] {
        let res = s.submit(wrong);
        assert!(
            matches!(res.outcome, TurnOutcome::Unrecognized { .. }),
            "expected `{wrong}` to be rejected because `ー`/`・`/`〜` must not be stripped (got {:?})",
            res.outcome
        );
    }
    assert!(matches!(
        s.submit("コーヒー").outcome,
        TurnOutcome::Filled { .. }
    ));
    assert!(matches!(
        s.submit("ペン・ケース").outcome,
        TurnOutcome::Filled { .. }
    ));
    assert_eq!(s.submit("一〜三日").status, SessionStatus::Completed);
}

fn collect_staged_content_packs() -> Vec<PathBuf> {
    let staged_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/staged");
    let mut packs = Vec::new();
    let entries = fs::read_dir(&staged_root)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", staged_root.display()));
    for entry in entries {
        let entry = entry.expect("read_dir entry");
        let candidate = entry.path().join("content.json");
        if candidate.is_file() {
            packs.push(candidate);
        }
    }
    packs.sort();
    packs
}

fn slice_by_char_span(text: &str, start: usize, end: usize) -> String {
    text.chars()
        .skip(start)
        .take(end.saturating_sub(start))
        .collect()
}

fn build_natural_sentence_lattice(prompt_id: &str, sentence: &Value) -> RealizationLattice {
    let japanese = sentence["japanese"]
        .as_str()
        .unwrap_or_else(|| panic!("missing japanese on {prompt_id}"));
    let raw_slots = sentence["slots"]
        .as_array()
        .unwrap_or_else(|| panic!("missing slots on {prompt_id}"));
    assert!(
        !raw_slots.is_empty(),
        "expected non-empty slots on {prompt_id}"
    );

    let total_chars = japanese.chars().count();
    let mut slots = Vec::with_capacity(raw_slots.len());
    let mut ordering = Vec::with_capacity(raw_slots.len().saturating_sub(1));

    for (idx, slot) in raw_slots.iter().enumerate() {
        let text = slot["text"]
            .as_str()
            .unwrap_or_else(|| panic!("missing slot.text on {prompt_id}[{idx}]"));
        let mut surfaces = vec![text.to_string()];

        // Preserve any natural trailing inter-slot punctuation from `japanese` on the slot
        // (e.g., Clause-1 trailing `。`/`？` or `,`/`、`) to exercise symmetric stripping.
        if let Some(span) = slot["span"].as_array() {
            if let Some(end) = span.get(1).and_then(Value::as_u64).map(|v| v as usize) {
                let next_start = raw_slots
                    .get(idx + 1)
                    .and_then(|nxt| nxt["span"].as_array())
                    .and_then(|sp| sp.first())
                    .and_then(Value::as_u64)
                    .map_or(total_chars, |v| v as usize);
                if next_start > end {
                    let gap = slice_by_char_span(japanese, end, next_start);
                    let with_gap = format!("{text}{gap}");
                    if !surfaces.contains(&with_gap) {
                        surfaces.push(with_gap);
                    }
                }
            }
        }

        let sid = format!("s{idx}");
        if idx > 0 {
            ordering.push(OrderingConstraint {
                before: SlotId::new(format!("s{}", idx - 1)),
                after: SlotId::new(&sid),
            });
        }
        slots.push(make_slot(
            &sid,
            idx,
            false,
            vec![make_realization(
                &format!("r{idx}"),
                &surfaces.iter().map(String::as_str).collect::<Vec<_>>(),
                text,
                &[],
            )],
        ));
    }

    RealizationLattice {
        lattice_id: format!("staged_audit:{prompt_id}"),
        is_symbolic_fixture: true,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: String::new(),
        slots,
        ordering,
        lp_bindings: Vec::new(),
    }
}

#[test]
fn all_17_staged_content_packs_have_zero_collisions_and_100pct_canonical_completion() {
    let packs = collect_staged_content_packs();
    assert!(
        packs.len() >= 17,
        "expected at least 17 committed data/staged/*/content.json packs, found {}",
        packs.len()
    );

    let mut total_canonicals = 0usize;
    let mut total_valid_alts = 0usize;
    let mut total_near_misses = 0usize;
    let mut pack_names = BTreeSet::new();

    for pack_path in &packs {
        let pack_name = pack_path
            .parent()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
            .expect("pack directory name")
            .to_string();
        pack_names.insert(pack_name.clone());

        let raw = fs::read_to_string(pack_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", pack_path.display()));
        let doc: Value = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("failed to parse {}: {e}", pack_path.display()));
        let lps = doc["learning_points"]
            .as_array()
            .unwrap_or_else(|| panic!("missing learning_points in {pack_name}"));

        for lp in lps {
            let lp_id = lp["id"].as_str().unwrap_or("<unknown>");
            let sentences = lp["sentences"]
                .as_array()
                .unwrap_or_else(|| panic!("missing sentences on {lp_id}"));

            let mut prompt_lattices: BTreeMap<String, RealizationLattice> = BTreeMap::new();
            let mut prompt_accepted_surfaces: BTreeMap<String, Vec<String>> = BTreeMap::new();
            let mut lp_all_accepted_surfaces: Vec<String> = Vec::new();

            for sentence in sentences {
                let prompt_id = sentence["id"]
                    .as_str()
                    .unwrap_or_else(|| panic!("missing sentence.id on {lp_id}"))
                    .to_string();
                let japanese = sentence["japanese"]
                    .as_str()
                    .unwrap_or_else(|| panic!("missing japanese on {prompt_id}"));
                let reading = sentence["reading"].as_str().unwrap_or("");
                total_canonicals += 1;

                // Natural multi-slot grading must complete 100% of canonical sentences verbatim.
                let natural_lattice = build_natural_sentence_lattice(&prompt_id, sentence);
                let mut natural_session = GradeSession::new(natural_lattice.clone())
                    .unwrap_or_else(|e| panic!("invalid lattice for {prompt_id}: {e:?}"));
                let res = natural_session.submit(japanese);
                assert_eq!(
                    res.status,
                    SessionStatus::Completed,
                    "canonical verbatim failed to complete in {pack_name}/{prompt_id}: `{japanese}` -> {:?}",
                    res.outcome
                );
                prompt_lattices.insert(prompt_id.clone(), natural_lattice);

                let mut accepted = vec![japanese.to_string()];
                if !reading.is_empty() {
                    accepted.push(reading.to_string());
                }
                if let Some(alts) = sentence["valid_alternatives"].as_array() {
                    for alt in alts {
                        total_valid_alts += 1;
                        if let Some(alt_jp) = alt["japanese"].as_str() {
                            accepted.push(alt_jp.to_string());
                        }
                        if let Some(alt_rd) = alt["reading"].as_str() {
                            if !alt_rd.is_empty() {
                                accepted.push(alt_rd.to_string());
                            }
                        }
                    }
                }
                lp_all_accepted_surfaces.extend(accepted.iter().cloned());
                prompt_accepted_surfaces.insert(prompt_id, accepted);
            }

            // Build a single-slot LP-wide accepted-surface matcher using the real grader engine
            // to prove zero full-sentence (japanese or reading) collisions against any NM.
            let lp_accept_lattice = RealizationLattice {
                lattice_id: format!("staged_lp_accept:{lp_id}"),
                is_symbolic_fixture: true,
                register_policy: RegisterPolicy::Any,
                terminal_punctuation: String::new(),
                slots: vec![make_slot(
                    "whole",
                    0,
                    false,
                    vec![make_realization(
                        "r_accept",
                        &lp_all_accepted_surfaces
                            .iter()
                            .map(String::as_str)
                            .collect::<Vec<_>>(),
                        lp_all_accepted_surfaces[0].as_str(),
                        &[],
                    )],
                )],
                ordering: Vec::new(),
                lp_bindings: Vec::new(),
            };

            if let Some(near_misses) = lp["contrast_near_misses"].as_array() {
                for (nm_idx, nm) in near_misses.iter().enumerate() {
                    total_near_misses += 1;
                    let target_id = nm["against"]
                        .as_str()
                        .or_else(|| nm["applies_to"].as_str())
                        .unwrap_or_else(|| {
                            panic!("missing against/applies_to on {pack_name}/{lp_id}#nm[{nm_idx}]")
                        });
                    let nm_jp = nm["japanese"].as_str().unwrap_or_else(|| {
                        panic!("missing japanese on {pack_name}/{lp_id}#nm[{nm_idx}]")
                    });
                    let nm_rd = nm["reading"].as_str().unwrap_or("");

                    // 1. Multi-slot natural lattice for the target prompt must never complete on NM.
                    let target_lattice = prompt_lattices.get(target_id).unwrap_or_else(|| {
                        panic!("unknown target prompt `{target_id}` on {pack_name}/{lp_id}#nm[{nm_idx}]")
                    });
                    let mut target_session =
                        GradeSession::new(target_lattice.clone()).expect("valid target lattice");
                    let nm_multi = target_session.submit(nm_jp);
                    assert_ne!(
                        nm_multi.status,
                        SessionStatus::Completed,
                        "COLLISION: near-miss `{nm_jp}` completed canonical multi-slot lattice for {pack_name}/{target_id}"
                    );

                    // 2. Single-slot accepted-surface matcher (canon + all valid_alts across the LP,
                    //    both japanese and reading) must never accept NM.
                    let mut accept_session =
                        GradeSession::new(lp_accept_lattice.clone()).expect("valid accept lattice");
                    let nm_single_jp = accept_session.submit(nm_jp);
                    assert!(
                        !matches!(nm_single_jp.outcome, TurnOutcome::Filled { .. }),
                        "COLLISION: near-miss japanese `{nm_jp}` matched an accepted surface in {pack_name}/{lp_id} (target {target_id})"
                    );
                    if !nm_rd.is_empty() {
                        let mut rd_session = GradeSession::new(lp_accept_lattice.clone())
                            .expect("valid accept lattice");
                        let nm_single_rd = rd_session.submit(nm_rd);
                        assert!(
                            !matches!(nm_single_rd.outcome, TurnOutcome::Filled { .. }),
                            "COLLISION: near-miss reading `{nm_rd}` matched an accepted surface in {pack_name}/{lp_id} (target {target_id})"
                        );
                    }

                    // 3. Verify `nm_jp` itself is non-empty after soft-punctuation stripping
                    //    (so non-match above is a true semantic distinction, not empty collapse).
                    let nm_self_lattice = RealizationLattice {
                        lattice_id: format!("staged_nm_nonempty:{lp_id}#nm[{nm_idx}]"),
                        is_symbolic_fixture: true,
                        register_policy: RegisterPolicy::Any,
                        terminal_punctuation: String::new(),
                        slots: vec![make_slot(
                            "nm_self",
                            0,
                            false,
                            vec![make_realization("r_nm", &[nm_jp], nm_jp, &[])],
                        )],
                        ordering: Vec::new(),
                        lp_bindings: Vec::new(),
                    };
                    let mut nm_self_session =
                        GradeSession::new(nm_self_lattice).expect("valid nm self lattice");
                    assert!(
                        matches!(nm_self_session.submit(nm_jp).outcome, TurnOutcome::Filled { .. }),
                        "near-miss `{nm_jp}` collapsed to empty in {pack_name}/{lp_id}#nm[{nm_idx}]"
                    );
                    assert!(
                        prompt_accepted_surfaces.contains_key(target_id),
                        "missing accepted surfaces for {target_id}"
                    );
                }
            }
        }
    }

    for expected_pack in [
        "batch3", "batch4", "batch5", "batch6", "batch8", "p1", "bridge-b",
    ] {
        assert!(
            pack_names.contains(expected_pack),
            "expected pack `{expected_pack}` among staged packs"
        );
    }
    assert!(
        total_canonicals >= 1404,
        "expected >= 1404 canonical sentences, checked {total_canonicals}"
    );
    assert!(
        total_valid_alts >= 3073,
        "expected >= 3073 valid alternatives, checked {total_valid_alts}"
    );
    assert!(
        total_near_misses >= 1329,
        "expected >= 1329 contrast near-misses, checked {total_near_misses}"
    );
}
