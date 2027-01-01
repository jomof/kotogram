//! Integration tests for Japanese kanji, okurigana, and mixed-script
//! orthography normalization across `GradeSession`, `diff.rs`, and `vocab.rs`.

use std::collections::BTreeMap;

use kg_contracts::VocabQuizKind;
use kg_grade::{
    diff_attempt_against_lattice_with_alts, grade_vocab_input, GradeSession, HostStemPartial,
    LpId, Realization, RealizationId, RealizationLattice, Register, RegisterPolicy,
    SentenceAlternative, SessionStatus, SlotId, SlotSpec, TurnOutcome, VocabConfusableRef,
    VocabGradeOutcome, VocabMatchSpec,
};

fn mk_real(
    id: &str,
    surfaces: &[&str],
    display: &str,
    register: Option<Register>,
    lps: &[&str],
) -> Realization {
    Realization {
        id: RealizationId::new(id),
        accepted_surfaces: surfaces.iter().map(|s| (*s).to_owned()).collect(),
        canonical_display: display.to_owned(),
        register,
        branch_constraints: BTreeMap::new(),
        is_alternate_only: false,
        probed_lps: lps.iter().map(|s| LpId::new(*s)).collect(),
        exposed_lps: Vec::new(),
        is_contrast_near_miss: false,
        contrast_failed_lps: Vec::new(),
        contrast_code: None,
    }
}

fn mk_nm(id: &str, surfaces: &[&str], display: &str, failed_lps: &[&str]) -> Realization {
    Realization {
        id: RealizationId::new(id),
        accepted_surfaces: surfaces.iter().map(|s| (*s).to_owned()).collect(),
        canonical_display: display.to_owned(),
        register: None,
        branch_constraints: BTreeMap::new(),
        is_alternate_only: false,
        probed_lps: Vec::new(),
        exposed_lps: Vec::new(),
        is_contrast_near_miss: true,
        contrast_failed_lps: failed_lps.iter().map(|s| LpId::new(*s)).collect(),
        contrast_code: Some("contrast_near_miss".to_owned()),
    }
}

fn mk_slot(id: &str, order: usize, realizations: Vec<Realization>) -> SlotSpec {
    SlotSpec {
        id: SlotId::new(id),
        display_order: order,
        optional: false,
        placeholder: "＿＿".to_owned(),
        requires_bound_host: false,
        realizations,
    }
}

fn simple_lattice(id: &str, slots: Vec<SlotSpec>) -> RealizationLattice {
    RealizationLattice {
        lattice_id: id.to_owned(),
        is_symbolic_fixture: false,
        register_policy: RegisterPolicy::Any,
        terminal_punctuation: "。".to_owned(),
        slots,
        ordering: Vec::new(),
        lp_bindings: Vec::new(),
    }
}

#[test]
fn gate33_day1_turn382_kodomotachi_both_directions_and_diff() {
    // Target authored as `子どもたち` -> learner types `子供たち` (and `子供達` / `子ども達`).
    let lattice_kodomo_kana = simple_lattice(
        "test:g33_turn382",
        vec![
            mk_slot(
                "s0",
                0,
                vec![mk_real(
                    "r0",
                    &["こどもたち", "子どもたち"],
                    "こどもたち",
                    None,
                    &["lp:lex.kodomotachi.children"],
                )],
            ),
            mk_slot(
                "s1",
                1,
                vec![mk_real(
                    "r1",
                    &["に"],
                    "に",
                    None,
                    &["lp:gram.ni.passive-agent"],
                )],
            ),
            mk_slot(
                "s2",
                2,
                vec![mk_real(
                    "r2",
                    &["わらわれた", "笑われた"],
                    "わらわれた",
                    Some(Register::Casual),
                    &["lp:lex.warau.laugh"],
                )],
            ),
        ],
    );

    for attempt in [
        "子供たちに笑われた",
        "子供たちに笑われた。",
        "子供達に笑われた",
        "子ども達に笑われた",
        "子どもたちに笑われた",
    ] {
        let mut sess = GradeSession::new(lattice_kodomo_kana.clone()).unwrap();
        let res = sess.submit(attempt);
        assert_eq!(
            res.status,
            SessionStatus::Completed,
            "expected acceptance for {attempt:?}, got {:?}",
            res.outcome
        );
        assert!(sess.one_shot_complete());
        let diff = diff_attempt_against_lattice_with_alts(
            attempt,
            attempt,
            &lattice_kodomo_kana,
            &[],
            &[],
            &[],
        );
        assert_eq!(diff.normalized_hiragana, "こどもたちにわらわれた");
        assert_eq!(diff.edit_distance, 0);
    }

    // Reverse direction (Gate 33 scout turn_1035 / placement turn_1360):
    // Target authored as `子供たち` -> learner types `子どもたち` / `子ども達`.
    let lattice_kodomo_kanji = simple_lattice(
        "test:g33_scout_1035",
        vec![
            mk_slot(
                "s0",
                0,
                vec![mk_real(
                    "r0",
                    &["こどもたち", "子供たち"],
                    "こどもたち",
                    None,
                    &["lp:lex.kodomotachi.children"],
                )],
            ),
            mk_slot(
                "s1",
                1,
                vec![mk_real("r1", &["は"], "は", None, &["lp:gram.wa.topic"])],
            ),
            mk_slot(
                "s2",
                2,
                vec![mk_real(
                    "r2",
                    &["ねたよ", "寝たよ"],
                    "ねたよ",
                    Some(Register::Casual),
                    &["lp:lex.neru.sleep"],
                )],
            ),
        ],
    );

    for attempt in [
        "子どもたちは寝たよ",
        "子ども達は寝たよ",
        "子供たちは寝たよ",
        "子供達は寝たよ",
    ] {
        let mut sess = GradeSession::new(lattice_kodomo_kanji.clone()).unwrap();
        let res = sess.submit(attempt);
        assert_eq!(
            res.status,
            SessionStatus::Completed,
            "expected acceptance for {attempt:?}, got {:?}",
            res.outcome
        );
    }
}

#[test]
fn gate33_placement_turn1013_zenzen_and_kana_corpus_words() {
    let lattice = simple_lattice(
        "test:g33_turn1013",
        vec![
            mk_slot(
                "s0",
                0,
                vec![mk_real(
                    "r0",
                    &["ぜんぜん"],
                    "ぜんぜん",
                    None,
                    &["lp:lex.zenzen.not-at-all"],
                )],
            ),
            mk_slot(
                "s1",
                1,
                vec![mk_real(
                    "r1",
                    &["さむくないよ", "寒くないよ"],
                    "さむくないよ",
                    Some(Register::Casual),
                    &["lp:lex.samui.cold-weather"],
                )],
            ),
        ],
    );

    let mut sess = GradeSession::new(lattice.clone()).unwrap();
    let res = sess.submit("全然寒くないよ。");
    assert_eq!(res.status, SessionStatus::Completed);
    assert!(sess.one_shot_complete());

    let diff_ok = diff_attempt_against_lattice_with_alts(
        "全然寒くないよ。",
        "全然寒くないよ",
        &lattice,
        &[],
        &[],
        &[],
    );
    assert_eq!(diff_ok.normalized_hiragana, "ぜんぜんさむくないよ");
    assert_eq!(diff_ok.edit_distance, 0);

    // Partial/wrong-tense attempt still converts `全然` -> `ぜんぜん` so diff isolates real error.
    let diff_err = diff_attempt_against_lattice_with_alts(
        "全然寒くなかったよ",
        "全然寒くなかったよ",
        &lattice,
        &[],
        &[],
        &[("寒".to_owned(), "さむ".to_owned())],
    );
    assert_eq!(diff_err.normalized_hiragana, "ぜんぜんさむくなかったよ");
    assert!(diff_err.edit_distance > 0);

    // Other common kana-written corpus words accept standard kanji spellings.
    let cases = [
        (&["きれい"][..], "綺麗"),
        (&["たくさん"], "沢山"),
        (&["だいじょうぶ"], "大丈夫"),
        (&["ほんとう"], "本当"),
        (&["いろいろ"], "色々"),
        (&["ときどき"], "時々"),
        (&["おいしい"], "美味しい"),
        (&["うれしい"], "嬉しい"),
        (&["かわいい"], "可愛い"),
        (&["すごい"], "凄い"),
        (&["みんなが"], "皆が"),
        (&["できる"], "出来る"),
        (&["わかる"], "分かる"),
        (&["ありがとう"], "有難う"),
        (&["ください"], "下さい"),
    ];
    for (targets, kanji_input) in cases {
        let lat = simple_lattice(
            "test:kana_to_kanji",
            vec![mk_slot(
                "s0",
                0,
                vec![mk_real("r0", targets, targets[0], None, &["lp:lex.x"])],
            )],
        );
        let mut s = GradeSession::new(lat).unwrap();
        assert_eq!(
            s.submit(kanji_input).status,
            SessionStatus::Completed,
            "failed for {kanji_input:?} against {targets:?}"
        );
    }
}

#[test]
fn gate33_placement_turn1031_okurigana_and_compound_variants_bidirectional() {
    // `入口は` <-> `入り口は` <-> `いり口は`
    let lat_iri_short = simple_lattice(
        "test:g33_turn1031_short",
        vec![
            mk_slot(
                "s0",
                0,
                vec![mk_real(
                    "r0",
                    &["いりぐちは", "入口は"],
                    "いりぐちは",
                    None,
                    &["lp:lex.iriguchi.entrance"],
                )],
            ),
            mk_slot(
                "s1",
                1,
                vec![mk_real(
                    "r1",
                    &["そちらです"],
                    "そちらです",
                    Some(Register::Polite),
                    &["lp:lex.sochira"],
                )],
            ),
        ],
    );
    for attempt in ["入り口はそちらです。", "いり口はそちらです。", "入口はそちらです。"] {
        let mut s = GradeSession::new(lat_iri_short.clone()).unwrap();
        assert_eq!(
            s.submit(attempt).status,
            SessionStatus::Completed,
            "failed {attempt:?}"
        );
    }
    let diff = diff_attempt_against_lattice_with_alts(
        "入り口はそちらです。",
        "入り口はそちらです",
        &lat_iri_short,
        &[],
        &[],
        &[],
    );
    assert_eq!(diff.normalized_hiragana, "いりぐちはそちらです");
    assert_eq!(diff.edit_distance, 0);

    // Reverse: `入り口` authored -> `入口` accepted.
    let lat_iri_long = simple_lattice(
        "test:g33_turn1031_long",
        vec![
            mk_slot(
                "s0",
                0,
                vec![mk_real(
                    "r0",
                    &["いりぐち", "入り口"],
                    "いりぐち",
                    None,
                    &["lp:lex.iriguchi.entrance"],
                )],
            ),
            mk_slot(
                "s1",
                1,
                vec![mk_real("r1", &["は"], "は", None, &["lp:gram.wa"])],
            ),
            mk_slot(
                "s2",
                2,
                vec![mk_real(
                    "r2",
                    &["そちらです"],
                    "そちらです",
                    None,
                    &["lp:lex.sochira"],
                )],
            ),
        ],
    );
    let mut s_rev = GradeSession::new(lat_iri_long).unwrap();
    assert_eq!(
        s_rev.submit("入口はそちらです").status,
        SessionStatus::Completed
    );

    // Systematic compound okurigana + mixed script pairs across the 85 packs.
    let pairs: &[(&[&str], &str, &[&str])] = &[
        (&["でいりぐち", "出入口"], "でいりぐち", &["出入り口"]),
        (&["でいりぐち", "出入り口"], "でいりぐち", &["出入口"]),
        (&["うけつけ", "受付"], "うけつけ", &["受け付け", "受付け"]),
        (&["うけつけ", "受け付け"], "うけつけ", &["受付", "受付け"]),
        (&["ひっこし", "引っ越し"], "ひっこし", &["引越し", "引越"]),
        (&["ひっこした", "引っ越した"], "ひっこした", &["引越した"]),
        (&["もうしこみ", "申し込み"], "もうしこみ", &["申込み", "申込"]),
        (&["もうしこみしょ", "申込書"], "もうしこみしょ", &["申し込み書", "申込み書"]),
        (&["うりあげ", "売り上げ"], "うりあげ", &["売上げ", "売上"]),
        (&["かいもの", "買い物"], "かいもの", &["買物"]),
        (&["のみもの", "飲物"], "のみもの", &["飲み物"]),
        (&["うちあわせ", "打ち合わせ"], "うちあわせ", &["打合せ", "打合"]),
        (&["あさごはん", "朝ご飯"], "あさごはん", &["朝ごはん", "朝御飯"]),
        (&["ごちそう", "ご馳走"], "ごちそう", &["御馳走"]),
        (&["ともだち", "友達"], "ともだち", &["友だち"]),
        (&["ともだち", "友だち"], "ともだち", &["友達"]),
        (&["みなおした", "見直した"], "みなおした", &["見なおした"]),
        (&["みつかる", "見つかる"], "みつかる", &["見付かる"]),
        (&["おもいついた", "思いついた"], "おもいついた", &["思い付いた"]),
        (&["かざりつけ", "飾り付け"], "かざりつけ", &["飾りつけ"]),
        (&["つけもの", "漬け物"], "つけもの", &["漬物"]),
        (&["つりばし", "吊り橋"], "つりばし", &["つり橋"]),
        (&["いっかげつ", "一か月"], "いっかげつ", &["一ヶ月", "一ケ月", "一カ月", "一箇月"]),
        (&["ひとびと", "人々"], "ひとびと", &["人人"]),
        (&["わたなべ", "渡辺"], "わたなべ", &["渡邊"]),
        (&["きもち", "気持ち"], "きもち", &["氣持ち"]),
        (&["ごがつ", "五月"], "ごがつ", &["５月"]),
    ];
    for (targets, display, inputs) in pairs {
        let lat = simple_lattice(
            "test:okuri_pair",
            vec![mk_slot(
                "s0",
                0,
                vec![mk_real("r0", targets, display, None, &["lp:lex.x"])],
            )],
        );
        for inp in *inputs {
            let mut s = GradeSession::new(lat.clone()).unwrap();
            assert_eq!(
                s.submit(inp).status,
                SessionStatus::Completed,
                "expected {inp:?} to match {targets:?}"
            );
        }
    }
}

#[test]
fn host_partials_and_sentence_alternatives_honor_orthography_variants() {
    let lat = simple_lattice(
        "test:partial_kodomo",
        vec![
            mk_slot(
                "s0",
                0,
                vec![mk_real(
                    "r0",
                    &["こどもを", "子供を"],
                    "こどもを",
                    None,
                    &["lp:gram.wo"],
                )],
            ),
            mk_slot(
                "s1",
                1,
                vec![mk_real(
                    "r1",
                    &["みました", "見ました"],
                    "みました",
                    None,
                    &["lp:lex.miru"],
                )],
            ),
        ],
    );
    let partials = vec![HostStemPartial {
        slot_id: SlotId::new("s0"),
        host_surfaces: vec!["こども".to_owned(), "子供".to_owned()],
        host_display: "こども".to_owned(),
    }];
    let alts = vec![SentenceAlternative {
        id: RealizationId::new("alt0"),
        accepted_surfaces: vec!["こどもをみた".to_owned(), "子供を見た".to_owned()],
        slot_readings: vec!["こどもを".to_owned(), "みた".to_owned()],
        canonical_display: "こどもをみた".to_owned(),
        register: Some(Register::Casual),
        is_alternate_only: true,
        probed_lps: Vec::new(),
        exposed_lps: Vec::new(),
    }];

    // Host partial placement with `子ども` then suffix `を` then `見ました`.
    let mut s1 = GradeSession::with_side_tables(lat.clone(), partials.clone(), alts.clone()).unwrap();
    let r1 = s1.submit("子ども");
    assert_eq!(r1.status, SessionStatus::InProgress);
    assert_eq!(r1.learner_view.collapsed_partial, "こども___");
    let r2 = s1.submit("を");
    assert_eq!(r2.status, SessionStatus::InProgress);
    assert_eq!(s1.submit("見ました").status, SessionStatus::Completed);

    // Sentence alternative completion using `子どもを見た`.
    let mut s2 = GradeSession::with_side_tables(lat, partials, alts).unwrap();
    assert_eq!(s2.submit("子どもを見た").status, SessionStatus::Completed);
}

#[test]
fn standalone_vocab_accepts_orthography_variants_for_surface_but_keeps_reading_strict() {
    let kodomo_spec = VocabMatchSpec {
        quiz_kind: VocabQuizKind::MeaningToSurface,
        accepted_surfaces: vec!["子供".to_owned(), "こども".to_owned()],
        accepted_readings: vec!["こども".to_owned()],
        confusables: Vec::new(),
    };
    assert_eq!(
        grade_vocab_input(&kodomo_spec, "子ども"),
        VocabGradeOutcome::Matched
    );

    let iriguchi_spec = VocabMatchSpec {
        quiz_kind: VocabQuizKind::MeaningToSurface,
        accepted_surfaces: vec!["入口".to_owned(), "いりぐち".to_owned()],
        accepted_readings: vec!["いりぐち".to_owned()],
        confusables: Vec::new(),
    };
    assert_eq!(
        grade_vocab_input(&iriguchi_spec, "入り口"),
        VocabGradeOutcome::Matched
    );

    let zenzen_spec = VocabMatchSpec {
        quiz_kind: VocabQuizKind::MeaningToSurface,
        accepted_surfaces: vec!["ぜんぜん".to_owned()],
        accepted_readings: vec!["ぜんぜん".to_owned()],
        confusables: Vec::new(),
    };
    assert_eq!(
        grade_vocab_input(&zenzen_spec, "全然"),
        VocabGradeOutcome::Matched
    );

    // `SurfaceToReading` still strictly rejects kanji.
    let reading_spec = VocabMatchSpec {
        quiz_kind: VocabQuizKind::SurfaceToReading,
        accepted_surfaces: vec!["入口".to_owned()],
        accepted_readings: vec!["いりぐち".to_owned()],
        confusables: Vec::new(),
    };
    assert_eq!(
        grade_vocab_input(&reading_spec, "入り口"),
        VocabGradeOutcome::Unmatched
    );
    assert_eq!(
        grade_vocab_input(&reading_spec, "いりぐち"),
        VocabGradeOutcome::Matched
    );

    // Confusable near-miss still triggers even if typed with variant orthography.
    let conf_spec = VocabMatchSpec {
        quiz_kind: VocabQuizKind::ConfusableDisambiguation,
        accepted_surfaces: vec!["出口".to_owned(), "でぐち".to_owned()],
        accepted_readings: vec!["でぐち".to_owned()],
        confusables: vec![VocabConfusableRef {
            sibling_lp_id: kg_contracts::LpId::new("lp:lex.iriguchi.entrance").unwrap(),
            accepted_surfaces: vec!["入口".to_owned(), "いりぐち".to_owned()],
        }],
    };
    assert_eq!(
        grade_vocab_input(&conf_spec, "入り口"),
        VocabGradeOutcome::ConfusableNearMiss {
            sibling_lp_id: kg_contracts::LpId::new("lp:lex.iriguchi.entrance").unwrap(),
        }
    );
}

#[test]
fn rejects_wrong_kanji_homophones_wrong_inflections_and_preserves_contrast_near_misses() {
    // 1. Homophone wrong-kanji traps must ALWAYS be rejected.
    let homophone_cases: &[(&[&str], &str, &[&str])] = &[
        (&["あつい", "暑い"], "あつい", &["熱い", "厚い"]),
        (&["こうえん", "公園"], "こうえん", &["公演", "講演"]),
        (&["きく", "聞く"], "きく", &["効く", "利く"]),
        (&["とる", "取る"], "とる", &["撮る", "採る"]),
        (&["かえる", "帰る"], "かえる", &["変える", "買える"]),
        (&["はし", "橋"], "はし", &["箸", "端"]),
        (&["かんじ", "漢字"], "かんじ", &["感じ"]),
        (&["いっかい", "一回"], "いっかい", &["一階"]),
        (&["でぐち", "出口"], "でぐち", &["出入り口", "出入口"]),
        (&["でいりぐち", "出入り口"], "でいりぐち", &["出口"]),
        (&["こども", "子ども"], "こども", &["小供", "子友", "子"]),
        (&["もうしこみ", "申し込み"], "もうしこみ", &["申し込む", "申込む"]),
        (&["ひっこし", "引っ越し"], "ひっこし", &["引っ越す", "引越す"]),
        (&["はなす", "話す"], "はなす", &["話"]),
        (&["いる"], "いる", &["要る"]),
        (&["じかん", "時間"], "じかん", &["時か間"]),
        (&["きょう", "今日"], "きょう", &["今よ日"]),
        (&["ついたち", "一日"], "ついたち", &["一た日"]),
        (&["おとこども", "男ども"], "おとこども", &["男子供", "男子ども"]),
    ];
    for (targets, display, bad_inputs) in homophone_cases {
        let lat = simple_lattice(
            "test:negative_guard",
            vec![mk_slot(
                "s0",
                0,
                vec![mk_real("r0", targets, display, None, &["lp:lex.x"])],
            )],
        );
        for bad in *bad_inputs {
            let mut s = GradeSession::new(lat.clone()).unwrap();
            let res = s.submit(bad);
            assert_eq!(
                res.status,
                SessionStatus::InProgress,
                "must reject {bad:?} against {targets:?}"
            );
            assert!(
                matches!(res.outcome, TurnOutcome::Unrecognized { .. }),
                "expected Unrecognized for {bad:?}, got {:?}",
                res.outcome
            );
        }
    }

    // 2. Diffing a wrong-kanji homophone must NOT pretend 0 edit distance.
    let hot_lat = simple_lattice(
        "test:hot_diff",
        vec![mk_slot(
            "s0",
            0,
            vec![mk_real("r0", &["あつい", "暑い"], "あつい", None, &["lp:lex.atsui"])],
        )],
    );
    let diff = diff_attempt_against_lattice_with_alts("熱い", "熱い", &hot_lat, &[], &[], &[]);
    assert_eq!(diff.normalized_hiragana, "熱い");
    assert!(diff.edit_distance > 0);

    // 3. Contrast near-miss must STILL fire (including via orthography variant `友だちは` / `子供は`).
    let nm_lat = simple_lattice(
        "test:nm_guard",
        vec![
            mk_slot(
                "s0",
                0,
                vec![
                    mk_real(
                        "r_ok",
                        &["ともだちが", "友達が"],
                        "ともだちが",
                        None,
                        &["lp:gram.ga"],
                    ),
                    mk_nm(
                        "r_nm",
                        &["ともだちは", "友達は"],
                        "ともだちは",
                        &["lp:gram.ga"],
                    ),
                ],
            ),
            mk_slot(
                "s1",
                1,
                vec![mk_real(
                    "r1",
                    &["わらった", "笑った"],
                    "わらった",
                    None,
                    &["lp:lex.warau"],
                )],
            ),
        ],
    );
    let mut s_nm = GradeSession::new(nm_lat).unwrap();
    let res_nm = s_nm.submit("友だちは笑った");
    assert!(
        matches!(res_nm.outcome, TurnOutcome::RejectedContrastNearMiss { .. }),
        "expected RejectedContrastNearMiss, got {:?}",
        res_nm.outcome
    );
}

#[test]
fn suru_verbs_and_grammatical_suffixes_never_over_match_base_nouns() {
    let denwa_lp = kg_contracts::LpId::new("lp:lex.denwa.phone").unwrap();
    let denwa_suru_spec = VocabMatchSpec {
        quiz_kind: VocabQuizKind::MeaningToSurface,
        accepted_surfaces: vec![
            "電話する".to_owned(),
            "電話して".to_owned(),
            "電話し".to_owned(),
            "でんわする".to_owned(),
            "でんわして".to_owned(),
            "でんわし".to_owned(),
        ],
        accepted_readings: vec![
            "でんわし".to_owned(),
            "でんわして".to_owned(),
            "でんわする".to_owned(),
        ],
        confusables: vec![VocabConfusableRef {
            sibling_lp_id: denwa_lp.clone(),
            accepted_surfaces: vec!["電話".to_owned(), "でんわ".to_owned()],
        }],
    };
    assert_eq!(
        grade_vocab_input(&denwa_suru_spec, "電話する"),
        VocabGradeOutcome::Matched
    );
    assert_eq!(
        grade_vocab_input(&denwa_suru_spec, "電話"),
        VocabGradeOutcome::ConfusableNearMiss {
            sibling_lp_id: denwa_lp.clone(),
        }
    );
    assert_eq!(
        grade_vocab_input(&denwa_suru_spec, "でんわ"),
        VocabGradeOutcome::ConfusableNearMiss {
            sibling_lp_id: denwa_lp,
        }
    );

    let pairs = [
        ("勉強する", "べんきょうする", "勉強し", "べんきょうし", "勉強", "lp:lex.benkyou"),
        ("心配する", "しんぱいする", "心配し", "しんぱいし", "心配", "lp:lex.shinpai"),
        ("仕事する", "しごとする", "仕事し", "しごとし", "仕事", "lp:lex.shigoto"),
        ("約束する", "やくそくする", "約束し", "やくそくし", "約束", "lp:lex.yakusoku"),
        ("提出する", "ていしゅつする", "提出し", "ていしゅつし", "提出", "lp:lex.teishutsu"),
        ("外出する", "がいしゅつする", "外出し", "がいしゅつし", "外出", "lp:lex.gaishutsu"),
        ("解消する", "かいしょうする", "解消し", "かいしょうし", "解消", "lp:lex.kaishou"),
    ];
    for (lemma, r_lemma, stem, r_stem, noun, sib) in pairs {
        let sib_lp = kg_contracts::LpId::new(sib).unwrap();
        let verb_spec = VocabMatchSpec {
            quiz_kind: VocabQuizKind::MeaningToSurface,
            accepted_surfaces: vec![
                lemma.to_owned(),
                stem.to_owned(),
                r_lemma.to_owned(),
                r_stem.to_owned(),
            ],
            accepted_readings: vec![r_stem.to_owned(), r_lemma.to_owned()],
            confusables: vec![VocabConfusableRef {
                sibling_lp_id: sib_lp.clone(),
                accepted_surfaces: vec![noun.to_owned()],
            }],
        };
        assert_eq!(
            grade_vocab_input(&verb_spec, noun),
            VocabGradeOutcome::ConfusableNearMiss {
                sibling_lp_id: sib_lp,
            },
            "noun {noun:?} must classify as ConfusableNearMiss against {lemma:?}"
        );

        let noun_spec = VocabMatchSpec {
            quiz_kind: VocabQuizKind::MeaningToSurface,
            accepted_surfaces: vec![noun.to_owned()],
            accepted_readings: Vec::new(),
            confusables: Vec::new(),
        };
        for suffixed in [lemma, stem, &format!("{noun}な"), &format!("{noun}的"), &format!("{noun}だ"), &format!("{noun}です"), &format!("{noun}で")] {
            assert_eq!(
                grade_vocab_input(&noun_spec, suffixed),
                VocabGradeOutcome::Unmatched,
                "{suffixed:?} must NOT match noun {noun:?}"
            );
        }
    }

    // Sentence lattice: missing `し` in `病院に電話しました` or `レポートを提出しました` must NOT complete.
    for (verb_stem, verb_reading, noun_attempt) in [
        ("電話し", "でんわし", "電話ました"),
        ("提出し", "ていしゅつし", "提出ました"),
        ("外出し", "がいしゅつし", "外出ました"),
    ] {
        let lat = simple_lattice(
            "test:suru_stem_guard",
            vec![
                mk_slot(
                    "s0",
                    0,
                    vec![mk_real("r0", &[verb_reading, verb_stem], verb_reading, None, &["lp:lex.x"])],
                ),
                mk_slot(
                    "s1",
                    1,
                    vec![mk_real("r1", &["ました"], "ました", Some(Register::Polite), &["lp:morph.mashita"])],
                ),
            ],
        );
        let mut sess = GradeSession::new(lat).unwrap();
        let res = sess.submit(noun_attempt);
        assert_eq!(
            res.status,
            SessionStatus::InProgress,
            "incomplete {noun_attempt:?} must NOT complete {verb_stem}ました"
        );
    }

    // Non-okurigana nouns ending in kana matching kanji kun'yomi must NOT accept extra kana.
    let non_okuri_cases = [
        (&["しあい", "試合"][..], "しあい", "試合い"),
        (&["ぐあい", "具合"], "ぐあい", "具合い"),
        (&["ばあい", "場合"], "ばあい", "場合い"),
        (&["ばんぐみ", "番組"], "ばんぐみ", "番組み"),
        (&["かどで", "門出"], "かどで", "門出で"),
        (&["はなします", "話します"], "はなします", "話ます"),
    ];
    for (targets, display, bad) in non_okuri_cases {
        let lat = simple_lattice(
            "test:non_okuri_guard",
            vec![mk_slot(
                "s0",
                0,
                vec![mk_real("r0", targets, display, None, &["lp:lex.x"])],
            )],
        );
        let mut sess = GradeSession::new(lat).unwrap();
        assert_eq!(
            sess.submit(bad).status,
            SessionStatus::InProgress,
            "{bad:?} must NOT match {targets:?}"
        );
    }

    // 2-slot kun'yomi verb-stem + auxiliary lattices must reject okurigana-stripped stems.
    let two_slot_verb_stem_cases = [
        ("かたづけ", "片付け", "ます", "片付ます"),
        ("かたづけ", "片付け", "ません", "片付ません"),
        ("とりつけ", "取り付け", "ます", "取付ます"),
        ("みなおし", "見直し", "ます", "見直ます"),
        ("しめきり", "締め切り", "ます", "締切ます"),
        ("うりきれ", "売り切れ", "ました", "売切ました"),
        ("ひっこし", "引っ越し", "ます", "引越ます"),
        ("とりくみ", "取り組み", "ます", "取組ます"),
        ("もうしこみ", "申し込み", "ます", "申込ます"),
        ("うけいれ", "受け入れ", "がたい", "受入がたい"),
    ];
    for (stem_read, stem_kanji, aux, bad_attempt) in two_slot_verb_stem_cases {
        let lat = simple_lattice(
            "test:two_slot_verb_stem_guard",
            vec![
                mk_slot(
                    "s0",
                    0,
                    vec![mk_real(
                        "r0",
                        &[stem_read, stem_kanji],
                        stem_read,
                        None,
                        &["lp:lex.x"],
                    )],
                ),
                mk_slot(
                    "s1",
                    1,
                    vec![mk_real("r1", &[aux], aux, Some(Register::Polite), &["lp:morph.x"])],
                ),
            ],
        );
        let mut sess = GradeSession::new(lat).unwrap();
        let res = sess.submit(bad_attempt);
        assert_eq!(
            res.status,
            SessionStatus::InProgress,
            "2-slot {stem_kanji} + {aux} must NOT accept {bad_attempt:?}"
        );
    }

    // Nominal 2-slot `[compound] + [particle/suffix]` keeps working cleanly.
    let nominal_two_slot_cases = [
        ("ひっこし", "引っ越し", "は", "引越は"),
        ("しめきり", "締め切り", "に", "締切に"),
        ("もうしこみ", "申し込み", "を", "申込を"),
        ("こども", "子ども", "たち", "子供たち"),
    ];
    for (noun_read, noun_kanji, suf, ok_attempt) in nominal_two_slot_cases {
        let lat = simple_lattice(
            "test:two_slot_nominal_ok",
            vec![
                mk_slot(
                    "s0",
                    0,
                    vec![mk_real(
                        "r0",
                        &[noun_read, noun_kanji],
                        noun_read,
                        None,
                        &["lp:lex.x"],
                    )],
                ),
                mk_slot(
                    "s1",
                    1,
                    vec![mk_real("r1", &[suf], suf, None, &["lp:gram.x"])],
                ),
            ],
        );
        let mut sess = GradeSession::new(lat).unwrap();
        assert_eq!(
            sess.submit(ok_attempt).status,
            SessionStatus::Completed,
            "2-slot nominal {noun_kanji} + {suf} should accept {ok_attempt:?}"
        );
    }
}
