#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

use kg_contracts::{sha256_hex, FixtureKind, LpKind};
use kg_corpus::freq::{
    DispersionAxis, FreqEngineConfig, LpFrequencyInput, LpUtilityArtifact, SenseModel,
    SourceDispersion, SourceObservation, LP_UTILITY_SCHEMA,
};
use kg_corpus::obligations::{
    BandStatus, BlendWeights, CanonicalUnit, EditionStatus, ExpansionRegister, ExternalLexiconRefs,
    FrequencyPipelineMode, FrequencyProvenance, LpDomain, ObligationBand, ObligationLineage,
    TierPartitionRule, VocabObligationEntry, VocabObligationsManifest, VocabTier, VocabTierCounts,
    VOCAB_OBLIGATIONS_SCHEMA,
};
use serde_json::{json, Value};
use tempfile::TempDir;

fn kg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kg")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn run_kg(args: &[&str], env_vars: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(kg_bin());
    cmd.args(args)
        .env_remove("NO_COLOR")
        .env_remove("CLICOLOR")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("FORCE_COLOR")
        .env_remove("RUST_BACKTRACE")
        .env_remove("RUST_LIB_BACKTRACE");
    for (k, v) in env_vars {
        cmd.env(k, v);
    }
    cmd.output().expect("execute kg binary")
}

fn assert_escape_and_spinner_free(bytes: &[u8], label: &str) {
    assert!(
        !bytes.contains(&0x1b),
        "{label}: found raw ESC (0x1b) byte in output"
    );
    let text = std::str::from_utf8(bytes)
        .unwrap_or_else(|e| panic!("{label}: output must be valid UTF-8: {e}"));
    for ch in text.chars() {
        let code = ch as u32;
        assert!(ch != '\r', "{label}: found carriage return '\\r'");
        if ch.is_control() {
            assert!(
                ch == '\n' || ch == '\t',
                "{label}: found disallowed control character U+{code:04X}"
            );
        }
        assert!(
            !(0x2800..=0x28FF).contains(&code),
            "{label}: found Braille spinner character U+{code:04X}"
        );
    }
}

fn assert_fail_closed_single_line(out: &Output, label: &str) -> String {
    assert_eq!(
        out.status.code(),
        Some(1),
        "{label}: expected exit code 1, got {:?}; stdout={:?}; stderr={:?}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stdout.is_empty(),
        "{label}: failing CLI command must not write stdout, got: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert_escape_and_spinner_free(&out.stderr, label);
    let stderr = String::from_utf8(out.stderr.clone()).expect("stderr UTF-8");
    assert_eq!(
        stderr.lines().count(),
        1,
        "{label}: expected single-line stderr, got: {stderr:?}"
    );
    assert!(
        stderr.starts_with("Error: "),
        "{label}: expected `Error: ` prefix, got: {stderr:?}"
    );
    for forbidden in [
        "Stack backtrace:",
        "stack backtrace",
        "Caused by:",
        "thread '",
        "panicked at",
        "crates/kg-",
    ] {
        assert!(
            !stderr.contains(forbidden),
            "{label}: leaked '{forbidden}' in stderr: {stderr:?}"
        );
    }
    stderr
}

fn fixed_obs(count: f64, exposure_m: f64, evenness: f64) -> SourceObservation {
    SourceObservation {
        lemma_count: count,
        exposure_millions: exposure_m,
        dispersion: SourceDispersion::FixedEvenness { evenness },
        digest: None,
    }
}

fn axes_obs(
    count: f64,
    exposure_m: f64,
    part_counts: Vec<f64>,
    part_totals: Vec<f64>,
) -> SourceObservation {
    SourceObservation {
        lemma_count: count,
        exposure_millions: exposure_m,
        dispersion: SourceDispersion::Axes {
            axes: vec![DispersionAxis {
                part_counts,
                part_totals,
            }],
        },
        digest: None,
    }
}

fn build_multi_tier_inputs() -> Vec<LpFrequencyInput> {
    let mut inputs = Vec::new();
    for i in 0..19usize {
        let count_s = if i < 3 { 0.0 } else { (i as f64).powi(2) * 3.0 };
        let count_w = if i < 3 {
            0.0
        } else {
            (i as f64).powi(2) * 120.0
        };
        let exp_s = if i < 3 { 100.0 } else { 2.4 };
        let exp_w = if i < 3 { 100.0 } else { 104.3 };
        inputs.push(LpFrequencyInput {
            lp_id: format!("lp:lex.synth-{i:02}.main"),
            kind: LpKind::LexemeSense,
            alignment_unit: "suw".to_string(),
            spoken: Some(axes_obs(
                count_s,
                exp_s,
                vec![count_s * 0.4, count_s * 0.3, count_s * 0.2, count_s * 0.1],
                vec![0.40, 0.30, 0.20, 0.10],
            )),
            written: Some(axes_obs(
                count_w,
                exp_w,
                vec![count_w * 0.5, count_w * 0.3, count_w * 0.2],
                vec![0.50, 0.30, 0.20],
            )),
            sense_model: if i >= 10 && i % 4 == 0 {
                SenseModel::UntaggedPolysemous {
                    sense_k: 4,
                    alpha_s: 0.5,
                }
            } else {
                SenseModel::Monosemous
            },
            register_profile: BTreeSet::from(["unmarked".to_string()]),
            symbolic_fixture: true,
        });
    }

    for (idx, (cs, cw, es, ew)) in [
        (0.0, 0.0, 100.0, 100.0),
        (500.0, 10_000.0, 2.4, 104.3),
        (800.0, 20_000.0, 2.4, 104.3),
        (1_200.0, 30_000.0, 2.4, 104.3),
    ]
    .into_iter()
    .enumerate()
    {
        inputs.push(LpFrequencyInput {
            lp_id: format!("lp:colloc.synth-{idx:02}.phrase"),
            kind: LpKind::Collocation,
            alignment_unit: "luw".to_string(),
            spoken: Some(fixed_obs(cs, es, 0.75)),
            written: Some(fixed_obs(cw, ew, 0.80)),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::from(["unmarked".to_string()]),
            symbolic_fixture: true,
        });
    }

    for (idx, (cs, cw)) in [(250.0, 4_000.0), (1_500.0, 50_000.0)]
        .into_iter()
        .enumerate()
    {
        inputs.push(LpFrequencyInput {
            lp_id: format!("lp:orth.synth-{idx:02}.form"),
            kind: LpKind::Orthography,
            alignment_unit: "suw".to_string(),
            spoken: Some(fixed_obs(cs, 2.4, 0.85)),
            written: Some(fixed_obs(cw, 104.3, 0.85)),
            sense_model: SenseModel::Monosemous,
            register_profile: BTreeSet::from(["unmarked".to_string()]),
            symbolic_fixture: true,
        });
    }

    inputs
}

fn build_rank_input_json(inputs: &[LpFrequencyInput]) -> Value {
    let cfg = FreqEngineConfig {
        mc_draws: 300,
        top_k_cutoffs: vec![5, 10, 20],
        ..FreqEngineConfig::default()
    };
    json!({
        "edition": "unratified",
        "config": cfg,
        "inputs": inputs,
    })
}

fn build_manifest_from_artifacts(
    artifacts: &[LpUtilityArtifact],
    tier_counts: VocabTierCounts,
    utility_sha256: Option<String>,
) -> VocabObligationsManifest {
    let obligations: Vec<VocabObligationEntry> = artifacts
        .iter()
        .enumerate()
        .map(|(idx, art)| VocabObligationEntry {
            lp_id: art.lp_id.clone(),
            slug: format!("synth-vocab-{idx:02}"),
            domain: LpDomain::Vocab,
            kind: art.lp_kind,
            fixture_kind: FixtureKind::Production,
            pos: if art.lp_kind == LpKind::Collocation {
                "collocation_mwe".to_string()
            } else {
                "noun".to_string()
            },
            estimated_jlpt_band: ObligationBand::Unestimated,
            band_status: BandStatus::Unestimated,
            tier: art.tier,
            is_tail: art.is_tail,
            u_freq: Some(art.u_freq),
            u_freq_ci: Some([art.u_freq_ci_lo, art.u_freq_ci_hi]),
            sense_ambiguity_k: art.sense_k,
            external_refs: ExternalLexiconRefs::default(),
            register_tags: BTreeSet::from(["unmarked".to_string()]),
            lineage: ObligationLineage::default(),
        })
        .collect();

    VocabObligationsManifest {
        schema: VOCAB_OBLIGATIONS_SCHEMA.to_string(),
        edition_status: EditionStatus::Unratified,
        edition_id: "unratified".to_string(),
        edition_digest: None,
        rubric_eligible: false,
        canonical_unit: CanonicalUnit::LexemeSenseReadingUse,
        tier_partition_rule: TierPartitionRule::canonical(),
        frequency_provenance: FrequencyProvenance {
            pipeline_mode: FrequencyPipelineMode::Ninjal7030,
            blend_weights: Some(BlendWeights {
                spoken: 0.70,
                written: 0.30,
            }),
            sensitivity_grid_complete: true,
            utility_artifact_sha256: utility_sha256,
            source_data_cards: Vec::new(),
        },
        tier_counts,
        staging_inventory_snapshot: None,
        obligations,
        expansion_register: ExpansionRegister::default(),
    }
}

#[test]
fn corpus_help_lists_rank_vocab_and_audit_vocab_deterministically() {
    let cases: &[(&[&str], &[&str])] = &[
        (&["corpus", "--help"], &["rank-vocab", "audit-vocab"]),
        (
            &["corpus", "rank-vocab", "--help"],
            &["--input", "--out", "--seed", "--provenance", "--repo-root"],
        ),
        (
            &["corpus", "audit-vocab", "--help"],
            &["--manifest", "--utility", "--repo-root"],
        ),
    ];

    for (args, expected_needles) in cases {
        let out_a = run_kg(args, &[("NO_COLOR", "1"), ("TERM", "dumb")]);
        let out_b = run_kg(args, &[("CLICOLOR_FORCE", "1"), ("FORCE_COLOR", "1")]);
        assert!(out_a.status.success(), "{args:?} failed");
        assert!(out_b.status.success(), "{args:?} (color env) failed");
        assert!(out_a.stderr.is_empty());
        assert!(out_b.stderr.is_empty());
        assert_eq!(out_a.stdout, out_b.stdout);
        assert_escape_and_spinner_free(&out_a.stdout, &format!("kg {}", args.join(" ")));
        let text = String::from_utf8(out_a.stdout).unwrap();
        for needle in *expected_needles {
            assert!(
                text.contains(needle),
                "expected '{needle}' in help for {args:?}, got:\n{text}"
            );
        }
    }
}

#[test]
fn rank_vocab_deterministic_2x_byte_identical_multi_tier_fixture() {
    let tmp = TempDir::new().unwrap();
    let inputs = build_multi_tier_inputs();
    let mut reversed_inputs = inputs.clone();
    reversed_inputs.reverse();

    let in_path = tmp.path().join("freq-input.json");
    let in_rev_path = tmp.path().join("freq-input-rev.json");
    fs::write(
        &in_path,
        serde_json::to_vec_pretty(&build_rank_input_json(&inputs)).unwrap(),
    )
    .unwrap();
    fs::write(
        &in_rev_path,
        serde_json::to_vec_pretty(&build_rank_input_json(&reversed_inputs)).unwrap(),
    )
    .unwrap();

    let out_a = tmp.path().join("run_a/utility.json");
    let out_b = tmp.path().join("run_b/utility.json");
    let out_rev = tmp.path().join("run_rev/utility.json");
    let out_seed2 = tmp.path().join("run_seed2/utility.json");

    let res_a = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            in_path.to_str().unwrap(),
            "--out",
            out_a.to_str().unwrap(),
            "--seed",
            "424242",
        ],
        &[("NO_COLOR", "1"), ("TERM", "dumb")],
    );
    let res_b = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            in_path.to_str().unwrap(),
            "--out",
            out_b.to_str().unwrap(),
            "--seed",
            "424242",
        ],
        &[("CLICOLOR_FORCE", "1"), ("FORCE_COLOR", "1")],
    );
    let res_rev = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            in_rev_path.to_str().unwrap(),
            "--out",
            out_rev.to_str().unwrap(),
            "--seed",
            "424242",
        ],
        &[("NO_COLOR", "1")],
    );

    for (label, res) in [("run_a", &res_a), ("run_b", &res_b), ("run_rev", &res_rev)] {
        assert!(
            res.status.success(),
            "{label} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        assert!(res.stderr.is_empty(), "{label} wrote stderr");
        assert_escape_and_spinner_free(&res.stdout, label);
    }

    assert_eq!(
        res_a.stdout, res_b.stdout,
        "stdout summary must be 2x byte-identical"
    );
    assert_eq!(
        res_a.stdout, res_rev.stdout,
        "stdout summary must be order-invariant"
    );

    let bytes_a = fs::read(&out_a).unwrap();
    let bytes_b = fs::read(&out_b).unwrap();
    let bytes_rev = fs::read(&out_rev).unwrap();
    assert_eq!(
        bytes_a, bytes_b,
        "utility artifact JSON must be 2x byte-identical"
    );
    assert_eq!(
        bytes_a, bytes_rev,
        "utility artifact JSON must be order-invariant"
    );
    assert!(
        bytes_a.ends_with(b"\n"),
        "canonical JSON artifact should end with trailing newline"
    );
    let artifact_text = std::str::from_utf8(&bytes_a).unwrap();
    assert!(
        !artifact_text.contains(tmp.path().to_str().unwrap()),
        "utility artifact must not leak local filesystem paths"
    );

    let summary: Value = serde_json::from_slice(&res_a.stdout).unwrap();
    let expected_sha = sha256_hex(&bytes_a);
    assert_eq!(summary["schema"], LP_UTILITY_SCHEMA);
    assert_eq!(summary["utility_artifact_sha256"], expected_sha);
    assert_eq!(summary["lp_count"], 25);
    assert_eq!(summary["rubric_eligible"], false);

    let tier_counts: VocabTierCounts =
        serde_json::from_value(summary["tier_counts"].clone()).unwrap();
    assert_eq!(tier_counts.total_v, 25);
    assert_eq!(tier_counts.tier_sum(), Some(25));
    for tier in VocabTier::ALL {
        assert!(
            tier_counts.get(tier) > 0,
            "multi-tier fixture must populate tier {tier:?}"
        );
    }
    assert_eq!(summary["tail_count"], tier_counts.unweighted_tail);
    assert!(
        summary["needs_sense_audit_count"].as_u64().unwrap() > 0,
        "high-Zipf untagged polysemous LPs must trigger needs_sense_audit_count > 0"
    );
    let min_tau = summary["min_kendall_tau_b"]
        .as_f64()
        .expect("min_kendall_tau_b must be present and finite");
    assert!(min_tau.is_finite() && (-1.0..=1.0).contains(&min_tau));

    let artifact_doc: Value = serde_json::from_slice(&bytes_a).unwrap();
    assert_eq!(artifact_doc["schema"], LP_UTILITY_SCHEMA);
    assert_eq!(artifact_doc["rubric_eligible"], false);
    assert_eq!(artifact_doc["seed"], 424242);
    assert_eq!(
        artifact_doc["sensitivity"]["grid_points"]
            .as_array()
            .unwrap()
            .len(),
        7
    );
    assert_eq!(
        artifact_doc["sensitivity"]["pairwise_correlations"]
            .as_array()
            .unwrap()
            .len(),
        21
    );
    let artifacts: Vec<LpUtilityArtifact> =
        serde_json::from_value(artifact_doc["artifacts"].clone()).unwrap();
    assert_eq!(artifacts.len(), 25);
    let rare_colloc = artifacts
        .iter()
        .find(|a| a.lp_id == "lp:colloc.synth-00.phrase")
        .unwrap();
    assert_eq!(rare_colloc.tier, VocabTier::UnweightedTail);
    assert!(rare_colloc.is_tail);
    let freq_colloc = artifacts
        .iter()
        .find(|a| a.lp_id == "lp:colloc.synth-01.phrase")
        .unwrap();
    assert_eq!(freq_colloc.tier, VocabTier::Idiom);
    assert!(!freq_colloc.is_tail);

    let res_seed2 = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            in_path.to_str().unwrap(),
            "--out",
            out_seed2.to_str().unwrap(),
            "--seed",
            "999999",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(res_seed2.status.success());
    let bytes_seed2 = fs::read(&out_seed2).unwrap();
    assert_ne!(
        bytes_a, bytes_seed2,
        "distinct --seed must propagate into artifact output"
    );
}

#[test]
fn rank_vocab_rejects_malformed_nan_row2_raw_payload_and_redb_fail_closed() {
    let tmp = TempDir::new().unwrap();
    let bt_env = [
        ("RUST_BACKTRACE", "full"),
        ("RUST_LIB_BACKTRACE", "1"),
        ("NO_COLOR", "1"),
    ];

    let valid_lp = LpFrequencyInput {
        lp_id: "lp:lex.synth-ok.main".to_string(),
        kind: LpKind::LexemeSense,
        alignment_unit: "suw".to_string(),
        spoken: Some(fixed_obs(20.0, 2.4, 0.8)),
        written: Some(fixed_obs(200.0, 104.3, 0.8)),
        sense_model: SenseModel::Monosemous,
        register_profile: BTreeSet::new(),
        symbolic_fixture: true,
    };

    let bad_inputs: Vec<(&str, String, Option<&str>)> = vec![
        ("malformed_json", "{not valid json".to_string(), None),
        (
            "literal_nan",
            r#"{"edition":"unratified","inputs":[{"lp_id":"lp:lex.nan.a","kind":"lexeme_sense","alignment_unit":"suw","spoken":{"lemma_count":NaN,"exposure_millions":2.4,"dispersion":{"mode":"prior_only"}},"sense_model":{"mode":"monosemous"}}]}"#.to_string(),
            None,
        ),
        (
            "string_nan",
            r#"{"edition":"unratified","inputs":[{"lp_id":"lp:lex.nan.b","kind":"lexeme_sense","alignment_unit":"suw","spoken":{"lemma_count":"NaN","exposure_millions":2.4,"dispersion":{"mode":"prior_only"}},"sense_model":{"mode":"monosemous"}}]}"#.to_string(),
            None,
        ),
        (
            "negative_count",
            serde_json::to_string(&json!({
                "edition": "unratified",
                "inputs": [{
                    "lp_id": "lp:lex.neg.a",
                    "kind": "lexeme_sense",
                    "alignment_unit": "suw",
                    "spoken": { "lemma_count": -1.0, "exposure_millions": 2.4, "dispersion": { "mode": "prior_only" } },
                    "sense_model": { "mode": "monosemous" }
                }]
            }))
            .unwrap(),
            None,
        ),
        (
            "zero_exposure",
            serde_json::to_string(&json!({
                "edition": "unratified",
                "inputs": [{
                    "lp_id": "lp:lex.zeroexp.a",
                    "kind": "lexeme_sense",
                    "alignment_unit": "suw",
                    "spoken": { "lemma_count": 5.0, "exposure_millions": 0.0, "dispersion": { "mode": "prior_only" } },
                    "sense_model": { "mode": "monosemous" }
                }]
            }))
            .unwrap(),
            None,
        ),
        (
            "unknown_top_field",
            serde_json::to_string(&json!({
                "edition": "unratified",
                "unexpected_knob": true,
                "inputs": [valid_lp]
            }))
            .unwrap(),
            None,
        ),
        (
            "duplicate_key",
            format!(
                r#"{{"edition":"unratified","edition":"unratified","inputs":[{}]}}"#,
                serde_json::to_string(&valid_lp).unwrap()
            ),
            Some("duplicate JSON key"),
        ),
        (
            "empty_inputs",
            r#"{"edition":"unratified","inputs":[]}"#.to_string(),
            Some("at least one LP"),
        ),
        (
            "row2_gram_prefix",
            serde_json::to_string(&json!({
                "edition": "unratified",
                "inputs": [{
                    "lp_id": "lp:gram.synth-passive.agent",
                    "kind": "lexeme_sense",
                    "alignment_unit": "suw",
                    "spoken": { "lemma_count": 10.0, "exposure_millions": 2.4, "dispersion": { "mode": "prior_only" } },
                    "sense_model": { "mode": "monosemous" }
                }]
            }))
            .unwrap(),
            Some("Row 2"),
        ),
        (
            "row2_disc_prefix",
            serde_json::to_string(&json!({
                "edition": "unratified",
                "inputs": [{
                    "lp_id": "lp:disc.synth-topic.shift",
                    "kind": "lexeme_sense",
                    "alignment_unit": "suw",
                    "spoken": { "lemma_count": 10.0, "exposure_millions": 2.4, "dispersion": { "mode": "prior_only" } },
                    "sense_model": { "mode": "monosemous" }
                }]
            }))
            .unwrap(),
            Some("Row 2"),
        ),
        (
            "row2_grammar_kind",
            serde_json::to_string(&json!({
                "edition": "unratified",
                "inputs": [{
                    "lp_id": "lp:sym:gram_kind",
                    "kind": "grammar",
                    "alignment_unit": "pattern",
                    "spoken": { "lemma_count": 10.0, "exposure_millions": 2.4, "dispersion": { "mode": "prior_only" } },
                    "sense_model": { "mode": "monosemous" }
                }]
            }))
            .unwrap(),
            Some("Row 2"),
        ),
        (
            "raw_payload_forbidden_key",
            serde_json::to_string(&json!({
                "edition": "unratified",
                "jmdict_xml": "forbidden",
                "inputs": [valid_lp]
            }))
            .unwrap(),
            Some("cap 59"),
        ),
        (
            "raw_payload_jmdict_marker_in_alignment",
            serde_json::to_string(&json!({
                "edition": "unratified",
                "inputs": [{
                    "lp_id": "lp:lex.poison.a",
                    "kind": "lexeme_sense",
                    "alignment_unit": "<entry><gloss>leaked</gloss></entry>",
                    "spoken": { "lemma_count": 10.0, "exposure_millions": 2.4, "dispersion": { "mode": "prior_only" } },
                    "sense_model": { "mode": "monosemous" }
                }]
            }))
            .unwrap(),
            Some("cap 59"),
        ),
        (
            "raw_payload_marker_in_register_profile",
            serde_json::to_string(&json!({
                "edition": "unratified",
                "inputs": [{
                    "lp_id": "lp:lex.poison.b",
                    "kind": "lexeme_sense",
                    "alignment_unit": "suw",
                    "spoken": { "lemma_count": 10.0, "exposure_millions": 2.4, "dispersion": { "mode": "prior_only" } },
                    "sense_model": { "mode": "monosemous" },
                    "register_profile": ["<!DOCTYPE JMdict>"]
                }]
            }))
            .unwrap(),
            Some("cap 59"),
        ),
    ];

    for (name, payload, expected_needle) in bad_inputs {
        let in_file = tmp.path().join(format!("{name}.json"));
        let out_file = tmp.path().join(format!("{name}-out.json"));
        fs::write(&in_file, payload).unwrap();

        let res = run_kg(
            &[
                "corpus",
                "rank-vocab",
                "--input",
                in_file.to_str().unwrap(),
                "--out",
                out_file.to_str().unwrap(),
            ],
            &bt_env,
        );
        let stderr = assert_fail_closed_single_line(&res, name);
        if let Some(needle) = expected_needle {
            assert!(
                stderr.contains(needle),
                "{name}: expected stderr to contain '{needle}', got: {stderr:?}"
            );
        }
        assert!(
            !out_file.exists(),
            "{name}: failing rank-vocab must not create --out file"
        );
    }

    let valid_input_file = tmp.path().join("valid-for-redb.json");
    fs::write(
        &valid_input_file,
        serde_json::to_vec_pretty(&json!({
            "edition": "unratified",
            "inputs": [valid_lp]
        }))
        .unwrap(),
    )
    .unwrap();

    for redb_name in ["new-learner.redb", "UPPER.REDB", ".redb"] {
        let target = tmp.path().join("nested_redb").join(redb_name);
        let res = run_kg(
            &[
                "corpus",
                "rank-vocab",
                "--input",
                valid_input_file.to_str().unwrap(),
                "--out",
                target.to_str().unwrap(),
            ],
            &bt_env,
        );
        let stderr = assert_fail_closed_single_line(&res, redb_name);
        assert!(
            stderr.contains(".redb"),
            "{redb_name}: expected .redb refusal message, got: {stderr:?}"
        );
        assert!(
            !target.exists(),
            "{redb_name}: rank-vocab must never create .redb file"
        );
    }

    let existing_redb = tmp.path().join("existing-learner.redb");
    let sentinel = b"DO_NOT_OVERWRITE_REDB_SENTINEL";
    fs::write(&existing_redb, sentinel).unwrap();
    let res_overwrite = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            valid_input_file.to_str().unwrap(),
            "--out",
            existing_redb.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res_overwrite, "existing_redb");
    assert!(stderr.contains(".redb"));
    assert_eq!(
        fs::read(&existing_redb).unwrap(),
        sentinel,
        "rank-vocab must never overwrite an existing .redb file"
    );
}

#[test]
fn audit_vocab_passes_on_committed_data_obligations_vocab_v1() {
    let manifest_path = repo_root().join("data/obligations/vocab-v1.json");
    let expected_sha = sha256_hex(&fs::read(&manifest_path).expect("read vocab-v1.json"));

    let out_a = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_path.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1"), ("TERM", "dumb")],
    );
    let out_b = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_path.to_str().unwrap(),
        ],
        &[("CLICOLOR_FORCE", "1"), ("FORCE_COLOR", "1")],
    );

    assert!(
        out_a.status.success(),
        "audit-vocab on vocab-v1.json failed: {}",
        String::from_utf8_lossy(&out_a.stderr)
    );
    assert!(out_b.status.success());
    assert!(out_a.stderr.is_empty());
    assert!(out_b.stderr.is_empty());
    assert_eq!(out_a.stdout, out_b.stdout);
    assert_escape_and_spinner_free(&out_a.stdout, "audit-vocab vocab-v1.json");

    let summary: Value = serde_json::from_slice(&out_a.stdout).unwrap();
    assert_eq!(summary["passed"], true);
    assert_eq!(summary["edition_status"], "ratified");
    assert_eq!(summary["rubric_eligible"], true);
    assert_eq!(summary["manifest_sha256"], expected_sha);
    assert_eq!(summary["obligation_count"], 3482);
    assert_eq!(
        summary["tier_counts"],
        json!({
            "core": 522,
            "mid": 1392,
            "low": 870,
            "idiom": 1,
            "unweighted_tail": 697,
            "total_v": 3482
        })
    );
    assert_eq!(summary["utility_sha256_verified"], false);
}

#[test]
fn audit_vocab_verifies_rank_vocab_utility_artifact_and_sha256_pin() {
    let tmp = TempDir::new().unwrap();
    let inputs = build_multi_tier_inputs();
    let rank_in = tmp.path().join("rank-in.json");
    let utility_out = tmp.path().join("utility-out.json");
    fs::write(
        &rank_in,
        serde_json::to_vec_pretty(&build_rank_input_json(&inputs)).unwrap(),
    )
    .unwrap();

    let rank_res = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            rank_in.to_str().unwrap(),
            "--out",
            utility_out.to_str().unwrap(),
            "--seed",
            "77",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        rank_res.status.success(),
        "rank-vocab failed: {}",
        String::from_utf8_lossy(&rank_res.stderr)
    );
    let rank_summary: Value = serde_json::from_slice(&rank_res.stdout).unwrap();
    let utility_sha = rank_summary["utility_artifact_sha256"]
        .as_str()
        .unwrap()
        .to_string();

    let utility_doc: Value = serde_json::from_slice(&fs::read(&utility_out).unwrap()).unwrap();
    let artifacts: Vec<LpUtilityArtifact> =
        serde_json::from_value(utility_doc["artifacts"].clone()).unwrap();
    let tier_counts: VocabTierCounts =
        serde_json::from_value(utility_doc["tier_counts"].clone()).unwrap();

    // Pinned bare hex SHA-256 passes with utility_sha256_verified = true.
    let manifest_pinned =
        build_manifest_from_artifacts(&artifacts, tier_counts, Some(utility_sha.clone()));
    let manifest_pinned_path = tmp.path().join("manifest-pinned.json");
    let manifest_pinned_json = manifest_pinned.to_canonical_json_pretty().unwrap();
    fs::write(&manifest_pinned_path, &manifest_pinned_json).unwrap();

    let audit_pinned = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_pinned_path.to_str().unwrap(),
            "--utility",
            utility_out.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        audit_pinned.status.success(),
        "audit-vocab pinned failed: {}",
        String::from_utf8_lossy(&audit_pinned.stderr)
    );
    assert!(audit_pinned.stderr.is_empty());
    let summary_pinned: Value = serde_json::from_slice(&audit_pinned.stdout).unwrap();
    assert_eq!(summary_pinned["passed"], true);
    assert_eq!(summary_pinned["edition_status"], "unratified");
    assert_eq!(summary_pinned["rubric_eligible"], false);
    assert_eq!(
        summary_pinned["manifest_sha256"],
        sha256_hex(manifest_pinned_json.as_bytes())
    );
    assert_eq!(summary_pinned["obligation_count"], 25);
    assert_eq!(summary_pinned["tier_counts"], rank_summary["tier_counts"]);
    assert_eq!(summary_pinned["utility_sha256_verified"], true);

    // Pinned `sha256:<hex>` form also verifies cleanly.
    let manifest_prefixed = build_manifest_from_artifacts(
        &artifacts,
        tier_counts,
        Some(format!("sha256:{utility_sha}")),
    );
    let manifest_prefixed_path = tmp.path().join("manifest-prefixed.json");
    fs::write(
        &manifest_prefixed_path,
        manifest_prefixed.to_canonical_json_pretty().unwrap(),
    )
    .unwrap();
    let audit_prefixed = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_prefixed_path.to_str().unwrap(),
            "--utility",
            utility_out.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(audit_prefixed.status.success());
    let summary_prefixed: Value = serde_json::from_slice(&audit_prefixed.stdout).unwrap();
    assert_eq!(summary_prefixed["utility_sha256_verified"], true);

    // Unpinned manifest with valid `--utility` passes with utility_sha256_verified = false.
    let manifest_unpinned = build_manifest_from_artifacts(&artifacts, tier_counts, None);
    let manifest_unpinned_path = tmp.path().join("manifest-unpinned.json");
    fs::write(
        &manifest_unpinned_path,
        manifest_unpinned.to_canonical_json_pretty().unwrap(),
    )
    .unwrap();
    let audit_unpinned = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_unpinned_path.to_str().unwrap(),
            "--utility",
            utility_out.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(audit_unpinned.status.success());
    let summary_unpinned: Value = serde_json::from_slice(&audit_unpinned.stdout).unwrap();
    assert_eq!(summary_unpinned["passed"], true);
    assert_eq!(summary_unpinned["utility_sha256_verified"], false);

    // Bare `Vec<LpUtilityArtifact>` array also validates and verifies SHA-256.
    let array_bytes = serde_json::to_vec_pretty(&artifacts).unwrap();
    let array_sha = sha256_hex(&array_bytes);
    let array_path = tmp.path().join("utility-array.json");
    fs::write(&array_path, &array_bytes).unwrap();
    let manifest_array = build_manifest_from_artifacts(&artifacts, tier_counts, Some(array_sha));
    let manifest_array_path = tmp.path().join("manifest-array.json");
    fs::write(
        &manifest_array_path,
        manifest_array.to_canonical_json_pretty().unwrap(),
    )
    .unwrap();
    let audit_array = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_array_path.to_str().unwrap(),
            "--utility",
            array_path.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(audit_array.status.success());
    let summary_array: Value = serde_json::from_slice(&audit_array.stdout).unwrap();
    assert_eq!(summary_array["utility_sha256_verified"], true);
}

#[test]
fn audit_vocab_fails_closed_on_cap59_raw_payloads_sha_mismatch_and_boundary_violations() {
    let tmp = TempDir::new().unwrap();
    let bt_env = [
        ("RUST_BACKTRACE", "full"),
        ("RUST_LIB_BACKTRACE", "1"),
        ("NO_COLOR", "1"),
    ];

    let committed_path = repo_root().join("data/obligations/vocab-v1.json");
    let committed_raw = fs::read_to_string(&committed_path).unwrap();
    let committed_val: Value = serde_json::from_str(&committed_raw).unwrap();

    // Embedded JMdict XML dump marker in manifest triggers cap 59 firewall.
    let mut jmdict_marker = committed_val.clone();
    jmdict_marker["staging_inventory_snapshot"]["note"] =
        json!("<entry><gloss>raw jmdict payload</gloss></entry>");
    let jmdict_marker_path = tmp.path().join("jmdict-marker.json");
    fs::write(
        &jmdict_marker_path,
        serde_json::to_vec_pretty(&jmdict_marker).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            jmdict_marker_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "jmdict_marker");
    assert!(stderr.contains("cap 59"), "expected cap 59 in {stderr:?}");

    // Embedded BCCWJ raw-text payload key triggers cap 59 firewall.
    let mut bccwj_key = committed_val.clone();
    bccwj_key["bccwj_text"] = json!("forbidden raw corpus line");
    let bccwj_key_path = tmp.path().join("bccwj-key.json");
    fs::write(
        &bccwj_key_path,
        serde_json::to_vec_pretty(&bccwj_key).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            bccwj_key_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "bccwj_key");
    assert!(stderr.contains("cap 59"), "expected cap 59 in {stderr:?}");

    // Restricted NINJAL BCCWJ source falsely marked MIT-distributable triggers cap 59.
    let mut restricted_mit = committed_val.clone();
    restricted_mit["frequency_provenance"]["source_data_cards"][1]["distribution_mode"] =
        json!("mit_distributable");
    restricted_mit["frequency_provenance"]["source_data_cards"][1]["mit_repo_redistributable"] =
        json!(true);
    let restricted_mit_path = tmp.path().join("restricted-mit.json");
    fs::write(
        &restricted_mit_path,
        serde_json::to_vec_pretty(&restricted_mit).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            restricted_mit_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "restricted_mit");
    assert!(stderr.contains("cap 59"), "expected cap 59 in {stderr:?}");

    // Duplicate JSON key in manifest fails closed.
    let dup_raw = committed_raw.replacen(
        "\"edition_status\": \"ratified\",",
        "\"edition_status\": \"ratified\", \"edition_status\": \"ratified\",",
        1,
    );
    let dup_path = tmp.path().join("dup-key-manifest.json");
    fs::write(&dup_path, dup_raw).unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            dup_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "dup_key_manifest");
    assert!(stderr.contains("duplicate JSON key"));

    // Unratified manifest claiming rubric_eligible=true fails closed.
    let mut false_rubric = committed_val.clone();
    false_rubric["edition_status"] = json!("unratified");
    false_rubric["edition_id"] = json!("unratified");
    false_rubric["edition_digest"] = json!(null);
    false_rubric["rubric_eligible"] = json!(true);
    let false_rubric_path = tmp.path().join("false-rubric.json");
    fs::write(
        &false_rubric_path,
        serde_json::to_vec_pretty(&false_rubric).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            false_rubric_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res, "false_rubric");

    // Row 2 discourse LP inside Row 3 vocab manifest fails closed.
    let mut row2_manifest = committed_val.clone();
    row2_manifest["tier_counts"] = json!({
        "core": 0,
        "mid": 0,
        "low": 0,
        "idiom": 0,
        "unweighted_tail": 1,
        "total_v": 1
    });
    row2_manifest["obligations"] = json!([{
        "lp_id": "lp:disc.synth-01.topic",
        "slug": "synth-disc-01",
        "domain": "vocab",
        "kind": "discourse",
        "fixture_kind": "production",
        "pos": "discourse",
        "estimated_jlpt_band": "unestimated",
        "band_status": "unestimated",
        "tier": "unweighted_tail",
        "is_tail": true,
        "u_freq": 0.05,
        "sense_ambiguity_k": 1
    }]);
    let row2_path = tmp.path().join("row2-manifest.json");
    fs::write(
        &row2_path,
        serde_json::to_vec_pretty(&row2_manifest).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            row2_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res, "row2_manifest");

    // Generate a valid utility file via rank-vocab, then test SHA mismatch and cap 59 utility payloads.
    let inputs = build_multi_tier_inputs();
    let rank_in = tmp.path().join("rank-in-fail.json");
    let utility_ok = tmp.path().join("utility-ok.json");
    fs::write(
        &rank_in,
        serde_json::to_vec_pretty(&build_rank_input_json(&inputs)).unwrap(),
    )
    .unwrap();
    let rank_res = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            rank_in.to_str().unwrap(),
            "--out",
            utility_ok.to_str().unwrap(),
            "--seed",
            "11",
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(rank_res.status.success());

    let utility_doc: Value = serde_json::from_slice(&fs::read(&utility_ok).unwrap()).unwrap();
    let artifacts: Vec<LpUtilityArtifact> =
        serde_json::from_value(utility_doc["artifacts"].clone()).unwrap();
    let tier_counts: VocabTierCounts =
        serde_json::from_value(utility_doc["tier_counts"].clone()).unwrap();

    // Manifest pinned to wrong utility SHA-256 fails closed.
    let wrong_sha = "0".repeat(64);
    let manifest_wrong_sha =
        build_manifest_from_artifacts(&artifacts, tier_counts, Some(wrong_sha));
    let manifest_wrong_sha_path = tmp.path().join("manifest-wrong-sha.json");
    fs::write(
        &manifest_wrong_sha_path,
        manifest_wrong_sha.to_canonical_json_pretty().unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_wrong_sha_path.to_str().unwrap(),
            "--utility",
            utility_ok.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "utility_sha_mismatch");
    assert!(
        stderr.contains("SHA-256 mismatch"),
        "expected SHA-256 mismatch in {stderr:?}"
    );

    // 1-byte tamper of utility file after pinning genuine SHA fails closed.
    let genuine_sha = sha256_hex(&fs::read(&utility_ok).unwrap());
    let manifest_genuine =
        build_manifest_from_artifacts(&artifacts, tier_counts, Some(genuine_sha));
    let manifest_genuine_path = tmp.path().join("manifest-genuine.json");
    fs::write(
        &manifest_genuine_path,
        manifest_genuine.to_canonical_json_pretty().unwrap(),
    )
    .unwrap();
    let tampered_utility = tmp.path().join("utility-tampered.json");
    let mut tampered_bytes = fs::read(&utility_ok).unwrap();
    tampered_bytes.push(b'\n');
    fs::write(&tampered_utility, &tampered_bytes).unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_genuine_path.to_str().unwrap(),
            "--utility",
            tampered_utility.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "utility_tampered_byte");
    assert!(stderr.contains("SHA-256 mismatch"));

    // Utility artifact containing embedded JMdict XML marker fails closed with cap 59.
    let mut poisoned_utility = utility_doc.clone();
    poisoned_utility["artifacts"][0]["alignment_unit"] = json!("<!DOCTYPE JMdict><entry>");
    let poisoned_utility_path = tmp.path().join("utility-poisoned.json");
    fs::write(
        &poisoned_utility_path,
        serde_json::to_vec_pretty(&poisoned_utility).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            committed_path.to_str().unwrap(),
            "--utility",
            poisoned_utility_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "utility_poisoned_jmdict");
    assert!(stderr.contains("cap 59"), "expected cap 59 in {stderr:?}");

    // Utility artifact containing forbidden BCCWJ key fails closed with cap 59.
    let mut bccwj_utility = utility_doc;
    bccwj_utility["bccwj_rows"] = json!(["forbidden"]);
    let bccwj_utility_path = tmp.path().join("utility-bccwj-key.json");
    fs::write(
        &bccwj_utility_path,
        serde_json::to_vec_pretty(&bccwj_utility).unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            committed_path.to_str().unwrap(),
            "--utility",
            bccwj_utility_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "utility_bccwj_key");
    assert!(stderr.contains("cap 59"), "expected cap 59 in {stderr:?}");

    // Duplicate key in utility artifact fails closed.
    let dup_utility_raw = fs::read_to_string(&utility_ok).unwrap().replacen(
        "\"rubric_eligible\": false,",
        "\"rubric_eligible\": false, \"rubric_eligible\": false,",
        1,
    );
    let dup_utility_path = tmp.path().join("utility-dup-key.json");
    fs::write(&dup_utility_path, dup_utility_raw).unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            committed_path.to_str().unwrap(),
            "--utility",
            dup_utility_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let stderr = assert_fail_closed_single_line(&res, "utility_dup_key");
    assert!(stderr.contains("duplicate JSON key"));

    // Tier partition mismatch in manifest fails closed.
    let mut bad_tier_manifest = build_manifest_from_artifacts(&artifacts, tier_counts, None);
    let first_non_tail = bad_tier_manifest
        .obligations
        .iter_mut()
        .find(|e| e.tier == VocabTier::Core)
        .expect("core entry");
    first_non_tail.tier = VocabTier::Low;
    let bad_tier_path = tmp.path().join("manifest-bad-tier.json");
    fs::write(
        &bad_tier_path,
        bad_tier_manifest.to_canonical_json_pretty().unwrap(),
    )
    .unwrap();
    let res = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            bad_tier_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res, "manifest_bad_tier");
}

#[test]
fn rank_and_audit_vocab_enforce_provenance_and_repo_root_disk_parity() {
    let tmp = TempDir::new().unwrap();
    let root = repo_root();
    let bt_env = [
        ("RUST_BACKTRACE", "full"),
        ("RUST_LIB_BACKTRACE", "1"),
        ("NO_COLOR", "1"),
    ];
    let hash_repo_file = |rel: &str| sha256_hex(&fs::read(root.join(rel)).unwrap());

    let cejc_sha = "1".repeat(64);
    let bccwj_suw_sha = "2".repeat(64);
    let bccwj_luw_sha = "3".repeat(64);
    let jmdict_sha = "4".repeat(64);

    let cejc_card = json!({
        "card_id": "ninjal-cejc",
        "data_card_ref": "docs/data-cards/cejc.md",
        "data_card_sha256": hash_repo_file("docs/data-cards/cejc.md"),
        "license": "CC-BY-NC-ND-3.0-NINJAL-Research-Education",
        "distribution_mode": "personal_use_cataloged",
        "mit_repo_redistributable": false,
        "clearance_status": "cleared",
        "snapshot_version": "cejc-wc-ver202209",
        "source_sha256": cejc_sha
    });
    let bccwj_card = json!({
        "card_id": "ninjal-bccwj",
        "data_card_ref": "docs/data-cards/bccwj.md",
        "data_card_sha256": hash_repo_file("docs/data-cards/bccwj.md"),
        "license": "CC-BY-NC-ND-3.0-NINJAL-Research-Education",
        "distribution_mode": "personal_use_cataloged",
        "mit_repo_redistributable": false,
        "clearance_status": "cleared",
        "snapshot_version": "bccwj-ver1_0",
        "source_sha256": bccwj_suw_sha
    });
    let jmdict_card = json!({
        "card_id": "edrdg-jmdict",
        "data_card_ref": "docs/data-cards/jmdict-edrdg.md",
        "data_card_sha256": hash_repo_file("docs/data-cards/jmdict-edrdg.md"),
        "license": "CC-BY-SA-4.0",
        "distribution_mode": "personal_use_cataloged",
        "mit_repo_redistributable": false,
        "clearance_status": "cleared",
        "snapshot_version": "JMdict_e-2026-12-27",
        "source_sha256": jmdict_sha
    });
    let provenance_val = json!({
        "spoken_source": cejc_card,
        "written_source": bccwj_card,
        "written_additional_sha256s": [bccwj_luw_sha],
        "auxiliary_sources": [jmdict_card]
    });

    let mut inputs = build_multi_tier_inputs();
    for item in &mut inputs {
        if let Some(sp) = item.spoken.as_mut() {
            sp.digest = Some(cejc_sha.clone());
        }
        if let Some(wr) = item.written.as_mut() {
            wr.digest = Some(if item.alignment_unit == "luw" {
                bccwj_luw_sha.clone()
            } else {
                bccwj_suw_sha.clone()
            });
        }
    }

    let rank_in_plain = tmp.path().join("rank-plain.json");
    let rank_in_inline = tmp.path().join("rank-inline.json");
    let prov_path = tmp.path().join("provenance.json");
    let plain_val = build_rank_input_json(&inputs);
    let mut inline_val = plain_val.clone();
    inline_val["provenance"] = provenance_val.clone();

    fs::write(
        &rank_in_plain,
        serde_json::to_vec_pretty(&plain_val).unwrap(),
    )
    .unwrap();
    fs::write(
        &rank_in_inline,
        serde_json::to_vec_pretty(&inline_val).unwrap(),
    )
    .unwrap();
    fs::write(
        &prov_path,
        serde_json::to_vec_pretty(&provenance_val).unwrap(),
    )
    .unwrap();

    let out_cli_prov = tmp.path().join("out-cli-prov.json");
    let out_inline_prov = tmp.path().join("out-inline-prov.json");

    let res_cli = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            rank_in_plain.to_str().unwrap(),
            "--out",
            out_cli_prov.to_str().unwrap(),
            "--seed",
            "123",
            "--provenance",
            prov_path.to_str().unwrap(),
            "--repo-root",
            root.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res_cli.status.success(),
        "rank-vocab --provenance --repo-root failed: {}",
        String::from_utf8_lossy(&res_cli.stderr)
    );
    let summary_cli: Value = serde_json::from_slice(&res_cli.stdout).unwrap();
    assert_eq!(summary_cli["provenance_verified"], true);
    assert_eq!(summary_cli["repo_root_verified"], true);

    let res_inline = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            rank_in_inline.to_str().unwrap(),
            "--out",
            out_inline_prov.to_str().unwrap(),
            "--seed",
            "123",
            "--repo-root",
            root.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        res_inline.status.success(),
        "rank-vocab inline provenance failed: {}",
        String::from_utf8_lossy(&res_inline.stderr)
    );
    assert_eq!(res_cli.stdout, res_inline.stdout);
    let bundle_bytes = fs::read(&out_cli_prov).unwrap();
    assert_eq!(bundle_bytes, fs::read(&out_inline_prov).unwrap());
    let bundle_doc: Value = serde_json::from_slice(&bundle_bytes).unwrap();
    assert_eq!(
        bundle_doc["provenance"]["spoken_source"]["card_id"],
        "ninjal-cejc"
    );

    // Specifying both --provenance and inline input.provenance fails closed.
    let out_both = tmp.path().join("out-both.json");
    let res_both = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            rank_in_inline.to_str().unwrap(),
            "--out",
            out_both.to_str().unwrap(),
            "--provenance",
            prov_path.to_str().unwrap(),
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res_both, "both_provenance");
    assert!(!out_both.exists());

    // Passing --repo-root without provenance fails closed.
    let out_no_prov = tmp.path().join("out-no-prov.json");
    let res_no_prov = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            rank_in_plain.to_str().unwrap(),
            "--out",
            out_no_prov.to_str().unwrap(),
            "--repo-root",
            root.to_str().unwrap(),
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res_no_prov, "repo_root_without_provenance");
    assert!(!out_no_prov.exists());

    // Nonexistent --repo-root fails closed.
    let missing_root = tmp.path().join("does-not-exist");
    let out_bad_root = tmp.path().join("out-bad-root.json");
    let res_bad_root = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            rank_in_inline.to_str().unwrap(),
            "--out",
            out_bad_root.to_str().unwrap(),
            "--repo-root",
            missing_root.to_str().unwrap(),
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&res_bad_root, "missing_repo_root");
    assert!(!out_bad_root.exists());

    // Uncataloged, rejected, mismatched digest, duplicate-key, and raw-payload provenance all fail closed.
    let mut uncat = provenance_val.clone();
    uncat["spoken_source"]["card_id"] = json!("rogue-subs");
    let uncat_path = tmp.path().join("prov-uncat.json");
    fs::write(&uncat_path, serde_json::to_vec_pretty(&uncat).unwrap()).unwrap();

    let mut rejected = provenance_val.clone();
    rejected["auxiliary_sources"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "card_id": "tatoeba-tanaka-rejected",
            "data_card_ref": "docs/data-cards/tatoeba-tanaka-rejected.md",
            "data_card_sha256": hash_repo_file("docs/data-cards/tatoeba-tanaka-rejected.md"),
            "license": "CC-BY-2.0-FR",
            "distribution_mode": "personal_use_cataloged",
            "mit_repo_redistributable": false,
            "clearance_status": "cleared",
            "source_sha256": "9".repeat(64)
        }));
    let rejected_path = tmp.path().join("prov-rejected.json");
    fs::write(
        &rejected_path,
        serde_json::to_vec_pretty(&rejected).unwrap(),
    )
    .unwrap();

    let mut missing_luw = provenance_val.clone();
    missing_luw["written_additional_sha256s"] = json!([]);
    let missing_luw_path = tmp.path().join("prov-missing-luw.json");
    fs::write(
        &missing_luw_path,
        serde_json::to_vec_pretty(&missing_luw).unwrap(),
    )
    .unwrap();

    let mut payload_prov = provenance_val.clone();
    payload_prov["jmdict_xml"] = json!("<entry/>");
    let payload_prov_path = tmp.path().join("prov-payload.json");
    fs::write(
        &payload_prov_path,
        serde_json::to_vec_pretty(&payload_prov).unwrap(),
    )
    .unwrap();

    for (label, pfile) in [
        ("uncat_prov", &uncat_path),
        ("rejected_prov", &rejected_path),
        ("missing_luw_sha", &missing_luw_path),
        ("payload_prov", &payload_prov_path),
    ] {
        let out_f = tmp.path().join(format!("out-{label}.json"));
        let res = run_kg(
            &[
                "corpus",
                "rank-vocab",
                "--input",
                rank_in_plain.to_str().unwrap(),
                "--out",
                out_f.to_str().unwrap(),
                "--provenance",
                pfile.to_str().unwrap(),
                "--repo-root",
                root.to_str().unwrap(),
            ],
            &bt_env,
        );
        let stderr = assert_fail_closed_single_line(&res, label);
        assert!(
            stderr.contains("cap 59"),
            "{label}: expected cap 59 in {stderr:?}"
        );
        assert!(!out_f.exists(), "{label}: must not write --out");
    }

    // Build a temporary repo_root mirror to test on-disk tampering & missing catalog.
    let fake_root = tmp.path().join("fake-repo");
    fs::create_dir_all(fake_root.join("docs/data-cards")).unwrap();
    for rel in [
        "docs/data-cards/cejc.md",
        "docs/data-cards/bccwj.md",
        "docs/data-cards/jmdict-edrdg.md",
        "LICENSING_CONSIDERATIONS.md",
    ] {
        fs::copy(root.join(rel), fake_root.join(rel)).unwrap();
    }

    // Build a PersonalUseCataloged manifest pinned to out_cli_prov.
    let artifacts: Vec<LpUtilityArtifact> =
        serde_json::from_value(bundle_doc["artifacts"].clone()).unwrap();
    let tier_counts: VocabTierCounts =
        serde_json::from_value(bundle_doc["tier_counts"].clone()).unwrap();
    let mut manifest =
        build_manifest_from_artifacts(&artifacts, tier_counts, Some(sha256_hex(&bundle_bytes)));
    manifest.frequency_provenance.source_data_cards = vec![
        serde_json::from_value(cejc_card).unwrap(),
        serde_json::from_value(bccwj_card).unwrap(),
        serde_json::from_value(jmdict_card).unwrap(),
    ];
    let manifest_path = tmp.path().join("manifest-d12.json");
    fs::write(&manifest_path, manifest.to_canonical_json_pretty().unwrap()).unwrap();

    // Audit committed vocab-v1.json against live repo_root.
    let committed_audit = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            root.join("data/obligations/vocab-v1.json")
                .to_str()
                .unwrap(),
            "--repo-root",
            root.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        committed_audit.status.success(),
        "committed vocab-v1.json audit --repo-root failed: {}",
        String::from_utf8_lossy(&committed_audit.stderr)
    );
    let committed_summary: Value = serde_json::from_slice(&committed_audit.stdout).unwrap();
    assert_eq!(committed_summary["repo_root_verified"], true);

    // Audit D12 manifest + provenance-enabled utility bundle against fake_root (passes).
    let audit_ok = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--utility",
            out_cli_prov.to_str().unwrap(),
            "--repo-root",
            fake_root.to_str().unwrap(),
        ],
        &[("NO_COLOR", "1")],
    );
    assert!(
        audit_ok.status.success(),
        "audit-vocab --repo-root failed: {}",
        String::from_utf8_lossy(&audit_ok.stderr)
    );
    let audit_summary: Value = serde_json::from_slice(&audit_ok.stdout).unwrap();
    assert_eq!(audit_summary["passed"], true);
    assert_eq!(audit_summary["utility_sha256_verified"], true);
    assert_eq!(audit_summary["repo_root_verified"], true);

    // Audit with nonexistent --repo-root fails closed.
    let audit_missing_root = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--repo-root",
            missing_root.to_str().unwrap(),
        ],
        &bt_env,
    );
    let _ = assert_fail_closed_single_line(&audit_missing_root, "audit_missing_repo_root");

    // Tamper on-disk cejc.md -> both rank-vocab and audit-vocab fail closed with cap 59.
    fs::write(fake_root.join("docs/data-cards/cejc.md"), b"tampered\n").unwrap();
    let out_tampered_card = tmp.path().join("out-tampered-card.json");
    let rank_tampered = run_kg(
        &[
            "corpus",
            "rank-vocab",
            "--input",
            rank_in_inline.to_str().unwrap(),
            "--out",
            out_tampered_card.to_str().unwrap(),
            "--repo-root",
            fake_root.to_str().unwrap(),
        ],
        &bt_env,
    );
    assert!(
        assert_fail_closed_single_line(&rank_tampered, "rank_tampered_card").contains("cap 59")
    );
    assert!(!out_tampered_card.exists());

    let audit_tampered = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--repo-root",
            fake_root.to_str().unwrap(),
        ],
        &bt_env,
    );
    assert!(
        assert_fail_closed_single_line(&audit_tampered, "audit_tampered_card").contains("cap 59")
    );

    // Restore cejc.md, remove LICENSING_CONSIDERATIONS.md -> fails closed with cap 59.
    fs::copy(
        root.join("docs/data-cards/cejc.md"),
        fake_root.join("docs/data-cards/cejc.md"),
    )
    .unwrap();
    fs::remove_file(fake_root.join("LICENSING_CONSIDERATIONS.md")).unwrap();
    let audit_no_cat = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--repo-root",
            fake_root.to_str().unwrap(),
        ],
        &bt_env,
    );
    assert!(assert_fail_closed_single_line(&audit_no_cat, "audit_no_catalog").contains("cap 59"));

    // Restore catalog; audit fails closed with cap 59 if utility bundle's embedded provenance omits spoken_source.
    fs::copy(
        root.join("LICENSING_CONSIDERATIONS.md"),
        fake_root.join("LICENSING_CONSIDERATIONS.md"),
    )
    .unwrap();
    let mut bad_bundle = bundle_doc;
    bad_bundle["provenance"]
        .as_object_mut()
        .unwrap()
        .remove("spoken_source");
    let bad_bundle_bytes = serde_json::to_vec_pretty(&bad_bundle).unwrap();
    let bad_bundle_path = tmp.path().join("bad-bundle.json");
    fs::write(&bad_bundle_path, &bad_bundle_bytes).unwrap();
    let mut bad_bundle_manifest = manifest;
    bad_bundle_manifest
        .frequency_provenance
        .utility_artifact_sha256 = Some(sha256_hex(&bad_bundle_bytes));
    let bad_bundle_manifest_path = tmp.path().join("bad-bundle-manifest.json");
    fs::write(
        &bad_bundle_manifest_path,
        bad_bundle_manifest.to_canonical_json_pretty().unwrap(),
    )
    .unwrap();
    let audit_bad_bundle = run_kg(
        &[
            "corpus",
            "audit-vocab",
            "--manifest",
            bad_bundle_manifest_path.to_str().unwrap(),
            "--utility",
            bad_bundle_path.to_str().unwrap(),
            "--repo-root",
            fake_root.to_str().unwrap(),
        ],
        &bt_env,
    );
    assert!(
        assert_fail_closed_single_line(&audit_bad_bundle, "audit_bad_bundle_prov")
            .contains("cap 59")
    );
}
