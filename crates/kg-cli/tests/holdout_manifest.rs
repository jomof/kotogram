#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use kg_cli::holdouts::{
    audit_holdout_manifest, HoldoutAuditOptions, HoldoutAuditReport, HoldoutManifest,
    HOLDOUT_AUDIT_SCHEMA, HOLDOUT_COMMITMENT_SCHEMA, HOLDOUT_MANIFEST_SCHEMA,
};
use kg_cli::pack_compiler::{compile_staged_dir, BuildPackOptions};
use kg_cli::preview::parse_and_validate_pack_bytes as parse_preview_cli_pack_bytes;
use kg_corpus::canonical_content_hash;
use kg_rpc::{
    parse_preview_pack_bytes, AuthContext, CoreSessionEngine, FixedClock, JsonRpcRequest,
    LoadedPreviewPack, PackLoadError, RpcDispatcher, JSONRPC_VERSION, METHOD_SESSION_NEXT,
    METHOD_SESSION_PREFETCH_BATCH,
};
use kg_store::RedbEventStore;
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

fn run_kg(args: &[&str]) -> Output {
    Command::new(kg_bin())
        .args(args)
        .env_remove("NO_COLOR")
        .env_remove("RUST_BACKTRACE")
        .output()
        .expect("execute kg binary")
}

fn write_json(path: &Path, value: &Value) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dir");
    }
    fs::write(path, serde_json::to_vec_pretty(value).unwrap()).expect("write json");
}

fn synthetic_staged_two_lps() -> Value {
    json!({
        "schema": "kotogram-staged-content/v1",
        "batch": "synth-holdout",
        "edition": "unratified",
        "rubric_eligible": false,
        "staging_status": "draft_staged_ai_triaged_not_ratified",
        "learning_points": [
            {
                "id": "lp:gram.synth.alpha",
                "domain": "grammar",
                "band": "N5",
                "root": true,
                "status": "staged_pending_independent_review",
                "explanation": "SYNTH_EXPLANATION_ALPHA",
                "production_contrast": "SYNTH_CONTRAST_ALPHA",
                "prereqs": { "any_of": [] },
                "contrast_near_misses": [],
                "sentences": [
                    {
                        "id": "st:synth.alpha/intro",
                        "role": "intro",
                        "japanese": "ぱぴぽです。",
                        "reading": "ぱぴぽです。",
                        "prompt_en": "SYNTH_PROMPT_ALPHA",
                        "idiomatic": "SYNTH_IDIOM_ALPHA",
                        "literal": "SYNTH_LIT_ALPHA",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "polite",
                            "policy": "open"
                        },
                        "evidence": {
                            "optional_slots": [],
                            "target_slots": ["SUBJ"],
                            "host_slots": []
                        },
                        "slots": [
                            {
                                "slot": "SUBJ",
                                "text": "ぱぴぽです",
                                "reading": "ぱぴぽです",
                                "span": [0, 5],
                                "lps": ["lp:gram.synth.alpha"],
                                "form_lps": []
                            }
                        ],
                        "valid_alternatives": []
                    }
                ]
            },
            {
                "id": "lp:lex.mamimu.beta",
                "domain": "vocab",
                "kind": "lexeme_sense",
                "band": "N5",
                "root": true,
                "status": "staged_pending_independent_review",
                "explanation": "SYNTH_EXPLANATION_BETA",
                "production_contrast": "beta gloss token match",
                "prereqs": { "any_of": [] },
                "contrast_near_misses": [],
                "sentences": [
                    {
                        "id": "st:synth.beta/intro",
                        "role": "intro",
                        "japanese": "まみむ。",
                        "reading": "まみむ。",
                        "prompt_en": "SYNTH_PROMPT_BETA",
                        "idiomatic": "SYNTH_IDIOM_BETA",
                        "literal": "beta gloss token match",
                        "register": {
                            "honorific": "none",
                            "channel": "spoken",
                            "formality": "neutral",
                            "politeness": "plain",
                            "policy": "open"
                        },
                        "evidence": {
                            "optional_slots": [],
                            "target_slots": ["SUBJ"],
                            "host_slots": []
                        },
                        "slots": [
                            {
                                "slot": "SUBJ",
                                "text": "まみむ",
                                "reading": "まみむ",
                                "span": [0, 3],
                                "lps": ["lp:lex.mamimu.beta"],
                                "form_lps": []
                            }
                        ],
                        "valid_alternatives": []
                    }
                ]
            }
        ]
    })
}

fn make_holdout_entry(
    id: &str,
    target_lp: &str,
    domain: &str,
    form_id: &str,
    japanese: &str,
    prompt_en: &str,
    required_support: &[&str],
) -> Value {
    json!({
        "id": id,
        "target_lp": target_lp,
        "domain": domain,
        "band": "N5",
        "form_id": form_id,
        "japanese": japanese,
        "reading": japanese,
        "prompt_en": prompt_en,
        "content_hash": canonical_content_hash(japanese).as_str(),
        "required_support": required_support,
        "formality": "polite",
        "linguistic_validity": "verified_valid",
        "rights": "original_kotogram_mit",
        "author_id": "opus-holdout-author-1",
        "reviewer_id": "verifier-holdout-1"
    })
}

fn make_manifest(
    edition_id: &str,
    edition_digest: Option<&str>,
    rubric_eligible: bool,
    entries: Vec<Value>,
) -> Value {
    json!({
        "schema": HOLDOUT_MANIFEST_SCHEMA,
        "edition_id": edition_id,
        "edition_digest": edition_digest,
        "rubric_eligible": rubric_eligible,
        "grammar_obligations_sha256": null,
        "vocab_obligations_sha256": null,
        "author_ids": ["opus-holdout-author-1"],
        "reviewer_id": "verifier-holdout-1",
        "overlap_policy": {
            "normalize_whitespace_and_punct": true,
            "max_surface_char_3gram_jaccard_bps": 6500,
            "max_prompt_en_token_jaccard_bps": 7000,
            "forbid_exact_content_hash": true,
            "forbid_exact_prompt_en_hash": true
        },
        "entries": entries
    })
}

fn compile_synth_pack(tmp: &Path) -> (PathBuf, PathBuf) {
    let staged_dir = tmp.join("staged");
    write_json(
        &staged_dir.join("synth/content.json"),
        &synthetic_staged_two_lps(),
    );
    let artifact = compile_staged_dir(
        &staged_dir,
        &BuildPackOptions {
            allow_unratified: true,
            edition_id: None,
            prose_ruby_path: None,
        },
    )
    .expect("compile synthetic staged pack");
    let pack_path = tmp.join("pack.json");
    fs::write(&pack_path, artifact.encoded_json.as_bytes()).expect("write pack.json");
    (staged_dir, pack_path)
}

#[test]
fn empty_scaffold_holdouts_audit_passes_deterministically() {
    let out1 = run_kg(&["audit", "--holdouts", "--format", "json"]);
    assert!(
        out1.status.success(),
        "empty scaffold `kg audit --holdouts` failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let out2 = run_kg(&["audit", "--holdouts", "--format", "json"]);
    assert!(out2.status.success());
    assert_eq!(out1.stdout, out2.stdout, "audit JSON must be deterministic");

    let report: HoldoutAuditReport =
        serde_json::from_slice(&out1.stdout).expect("parse HoldoutAuditReport");
    assert_eq!(report.schema, HOLDOUT_AUDIT_SCHEMA);
    assert_eq!(report.manifest_schema, HOLDOUT_MANIFEST_SCHEMA);
    assert_eq!(report.edition_id, "unratified");
    assert!(!report.rubric_eligible);
    assert!(report.passed);
    assert!(report.scaffold_empty);
    assert_eq!(report.authored_holdouts, 0);
    assert!(report.active_caps.is_empty());
    assert_eq!(report.manifest_sha256.len(), 64);
    assert_eq!(report.commitment_sha256.len(), 64);

    // Also verify against real repo `data/staged` and `data/obligations/` in honest 0-holdout state.
    let root = repo_root();
    let grammar_doc: Value =
        serde_json::from_slice(&fs::read(root.join("data/obligations/grammar-v1.json")).unwrap())
            .unwrap();
    let edition_digest = grammar_doc["edition_digest"].as_str().unwrap().to_owned();
    let prefixed_digest = format!("sha256:{edition_digest}");

    let tmp = TempDir::new().unwrap();
    let v1_empty = tmp.path().join("v1-empty-holdouts.json");
    write_json(
        &v1_empty,
        &json!({
            "schema": HOLDOUT_MANIFEST_SCHEMA,
            "edition_id": "v1.1.0",
            "edition_digest": prefixed_digest,
            "rubric_eligible": false,
            "author_ids": [],
            "reviewer_id": null,
            "entries": []
        }),
    );

    let repo_out = run_kg(&[
        "audit",
        "--holdouts",
        "--staged-dir",
        root.join("data/staged").to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        repo_out.status.success(),
        "repo empty scaffold check failed: {}",
        String::from_utf8_lossy(&repo_out.stderr)
    );
    let repo_report: HoldoutAuditReport =
        serde_json::from_slice(&repo_out.stdout).expect("parse repo HoldoutAuditReport");
    assert!(repo_report.passed);
    assert!(repo_report.scaffold_empty);
    assert_eq!(repo_report.authored_holdouts, 0);
    assert_eq!(repo_report.edition_id, "unratified");
    assert!(!repo_report.rubric_eligible);
    assert!(repo_report.expected_lp_count > 0);
    assert!(repo_report.leaks.is_empty());

    // Ratified obligations refuse an empty 0-entry holdout manifest fail-closed.
    let v1_reject = run_kg(&[
        "audit",
        "--holdouts",
        v1_empty.to_str().unwrap(),
        "--staged-dir",
        root.join("data/staged").to_str().unwrap(),
        "--holdouts-grammar",
        root.join("data/obligations/grammar-v1.json")
            .to_str()
            .unwrap(),
        "--holdouts-vocab",
        root.join("data/obligations/vocab-v1.json")
            .to_str()
            .unwrap(),
        "--format",
        "json",
    ]);
    assert!(!v1_reject.status.success());
    assert!(String::from_utf8_lossy(&v1_reject.stderr)
        .contains("ratified holdout manifest must contain at least one entry"));

    // Explicit empty manifest JSON file also passes cleanly.
    let empty_file = tmp.path().join("empty-holdouts.json");
    write_json(
        &empty_file,
        &json!({
            "schema": HOLDOUT_MANIFEST_SCHEMA,
            "edition_id": "unratified",
            "edition_digest": null,
            "rubric_eligible": false,
            "author_ids": [],
            "reviewer_id": null,
            "entries": []
        }),
    );
    let file_out = run_kg(&[
        "audit",
        "--holdouts",
        empty_file.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(file_out.status.success());
    let file_report: HoldoutAuditReport = serde_json::from_slice(&file_out.stdout).unwrap();
    assert!(file_report.passed);
    assert!(file_report.scaffold_empty);
    assert_eq!(file_report.authored_holdouts, 0);
}

#[test]
fn clean_disjoint_holdout_manifest_passes_and_emits_deterministic_digest() {
    let tmp = TempDir::new().unwrap();
    let (staged_dir, pack_path) = compile_synth_pack(tmp.path());

    let manifest = make_manifest(
        "unratified",
        None,
        false,
        vec![
            make_holdout_entry(
                "holdout:lp:gram.synth.alpha:01",
                "lp:gram.synth.alpha",
                "grammar",
                "transfer",
                "あいうえおです。",
                "Transfer alpha greeting",
                &["lp:lex.mamimu.beta"],
            ),
            make_holdout_entry(
                "holdout:lp:lex.synth.beta:01",
                "lp:lex.mamimu.beta",
                "vocab",
                "transfer",
                "かきくけこ。",
                "Transfer beta expression",
                &[],
            ),
        ],
    );
    let manifest_path = tmp.path().join("holdouts.json");
    let report_out = tmp.path().join("holdouts-report.json");
    write_json(&manifest_path, &manifest);

    let out1 = run_kg(&[
        "audit",
        "--holdouts",
        manifest_path.to_str().unwrap(),
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--holdouts-pack",
        pack_path.to_str().unwrap(),
        "--holdouts-report-out",
        report_out.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        out1.status.success(),
        "disjoint holdout audit failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let out2 = run_kg(&[
        "audit",
        "--holdouts",
        manifest_path.to_str().unwrap(),
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--holdouts-pack",
        pack_path.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(out2.status.success());
    assert_eq!(out1.stdout, out2.stdout);
    assert_eq!(fs::read(&report_out).unwrap(), out1.stdout);

    let report: HoldoutAuditReport = serde_json::from_slice(&out1.stdout).unwrap();
    assert!(report.passed);
    assert!(!report.scaffold_empty);
    assert_eq!(report.authored_holdouts, 2);
    assert_eq!(report.expected_lp_count, 2);
    assert_eq!(report.covered_lp_count, 2);
    assert!(report.missing_lps.is_empty());
    assert!(report.leaks.is_empty());
    assert!(report.overlap_violations.is_empty());
    assert!(report.rct_form_collisions.is_empty());
    assert!(!report.rubric_eligible);

    // Also test ratified edition pinning with matching `--content-edition` + `--edition-digest`.
    let digest = "a".repeat(64);
    let ratified_manifest = make_manifest(
        "v1.0.0",
        Some(&digest),
        true,
        vec![
            make_holdout_entry(
                "holdout:lp:gram.synth.alpha:01",
                "lp:gram.synth.alpha",
                "grammar",
                "transfer",
                "あいうえおです。",
                "Transfer alpha greeting",
                &[],
            ),
            make_holdout_entry(
                "holdout:lp:lex.synth.beta:01",
                "lp:lex.mamimu.beta",
                "vocab",
                "transfer",
                "かきくけこ。",
                "Transfer beta expression",
                &[],
            ),
        ],
    );
    let ratified_path = tmp.path().join("holdouts-ratified.json");
    write_json(&ratified_path, &ratified_manifest);
    let ratified_out = run_kg(&[
        "audit",
        "--holdouts",
        ratified_path.to_str().unwrap(),
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--content-edition",
        "v1.0.0",
        "--edition-digest",
        &digest,
        "--format",
        "json",
    ]);
    assert!(
        ratified_out.status.success(),
        "ratified holdout audit failed: {}",
        String::from_utf8_lossy(&ratified_out.stderr)
    );
    let ratified_report: HoldoutAuditReport = serde_json::from_slice(&ratified_out.stdout).unwrap();
    assert!(ratified_report.passed);
    assert!(ratified_report.rubric_eligible);
    assert_eq!(ratified_report.edition_id, "v1.0.0");
    assert_eq!(
        ratified_report.edition_digest.as_deref(),
        Some(digest.as_str())
    );
}

#[test]
fn rejects_leaks_lexical_overlap_and_rct_collisions() {
    let tmp = TempDir::new().unwrap();
    let (staged_dir, pack_path) = compile_synth_pack(tmp.path());

    // 1. Exact ID + exact normalized surface + exact prompt collision.
    let leak_manifest = make_manifest(
        "unratified",
        None,
        false,
        vec![
            make_holdout_entry(
                "st:synth.alpha/intro",
                "lp:gram.synth.alpha",
                "grammar",
                "transfer",
                "ぱぴぽです", // omits terminal `。` -> caught by normalized_surface_leak
                "  synth_prompt_alpha  ", // whitespace/case variant -> caught by exact_prompt_en_leak
                &[],
            ),
            make_holdout_entry(
                "holdout:lp:lex.synth.beta:01",
                "lp:lex.mamimu.beta",
                "vocab",
                "transfer",
                "まみむ。", // exact canonical_content_hash leak
                "Transfer beta expression",
                &[],
            ),
        ],
    );
    let leak_path = tmp.path().join("leak.json");
    write_json(&leak_path, &leak_manifest);
    let report = audit_holdout_manifest(&HoldoutAuditOptions {
        manifest_path: Some(leak_path.clone()),
        staged_dir: Some(staged_dir.clone()),
        pack_path: Some(pack_path.clone()),
        ..Default::default()
    })
    .unwrap();
    assert!(!report.passed);
    assert!(report
        .active_caps
        .iter()
        .any(|c| c.cap == 59 && c.reason == "answer_or_holdout_leak"));
    assert!(report.leaks.iter().any(|l| l.kind == "exact_id_leak"));
    assert!(report
        .leaks
        .iter()
        .any(|l| l.kind == "normalized_surface_leak"));
    assert!(report
        .leaks
        .iter()
        .any(|l| l.kind == "exact_prompt_en_leak"));
    assert!(report
        .leaks
        .iter()
        .any(|l| l.kind == "exact_content_hash_leak"));

    let cli_leak = run_kg(&[
        "audit",
        "--holdouts",
        leak_path.to_str().unwrap(),
        "--staged-dir",
        staged_dir.to_str().unwrap(),
        "--holdouts-pack",
        pack_path.to_str().unwrap(),
    ]);
    assert!(!cli_leak.status.success());

    // 2. Same-LP surface 3-gram Jaccard > 6500 bps and prompt_en token Jaccard > 7000 bps.
    let overlap_manifest = make_manifest(
        "unratified",
        None,
        false,
        vec![
            make_holdout_entry(
                "holdout:lp:gram.synth.alpha:ngram",
                "lp:gram.synth.alpha",
                "grammar",
                "transfer",
                "ぱぴぽですか。", // shares 3-grams ぱぴぽ, ぴぽで, ぽです with ぱぴぽです -> 3/4 = 7500 bps
                "Completely different English cue",
                &[],
            ),
            make_holdout_entry(
                "holdout:lp:lex.synth.beta:tok",
                "lp:lex.mamimu.beta",
                "vocab",
                "transfer",
                "たちつてと。",
                "beta gloss token", // 3/4 = 7500 bps > 7000 bps against vocab item prompt_token
                &[],
            ),
        ],
    );
    let overlap_path = tmp.path().join("overlap.json");
    write_json(&overlap_path, &overlap_manifest);
    let overlap_report = audit_holdout_manifest(&HoldoutAuditOptions {
        manifest_path: Some(overlap_path),
        staged_dir: Some(staged_dir.clone()),
        pack_path: Some(pack_path.clone()),
        ..Default::default()
    })
    .unwrap();
    assert!(!overlap_report.passed);
    assert!(overlap_report
        .overlap_violations
        .iter()
        .any(|v| v.kind == "surface_char_3gram_overlap" && v.similarity_bps > 6500));
    assert!(overlap_report
        .overlap_violations
        .iter()
        .any(|v| v.kind == "prompt_en_token_overlap" && v.similarity_bps > 7000));

    // 3. RCT form_b vs form_c collision.
    let rct_manifest = make_manifest(
        "unratified",
        None,
        false,
        vec![
            make_holdout_entry(
                "holdout:lp:gram.synth.alpha:b",
                "lp:gram.synth.alpha",
                "grammar",
                "form_b",
                "なにぬねのです。",
                "Unique prompt B",
                &[],
            ),
            make_holdout_entry(
                "holdout:lp:gram.synth.alpha:c",
                "lp:gram.synth.alpha",
                "grammar",
                "form_c",
                "なにぬねのです。",
                "Unique prompt C",
                &[],
            ),
            make_holdout_entry(
                "holdout:lp:lex.synth.beta:01",
                "lp:lex.mamimu.beta",
                "vocab",
                "form_b",
                "はひふへほ。",
                "Unique beta prompt",
                &[],
            ),
        ],
    );
    let rct_path = tmp.path().join("rct.json");
    write_json(&rct_path, &rct_manifest);
    let rct_report = audit_holdout_manifest(&HoldoutAuditOptions {
        manifest_path: Some(rct_path),
        staged_dir: Some(staged_dir),
        ..Default::default()
    })
    .unwrap();
    assert!(!rct_report.passed);
    assert_eq!(rct_report.rct_form_collisions.len(), 1);
}

#[test]
fn rejects_missing_lp_coverage_and_structural_violations() {
    let tmp = TempDir::new().unwrap();
    let (staged_dir, _) = compile_synth_pack(tmp.path());

    // Missing LP coverage when entries is non-empty (only 1 of 2 LPs covered).
    let partial_manifest = make_manifest(
        "unratified",
        None,
        false,
        vec![make_holdout_entry(
            "holdout:lp:gram.synth.alpha:01",
            "lp:gram.synth.alpha",
            "grammar",
            "transfer",
            "あいうえおです。",
            "Transfer alpha greeting",
            &[],
        )],
    );
    let partial_path = tmp.path().join("partial.json");
    write_json(&partial_path, &partial_manifest);
    let partial_report = audit_holdout_manifest(&HoldoutAuditOptions {
        manifest_path: Some(partial_path.clone()),
        staged_dir: Some(staged_dir.clone()),
        ..Default::default()
    })
    .unwrap();
    assert!(!partial_report.passed);
    assert_eq!(
        partial_report.missing_lps,
        vec!["lp:lex.mamimu.beta".to_owned()]
    );
    assert!(!run_kg(&[
        "audit",
        "--holdouts",
        partial_path.to_str().unwrap(),
        "--staged-dir",
        staged_dir.to_str().unwrap(),
    ])
    .status
    .success());

    // Duplicate JSON keys rejected.
    let dup_path = tmp.path().join("dup.json");
    fs::write(
        &dup_path,
        r#"{"schema":"kotogram-holdout-manifest/v1","schema":"kotogram-holdout-manifest/v1","edition_id":"unratified","rubric_eligible":false,"entries":[]}"#,
    )
    .unwrap();
    assert!(audit_holdout_manifest(&HoldoutAuditOptions {
        manifest_path: Some(dup_path),
        ..Default::default()
    })
    .is_err());

    // SoD violation rejected (`reviewer_id == author_id`).
    let mut sod = partial_manifest.clone();
    sod["reviewer_id"] = json!("opus-holdout-author-1");
    let sod_path = tmp.path().join("sod.json");
    write_json(&sod_path, &sod);
    assert!(audit_holdout_manifest(&HoldoutAuditOptions {
        manifest_path: Some(sod_path),
        ..Default::default()
    })
    .is_err());

    // Invalid content_hash rejected.
    let mut bad_hash = partial_manifest.clone();
    bad_hash["entries"][0]["content_hash"] = json!("0".repeat(64));
    let bad_hash_path = tmp.path().join("bad-hash.json");
    write_json(&bad_hash_path, &bad_hash);
    assert!(audit_holdout_manifest(&HoldoutAuditOptions {
        manifest_path: Some(bad_hash_path),
        ..Default::default()
    })
    .is_err());

    // Ratified with null edition_digest rejected.
    let mut bad_ratified = partial_manifest;
    bad_ratified["edition_id"] = json!("v1.0.0");
    let bad_ratified_path = tmp.path().join("bad-ratified.json");
    write_json(&bad_ratified_path, &bad_ratified);
    assert!(audit_holdout_manifest(&HoldoutAuditOptions {
        manifest_path: Some(bad_ratified_path),
        ..Default::default()
    })
    .is_err());
}

#[test]
fn pack_compiler_strips_holdout_sentences_and_lps_from_compiled_pack() {
    let tmp = TempDir::new().unwrap();
    let staged_dir = tmp.path().join("staged");

    let mut content = synthetic_staged_two_lps();
    // Add holdout sentences (both `is_holdout: true` and `role: "holdout"`) to alpha.
    let alpha_sents = content["learning_points"][0]["sentences"]
        .as_array_mut()
        .unwrap();
    alpha_sents.push(json!({
        "id": "st:synth.alpha/holdout_flag",
        "role": "practice",
        "is_holdout": true,
        "japanese": "さしすせそです。",
        "reading": "さしすせそです。",
        "prompt_en": "HOLDOUT_FLAG_SENTENCE",
        "idiomatic": "HOLDOUT_FLAG_IDIOM",
        "literal": "HOLDOUT_FLAG_LIT",
        "register": {
            "honorific": "none",
            "channel": "spoken",
            "formality": "neutral",
            "politeness": "polite",
            "policy": "open"
        },
        "evidence": { "optional_slots": [], "target_slots": ["SUBJ"], "host_slots": [] },
        "slots": [
            {
                "slot": "SUBJ",
                "text": "さしすせそです",
                "reading": "さしすせそです",
                "span": [0, 7],
                "lps": ["lp:gram.synth.alpha"],
                "form_lps": []
            }
        ],
        "valid_alternatives": []
    }));
    alpha_sents.push(json!({
        "id": "st:synth.alpha/holdout_role",
        "role": "holdout",
        "japanese": "たちつてとです。",
        "reading": "たちつてとです。",
        "prompt_en": "HOLDOUT_ROLE_SENTENCE",
        "idiomatic": "HOLDOUT_ROLE_IDIOM",
        "literal": "HOLDOUT_ROLE_LIT",
        "register": {
            "honorific": "none",
            "channel": "spoken",
            "formality": "neutral",
            "politeness": "polite",
            "policy": "open"
        },
        "evidence": { "optional_slots": [], "target_slots": ["SUBJ"], "host_slots": [] },
        "slots": [
            {
                "slot": "SUBJ",
                "text": "たちつてとです",
                "reading": "たちつてとです",
                "span": [0, 7],
                "lps": ["lp:gram.synth.alpha"],
                "form_lps": []
            }
        ],
        "valid_alternatives": []
    }));
    // Mark beta LP itself as `is_holdout: true`.
    content["learning_points"][1]["is_holdout"] = json!(true);
    // Add a non-holdout vocab LP gamma that has 1 normal intro + 1 holdout sentence so
    // `prefetch_batch` exercises real vocab cards while verifying holdouts never leak.
    content["learning_points"].as_array_mut().unwrap().push(json!({
        "id": "lp:lex.kakiku.gamma",
        "domain": "vocab",
        "kind": "lexeme_sense",
        "band": "N5",
        "root": true,
        "status": "staged_pending_independent_review",
        "explanation": "SYNTH_EXPLANATION_GAMMA",
        "production_contrast": "gamma gloss",
        "prereqs": { "any_of": [] },
        "contrast_near_misses": [],
        "sentences": [
            {
                "id": "st:synth.gamma/intro",
                "role": "intro",
                "japanese": "かきく。",
                "reading": "かきく。",
                "prompt_en": "SYNTH_PROMPT_GAMMA",
                "idiomatic": "SYNTH_IDIOM_GAMMA",
                "literal": "gamma gloss",
                "register": {
                    "honorific": "none",
                    "channel": "spoken",
                    "formality": "neutral",
                    "politeness": "plain",
                    "policy": "open"
                },
                "evidence": { "optional_slots": [], "target_slots": ["SUBJ"], "host_slots": [] },
                "slots": [
                    {
                        "slot": "SUBJ",
                        "text": "かきく",
                        "reading": "かきく",
                        "span": [0, 3],
                        "lps": ["lp:lex.kakiku.gamma"],
                        "form_lps": []
                    }
                ],
                "valid_alternatives": []
            },
            {
                "id": "st:synth.gamma/holdout",
                "role": "holdout",
                "is_holdout": true,
                "japanese": "らりる。",
                "reading": "らりる。",
                "prompt_en": "HOLDOUT_GAMMA_PROMPT",
                "idiomatic": "HOLDOUT_GAMMA_IDIOM",
                "literal": "HOLDOUT_GAMMA_LIT",
                "register": {
                    "honorific": "none",
                    "channel": "spoken",
                    "formality": "neutral",
                    "politeness": "plain",
                    "policy": "open"
                },
                "evidence": { "optional_slots": [], "target_slots": ["SUBJ"], "host_slots": [] },
                "slots": [
                    {
                        "slot": "SUBJ",
                        "text": "らりる",
                        "reading": "らりる",
                        "span": [0, 3],
                        "lps": ["lp:lex.kakiku.gamma"],
                        "form_lps": []
                    }
                ],
                "valid_alternatives": []
            }
        ]
    }));

    write_json(&staged_dir.join("synth/content.json"), &content);

    let artifact = compile_staged_dir(
        &staged_dir,
        &BuildPackOptions {
            allow_unratified: true,
            edition_id: None,
            prose_ruby_path: None,
        },
    )
    .expect("compile_staged_dir with holdouts stripped");

    assert_eq!(artifact.pack.items.len(), 2);
    assert_eq!(artifact.pack.vocab_items.len(), 1);
    assert_eq!(
        artifact.pack.vocab_items[0].lp_id.as_str(),
        "lp:lex.kakiku.gamma"
    );
    for forbidden in [
        "st:synth.alpha/holdout_flag",
        "st:synth.alpha/holdout_role",
        "st:synth.gamma/holdout",
        "さしすせそです",
        "たちつてとです",
        "らりる",
        "HOLDOUT_FLAG_SENTENCE",
        "HOLDOUT_ROLE_SENTENCE",
        "HOLDOUT_GAMMA_PROMPT",
        "st:synth.beta/intro",
        "まみむ",
    ] {
        assert!(
            !artifact.encoded_json.contains(forbidden),
            "compiled pack leaked holdout string {forbidden:?}"
        );
    }

    // Verify learner sessions and `session.prefetch_batch` never surface stripped holdouts.
    let engine = CoreSessionEngine::from_preview_pack_bytes(artifact.encoded_json.as_bytes())
        .expect("load stripped pack into CoreSessionEngine");
    let db_dir = TempDir::new().unwrap();
    let store = RedbEventStore::open(db_dir.path().join("state.redb")).unwrap();
    let dispatcher = RpcDispatcher::new(store, engine, FixedClock::new(1_700_000_000_000));
    let auth = AuthContext::new("holdout-test-learner");

    let next_resp = dispatcher.handle_request(
        &auth,
        JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(json!(1)),
            method: METHOD_SESSION_NEXT.to_owned(),
            params: Some(json!({
                "request_id": "00000000-0000-4000-8000-000000000001",
                "session_id": "sess-1",
                "session_rev": 0
            })),
        },
    );
    assert!(
        next_resp.error.is_none(),
        "session.next failed: {:?}",
        next_resp.error
    );
    let next_raw = serde_json::to_string(&next_resp.result).unwrap();
    assert!(!next_raw.contains("holdout"));
    assert!(!next_raw.contains("さしすせそ"));
    assert!(!next_raw.contains("たちつてと"));
    assert!(!next_raw.contains("まみむ"));
    assert!(!next_raw.contains("らりる"));

    let prefetch_resp = dispatcher.handle_request(
        &auth,
        JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id: Some(json!(2)),
            method: METHOD_SESSION_PREFETCH_BATCH.to_owned(),
            params: Some(json!({
                "request_id": "00000000-0000-4000-8000-000000000002",
                "session_id": "sess-2",
                "session_rev": 0,
                "count": 4
            })),
        },
    );
    assert!(
        prefetch_resp.error.is_none(),
        "prefetch_batch failed: {:?}",
        prefetch_resp.error
    );
    let prefetch_raw = serde_json::to_string(&prefetch_resp.result).unwrap();
    assert!(!prefetch_raw.contains("holdout"));
    assert!(!prefetch_raw.contains("まみむ"));
    assert!(!prefetch_raw.contains("らりる"));
}

#[test]
fn pack_loaders_and_core_engine_reject_injected_holdout_items() {
    let tmp = TempDir::new().unwrap();
    let (_, pack_path) = compile_synth_pack(tmp.path());
    let base_bytes = fs::read(&pack_path).unwrap();
    let base: Value = serde_json::from_slice(&base_bytes).unwrap();

    // Case 1: items[0].is_holdout = true
    let mut item_holdout = base.clone();
    item_holdout["items"][0]["is_holdout"] = json!(true);
    let item_holdout_bytes = serde_json::to_vec(&item_holdout).unwrap();
    assert_eq!(
        parse_preview_pack_bytes(&item_holdout_bytes).unwrap_err(),
        PackLoadError::InvalidField
    );
    assert_eq!(
        CoreSessionEngine::from_preview_pack_bytes(&item_holdout_bytes).unwrap_err(),
        PackLoadError::InvalidField
    );
    assert!(parse_preview_cli_pack_bytes(&item_holdout_bytes).is_err());

    // Case 2: items[0].role = "holdout"
    let mut role_holdout = base.clone();
    role_holdout["items"][0]["role"] = json!("holdout");
    let role_holdout_bytes = serde_json::to_vec(&role_holdout).unwrap();
    assert_eq!(
        parse_preview_pack_bytes(&role_holdout_bytes).unwrap_err(),
        PackLoadError::InvalidField
    );
    assert_eq!(
        CoreSessionEngine::from_preview_pack_bytes(&role_holdout_bytes).unwrap_err(),
        PackLoadError::InvalidField
    );
    assert!(parse_preview_cli_pack_bytes(&role_holdout_bytes).is_err());

    // Case 3: vocab_items[0].is_holdout = true
    let mut vocab_holdout = base;
    vocab_holdout["vocab_items"][0]["is_holdout"] = json!(true);
    let vocab_holdout_bytes = serde_json::to_vec(&vocab_holdout).unwrap();
    assert_eq!(
        parse_preview_pack_bytes(&vocab_holdout_bytes).unwrap_err(),
        PackLoadError::InvalidField
    );
    assert!(parse_preview_cli_pack_bytes(&vocab_holdout_bytes).is_err());

    // Case 4: Even if a caller manually constructs LoadedPreviewPack bypassing
    // `parse_preview_pack_bytes`, `CoreSessionEngine::from_preview_pack_with_seed` rejects it.
    let mut valid_loaded = parse_preview_pack_bytes(&base_bytes).unwrap();
    valid_loaded.pack.items[0].is_holdout = Some(true);
    assert_eq!(
        CoreSessionEngine::from_preview_pack_with_seed(
            LoadedPreviewPack {
                pack: valid_loaded.pack.clone(),
                sha256: valid_loaded.sha256.clone(),
            },
            0
        )
        .unwrap_err(),
        PackLoadError::InvalidField
    );
    valid_loaded.pack.items[0].is_holdout = None;
    valid_loaded.pack.items[0].role = Some("holdout".to_owned());
    assert_eq!(
        CoreSessionEngine::from_preview_pack_with_seed(valid_loaded, 0).unwrap_err(),
        PackLoadError::InvalidField
    );

    // Case 5: `kg audit --holdouts --holdouts-pack <tainted_pack>` detects holdout-flagged items.
    let tainted_pack_path = tmp.path().join("tainted-pack.json");
    fs::write(&tainted_pack_path, &role_holdout_bytes).unwrap();
    let tainted_out = run_kg(&[
        "audit",
        "--holdouts",
        "--holdouts-pack",
        tainted_pack_path.to_str().unwrap(),
    ]);
    assert!(!tainted_out.status.success());
}

#[test]
fn commitment_is_zero_prose_and_holdout_wall_and_text_mode_work() {
    let manifest_val = make_manifest(
        "unratified",
        None,
        false,
        vec![make_holdout_entry(
            "holdout:lp:gram.synth.alpha:01",
            "lp:gram.synth.alpha",
            "grammar",
            "transfer",
            "あいうえおです。",
            "Transfer alpha greeting",
            &[],
        )],
    );
    let manifest: HoldoutManifest = serde_json::from_value(manifest_val).unwrap();
    let commitment = manifest
        .to_commitment(&"b".repeat(64))
        .expect("build zero-prose commitment");
    assert_eq!(commitment.schema, HOLDOUT_COMMITMENT_SCHEMA);
    assert_eq!(commitment.entry_count, 1);
    let commitment_json = serde_json::to_string(&commitment).unwrap();
    assert!(!commitment_json.contains("あいうえおです"));
    assert!(!commitment_json.contains("Transfer alpha greeting"));

    let wall = manifest.to_holdout_wall().expect("build HoldoutWall");
    assert_eq!(wall.len(), 1);
    assert!(wall.contains_leak(
        &kg_corpus::SentenceId::new("other:id"),
        &canonical_content_hash("  あいうえおです。  ")
    ));

    let text_out = run_kg(&["audit", "--holdouts", "--format", "text"]);
    assert!(
        text_out.status.success(),
        "text audit failed: {}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let stdout = String::from_utf8(text_out.stdout).unwrap();
    assert!(stdout.contains("Kotogram Holdout Manifest Audit"));
    assert!(stdout.contains("scaffold_empty                 : true"));
    assert!(stdout.contains("authored_holdouts              : 0"));
}

#[test]
fn holdout_audit_intersects_covered_lps_guards_empty_expected_and_catches_reading_collisions() {
    let tmp = TempDir::new().unwrap();
    let (staged_dir, pack_path) = compile_synth_pack(tmp.path());

    // 1. When obligations are absent (`expected_lps` is empty), `rubric_eligible` must be false
    //    and `covered_lp_count` must be 0 even if manifest has entries and `rubric_eligible: true`.
    let digest = "a".repeat(64);
    let no_ob_manifest = make_manifest(
        "v1.0.0",
        Some(&digest),
        true,
        vec![make_holdout_entry(
            "holdout:lp:gram.synth.alpha:01",
            "lp:gram.synth.alpha",
            "grammar",
            "transfer",
            "あいうえおです。",
            "Transfer alpha expression",
            &[],
        )],
    );
    let no_ob_path = tmp.path().join("no-ob.json");
    write_json(&no_ob_path, &no_ob_manifest);
    let no_ob_report = audit_holdout_manifest(&HoldoutAuditOptions {
        manifest_path: Some(no_ob_path),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(no_ob_report.expected_lp_count, 0);
    assert_eq!(no_ob_report.covered_lp_count, 0);
    assert!(!no_ob_report.rubric_eligible);

    // 2. When `form_b` and `form_c` differ in kanji surface (`japanese`) or English prompt
    //    but share identical normalized `reading`, `rct_form_collisions` must catch it.
    let mut form_b = make_holdout_entry(
        "holdout:lp:gram.synth.alpha:b",
        "lp:gram.synth.alpha",
        "grammar",
        "transfer",
        "日本に行きます。",
        "Going to Japan (form B).",
        &[],
    );
    form_b["form_id"] = json!("form_b");
    form_b["reading"] = json!("にほんにいきます。");

    let mut form_c = make_holdout_entry(
        "holdout:lp:gram.synth.alpha:c",
        "lp:gram.synth.alpha",
        "grammar",
        "transfer",
        "にほんに行きます。",
        "Heading to Japan (form C).",
        &[],
    );
    form_c["form_id"] = json!("form_c");
    form_c["reading"] = json!("にほんにいきます。");

    let rct_manifest = make_manifest("unratified", None, false, vec![form_b, form_c]);
    let rct_path = tmp.path().join("rct-reading-collision.json");
    write_json(&rct_path, &rct_manifest);
    let rct_report = audit_holdout_manifest(&HoldoutAuditOptions {
        manifest_path: Some(rct_path),
        staged_dir: Some(staged_dir),
        pack_path: Some(pack_path),
        ..Default::default()
    })
    .unwrap();
    assert!(!rct_report.passed);
    assert!(
        rct_report
            .rct_form_collisions
            .iter()
            .any(|c| c.contains("holdout:lp:gram.synth.alpha:b")
                && c.contains("holdout:lp:gram.synth.alpha:c")),
        "expected form_b vs form_c reading collision, got {:?}",
        rct_report.rct_form_collisions
    );
}
