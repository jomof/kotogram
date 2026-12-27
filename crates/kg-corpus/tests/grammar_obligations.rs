use kg_contracts::{FixtureKind, HardCapKind, LpKind, SubgateId, ALL_SUBGATE_SPECS};
use kg_corpus::grammar_obligations::{
    audit_morphology_skeleton_coverage, expected_grammar_prefix, is_grammar_kind,
    is_valid_morph_cell_id, load_grammar_obligations_file,
    parse_and_validate_grammar_obligations_json, row2_total_weight_cp,
    scan_grammar_json_for_embedded_payloads, verify_disjoint_strata,
    verify_grammar_repo_refs_on_disk, GrammarCanonicalUnit, GrammarKindCounts,
    GrammarObligationEntry, GrammarObligationViolation, GrammarObligationsManifest,
    GrammarStagingInventorySnapshot, GrammarStratum, GrammarStratumCounts, JlptFiveBandCounts,
    LegacyCrosswalkAccountability, MorphologySkeletonCoverage, StagedPackRef, StratificationRule,
    GRAMMAR_OBLIGATIONS_SCHEMA, LEGACY_CROSSWALK_G_SCHEMA, MORPH_GRID_SECTIONS_COUNT,
    MORPH_GRID_SPEC_REF, MORPH_SKELETON_FAMILY_COUNT, MORPH_SKELETON_ROW2_GRAMMAR_CELLS,
    MORPH_SKELETON_ROW2_GRAMMAR_LPS, MORPH_SKELETON_ROW3_ORTHOGRAPHY_CELLS,
    MORPH_SKELETON_ROW3_ORTHOGRAPHY_LPS, MORPH_SKELETON_SCHEMA, MORPH_SKELETON_TOTAL_CELLS,
    MORPH_SKELETON_TOTAL_LPS, STAGED_GRAMMAR_INVENTORY_SCHEMA,
};
use kg_corpus::obligations::{
    is_vocab_kind, load_vocab_obligations_file, BandStatus, ClearanceStatus, DistributionMode,
    EditionStatus, ExpansionExclusionCategory, ExpansionRegister, ExpansionRegisterItem,
    LineageOrigin, LineageStatus, LpDomain, ObligationBand, ObligationLineage, SourceRightsRef,
};
use kg_corpus::CorpusError;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

fn sample_sha256(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn cleared_offline_card(card_id: &str, file: &str, license: &str) -> SourceRightsRef {
    SourceRightsRef {
        card_id: card_id.to_string(),
        data_card_ref: format!("docs/data-cards/{file}"),
        data_card_sha256: Some(sample_sha256('a')),
        license: license.to_string(),
        distribution_mode: DistributionMode::OfflineReferenceOnly,
        mit_repo_redistributable: false,
        clearance_status: ClearanceStatus::Cleared,
        snapshot_version: Some("2026-12-27".to_string()),
        source_sha256: Some(sample_sha256('b')),
        rights_notes: None,
    }
}

fn make_entry(
    lp_id: &str,
    slug: &str,
    kind: LpKind,
    band: ObligationBand,
) -> GrammarObligationEntry {
    GrammarObligationEntry {
        lp_id: lp_id.to_string(),
        slug: slug.to_string(),
        domain: LpDomain::Grammar,
        kind,
        fixture_kind: FixtureKind::Production,
        estimated_jlpt_band: band,
        band_status: if band == ObligationBand::Unestimated {
            BandStatus::Unestimated
        } else {
            BandStatus::Verified
        },
        stratum: GrammarStratum::from_band(band),
        morphology_refs: BTreeSet::new(),
        morph_skeleton_lp_id: None,
        morph_family: None,
        legacy_source_sha256s: BTreeSet::new(),
        candidate_g_family_id: None,
        is_tail: false,
        register_tags: BTreeSet::from(["unmarked".to_string()]),
        lineage: ObligationLineage::default(),
    }
}

fn build_manifest(
    obligations: Vec<GrammarObligationEntry>,
    ratified: bool,
) -> GrammarObligationsManifest {
    let mut stratum_counts = GrammarStratumCounts::default();
    let mut kind_counts = GrammarKindCounts::default();
    let mut skeleton_lps = BTreeSet::new();
    let mut morph_cells = BTreeSet::new();
    let mut legacy_shas = BTreeSet::new();

    for e in &obligations {
        match e.stratum {
            GrammarStratum::N5 => stratum_counts.n5 += 1,
            GrammarStratum::N4 => stratum_counts.n4 += 1,
            GrammarStratum::N3 => stratum_counts.n3 += 1,
            GrammarStratum::N2 => stratum_counts.n2 += 1,
            GrammarStratum::N1 => stratum_counts.n1 += 1,
            GrammarStratum::CrossExtra => stratum_counts.cross_extra += 1,
        }
        stratum_counts.total_g += 1;
        match e.kind {
            LpKind::Grammar => kind_counts.grammar += 1,
            LpKind::MorphologyRule => kind_counts.morphology_rule += 1,
            LpKind::LexicalException => kind_counts.lexical_exception += 1,
            LpKind::RegisterChoice => kind_counts.register_choice += 1,
            LpKind::Discourse => kind_counts.discourse += 1,
            _ => {}
        }
        if let Some(sk) = &e.morph_skeleton_lp_id {
            skeleton_lps.insert(sk.clone());
        }
        for c in &e.morphology_refs {
            morph_cells.insert(c.clone());
        }
        for s in &e.legacy_source_sha256s {
            legacy_shas.insert(s.clone());
        }
    }

    let covered_lps = skeleton_lps.len() as u64;
    let deferred_lps = if ratified {
        MORPH_SKELETON_ROW2_GRAMMAR_LPS - covered_lps
    } else {
        0
    };

    GrammarObligationsManifest {
        schema: GRAMMAR_OBLIGATIONS_SCHEMA.to_string(),
        edition_status: if ratified {
            EditionStatus::Ratified
        } else {
            EditionStatus::Unratified
        },
        edition_id: if ratified {
            "v1.0.0".to_string()
        } else {
            "unratified".to_string()
        },
        edition_digest: ratified.then(|| format!("sha256:{}", sample_sha256('c'))),
        rubric_eligible: ratified,
        canonical_unit: GrammarCanonicalUnit::ProductiveChoiceContrast,
        stratification_rule: StratificationRule::canonical(),
        source_data_cards: vec![cleared_offline_card(
            "jpf-jf-standard-irodori",
            "jf-standard-irodori.md",
            "Copyright-The-Japan-Foundation-NonCommercial",
        )],
        stratum_counts,
        kind_counts,
        morphology_skeleton: MorphologySkeletonCoverage {
            source_schema: MORPH_SKELETON_SCHEMA.to_string(),
            source_skeleton_sha256: sample_sha256('1'),
            morph_grid_spec_ref: MORPH_GRID_SPEC_REF.to_string(),
            morph_grid_spec_sha256: Some(sample_sha256('2')),
            family_count: MORPH_SKELETON_FAMILY_COUNT,
            grid_sections_audited: MORPH_GRID_SECTIONS_COUNT,
            skeleton_total_lps: MORPH_SKELETON_TOTAL_LPS,
            row2_grammar_lps: MORPH_SKELETON_ROW2_GRAMMAR_LPS,
            excluded_row3_orthography_lps: MORPH_SKELETON_ROW3_ORTHOGRAPHY_LPS,
            skeleton_total_cells: MORPH_SKELETON_TOTAL_CELLS,
            row2_grammar_cells: MORPH_SKELETON_ROW2_GRAMMAR_CELLS,
            excluded_row3_orthography_cells: MORPH_SKELETON_ROW3_ORTHOGRAPHY_CELLS,
            covered_row2_lps: covered_lps,
            deferred_row2_lps: deferred_lps,
            covered_row2_cells: morph_cells.len() as u64,
            reconciliation_pending_grammar_lps: if ratified { 0 } else { 14 },
        },
        legacy_crosswalk: LegacyCrosswalkAccountability {
            source_schema: LEGACY_CROSSWALK_G_SCHEMA.to_string(),
            source_crosswalk_sha256: sample_sha256('3'),
            total_legacy_yaml_files: 1374,
            legacy_by_jlpt: JlptFiveBandCounts::legacy_canonical(),
            refined_grammar_files: 825,
            refined_hybrid_g_and_v_files: 434,
            refined_vocab_files: 115,
            candidate_g_family_count: 1185,
            v_crosslink_seed_count: 983,
            near_duplicate_headword_groups: 49,
            near_duplicate_headword_files: 130,
            extra_morphological_overlap_groups: 8,
            planned_splits_genuine: 3,
            planned_splits_register_only: 9,
            planned_md_leads: 25,
            sources_bunpro_jp_url: 1003,
            sources_local_dojg_path: 5,
            sources_unsourced: 366,
            speaker_gender_stereotype_files: 1098,
            linked_legacy_files_in_manifest: legacy_shas.len() as u64,
            committed_disposition_batches: vec![
                "data/dispositions/batch0.json".to_string(),
                "data/dispositions/batch1.json".to_string(),
            ],
            dispositioned_files_accepted: 47,
            dispositioned_files_quarantined: if ratified { 0 } else { 3 },
            dispositioned_files_excluded_approved: 1,
            required_import_total: 1373,
            strict_imported_complete: 0,
        },
        staging_inventory_snapshot: None,
        obligations,
        expansion_register: ExpansionRegister::default(),
    }
}

#[test]
fn committed_grammar_v1_manifest_is_valid_canonical_and_honest() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let manifest_path = repo_root.join("data/obligations/grammar-v1.json");
    let raw = fs::read_to_string(&manifest_path).expect("grammar-v1.json should exist");

    let (manifest, report) =
        load_grammar_obligations_file(&manifest_path).expect("grammar-v1.json should validate");
    assert!(report.valid, "violations: {:?}", report.violations);
    assert_eq!(manifest.edition_status, EditionStatus::Unratified);
    assert_eq!(manifest.edition_id, "unratified");
    assert_eq!(manifest.edition_digest, None);
    assert!(!manifest.rubric_eligible);
    assert!(!report.rubric_eligible);
    assert!(manifest.obligations.is_empty());
    assert_eq!(manifest.stratum_counts.total_g, 0);
    assert_eq!(manifest.kind_counts.sum(), Some(0));
    assert_eq!(manifest.morphology_skeleton.skeleton_total_lps, 262);
    assert_eq!(manifest.morphology_skeleton.row2_grammar_lps, 256);
    assert_eq!(
        manifest.morphology_skeleton.excluded_row3_orthography_lps,
        6
    );
    assert_eq!(manifest.morphology_skeleton.covered_row2_lps, 0);
    assert_eq!(manifest.legacy_crosswalk.total_legacy_yaml_files, 1374);
    assert_eq!(manifest.legacy_crosswalk.strict_imported_complete, 0);
    assert!(report
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::ContentEditionUnratified && c.kind.cap() == 89));

    let canonical = manifest
        .to_canonical_json_pretty()
        .expect("canonical serialization");
    assert_eq!(
        raw, canonical,
        "grammar-v1.json must stay canonically sorted"
    );

    let disk_violations = verify_grammar_repo_refs_on_disk(&manifest, &repo_root);
    assert!(
        disk_violations.is_empty(),
        "repo ref disk verification failed: {disk_violations:?}"
    );
}

#[test]
fn committed_grammar_v1_snapshot_matches_live_staged_graphs_and_vocab_boundary() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (grammar, _) =
        load_grammar_obligations_file(&repo_root.join("data/obligations/grammar-v1.json"))
            .expect("grammar-v1.json loads");
    let (vocab, _) = load_vocab_obligations_file(&repo_root.join("data/obligations/vocab-v1.json"))
        .expect("vocab-v1.json loads");
    let snap = grammar
        .staging_inventory_snapshot
        .as_ref()
        .expect("staging_inventory_snapshot present");
    assert_eq!(snap.rubric_points, 0);

    let mut staged_packs: Vec<String> = fs::read_dir(repo_root.join("data/staged"))
        .expect("data/staged dir exists")
        .filter_map(|entry| {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            (path.is_dir() && path.join("lp-graph.json").is_file())
                .then(|| entry.file_name().to_string_lossy().into_owned())
        })
        .collect();
    staged_packs.sort();
    assert_eq!(staged_packs.len(), 17);
    let snap_pack_ids: Vec<&str> = snap.packs.iter().map(|p| p.pack_id.as_str()).collect();
    assert_eq!(
        snap_pack_ids,
        staged_packs.iter().map(String::as_str).collect::<Vec<_>>()
    );

    let mut unique_nodes = BTreeMap::<String, (String, String, String)>::new();
    let mut raw_total = 0u64;
    let mut nodes_with_morph = BTreeSet::new();
    let mut unique_cells = BTreeSet::new();
    let mut unique_legacy_shas = BTreeSet::new();
    let mut baseline_3pack_vocab = BTreeSet::new();
    let mut baseline_3pack_discourse = BTreeSet::new();

    for pack in &staged_packs {
        let path = repo_root.join(format!("data/staged/{pack}/lp-graph.json"));
        let bytes = fs::read(&path).expect("staged lp-graph exists");
        let sha = kg_contracts::sha256_hex(&bytes);
        let parsed: serde_json::Value = serde_json::from_slice(&bytes).expect("valid JSON");
        let nodes = parsed["nodes"].as_object().expect("nodes map");
        let in_initial_3packs = matches!(pack.as_str(), "batch0" | "batch1" | "p1");

        let mut p_gram = 0u64;
        let mut p_vocab = 0u64;
        for (id, node) in nodes {
            raw_total += 1;
            let dom = node["domain"].as_str().expect("domain");
            let kind_str = node["kind"].as_str().expect("kind");
            let band_str = node["band"].as_str().expect("band");
            let meta = (dom.to_string(), kind_str.to_string(), band_str.to_string());
            if let Some(prev) = unique_nodes.insert(id.clone(), meta.clone()) {
                assert_eq!(prev, meta, "conflicting cross-pack metadata for {id}");
            }
            if dom == "grammar" {
                p_gram += 1;
                if in_initial_3packs && kind_str == "discourse" {
                    baseline_3pack_discourse.insert(id.clone());
                }
                if let Some(arr) = node.get("morphology_refs").and_then(|v| v.as_array()) {
                    if !arr.is_empty() {
                        nodes_with_morph.insert(id.clone());
                        for c in arr {
                            let cs = c.as_str().expect("cell str");
                            assert!(is_valid_morph_cell_id(cs), "invalid staged cell {cs}");
                            unique_cells.insert(cs.to_string());
                        }
                    }
                }
                if let Some(lsha) = node
                    .get("source_provenance")
                    .and_then(|v| v.get("legacy_sha256"))
                    .and_then(|v| v.as_str())
                {
                    unique_legacy_shas.insert(lsha.to_string());
                }
            } else {
                assert_eq!(dom, "vocab", "unexpected staged domain {dom} for {id}");
                p_vocab += 1;
                if in_initial_3packs {
                    baseline_3pack_vocab.insert(id.clone());
                }
            }
        }
        let pack_ref = snap
            .packs
            .iter()
            .find(|p| p.pack_id == *pack)
            .expect("pack ref present");
        assert_eq!(pack_ref.lp_graph_sha256, sha);
        assert_eq!(pack_ref.total_nodes, nodes.len() as u64);
        assert_eq!(pack_ref.grammar_domain_nodes, p_gram);
        assert_eq!(pack_ref.vocab_domain_nodes, p_vocab);
    }

    let mut grammar_total = 0u64;
    let mut vocab_total = 0u64;
    let mut kinds = BTreeMap::<String, u64>::new();
    let mut strata = BTreeMap::<&'static str, u64>::new();
    let mut pending_reconciliation = 0u64;

    for (id, (dom, kind_str, band_str)) in &unique_nodes {
        if dom == "grammar" {
            grammar_total += 1;
            *kinds.entry(kind_str.clone()).or_default() += 1;
            let stratum_key = match band_str.as_str() {
                "n5" => "n5",
                "n4" => "n4",
                "n3" => "n3",
                "n2" => "n2",
                "n1" => "n1",
                "cross" | "unbanded" | "unestimated" => "cross_extra",
                other => panic!("unexpected staged grammar band {other} for {id}"),
            };
            *strata.entry(stratum_key).or_default() += 1;
            let segs: Vec<&str> = id.split('.').collect();
            let expected_pref = match kind_str.as_str() {
                "grammar" => "lp:gram",
                "morphology_rule" => "lp:morph",
                "lexical_exception" => "lp:exc",
                "register_choice" => "lp:reg",
                "discourse" => "lp:disc",
                other => panic!("unexpected staged grammar kind {other} for {id}"),
            };
            if segs.len() != 3 || segs[0] != expected_pref {
                pending_reconciliation += 1;
            }
        } else {
            assert!(
                matches!(
                    kind_str.as_str(),
                    "lexeme_sense" | "collocation" | "orthography"
                ),
                "unexpected staged vocab kind {kind_str} for {id}"
            );
            vocab_total += 1;
        }
    }

    assert_eq!(snap.unique_total_nodes, unique_nodes.len() as u64);
    assert_eq!(
        snap.cross_pack_overlap_nodes,
        raw_total - unique_nodes.len() as u64
    );
    assert_eq!(snap.grammar_domain_total, grammar_total);
    assert_eq!(snap.excluded_vocab_row3_total, vocab_total);
    assert_eq!(
        snap.grammar_by_kind.grammar,
        *kinds.get("grammar").unwrap_or(&0)
    );
    assert_eq!(
        snap.grammar_by_kind.morphology_rule,
        *kinds.get("morphology_rule").unwrap_or(&0)
    );
    assert_eq!(
        snap.grammar_by_kind.lexical_exception,
        *kinds.get("lexical_exception").unwrap_or(&0)
    );
    assert_eq!(
        snap.grammar_by_kind.register_choice,
        *kinds.get("register_choice").unwrap_or(&0)
    );
    assert_eq!(
        snap.grammar_by_kind.discourse,
        *kinds.get("discourse").unwrap_or(&0)
    );
    assert_eq!(snap.grammar_by_stratum.n5, *strata.get("n5").unwrap_or(&0));
    assert_eq!(snap.grammar_by_stratum.n4, *strata.get("n4").unwrap_or(&0));
    assert_eq!(snap.grammar_by_stratum.n3, *strata.get("n3").unwrap_or(&0));
    assert_eq!(snap.grammar_by_stratum.n2, *strata.get("n2").unwrap_or(&0));
    assert_eq!(snap.grammar_by_stratum.n1, *strata.get("n1").unwrap_or(&0));
    assert_eq!(
        snap.grammar_by_stratum.cross_extra,
        *strata.get("cross_extra").unwrap_or(&0)
    );
    assert_eq!(snap.grammar_by_stratum.total_g, grammar_total);
    assert_eq!(
        snap.staged_nodes_with_morph_refs,
        nodes_with_morph.len() as u64
    );
    assert_eq!(snap.staged_unique_morph_cells, unique_cells.len() as u64);
    assert_eq!(
        snap.staged_unique_legacy_sha256s,
        unique_legacy_shas.len() as u64
    );
    assert_eq!(snap.id_reconciliation_pending_count, pending_reconciliation);

    // Live check of `legacy_crosswalk` against all committed `data/dispositions/*.json` manifests.
    let mut disp_batches: Vec<String> = fs::read_dir(repo_root.join("data/dispositions"))
        .expect("data/dispositions dir exists")
        .filter_map(|entry| {
            let entry = entry.expect("dir entry");
            let name = entry.file_name().to_string_lossy().into_owned();
            name.ends_with(".json")
                .then(|| format!("data/dispositions/{name}"))
        })
        .collect();
    disp_batches.sort();
    assert_eq!(
        grammar.legacy_crosswalk.committed_disposition_batches,
        disp_batches
    );
    let mut disp_accepted = 0u64;
    let mut disp_quarantined = 0u64;
    let mut disp_excluded = 0u64;
    let mut disp_strict = 0u64;
    for batch_ref in &disp_batches {
        let raw_batch = fs::read_to_string(repo_root.join(batch_ref)).expect("batch json exists");
        let parsed: serde_json::Value =
            serde_json::from_str(&raw_batch).expect("valid disposition json");
        let summary = &parsed["summary"];
        disp_accepted += summary["audited_dispositions"]
            .as_u64()
            .expect("audited_dispositions");
        disp_quarantined += summary["quarantined"].as_u64().expect("quarantined");
        disp_excluded += summary["excluded_approved"]
            .as_u64()
            .expect("excluded_approved");
        disp_strict += summary["strict_imported_complete"]
            .as_u64()
            .expect("strict_imported_complete");
    }
    assert_eq!(
        grammar.legacy_crosswalk.dispositioned_files_accepted,
        disp_accepted
    );
    assert_eq!(
        grammar.legacy_crosswalk.dispositioned_files_quarantined,
        disp_quarantined
    );
    assert_eq!(
        grammar
            .legacy_crosswalk
            .dispositioned_files_excluded_approved,
        disp_excluded
    );
    assert_eq!(
        grammar.legacy_crosswalk.required_import_total,
        grammar.legacy_crosswalk.total_legacy_yaml_files - disp_excluded
    );
    assert_eq!(
        grammar.legacy_crosswalk.strict_imported_complete,
        disp_strict
    );

    // Cross-row consistency with `data/obligations/vocab-v1.json`.
    // `vocab-v1.json` still pins the initial 3-pack (`batch0`, `batch1`, `p1`) snapshot until
    // Row 3 refreshes to all 17 staged packs; accept either the 3-pack baseline or full 17-pack total.
    let vsnap = vocab
        .staging_inventory_snapshot
        .as_ref()
        .expect("vocab staging snapshot");
    assert!(
        vsnap.repo_staged_vocab_count == baseline_3pack_vocab.len() as u64
            || vsnap.repo_staged_vocab_count == snap.excluded_vocab_row3_total,
        "vocab-v1.json repo_staged_vocab_count ({}) matches neither 3-pack baseline ({}) nor 17-pack total ({})",
        vsnap.repo_staged_vocab_count,
        baseline_3pack_vocab.len(),
        snap.excluded_vocab_row3_total,
    );
    assert!(
        vsnap.repo_staged_discourse_count == baseline_3pack_discourse.len() as u64
            || vsnap.repo_staged_discourse_count == snap.grammar_by_kind.discourse,
        "vocab-v1.json repo_staged_discourse_count ({}) matches neither 3-pack baseline ({}) nor 17-pack total ({})",
        vsnap.repo_staged_discourse_count,
        baseline_3pack_discourse.len(),
        snap.grammar_by_kind.discourse,
    );
    assert!(snap.excluded_vocab_row3_total >= vsnap.repo_staged_vocab_count);
    assert!(snap.grammar_by_kind.discourse >= vsnap.repo_staged_discourse_count);
}

#[test]
fn committed_grammar_v1_schema_is_valid_json() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let schema_path = repo_root.join("data/obligations/grammar-v1.schema.json");
    let raw = fs::read_to_string(&schema_path).expect("grammar-v1.schema.json should exist");
    let parsed: serde_json::Value =
        serde_json::from_str(&raw).expect("grammar-v1.schema.json must parse as JSON");
    assert_eq!(
        parsed["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(
        parsed["properties"]["schema"]["const"],
        GRAMMAR_OBLIGATIONS_SCHEMA
    );
    assert_eq!(
        parsed["additionalProperties"],
        serde_json::Value::Bool(false)
    );
}

#[test]
fn grammar_strata_map_to_all_row2_subgate_ids_summing_to_1200_cp() {
    let mut ids = BTreeSet::new();
    let mut total_cp = 0u64;
    for stratum in GrammarStratum::ALL {
        let id = stratum.subgate_id();
        assert_eq!(id.spec().row_id, 2);
        assert!(!id.spec().allowed_when_unratified);
        assert_eq!(stratum.weight_cp(), 200);
        assert!(ids.insert(id));
        total_cp += id.spec().max_points_cp;
    }
    assert_eq!(ids.len(), 6);
    assert_eq!(total_cp, 1200);
    assert_eq!(row2_total_weight_cp(), 1200);

    // Must exactly equal the Row 2 subgates registered in `kg-contracts`.
    let contract_row2: BTreeSet<SubgateId> = ALL_SUBGATE_SPECS
        .iter()
        .filter(|s| s.row_id == 2)
        .map(|s| s.id)
        .collect();
    assert_eq!(ids, contract_row2);
    assert_eq!(GrammarStratum::N5.subgate_id(), SubgateId::Row2GrammarN5);
    assert_eq!(
        GrammarStratum::CrossExtra.subgate_id(),
        SubgateId::Row2GrammarCrossExtra
    );

    // `is_grammar_kind` and `is_vocab_kind` partition all 8 `LpKind` variants.
    let all_kinds = [
        LpKind::Grammar,
        LpKind::LexemeSense,
        LpKind::MorphologyRule,
        LpKind::LexicalException,
        LpKind::RegisterChoice,
        LpKind::Discourse,
        LpKind::Collocation,
        LpKind::Orthography,
    ];
    for kind in all_kinds {
        assert_ne!(is_grammar_kind(kind), is_vocab_kind(kind));
        assert_eq!(
            expected_grammar_prefix(kind).is_some(),
            is_grammar_kind(kind)
        );
    }
}

#[test]
fn row2_accepts_all_five_grammar_prefixes_including_discourse_and_rejects_row3() {
    let valid_entries = vec![
        make_entry(
            "lp:gram.ni.passive-agent",
            "ni-passive-agent",
            LpKind::Grammar,
            ObligationBand::N4,
        ),
        make_entry(
            "lp:morph.godan-k.plain-past",
            "godan-k-plain-past",
            LpKind::MorphologyRule,
            ObligationBand::N5,
        ),
        make_entry(
            "lp:exc.iku.te-ta-onbin",
            "iku-te-ta-onbin",
            LpKind::LexicalException,
            ObligationBand::N5,
        ),
        make_entry(
            "lp:reg.copula.hyperpolite",
            "copula-hyperpolite",
            LpKind::RegisterChoice,
            ObligationBand::N4,
        ),
        make_entry(
            "lp:disc.tokoro-wo.apologetic-preface",
            "tokoro-wo-apologetic",
            LpKind::Discourse,
            ObligationBand::N2,
        ),
        make_entry(
            "lp:gram.aux-chain.multi-layer",
            "aux-chain-multi-layer",
            LpKind::Grammar,
            ObligationBand::Cross,
        ),
        make_entry(
            "lp:disc.zero-anaphora.pro-drop",
            "zero-anaphora-pro-drop",
            LpKind::Discourse,
            ObligationBand::Unbanded,
        ),
    ];
    let ok_manifest = build_manifest(valid_entries, true);
    let ok_rep = ok_manifest.validate();
    assert!(ok_rep.valid, "violations: {:?}", ok_rep.violations);
    assert_eq!(ok_manifest.stratum_counts.cross_extra, 2);
    assert_eq!(
        ok_manifest.subgate_denominators()[&SubgateId::Row2GrammarCrossExtra],
        2
    );

    // Reject Row 3 prefixes/kinds, 2-segment IDs, 4-segment IDs, ext:, and prefix/kind mismatches.
    let bad_entries = vec![
        make_entry(
            "lp:lex.mizu.water",
            "mizu-water",
            LpKind::LexemeSense,
            ObligationBand::N5,
        ),
        make_entry(
            "lp:colloc.ki.ga-au",
            "ki-ga-au",
            LpKind::Collocation,
            ObligationBand::N3,
        ),
        make_entry(
            "lp:orth.particle-kana.wa-o-e",
            "particle-kana",
            LpKind::Orthography,
            ObligationBand::N5,
        ),
        make_entry(
            "lp:lex.disguised.grammar",
            "disguised-grammar",
            LpKind::Grammar,
            ObligationBand::N5,
        ),
        make_entry(
            "lp:gram.to-ittemo-kagon-de-wa-nai",
            "two-seg-gram",
            LpKind::Grammar,
            ObligationBand::N1,
        ),
        make_entry(
            "lp:morph.copula.desu.past",
            "four-seg-morph",
            LpKind::MorphologyRule,
            ObligationBand::N5,
        ),
        make_entry(
            "lp:gram.hiite-wa.and-by-extension",
            "hiite-wa",
            LpKind::Discourse,
            ObligationBand::N1,
        ),
        make_entry(
            "ext:scaffold-greeting",
            "ext-greeting",
            LpKind::Grammar,
            ObligationBand::N5,
        ),
    ];
    let mut bad_manifest = build_manifest(bad_entries, false);
    bad_manifest.obligations.push({
        let mut wrong_dom = make_entry(
            "lp:gram.wa.topic",
            "wa-topic",
            LpKind::Grammar,
            ObligationBand::N5,
        );
        wrong_dom.domain = LpDomain::Vocab;
        wrong_dom
    });

    let rep = bad_manifest.validate();
    assert!(!rep.valid);
    for row3_id in [
        "lp:lex.mizu.water",
        "lp:colloc.ki.ga-au",
        "lp:orth.particle-kana.wa-o-e",
        "lp:lex.disguised.grammar",
        "lp:gram.wa.topic",
    ] {
        assert!(
            rep.violations.iter().any(|v| matches!(
                v,
                GrammarObligationViolation::Row3BoundaryViolation { lp_id, .. } if lp_id == row3_id
            )),
            "expected Row3BoundaryViolation for {row3_id}, got {:?}",
            rep.violations
        );
    }
    for invalid_id in [
        "lp:gram.to-ittemo-kagon-de-wa-nai",
        "lp:morph.copula.desu.past",
        "ext:scaffold-greeting",
    ] {
        assert!(rep.violations.iter().any(|v| matches!(
            v,
            GrammarObligationViolation::InvalidLpId { lp_id, .. } if lp_id == invalid_id
        )));
    }
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::LpPrefixKindMismatch {
            lp_id,
            expected_prefix,
            ..
        } if lp_id == "lp:gram.hiite-wa.and-by-extension" && expected_prefix == "lp:disc."
    )));
}

#[test]
fn unratified_and_ratified_edition_guards_fail_closed() {
    let entry = make_entry(
        "lp:gram.wa.topic",
        "wa-topic",
        LpKind::Grammar,
        ObligationBand::N5,
    );
    let mut unrat = build_manifest(vec![entry.clone()], false);
    unrat.rubric_eligible = true;
    unrat.edition_digest = Some(sample_sha256('e'));
    unrat.edition_id = "v1.0.0".to_string();
    unrat.legacy_crosswalk.strict_imported_complete = 1;
    let rep = unrat.validate();
    assert!(!rep.valid);
    assert!(!rep.rubric_eligible);
    assert!(rep
        .violations
        .contains(&GrammarObligationViolation::UnratifiedClaimsRubricEligibility));
    assert!(rep
        .violations
        .contains(&GrammarObligationViolation::UnratifiedHasEditionDigest));
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::EditionStatusIdMismatch {
            status: EditionStatus::Unratified,
            ..
        }
    )));
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::LegacyCrosswalkMismatch { .. }
    )));

    // `unratified-smoke` cannot masquerade as `Ratified`.
    let mut sneaky = build_manifest(vec![entry.clone()], true);
    sneaky.edition_id = "unratified-smoke".to_string();
    assert!(sneaky.validate().violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::EditionStatusIdMismatch {
            status: EditionStatus::Ratified,
            ..
        }
    )));

    // Ratified rejects empty obligations, missing digest, missing cards, unestimated band.
    let mut empty_rat = build_manifest(vec![], true);
    empty_rat.edition_digest = None;
    empty_rat.source_data_cards.clear();
    let empty_rep = empty_rat.validate();
    assert!(empty_rep
        .violations
        .contains(&GrammarObligationViolation::EmptyObligationsForRatified));
    assert!(empty_rep
        .violations
        .contains(&GrammarObligationViolation::MissingEditionDigestForRatified));
    assert!(empty_rep
        .violations
        .contains(&GrammarObligationViolation::MissingSourceDataCardsForRatified));

    let unest = make_entry(
        "lp:gram.foo.bar",
        "foo-bar",
        LpKind::Grammar,
        ObligationBand::Unestimated,
    );
    let unest_rat = build_manifest(vec![unest], true);
    assert!(unest_rat.validate().violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::UnestimatedBandInRatifiedEdition { lp_id } if lp_id == "lp:gram.foo.bar"
    )));

    // Pending blind-sample audit raises `cap 99`.
    let ok_rat = build_manifest(vec![entry], true);
    assert!(ok_rat
        .active_caps(Some(false))
        .iter()
        .any(|c| c.kind == HardCapKind::PendingBlindSampleAudit && c.kind.cap() == 99));
    assert!(ok_rat.active_caps(Some(true)).is_empty());
}

#[test]
fn duplicates_strata_counts_and_disjoint_cover_are_enforced() {
    let e1 = make_entry(
        "lp:gram.wa.topic",
        "wa-topic",
        LpKind::Grammar,
        ObligationBand::N5,
    );
    let e2 = make_entry(
        "lp:gram.ga.subject",
        "ga-subject",
        LpKind::Grammar,
        ObligationBand::N5,
    );
    let mut manifest = build_manifest(vec![e1.clone(), e2.clone()], false);
    manifest.obligations.push(e1.clone());
    manifest.obligations[1].stratum = GrammarStratum::N4;
    let rep = manifest.validate();
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::DuplicateLpId { lp_id } if lp_id == "lp:gram.wa.topic"
    )));
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::DuplicateSlug { slug } if slug == "wa-topic"
    )));
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::StratumBandMismatch { lp_id, expected: GrammarStratum::N5, actual: GrammarStratum::N4, .. }
            if lp_id == "lp:gram.ga.subject"
    )));
    assert!(rep
        .violations
        .iter()
        .any(|v| matches!(v, GrammarObligationViolation::StratumCountMismatch { .. })));
    assert!(rep
        .violations
        .iter()
        .any(|v| matches!(v, GrammarObligationViolation::KindCountMismatch { .. })));

    let universe: BTreeSet<String> = ["lp:gram.a.one", "lp:gram.b.two", "lp:gram.c.three"]
        .into_iter()
        .map(str::to_string)
        .collect();
    let mut buckets = BTreeMap::new();
    buckets.insert(
        GrammarStratum::N5,
        vec![
            "lp:gram.a.one".to_string(),
            "lp:gram.extra.four".to_string(),
        ],
    );
    buckets.insert(GrammarStratum::N4, vec!["lp:gram.a.one".to_string()]);
    let v = verify_disjoint_strata(&universe, &buckets);
    assert!(v.iter().any(|x| matches!(
        x,
        GrammarObligationViolation::DoubleCountedLpId { lp_id, .. } if lp_id == "lp:gram.a.one"
    )));
    assert!(v.iter().any(|x| matches!(
        x,
        GrammarObligationViolation::MissingLpIdFromPartition { lp_id } if lp_id == "lp:gram.b.two"
    )));
    assert!(v.iter().any(|x| matches!(
        x,
        GrammarObligationViolation::UnknownLpIdInPartition { lp_id, .. } if lp_id == "lp:gram.extra.four"
    )));
}

#[test]
fn morphology_skeleton_and_legacy_crosswalk_accountability_guards() {
    let mut e1 = make_entry(
        "lp:reg.rareru.honorific",
        "rareru-honorific",
        LpKind::RegisterChoice,
        ObligationBand::N4,
    );
    // 2-segment source ID is permitted strictly as provenance pointer to the skeleton.
    e1.morph_skeleton_lp_id = Some("lp:morph.honorific-rareru".to_string());
    e1.morph_family = Some("rareru_split".to_string());
    e1.morphology_refs
        .insert("morph:ichidan:honorific".to_string());
    e1.morphology_refs
        .insert("morph:copula:da:attr_noun".to_string());
    e1.legacy_source_sha256s.insert(sample_sha256('7'));
    e1.candidate_g_family_id = Some("gfam:60d5a1435ebf".to_string());

    let mut manifest = build_manifest(vec![e1.clone()], true);
    assert!(
        manifest.validate().valid,
        "{:?}",
        manifest.validate().violations
    );

    // Audit against explicit required sets.
    let req_lps = BTreeSet::from([
        "lp:morph.honorific-rareru".to_string(),
        "lp:morph.dict.godan".to_string(),
    ]);
    let req_cells = BTreeSet::from([
        "morph:ichidan:honorific".to_string(),
        "morph:godan:dict".to_string(),
    ]);
    let audit = audit_morphology_skeleton_coverage(&manifest, &req_lps, &req_cells);
    assert_eq!(audit.covered_lp_ids.len(), 1);
    assert!(audit.missing_lp_ids.contains("lp:morph.dict.godan"));
    assert!(audit.unknown_cells.contains("morph:copula:da:attr_noun"));

    // Reject duplicate skeleton claim, Row 3 orthography skeleton claim, invalid cell, and tampered totals.
    let mut e2 = make_entry(
        "lp:morph.rareru.dup",
        "rareru-dup",
        LpKind::MorphologyRule,
        ObligationBand::N4,
    );
    e2.morph_skeleton_lp_id = Some("lp:morph.honorific-rareru".to_string());
    e2.morphology_refs.insert("bad-cell".to_string());
    let mut e3 = make_entry(
        "lp:gram.orth.sneak",
        "orth-sneak",
        LpKind::Grammar,
        ObligationBand::N5,
    );
    e3.morph_skeleton_lp_id = Some("lp:orth.particle-kana.wa-o-e".to_string());
    let mut bad = build_manifest(vec![e1, e2, e3], true);
    bad.morphology_skeleton.deferred_row2_lps = 0; // silent drop in ratified edition
    bad.morphology_skeleton.reconciliation_pending_grammar_lps = 2;
    bad.legacy_crosswalk.refined_vocab_files += 1;
    bad.legacy_crosswalk
        .committed_disposition_batches
        .push("../escape.json".to_string());
    let rep = bad.validate();
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::DuplicateMorphSkeletonLpClaim { skeleton_lp_id, .. }
            if skeleton_lp_id == "lp:morph.honorific-rareru"
    )));
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::InvalidMorphCellRef { cell_id, .. } if cell_id == "bad-cell"
    )));
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::Row3BoundaryViolation { lp_id, .. } if lp_id == "lp:gram.orth.sneak"
    )));
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::MorphSkeletonCoverageMismatch { .. }
    )));
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::LegacyCrosswalkMismatch { .. }
    )));
    assert!(rep
        .violations
        .iter()
        .any(|v| matches!(v, GrammarObligationViolation::InvalidRepoRef { .. })));

    // Stratification rule tamper & staging snapshot rubric_points != 0.
    manifest.stratification_rule.total_points_cp = 1500;
    manifest.staging_inventory_snapshot = Some(GrammarStagingInventorySnapshot {
        source_schema: STAGED_GRAMMAR_INVENTORY_SCHEMA.to_string(),
        rubric_points: 1,
        packs: vec![StagedPackRef {
            pack_id: "batch0".to_string(),
            lp_graph_ref: "data/staged/batch0/lp-graph.json".to_string(),
            lp_graph_sha256: sample_sha256('9'),
            total_nodes: 1,
            grammar_domain_nodes: 1,
            vocab_domain_nodes: 0,
        }],
        unique_total_nodes: 1,
        cross_pack_overlap_nodes: 0,
        grammar_domain_total: 1,
        grammar_by_kind: GrammarKindCounts {
            grammar: 1,
            ..Default::default()
        },
        grammar_by_stratum: GrammarStratumCounts {
            n5: 1,
            total_g: 1,
            ..Default::default()
        },
        excluded_vocab_row3_total: 0,
        overlap_with_morph_skeleton_lps: 0,
        staged_nodes_with_morph_refs: 0,
        staged_unique_morph_cells: 0,
        staged_unique_legacy_sha256s: 0,
        id_reconciliation_pending_count: 0,
        note: "tampered".to_string(),
    });
    let tamper_rep = manifest.validate();
    assert!(tamper_rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::InvalidStratificationRule { .. }
    )));
    assert!(tamper_rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::InvalidStagingInventorySnapshot { .. }
    )));
}

#[test]
fn rights_payload_gender_tag_lineage_and_duplicate_key_guards() {
    let entry = make_entry(
        "lp:gram.wa.topic",
        "wa-topic",
        LpKind::Grammar,
        ObligationBand::N5,
    );
    let mut manifest = build_manifest(vec![entry.clone()], false);

    // Restricted card marked `mit_distributable` triggers cap 59.
    for restricted in [
        "jpf-jf-standard-irodori",
        "bunpro-jp",
        "dojg",
        "ninjal-cejc",
    ] {
        manifest.source_data_cards = vec![SourceRightsRef {
            card_id: restricted.to_string(),
            data_card_ref: "docs/data-cards/jf-standard-irodori.md".to_string(),
            data_card_sha256: None,
            license: "MIT".to_string(),
            distribution_mode: DistributionMode::MitDistributable,
            mit_repo_redistributable: true,
            clearance_status: ClearanceStatus::Cleared,
            snapshot_version: None,
            source_sha256: None,
            rights_notes: None,
        }];
        let rep = manifest.validate();
        assert!(rep.violations.iter().any(|v| matches!(
            v,
            GrammarObligationViolation::RestrictedSourceMarkedMitDistributable { card_id }
                if card_id == restricted
        )));
        assert!(rep
            .active_caps
            .iter()
            .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));
    }

    // Permissive `Apache-2.0` on a non-restricted card is accepted.
    let mut perm = build_manifest(vec![entry.clone()], true);
    perm.source_data_cards = vec![SourceRightsRef {
        card_id: "worksapp-sudachidict".to_string(),
        data_card_ref: "docs/data-cards/sudachidict.md".to_string(),
        data_card_sha256: None,
        license: "Apache-2.0".to_string(),
        distribution_mode: DistributionMode::MitDistributable,
        mit_repo_redistributable: true,
        clearance_status: ClearanceStatus::Cleared,
        snapshot_version: Some("20241021".to_string()),
        source_sha256: Some(sample_sha256('f')),
        rights_notes: None,
    }];
    assert!(perm.validate().valid);

    // Forbidden payload keys (both Row 3 shared and Row 2 extra) are rejected before deserialization.
    let base_json = build_manifest(vec![entry.clone()], false)
        .to_canonical_json_pretty()
        .unwrap();
    for key in [
        "legacy_yaml",
        "matcher",
        "jmdict_gloss",
        "speaker_gender",
        "irodori_dialogue",
        "writeup",
    ] {
        let mut val: serde_json::Value = serde_json::from_str(&base_json).unwrap();
        val["obligations"][0]
            .as_object_mut()
            .unwrap()
            .insert(key.to_string(), serde_json::json!("x"));
        assert!(scan_grammar_json_for_embedded_payloads(&val)
            .iter()
            .any(|v| matches!(
                v,
                GrammarObligationViolation::EmbeddedRawPayloadField { key: k, .. } if k == key
            )));
        assert!(matches!(
            parse_and_validate_grammar_obligations_json(&val.to_string()),
            Err(CorpusError::GrammarObligationsInvalid { .. })
        ));
    }

    // XML/YAML dump marker in scalar note triggers cap 59.
    let mut xml = build_manifest(vec![entry.clone()], false);
    xml.source_data_cards[0].rights_notes = Some("bad ```yaml block".to_string());
    let xml_rep = xml.validate();
    assert!(xml_rep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::EmbeddedRawPayloadContent { .. }
    )));
    assert!(xml_rep
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo));

    // Forbidden register tag, inactive lineage, expansion register overlap, symbolic fixture mismatch.
    let mut bad = build_manifest(vec![entry], true);
    bad.obligations[0]
        .register_tags
        .insert("female_only".to_string());
    bad.obligations[0].fixture_kind = FixtureKind::SymbolicFixture;
    bad.obligations[0].lineage = ObligationLineage {
        origin: LineageOrigin::SplitFrom,
        status: LineageStatus::Retired,
        parents: BTreeSet::new(),
        superseded_by: BTreeSet::new(),
        retired_reason: None,
    };
    bad.expansion_register.items.push(ExpansionRegisterItem {
        lp_id: "lp:gram.wa.topic".to_string(),
        category: ExpansionExclusionCategory::ArchaicHistorical,
        reason_tag: "overlap".to_string(),
    });
    let brep = bad.validate();
    assert!(brep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::ForbiddenRegisterTag { tag, .. } if tag == "female_only"
    )));
    assert!(brep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::SymbolicFixtureInRatifiedEdition { .. }
    )));
    assert!(brep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::SymbolicPrefixFixtureKindMismatch { .. }
    )));
    assert!(brep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::InactiveObligationInDenominator { .. }
    )));
    assert!(brep
        .violations
        .iter()
        .any(|v| matches!(v, GrammarObligationViolation::InvalidLineage { .. })));
    assert!(brep.violations.iter().any(|v| matches!(
        v,
        GrammarObligationViolation::ObligationInExpansionRegister { .. }
    )));

    // Duplicate JSON object key rejected by strict serde deserialization.
    let dup_raw = base_json.replacen(
        "\"rubric_eligible\": false,",
        "\"rubric_eligible\": false,\n  \"rubric_eligible\": false,",
        1,
    );
    assert!(matches!(
        parse_and_validate_grammar_obligations_json(&dup_raw),
        Err(CorpusError::PersistenceIntegrityFailed { .. })
    ));
}

#[test]
fn deterministic_serialization_and_digest_are_order_independent() {
    let entries = vec![
        make_entry(
            "lp:gram.a.one",
            "a-one",
            LpKind::Grammar,
            ObligationBand::N5,
        ),
        make_entry(
            "lp:morph.b.two",
            "b-two",
            LpKind::MorphologyRule,
            ObligationBand::N4,
        ),
        make_entry(
            "lp:disc.c.three",
            "c-three",
            LpKind::Discourse,
            ObligationBand::N1,
        ),
    ];
    let mut a = build_manifest(entries, false);
    a.source_data_cards.push(cleared_offline_card(
        "ninjal-bccwj",
        "bccwj.md",
        "Proprietary-NINJAL-Research-Education",
    ));
    a.expansion_register.items.push(ExpansionRegisterItem {
        lp_id: "lp:gram.z.archaic".to_string(),
        category: ExpansionExclusionCategory::ArchaicHistorical,
        reason_tag: "classical".to_string(),
    });
    a.expansion_register.items.push(ExpansionRegisterItem {
        lp_id: "lp:gram.y.dialect".to_string(),
        category: ExpansionExclusionCategory::RegionalDialects,
        reason_tag: "regional".to_string(),
    });

    let mut b = a.clone();
    b.obligations.reverse();
    b.source_data_cards.reverse();
    b.legacy_crosswalk.committed_disposition_batches.reverse();
    b.expansion_register.items.reverse();

    assert_eq!(a.canonical_digest().unwrap(), b.canonical_digest().unwrap());
    assert_eq!(
        a.to_canonical_json_pretty().unwrap(),
        b.to_canonical_json_pretty().unwrap()
    );

    let json = a.to_canonical_json_pretty().unwrap();
    let (parsed, rep) = parse_and_validate_grammar_obligations_json(&json).unwrap();
    assert!(rep.valid);
    assert_eq!(parsed, a.canonicalized());
}
