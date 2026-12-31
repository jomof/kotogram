use kg_contracts::{FixtureKind, HardCapKind, LpKind, SubgateId};
use kg_corpus::grammar_obligations::load_grammar_obligations_file;
use kg_corpus::obligations::{
    load_vocab_obligations_file, parse_and_validate_vocab_obligations_json, partition_vocab,
    partition_vocab_with_rule, scan_json_for_embedded_payloads, verify_disjoint_buckets,
    verify_source_data_cards_on_disk, BandStatus, BlendWeights, CanonicalUnit, ClearanceStatus,
    DistributionMode, EditionStatus, ExpansionRegister, ExpansionRegisterItem, ExternalLexiconRefs,
    FrequencyPipelineMode, FrequencyProvenance, LineageOrigin, LineageStatus, LpDomain,
    MorphKeyRef, ObligationBand, ObligationLineage, ObligationViolation, PartitionInput,
    SourceRightsRef, TierPartitionRule, VocabObligationEntry, VocabObligationsManifest, VocabTier,
    VocabTierCounts, DEFAULT_U_MIN, VOCAB_OBLIGATIONS_SCHEMA,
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
        snapshot_version: Some("2026-12-01".to_string()),
        source_sha256: Some(sample_sha256('b')),
        rights_notes: None,
    }
}

fn make_entry(
    lp_id: &str,
    slug: &str,
    kind: LpKind,
    tier: VocabTier,
    u_freq: Option<f64>,
) -> VocabObligationEntry {
    VocabObligationEntry {
        lp_id: lp_id.to_string(),
        slug: slug.to_string(),
        domain: LpDomain::Vocab,
        kind,
        fixture_kind: FixtureKind::Production,
        pos: if kind == LpKind::Collocation {
            "collocation_mwe".to_string()
        } else {
            "noun".to_string()
        },
        estimated_jlpt_band: ObligationBand::N5,
        band_status: BandStatus::UnverifiedEstimate,
        tier,
        is_tail: tier == VocabTier::UnweightedTail,
        u_freq,
        u_freq_ci: u_freq.map(|u| [(u - 0.005).max(0.0), u + 0.05]),
        sense_ambiguity_k: 1,
        external_refs: ExternalLexiconRefs {
            jmdict_ent_seq: Some(1370260),
            jmdict_sense_index: Some(0),
            sudachi_key: None,
            unidic_key: None,
        },
        register_tags: BTreeSet::from(["unmarked".to_string()]),
        lineage: ObligationLineage::default(),
    }
}

fn build_manifest_from_inputs(
    items: &[(String, LpKind, f64)],
    ratified: bool,
) -> VocabObligationsManifest {
    let inputs: Vec<PartitionInput> = items
        .iter()
        .map(|(id, kind, u)| PartitionInput {
            lp_id: id.clone(),
            kind: *kind,
            u_freq: *u,
        })
        .collect();
    let part = partition_vocab(&inputs).expect("test inputs should partition cleanly");

    let obligations: Vec<VocabObligationEntry> = items
        .iter()
        .enumerate()
        .map(|(i, (id, kind, u))| {
            let assign = &part.assignments[id];
            make_entry(id, &format!("item-{i:03}"), *kind, assign.tier, Some(*u))
        })
        .collect();

    VocabObligationsManifest {
        schema: VOCAB_OBLIGATIONS_SCHEMA.to_string(),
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
        canonical_unit: CanonicalUnit::LexemeSenseReadingUse,
        tier_partition_rule: TierPartitionRule::canonical(),
        frequency_provenance: FrequencyProvenance {
            pipeline_mode: if ratified {
                FrequencyPipelineMode::Ninjal7030
            } else {
                FrequencyPipelineMode::OpenWrittenFallbackProvisional
            },
            blend_weights: Some(BlendWeights {
                spoken: 0.7,
                written: 0.3,
            }),
            sensitivity_grid_complete: ratified,
            utility_artifact_sha256: Some(sample_sha256('d')),
            source_data_cards: vec![cleared_offline_card(
                "edrdg-jmdict",
                "jmdict-edrdg.md",
                "CC-BY-SA-4.0",
            )],
        },
        tier_counts: part.counts,
        staging_inventory_snapshot: None,
        obligations,
        expansion_register: ExpansionRegister::default(),
    }
}

struct LiveStagedVocabCounts {
    pack_ids: Vec<String>,
    vocab_domain_total: u64,
    vocab_authored: u64,
    vocab_owed_canonical: u64,
    vocab_owed_alt_confusable_only: u64,
    vocab_owed_retired_crosswalk_only: u64,
    vocab_lex_count: u64,
    vocab_colloc_count: u64,
    vocab_orth_count: u64,
    excluded_discourse_row2_total: u64,
    excluded_discourse_authored: u64,
    excluded_discourse_owed: u64,
}

fn normalize_staged_lp_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let stripped = trimmed.strip_prefix("ext:").unwrap_or(trimmed);
    let rest = stripped.strip_prefix("lp:")?;
    let (prefix, tail) = rest.split_once('.')?;
    if prefix.is_empty()
        || tail.is_empty()
        || !prefix.bytes().all(|b| b.is_ascii_lowercase())
        || !tail.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
        })
    {
        return None;
    }
    Some(stripped.to_string())
}

fn push_lp_id(set: &mut BTreeSet<String>, value: &serde_json::Value) {
    if let Some(s) = value.as_str().and_then(normalize_staged_lp_id) {
        set.insert(s);
    }
}

fn collect_live_staged_vocab_counts(repo_root: &Path) -> LiveStagedVocabCounts {
    let mut pack_ids: Vec<String> = fs::read_dir(repo_root.join("data/staged"))
        .expect("data/staged dir exists")
        .filter_map(|entry| {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            (path.is_dir()
                && path.join("lp-graph.json").is_file()
                && path.join("content.json").is_file())
            .then(|| entry.file_name().to_string_lossy().into_owned())
        })
        .collect();
    pack_ids.sort();

    let mut authored = BTreeMap::<String, (String, String, String)>::new();
    let mut graph_canon_refs = BTreeSet::<String>::new();
    let mut content_canon_refs = BTreeSet::<String>::new();
    let mut content_alt_refs = BTreeSet::<String>::new();
    let mut content_crosswalk_old_refs = BTreeSet::<String>::new();

    for pack in &pack_ids {
        let graph_val: serde_json::Value = serde_json::from_slice(
            &fs::read(repo_root.join(format!("data/staged/{pack}/lp-graph.json")))
                .expect("lp-graph.json readable"),
        )
        .expect("lp-graph.json valid JSON");
        let content_val: serde_json::Value = serde_json::from_slice(
            &fs::read(repo_root.join(format!("data/staged/{pack}/content.json")))
                .expect("content.json readable"),
        )
        .expect("content.json valid JSON");

        let nodes = graph_val["nodes"].as_object().expect("nodes map");
        let lps = content_val["learning_points"]
            .as_array()
            .expect("learning_points array");

        let graph_ids: BTreeSet<&str> = nodes.keys().map(String::as_str).collect();
        let content_ids: BTreeSet<&str> = lps
            .iter()
            .map(|lp| lp["id"].as_str().expect("lp id"))
            .collect();
        assert_eq!(
            graph_ids, content_ids,
            "graph/content ID mismatch in {pack}"
        );

        for (id, node) in nodes {
            let meta = (
                node["domain"].as_str().expect("domain").to_string(),
                node["kind"].as_str().expect("kind").to_string(),
                node["band"].as_str().expect("band").to_string(),
            );
            if let Some(prev) = authored.insert(id.clone(), meta.clone()) {
                assert_eq!(prev, meta, "conflicting cross-pack metadata for {id}");
            }
            if let Some(prereqs) = node.get("prereqs").and_then(|v| v.as_array()) {
                for grp in prereqs {
                    if let Some(req) = grp.get("required").and_then(|v| v.as_array()) {
                        for item in req {
                            push_lp_id(&mut graph_canon_refs, item);
                        }
                    }
                }
            }
            for field in ["soft_sequence", "co_practice"] {
                if let Some(arr) = node.get(field).and_then(|v| v.as_array()) {
                    for item in arr {
                        push_lp_id(&mut graph_canon_refs, item);
                    }
                }
            }
        }
        if let Some(scaffolds) = graph_val
            .get("external_scaffolds")
            .and_then(|v| v.as_array())
        {
            for item in scaffolds {
                push_lp_id(&mut graph_canon_refs, item);
            }
        }
        if let Some(prompts) = graph_val.get("prompts").and_then(|v| v.as_object()) {
            for prompt in prompts.values() {
                for field in ["anchor_lps", "required_lps", "support_lps"] {
                    if let Some(arr) = prompt.get(field).and_then(|v| v.as_array()) {
                        for item in arr {
                            push_lp_id(&mut graph_canon_refs, item);
                        }
                    }
                }
            }
        }

        for lp in lps {
            if let Some(any_of) = lp
                .get("prereqs")
                .and_then(|v| v.get("any_of"))
                .and_then(|v| v.as_array())
            {
                for grp in any_of {
                    if let Some(all_of) = grp.get("all_of").and_then(|v| v.as_array()) {
                        for item in all_of {
                            push_lp_id(&mut content_canon_refs, item);
                        }
                    }
                }
            }
            if let Some(arr) = lp.get("soft_sequence").and_then(|v| v.as_array()) {
                for item in arr {
                    push_lp_id(&mut content_canon_refs, item);
                }
            }
            if let Some(arr) = lp.get("confusables").and_then(|v| v.as_array()) {
                for item in arr {
                    if item.is_string() {
                        push_lp_id(&mut content_alt_refs, item);
                    } else if let Some(obj) = item.as_object() {
                        if let Some(v) = obj.get("lp").or_else(|| obj.get("target")) {
                            push_lp_id(&mut content_alt_refs, v);
                        }
                    }
                }
            }
            if let Some(arr) = lp.get("contrast_near_misses").and_then(|v| v.as_array()) {
                for nm in arr {
                    for field in ["blame_lp_id", "confused_with"] {
                        if let Some(v) = nm.get(field) {
                            push_lp_id(&mut content_alt_refs, v);
                        }
                    }
                    if let Some(fails) = nm.get("fails_lps").and_then(|v| v.as_array()) {
                        for item in fails {
                            push_lp_id(&mut content_alt_refs, item);
                        }
                    }
                }
            }
            if let Some(rivals) = lp
                .get("production_contrast")
                .and_then(|v| v.get("rivals"))
                .and_then(|v| v.as_array())
            {
                for item in rivals {
                    push_lp_id(&mut content_alt_refs, item);
                }
            }
            if let Some(sentences) = lp.get("sentences").and_then(|v| v.as_array()) {
                for sent in sentences {
                    if let Some(supports) = sent.get("support_lps").and_then(|v| v.as_array()) {
                        for sup in supports {
                            if sup.is_string() {
                                push_lp_id(&mut content_canon_refs, sup);
                            } else if let Some(v) = sup.get("lp") {
                                push_lp_id(&mut content_canon_refs, v);
                            }
                        }
                    }
                    if let Some(slots) = sent.get("slots").and_then(|v| v.as_array()) {
                        for slot in slots {
                            for field in ["lps", "form_lps"] {
                                if let Some(arr) = slot.get(field).and_then(|v| v.as_array()) {
                                    for item in arr {
                                        push_lp_id(&mut content_canon_refs, item);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(alts) = sent.get("valid_alternatives").and_then(|v| v.as_array()) {
                        for alt in alts {
                            for field in ["extra_support_lps", "form_only_lps"] {
                                if let Some(arr) = alt.get(field).and_then(|v| v.as_array()) {
                                    for item in arr {
                                        push_lp_id(&mut content_alt_refs, item);
                                    }
                                }
                            }
                            if let Some(slots) = alt.get("slots").and_then(|v| v.as_array()) {
                                for slot in slots {
                                    for field in ["lps", "form_lps"] {
                                        if let Some(arr) =
                                            slot.get(field).and_then(|v| v.as_array())
                                        {
                                            for item in arr {
                                                push_lp_id(&mut content_alt_refs, item);
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(ev) = alt.get("evidence").and_then(|v| v.as_object()) {
                                for key in ev.keys() {
                                    if let Some(id) = normalize_staged_lp_id(key) {
                                        content_alt_refs.insert(id);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        match content_val.get("id_crosswalk") {
            Some(serde_json::Value::Array(entries)) => {
                for entry in entries {
                    if let Some(v) = entry.get("earlier_name") {
                        push_lp_id(&mut content_crosswalk_old_refs, v);
                    }
                }
            }
            Some(serde_json::Value::Object(map)) => {
                for section in ["renamed", "retagged"] {
                    if let Some(entries) = map.get(section).and_then(|v| v.as_array()) {
                        for entry in entries {
                            if let Some(v) = entry.get("v1") {
                                push_lp_id(&mut content_crosswalk_old_refs, v);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let authored_keys: BTreeSet<String> = authored.keys().cloned().collect();
    let content_unauthored_canon: BTreeSet<String> = content_canon_refs
        .difference(&authored_keys)
        .cloned()
        .collect();
    let graph_unauthored_canon: BTreeSet<String> = graph_canon_refs
        .difference(&authored_keys)
        .cloned()
        .collect();
    assert_eq!(
        content_unauthored_canon, graph_unauthored_canon,
        "content.json and lp-graph.json canonical unauthored refs must match"
    );

    let mut universe = authored_keys;
    universe.extend(content_canon_refs.iter().cloned());
    universe.extend(content_alt_refs.iter().cloned());
    universe.extend(content_crosswalk_old_refs.iter().cloned());

    let mut counts = LiveStagedVocabCounts {
        pack_ids,
        vocab_domain_total: 0,
        vocab_authored: 0,
        vocab_owed_canonical: 0,
        vocab_owed_alt_confusable_only: 0,
        vocab_owed_retired_crosswalk_only: 0,
        vocab_lex_count: 0,
        vocab_colloc_count: 0,
        vocab_orth_count: 0,
        excluded_discourse_row2_total: 0,
        excluded_discourse_authored: 0,
        excluded_discourse_owed: 0,
    };

    for id in universe {
        let classified = if let Some((dom, kind, _)) = authored.get(&id) {
            if dom == "vocab" {
                Some(("vocab", kind.as_str()))
            } else if kind == "discourse" {
                Some(("grammar", "discourse"))
            } else {
                None
            }
        } else if id.starts_with("lp:lex.") {
            Some(("vocab", "lexeme_sense"))
        } else if id.starts_with("lp:colloc.") {
            Some(("vocab", "collocation"))
        } else if id.starts_with("lp:orth.") {
            Some(("vocab", "orthography"))
        } else if id.starts_with("lp:disc.") {
            Some(("grammar", "discourse"))
        } else {
            None
        };

        let Some((dom, kind)) = classified else {
            continue;
        };

        if dom == "vocab" {
            counts.vocab_domain_total += 1;
            match kind {
                "lexeme_sense" => counts.vocab_lex_count += 1,
                "collocation" => counts.vocab_colloc_count += 1,
                "orthography" => counts.vocab_orth_count += 1,
                other => panic!("unexpected staged vocab kind {other} for {id}"),
            }
            if authored.contains_key(&id) {
                counts.vocab_authored += 1;
            } else if content_canon_refs.contains(&id) {
                counts.vocab_owed_canonical += 1;
            } else if content_alt_refs.contains(&id) {
                counts.vocab_owed_alt_confusable_only += 1;
            } else {
                counts.vocab_owed_retired_crosswalk_only += 1;
            }
        } else {
            counts.excluded_discourse_row2_total += 1;
            if authored.contains_key(&id) {
                counts.excluded_discourse_authored += 1;
            } else {
                counts.excluded_discourse_owed += 1;
            }
        }
    }

    counts
}

#[test]
fn committed_vocab_v1_manifest_is_valid_canonical_and_honest() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let manifest_path = repo_root.join("data/obligations/vocab-v1.json");
    let raw = fs::read_to_string(&manifest_path).expect("vocab-v1.json should exist");

    let (manifest, report) =
        load_vocab_obligations_file(&manifest_path).expect("vocab-v1.json should validate");
    assert!(report.valid, "violations: {:?}", report.violations);
    assert_eq!(manifest.edition_status, EditionStatus::Ratified);
    assert_eq!(manifest.edition_id, "v1.1.0");
    assert_eq!(
        manifest.edition_digest.as_deref(),
        Some("ef0bca9739c10f8bc40f6ad9e1697254d0cce3e42b2557c516412178c3c3d334")
    );
    assert!(manifest.rubric_eligible);
    assert!(report.rubric_eligible);
    assert_eq!(manifest.obligations.len(), 3482);
    assert_eq!(manifest.tier_counts.total_v, 3482);
    assert_eq!(manifest.tier_counts.idiom, 1);
    assert!(report.active_caps.is_empty());

    let snap = manifest
        .staging_inventory_snapshot
        .as_ref()
        .expect("staging_inventory_snapshot should be present");
    assert_eq!(snap.rubric_points, 0);
    assert_eq!(
        snap.source_inventory_sha256,
        "37026264ce190a3f3ad54cc9dfec63d62fff63cf53269cc6cfcb0175a4d794a7"
    );

    let live = collect_live_staged_vocab_counts(&repo_root);
    assert_eq!(live.pack_ids.len(), 81);
    assert_eq!(snap.vocab_domain_total, 3774);
    assert_eq!(snap.vocab_domain_total, live.vocab_domain_total);
    assert_eq!(snap.vocab_authored, 1214);
    assert_eq!(snap.vocab_authored, live.vocab_authored);
    assert_eq!(snap.vocab_owed_canonical, 1982);
    assert_eq!(snap.vocab_owed_canonical, live.vocab_owed_canonical);
    assert_eq!(snap.vocab_owed_alt_confusable_only, 537);
    assert_eq!(
        snap.vocab_owed_alt_confusable_only,
        live.vocab_owed_alt_confusable_only
    );
    assert_eq!(snap.vocab_owed_retired_crosswalk_only, 41);
    assert_eq!(
        snap.vocab_owed_retired_crosswalk_only,
        live.vocab_owed_retired_crosswalk_only
    );
    assert_eq!(snap.vocab_lex_count, 3760);
    assert_eq!(snap.vocab_lex_count, live.vocab_lex_count);
    assert_eq!(snap.vocab_colloc_count, 13);
    assert_eq!(snap.vocab_colloc_count, live.vocab_colloc_count);
    assert_eq!(snap.vocab_orth_count, 1);
    assert_eq!(snap.vocab_orth_count, live.vocab_orth_count);
    assert_eq!(snap.excluded_discourse_row2_total, 159);
    assert_eq!(
        snap.excluded_discourse_row2_total,
        live.excluded_discourse_row2_total
    );
    assert_eq!(snap.excluded_discourse_authored, 118);
    assert_eq!(
        snap.excluded_discourse_authored,
        live.excluded_discourse_authored
    );
    assert_eq!(snap.excluded_discourse_owed, 41);
    assert_eq!(snap.excluded_discourse_owed, live.excluded_discourse_owed);
    assert_eq!(snap.repo_staged_vocab_count, 1214);
    assert_eq!(snap.repo_staged_vocab_count, live.vocab_authored);
    assert_eq!(snap.repo_staged_discourse_count, 118);

    assert_eq!(manifest.frequency_provenance.source_data_cards.len(), 5);
    for card in &manifest.frequency_provenance.source_data_cards {
        assert_eq!(card.clearance_status, ClearanceStatus::Cleared);
        assert_eq!(
            card.distribution_mode,
            DistributionMode::PersonalUseCataloged
        );
        assert!(card.source_sha256.is_some());
        assert!(!card.mit_repo_redistributable);
    }
    assert!(manifest
        .expansion_register
        .items
        .iter()
        .any(|item| item.lp_id == "lp:lex.place-name.neko-iwa"));
    assert_eq!(
        snap.repo_staged_discourse_count,
        live.excluded_discourse_authored
    );

    // Cross-row consistency with `data/obligations/grammar-v1.json`.
    let (grammar, _) =
        load_grammar_obligations_file(&repo_root.join("data/obligations/grammar-v1.json"))
            .expect("grammar-v1.json loads");
    let gsnap = grammar
        .staging_inventory_snapshot
        .as_ref()
        .expect("grammar staging_inventory_snapshot present");
    let gsnap_pack_ids: Vec<String> = gsnap.packs.iter().map(|p| p.pack_id.clone()).collect();
    assert_eq!(gsnap_pack_ids, live.pack_ids);
    assert_eq!(
        snap.repo_staged_vocab_count,
        gsnap.excluded_vocab_row3_total
    );
    assert_eq!(snap.vocab_authored, gsnap.excluded_vocab_row3_total);
    assert_eq!(
        snap.repo_staged_discourse_count,
        gsnap.grammar_by_kind.discourse
    );
    assert_eq!(
        snap.excluded_discourse_authored,
        gsnap.grammar_by_kind.discourse
    );

    // Committed file must be strictly canonical JSON.
    let canonical = manifest
        .to_canonical_json_pretty()
        .expect("canonical serialization");
    assert_eq!(raw, canonical, "vocab-v1.json must stay canonically sorted");

    // Every referenced data card must exist on disk with matching SHA-256.
    let disk_violations = verify_source_data_cards_on_disk(&manifest, &repo_root);
    assert!(
        disk_violations.is_empty(),
        "data card disk verification failed: {disk_violations:?}"
    );
}

#[test]
fn committed_vocab_v1_schema_is_valid_json() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let schema_path = repo_root.join("data/obligations/vocab-v1.schema.json");
    let raw = fs::read_to_string(&schema_path).expect("vocab-v1.schema.json should exist");
    let parsed: serde_json::Value =
        serde_json::from_str(&raw).expect("vocab-v1.schema.json must parse as JSON");
    assert_eq!(
        parsed["properties"]["schema"]["const"],
        VOCAB_OBLIGATIONS_SCHEMA
    );
    assert_eq!(
        parsed["additionalProperties"],
        serde_json::Value::Bool(false)
    );
}

#[test]
fn partition_100_lexical_items_matches_exact_15_40_25_20_quantiles() {
    let items: Vec<PartitionInput> = (0..100)
        .map(|i| PartitionInput {
            lp_id: format!("lp:lex.w{i:03}.sense"),
            kind: if i % 10 == 0 {
                LpKind::Orthography
            } else {
                LpKind::LexemeSense
            },
            u_freq: 0.02 + (i as f64) * 0.009,
        })
        .collect();

    let result = partition_vocab(&items).expect("partition succeeds");
    assert_eq!(result.counts.core, 15);
    assert_eq!(result.counts.mid, 40);
    assert_eq!(result.counts.low, 25);
    assert_eq!(result.counts.idiom, 0);
    assert_eq!(result.counts.unweighted_tail, 20);
    assert_eq!(result.counts.total_v, 100);

    // Pairwise disjointness and exact cover.
    let universe: BTreeSet<String> = items.iter().map(|i| i.lp_id.clone()).collect();
    let vec_buckets: BTreeMap<VocabTier, Vec<String>> = result
        .buckets
        .iter()
        .map(|(&t, s)| (t, s.iter().cloned().collect()))
        .collect();
    assert!(verify_disjoint_buckets(&universe, &vec_buckets).is_empty());

    // Monotonicity: core >= mid >= low >= tail.
    let freq_of = |id: &str| items.iter().find(|i| i.lp_id == id).unwrap().u_freq;
    let min_core = result.buckets[&VocabTier::Core]
        .iter()
        .map(|id| freq_of(id))
        .fold(f64::INFINITY, f64::min);
    let max_mid = result.buckets[&VocabTier::Mid]
        .iter()
        .map(|id| freq_of(id))
        .fold(f64::NEG_INFINITY, f64::max);
    let min_mid = result.buckets[&VocabTier::Mid]
        .iter()
        .map(|id| freq_of(id))
        .fold(f64::INFINITY, f64::min);
    let max_low = result.buckets[&VocabTier::Low]
        .iter()
        .map(|id| freq_of(id))
        .fold(f64::NEG_INFINITY, f64::max);
    let min_low = result.buckets[&VocabTier::Low]
        .iter()
        .map(|id| freq_of(id))
        .fold(f64::INFINITY, f64::min);
    let max_tail = result.buckets[&VocabTier::UnweightedTail]
        .iter()
        .map(|id| freq_of(id))
        .fold(f64::NEG_INFINITY, f64::max);

    assert!(min_core > max_mid);
    assert!(min_mid > max_low);
    assert!(min_low > max_tail);
}

#[test]
fn partition_precedence_assigns_rare_collocation_to_tail_before_idiom() {
    let items = vec![
        (
            "lp:lex.a.floor".to_string(),
            LpKind::LexemeSense,
            DEFAULT_U_MIN,
        ),
        ("lp:colloc.b.rare".to_string(), LpKind::Collocation, 0.02),
        ("lp:colloc.c.common".to_string(), LpKind::Collocation, 0.99),
        ("lp:lex.d.s1".to_string(), LpKind::LexemeSense, 0.90),
        ("lp:lex.e.s2".to_string(), LpKind::LexemeSense, 0.80),
        ("lp:lex.f.s3".to_string(), LpKind::LexemeSense, 0.70),
        ("lp:lex.g.s4".to_string(), LpKind::LexemeSense, 0.60),
        ("lp:lex.h.s5".to_string(), LpKind::LexemeSense, 0.50),
        ("lp:lex.i.s6".to_string(), LpKind::LexemeSense, 0.40),
        ("lp:lex.j.s7".to_string(), LpKind::LexemeSense, 0.30),
    ];

    let manifest = build_manifest_from_inputs(&items, true);
    let report = manifest.validate();
    assert!(report.valid, "violations: {:?}", report.violations);
    assert!(report.rubric_eligible);
    assert!(report.active_caps.is_empty());

    let tier_of = |id: &str| {
        manifest
            .obligations
            .iter()
            .find(|e| e.lp_id == id)
            .unwrap()
            .tier
    };
    assert_eq!(tier_of("lp:lex.a.floor"), VocabTier::UnweightedTail);
    assert_eq!(tier_of("lp:colloc.b.rare"), VocabTier::UnweightedTail);
    assert_eq!(tier_of("lp:colloc.c.common"), VocabTier::Idiom);
    assert_eq!(manifest.tier_counts.unweighted_tail, 2);
    assert_eq!(manifest.tier_counts.idiom, 1);
    assert_eq!(manifest.tier_counts.core, 1);
    assert_eq!(manifest.tier_counts.mid, 3);
    assert_eq!(manifest.tier_counts.low, 3);
    assert_eq!(manifest.tier_counts.total_v, 10);

    // Moving the rare collocation into `idiom` must trigger PartitionPrecedenceViolation.
    let mut bad = manifest.clone();
    let entry = bad
        .obligations
        .iter_mut()
        .find(|e| e.lp_id == "lp:colloc.b.rare")
        .unwrap();
    entry.tier = VocabTier::Idiom;
    entry.is_tail = false;
    bad.tier_counts.unweighted_tail -= 1;
    bad.tier_counts.idiom += 1;

    let bad_report = bad.validate();
    assert!(!bad_report.valid);
    assert!(bad_report.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::PartitionPrecedenceViolation {
            lp_id,
            expected: VocabTier::UnweightedTail,
            actual: VocabTier::Idiom,
            ..
        } if lp_id == "lp:colloc.b.rare"
    )));
}

#[test]
fn partition_includes_all_u_min_entries_beyond_20_percent_quota() {
    let mut items = Vec::new();
    for i in 0..4 {
        items.push(PartitionInput {
            lp_id: format!("lp:lex.zero-{i}.sense"),
            kind: LpKind::LexemeSense,
            u_freq: DEFAULT_U_MIN,
        });
    }
    for i in 4..10 {
        items.push(PartitionInput {
            lp_id: format!("lp:lex.hi-{i}.sense"),
            kind: LpKind::LexemeSense,
            u_freq: 0.1 * (i as f64),
        });
    }
    let result = partition_vocab(&items).expect("partition succeeds");
    // 20% of 10 is 2, yet all 4 `u_min` entries must enter `unweighted_tail`.
    assert_eq!(result.counts.unweighted_tail, 4);
    assert_eq!(result.counts.total_v, 10);
    for i in 0..4 {
        let id = format!("lp:lex.zero-{i}.sense");
        assert_eq!(result.assignments[&id].tier, VocabTier::UnweightedTail);
        assert!(result.assignments[&id].is_tail);
    }
}

#[test]
fn partition_handles_heavy_idiom_share_and_small_sets_without_overflow_or_drop() {
    // 10 items: 2 tail + 6 non-tail idioms + 2 remaining lexical items.
    let mut items = vec![
        PartitionInput {
            lp_id: "lp:colloc.c0.s".to_string(),
            kind: LpKind::Collocation,
            u_freq: 0.01,
        },
        PartitionInput {
            lp_id: "lp:colloc.c1.s".to_string(),
            kind: LpKind::Collocation,
            u_freq: 0.02,
        },
    ];
    for i in 2..8 {
        items.push(PartitionInput {
            lp_id: format!("lp:colloc.c{i}.s"),
            kind: LpKind::Collocation,
            u_freq: 0.2 + (i as f64) * 0.05,
        });
    }
    items.push(PartitionInput {
        lp_id: "lp:lex.l0.s".to_string(),
        kind: LpKind::LexemeSense,
        u_freq: 0.9,
    });
    items.push(PartitionInput {
        lp_id: "lp:lex.l1.s".to_string(),
        kind: LpKind::LexemeSense,
        u_freq: 0.5,
    });

    let result = partition_vocab(&items).expect("partition succeeds");
    assert_eq!(result.counts.unweighted_tail, 2);
    assert_eq!(result.counts.idiom, 6);
    assert_eq!(
        result.counts.core + result.counts.mid + result.counts.low,
        2
    );
    assert_eq!(result.counts.total_v, 10);

    // Single-item set gets ceil(0.20 * 1) = 1 tail item, never silently skipped.
    let single = partition_vocab(&[PartitionInput {
        lp_id: "lp:lex.only.one".to_string(),
        kind: LpKind::LexemeSense,
        u_freq: 0.95,
    }])
    .expect("single item");
    assert_eq!(single.counts.unweighted_tail, 1);
    assert_eq!(single.counts.total_v, 1);

    // Custom rule math works and rejects degenerate tail_bps / u_min.
    let custom = TierPartitionRule {
        tail_bps: 5000,
        ..TierPartitionRule::canonical()
    };
    assert_eq!(
        partition_vocab_with_rule(&items, &custom)
            .unwrap()
            .counts
            .unweighted_tail,
        5
    );
    let invalid_rule = TierPartitionRule {
        u_min: 0.0,
        ..TierPartitionRule::canonical()
    };
    assert!(partition_vocab_with_rule(&items, &invalid_rule).is_err());
}

#[test]
fn double_count_and_bucket_cover_violations_are_rejected() {
    let items = vec![
        ("lp:lex.a.one".to_string(), LpKind::LexemeSense, 0.01),
        ("lp:lex.b.two".to_string(), LpKind::LexemeSense, 0.2),
        ("lp:lex.c.three".to_string(), LpKind::LexemeSense, 0.5),
        ("lp:lex.d.four".to_string(), LpKind::LexemeSense, 0.8),
        ("lp:lex.e.five".to_string(), LpKind::LexemeSense, 0.9),
    ];
    let mut manifest = build_manifest_from_inputs(&items, false);

    // Duplicate `lp_id` in obligations.
    let dup = manifest.obligations[0].clone();
    manifest.obligations.push(dup);
    let report = manifest.validate();
    assert!(!report.valid);
    assert!(report.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::DuplicateLpId { lp_id } if lp_id == "lp:lex.a.one"
    )));

    // Inflated tier_counts claiming an entry in both `idiom` and `unweighted_tail`.
    let mut inflated = build_manifest_from_inputs(&items, false);
    inflated.tier_counts.idiom += 1;
    let rep = inflated.validate();
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::TierCountMismatch {
            tier: VocabTier::Idiom,
            declared: 1,
            actual: 0
        }
    )));
    assert!(rep
        .violations
        .iter()
        .any(|v| matches!(v, ObligationViolation::TierTotalMismatch { .. })));

    // `verify_disjoint_buckets` catches cross-tier overlap, missing, and unknown IDs.
    let universe: BTreeSet<String> = ["lp:lex.a.one", "lp:lex.b.two", "lp:lex.c.three"]
        .into_iter()
        .map(str::to_string)
        .collect();
    let mut buckets = BTreeMap::new();
    buckets.insert(
        VocabTier::UnweightedTail,
        vec!["lp:lex.a.one".to_string(), "lp:lex.extra.four".to_string()],
    );
    buckets.insert(VocabTier::Idiom, vec!["lp:lex.a.one".to_string()]);
    let v = verify_disjoint_buckets(&universe, &buckets);
    assert!(v.iter().any(|x| matches!(
        x,
        ObligationViolation::DoubleCountedLpId { lp_id, .. } if lp_id == "lp:lex.a.one"
    )));
    assert!(v.iter().any(|x| matches!(
        x,
        ObligationViolation::MissingLpIdFromPartition { lp_id } if lp_id == "lp:lex.b.two"
    )));
    assert!(v.iter().any(|x| matches!(
        x,
        ObligationViolation::UnknownLpIdInPartition { lp_id, .. } if lp_id == "lp:lex.extra.four"
    )));
}

#[test]
fn row2_boundary_rejects_discourse_and_grammar_entries() {
    let disc_input = vec![PartitionInput {
        lp_id: "lp:disc.tokoro-wo.apologetic-preface".to_string(),
        kind: LpKind::Discourse,
        u_freq: 0.5,
    }];
    assert!(partition_vocab(&disc_input).is_err());

    let mut manifest = build_manifest_from_inputs(
        &[("lp:lex.mizu.water".to_string(), LpKind::LexemeSense, 0.5)],
        false,
    );
    manifest.obligations.push(make_entry(
        "lp:disc.wa.sentence-final",
        "wa-sentence-final",
        LpKind::Discourse,
        VocabTier::Core,
        Some(0.6),
    ));
    // Even if someone tags `lp:gram.hiite-wa` as `LexemeSense`, the prefix is rejected.
    manifest.obligations.push(make_entry(
        "lp:gram.hiite-wa.and-by-extension",
        "hiite-wa",
        LpKind::LexemeSense,
        VocabTier::Core,
        Some(0.7),
    ));
    // Two-segment ID missing a sense slug is rejected.
    manifest.obligations.push(make_entry(
        "lp:lex.sensei",
        "sensei",
        LpKind::LexemeSense,
        VocabTier::Core,
        Some(0.8),
    ));
    // Prefix/kind mismatch (`lp:lex.*` with `Collocation`) is rejected.
    manifest.obligations.push(make_entry(
        "lp:lex.bad.kind",
        "bad-kind",
        LpKind::Collocation,
        VocabTier::Idiom,
        Some(0.9),
    ));

    let report = manifest.validate();
    assert!(!report.valid);
    assert!(report.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::Row2BoundaryViolation { lp_id, .. }
            if lp_id == "lp:disc.wa.sentence-final"
    )));
    assert!(report.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::Row2BoundaryViolation { lp_id, .. }
            if lp_id == "lp:gram.hiite-wa.and-by-extension"
    )));
    assert!(report.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::InvalidLpId { lp_id, .. } if lp_id == "lp:lex.sensei"
    )));
    assert!(report.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::LpPrefixKindMismatch { lp_id, .. } if lp_id == "lp:lex.bad.kind"
    )));
}

#[test]
fn edition_status_never_claims_rubric_eligibility_while_unratified() {
    let items = vec![("lp:lex.mizu.water".to_string(), LpKind::LexemeSense, 0.5)];
    let mut manifest = build_manifest_from_inputs(&items, false);
    manifest.rubric_eligible = true;
    manifest.edition_digest = Some(sample_sha256('e'));
    let report = manifest.validate();
    assert!(!report.valid);
    assert!(!report.rubric_eligible);
    assert!(report
        .violations
        .contains(&ObligationViolation::UnratifiedClaimsRubricEligibility));
    assert!(report
        .violations
        .contains(&ObligationViolation::UnratifiedHasEditionDigest));

    // `unratified-smoke` cannot masquerade as `Ratified`.
    let mut sneaky = build_manifest_from_inputs(&items, true);
    sneaky.edition_id = "unratified-smoke".to_string();
    let sneaky_report = sneaky.validate();
    assert!(!sneaky_report.valid);
    assert!(sneaky_report.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::EditionStatusIdMismatch {
            status: EditionStatus::Ratified,
            ..
        }
    )));

    // Ratified edition requires non-empty obligations and edition_digest.
    let mut empty_ratified = build_manifest_from_inputs(&items, true);
    empty_ratified.obligations.clear();
    empty_ratified.tier_counts = VocabTierCounts::default();
    empty_ratified.edition_digest = None;
    let empty_rep = empty_ratified.validate();
    assert!(empty_rep
        .violations
        .contains(&ObligationViolation::EmptyObligationsForRatified));
    assert!(empty_rep
        .violations
        .contains(&ObligationViolation::MissingEditionDigestForRatified));

    // Incomplete tail triggers `cap 99` (`UnweightedRareTailIncomplete`).
    let valid_ratified = build_manifest_from_inputs(&items, true);
    let empty_approved = BTreeSet::new();
    let caps = valid_ratified.active_caps(Some(&empty_approved));
    assert!(caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnweightedRareTailIncomplete && c.kind.cap() == 99));
    let full_approved = BTreeSet::from(["lp:lex.mizu.water".to_string()]);
    assert!(valid_ratified.active_caps(Some(&full_approved)).is_empty());
}

#[test]
fn rights_provenance_and_embedded_payload_guards_trigger_cap_59() {
    let items = vec![("lp:lex.mizu.water".to_string(), LpKind::LexemeSense, 0.5)];
    let mut manifest = build_manifest_from_inputs(&items, false);

    // 1. Restricted dataset marked `mit_distributable` even with a fake MIT license.
    manifest.frequency_provenance.source_data_cards = vec![SourceRightsRef {
        card_id: "ninjal-cejc".to_string(),
        data_card_ref: "docs/data-cards/cejc.md".to_string(),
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
        ObligationViolation::RestrictedSourceMarkedMitDistributable { card_id }
            if card_id == "ninjal-cejc"
    )));
    assert!(rep
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));

    // 2. Non-MIT license on a custom card with `mit_distributable` + flag mismatch.
    manifest.frequency_provenance.source_data_cards = vec![SourceRightsRef {
        card_id: "custom-lexicon".to_string(),
        data_card_ref: "../outside.md".to_string(),
        data_card_sha256: None,
        license: "CC-BY-SA-4.0".to_string(),
        distribution_mode: DistributionMode::MitDistributable,
        mit_repo_redistributable: false,
        clearance_status: ClearanceStatus::Cleared,
        snapshot_version: None,
        source_sha256: None,
        rights_notes: None,
    }];
    let rep2 = manifest.validate();
    assert!(rep2.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::InvalidLicenseForDistributionMode { .. }
    )));
    assert!(rep2
        .violations
        .iter()
        .any(|v| matches!(v, ObligationViolation::RedistributableFlagMismatch { .. })));
    assert!(rep2
        .violations
        .iter()
        .any(|v| matches!(v, ObligationViolation::InvalidSourceCardRef { .. })));

    // 3. Raw JSON with forbidden `gloss` key or XML `<entry>` marker is rejected cleanly.
    let base_json = build_manifest_from_inputs(&items, false)
        .to_canonical_json_pretty()
        .unwrap();
    let mut val: serde_json::Value = serde_json::from_str(&base_json).unwrap();
    val["obligations"][0]
        .as_object_mut()
        .unwrap()
        .insert("jmdict_gloss".to_string(), serde_json::json!("water"));
    let scanned = scan_json_for_embedded_payloads(&val);
    assert!(scanned.iter().any(|v| matches!(
        v,
        ObligationViolation::EmbeddedRawPayloadField { key, .. } if key == "jmdict_gloss"
    )));
    let err = parse_and_validate_vocab_obligations_json(&val.to_string()).unwrap_err();
    assert!(matches!(err, CorpusError::VocabObligationsInvalid { .. }));

    // XML dump marker inside an otherwise allowed string field.
    let mut xml_manifest = build_manifest_from_inputs(&items, false);
    xml_manifest.frequency_provenance.source_data_cards[0].rights_notes =
        Some("note <entry><ent_seq>1</ent_seq></entry>".to_string());
    let xml_rep = xml_manifest.validate();
    assert!(xml_rep
        .violations
        .iter()
        .any(|v| matches!(v, ObligationViolation::EmbeddedRawPayloadContent { .. })));
    assert!(xml_rep
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo));

    // Sentence punctuation in morphological key token is rejected.
    let mut morph_manifest = build_manifest_from_inputs(&items, false);
    morph_manifest.obligations[0].external_refs.sudachi_key = Some(MorphKeyRef {
        lemma: "tok。".to_string(),
        l_form: None,
        pos1: "noun".to_string(),
    });
    assert!(morph_manifest
        .validate()
        .violations
        .iter()
        .any(|v| matches!(v, ObligationViolation::EmbeddedRawPayloadContent { .. })));
}

#[test]
fn deterministic_serialization_and_digest_are_order_independent() {
    let mut items_a = vec![
        ("lp:lex.a.one".to_string(), LpKind::LexemeSense, 0.5),
        ("lp:lex.b.two".to_string(), LpKind::LexemeSense, 0.5),
        ("lp:lex.c.three".to_string(), LpKind::LexemeSense, 0.5),
        ("lp:lex.d.four".to_string(), LpKind::LexemeSense, 0.01),
        ("lp:colloc.e.five".to_string(), LpKind::Collocation, 0.5),
    ];
    let manifest_a = build_manifest_from_inputs(&items_a, false);

    items_a.reverse();
    let mut manifest_b = manifest_a.clone();
    manifest_b.obligations.reverse();
    manifest_b.frequency_provenance.source_data_cards.reverse();

    assert_eq!(
        manifest_a.canonical_digest().unwrap(),
        manifest_b.canonical_digest().unwrap()
    );
    assert_eq!(
        manifest_a.to_canonical_json_pretty().unwrap(),
        manifest_b.to_canonical_json_pretty().unwrap()
    );

    // Tied partition assignment is also order-independent.
    let in_a: Vec<PartitionInput> = manifest_a
        .obligations
        .iter()
        .map(|e| PartitionInput {
            lp_id: e.lp_id.clone(),
            kind: e.kind,
            u_freq: e.u_freq.unwrap(),
        })
        .collect();
    let mut in_b = in_a.clone();
    in_b.reverse();
    assert_eq!(
        partition_vocab(&in_a).unwrap(),
        partition_vocab(&in_b).unwrap()
    );

    // Round-trip through strict JSON parser.
    let json = manifest_a.to_canonical_json_pretty().unwrap();
    let (parsed, report) = parse_and_validate_vocab_obligations_json(&json).unwrap();
    assert!(report.valid);
    assert_eq!(parsed, manifest_a.canonicalized());
}

#[test]
fn unscored_ratified_manifest_with_external_utility_digest_and_lineage_checks() {
    let items: Vec<(String, LpKind, f64)> = (0..10)
        .map(|i| {
            (
                format!("lp:lex.u{i:02}.s"),
                LpKind::LexemeSense,
                0.02 + i as f64 * 0.1,
            )
        })
        .collect();
    let mut manifest = build_manifest_from_inputs(&items, true);
    for entry in &mut manifest.obligations {
        entry.u_freq = None;
        entry.u_freq_ci = None;
    }
    // Valid when `utility_artifact_sha256` is pinned and counts satisfy quantile ratios.
    assert!(manifest.validate().valid);

    // Invalid if `utility_artifact_sha256` is omitted on a ratified unscored manifest.
    manifest.frequency_provenance.utility_artifact_sha256 = None;
    assert!(manifest.validate().violations.iter().any(|v| matches!(
        v,
        ObligationViolation::MissingFrequencyEvidenceForRatified { .. }
    )));

    // Inactive obligation and expansion register overlap are rejected.
    manifest.frequency_provenance.utility_artifact_sha256 = Some(sample_sha256('d'));
    manifest.obligations[0].lineage = ObligationLineage {
        origin: LineageOrigin::Created,
        status: LineageStatus::Retired,
        parents: BTreeSet::new(),
        superseded_by: BTreeSet::new(),
        retired_reason: Some("merged_duplicate".to_string()),
    };
    let overlap_id = manifest.obligations[1].lp_id.clone();
    manifest
        .expansion_register
        .items
        .push(ExpansionRegisterItem {
            lp_id: overlap_id.clone(),
            category: kg_corpus::obligations::ExpansionExclusionCategory::ArchaicHistorical,
            reason_tag: "out_of_scope".to_string(),
        });
    let rep = manifest.validate();
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::InactiveObligationInDenominator { .. }
    )));
    assert!(rep.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::ObligationInExpansionRegister { lp_id } if lp_id == &overlap_id
    )));

    // Partial frequency scores are rejected.
    let mut partial = build_manifest_from_inputs(&items, false);
    partial.obligations[0].u_freq = None;
    partial.obligations[0].u_freq_ci = None;
    assert!(partial.validate().violations.iter().any(|v| matches!(
        v,
        ObligationViolation::PartialFrequencyScores {
            scored: 9,
            unscored: 1
        }
    )));
}

#[test]
fn vocab_tiers_map_to_distinct_row3_subgate_ids_summing_to_1200_cp() {
    let mut ids = BTreeSet::new();
    let mut total_cp = 0u64;
    for tier in VocabTier::ALL {
        let id = tier.subgate_id();
        assert_eq!(id.spec().row_id, 3);
        assert!(!id.spec().allowed_when_unratified);
        assert!(ids.insert(id));
        total_cp += id.spec().max_points_cp;
    }
    assert_eq!(ids.len(), 5);
    assert_eq!(total_cp, 1200);
    assert_eq!(VocabTier::Core.subgate_id(), SubgateId::Row3VocabTierCore);
    assert_eq!(
        VocabTier::UnweightedTail.subgate_id(),
        SubgateId::Row3VocabUnweightedTail
    );
}

#[test]
fn tail_flag_symbolic_fixture_permissive_license_and_duplicate_json_key_guards() {
    let items = vec![("lp:lex.mizu.water".to_string(), LpKind::LexemeSense, 0.5)];
    let mut manifest = build_manifest_from_inputs(&items, false);
    manifest.obligations[0].is_tail = false;
    assert!(manifest
        .validate()
        .violations
        .iter()
        .any(|v| matches!(v, ObligationViolation::TailFlagMismatch { .. })));

    // Permissive MIT-compatible license (`Apache-2.0`) on a non-restricted card is accepted.
    let mut perm = build_manifest_from_inputs(&items, false);
    perm.frequency_provenance.source_data_cards = vec![SourceRightsRef {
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

    // Symbolic fixture is rejected in ratified editions and requires `lp:sym:`/`sym.` prefix.
    let mut sym = build_manifest_from_inputs(&items, true);
    sym.obligations[0].fixture_kind = FixtureKind::SymbolicFixture;
    let sym_rep = sym.validate();
    assert!(sym_rep.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::SymbolicFixtureInRatifiedEdition { .. }
    )));
    assert!(sym_rep.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::SymbolicPrefixFixtureKindMismatch { .. }
    )));

    // Duplicate object keys inside strict JSON are rejected.
    let raw = build_manifest_from_inputs(&items, false)
        .to_canonical_json_pretty()
        .unwrap();
    let dup_raw = raw.replacen(
        "\"rubric_eligible\": false,",
        "\"rubric_eligible\": false,\n  \"rubric_eligible\": false,",
        1,
    );
    assert!(matches!(
        parse_and_validate_vocab_obligations_json(&dup_raw),
        Err(CorpusError::PersistenceIntegrityFailed { .. })
    ));
}

#[test]
fn personal_use_cataloged_sources_pass_disk_and_sha256_verification_without_cap_59() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let hash_file = |rel: &str| {
        let bytes = fs::read(repo_root.join(rel)).expect("repo file readable");
        kg_contracts::sha256_hex(&bytes)
    };

    let cataloged_cards = vec![
        SourceRightsRef {
            card_id: "edrdg-jmdict".to_string(),
            data_card_ref: "docs/data-cards/jmdict-edrdg.md".to_string(),
            data_card_sha256: Some(hash_file("docs/data-cards/jmdict-edrdg.md")),
            license: "CC-BY-SA-4.0".to_string(),
            distribution_mode: DistributionMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: ClearanceStatus::Cleared,
            snapshot_version: Some("JMdict_e-2026-12-27".to_string()),
            source_sha256: Some(sample_sha256('1')),
            rights_notes: Some("D12 personal-use cataloged local cache".to_string()),
        },
        SourceRightsRef {
            card_id: "ninjal-cejc".to_string(),
            data_card_ref: "docs/data-cards/cejc.md".to_string(),
            data_card_sha256: Some(hash_file("docs/data-cards/cejc.md")),
            license: "Proprietary-NINJAL-Research-Education".to_string(),
            distribution_mode: DistributionMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: ClearanceStatus::Cleared,
            snapshot_version: Some("cejc-wc-202209".to_string()),
            source_sha256: Some(sample_sha256('2')),
            rights_notes: None,
        },
        SourceRightsRef {
            card_id: "ninjal-bccwj".to_string(),
            data_card_ref: "docs/data-cards/bccwj.md".to_string(),
            data_card_sha256: Some(hash_file("docs/data-cards/bccwj.md")),
            license: "Proprietary-NINJAL-Research-Education".to_string(),
            distribution_mode: DistributionMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: ClearanceStatus::Cleared,
            snapshot_version: Some("bccwj-suw-1.0".to_string()),
            source_sha256: Some(sample_sha256('3')),
            rights_notes: None,
        },
        SourceRightsRef {
            card_id: "ninjal-unidic".to_string(),
            data_card_ref: "docs/data-cards/unidic.md".to_string(),
            data_card_sha256: Some(hash_file("docs/data-cards/unidic.md")),
            license: "BSD-3-Clause".to_string(),
            distribution_mode: DistributionMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: ClearanceStatus::Cleared,
            snapshot_version: Some("unidic-cwj-3.1.1".to_string()),
            source_sha256: Some(sample_sha256('4')),
            rights_notes: None,
        },
        SourceRightsRef {
            card_id: "worksapp-sudachidict".to_string(),
            data_card_ref: "docs/data-cards/sudachidict.md".to_string(),
            data_card_sha256: Some(hash_file("docs/data-cards/sudachidict.md")),
            license: "Apache-2.0".to_string(),
            distribution_mode: DistributionMode::PersonalUseCataloged,
            mit_repo_redistributable: false,
            clearance_status: ClearanceStatus::Cleared,
            snapshot_version: Some("sudachidict-core-20241021".to_string()),
            source_sha256: Some(sample_sha256('5')),
            rights_notes: None,
        },
    ];

    let items = vec![
        ("lp:lex.mizu.water".to_string(), LpKind::LexemeSense, 0.75),
        (
            "lp:lex.yama.mountain".to_string(),
            LpKind::LexemeSense,
            0.50,
        ),
        ("lp:lex.kawa.river".to_string(), LpKind::LexemeSense, 0.25),
        ("lp:lex.sora.sky".to_string(), LpKind::LexemeSense, 0.125),
        ("lp:lex.tsuki.moon".to_string(), LpKind::LexemeSense, 0.01),
    ];
    let mut manifest = build_manifest_from_inputs(&items, true);
    manifest.frequency_provenance.source_data_cards = cataloged_cards;

    let report = manifest.validate_with_repo_root(&repo_root);
    assert!(report.valid, "violations: {:?}", report.violations);
    assert!(report.rubric_eligible);
    assert!(
        report.active_caps.is_empty(),
        "unexpected caps: {:?}",
        report.active_caps
    );

    // JSON round-trip preserves `personal_use_cataloged`.
    let canonical = manifest.to_canonical_json_pretty().unwrap();
    assert!(canonical.contains("\"distribution_mode\": \"personal_use_cataloged\""));
    let (parsed, parsed_rep) = parse_and_validate_vocab_obligations_json(&canonical).unwrap();
    assert!(parsed_rep.valid);
    assert_eq!(parsed, manifest.canonicalized());
}

#[test]
fn personal_use_cataloged_rejects_uncataloged_tatoeba_missing_catalog_or_sha_with_cap_59() {
    let items = vec![("lp:lex.mizu.water".to_string(), LpKind::LexemeSense, 0.5)];

    // 1. Uncataloged third-party dictionary fires UncatalogedPersonalUseSource + cap 59.
    let mut uncat = build_manifest_from_inputs(&items, false);
    uncat.frequency_provenance.source_data_cards = vec![SourceRightsRef {
        card_id: "uncataloged-web-scrape".to_string(),
        data_card_ref: "docs/data-cards/uncataloged-web-scrape.md".to_string(),
        data_card_sha256: Some(sample_sha256('a')),
        license: "Unknown-Third-Party".to_string(),
        distribution_mode: DistributionMode::PersonalUseCataloged,
        mit_repo_redistributable: false,
        clearance_status: ClearanceStatus::Cleared,
        snapshot_version: Some("1.0".to_string()),
        source_sha256: Some(sample_sha256('b')),
        rights_notes: None,
    }];
    let rep_uncat = uncat.validate();
    assert!(!rep_uncat.valid);
    assert!(rep_uncat.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::UncatalogedPersonalUseSource { card_id, .. }
            if card_id == "uncataloged-web-scrape"
    )));
    assert!(rep_uncat
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));

    // 2. Rejected Tatoeba/Tanaka source is ALWAYS blocked with cap 59 even under PersonalUseCataloged.
    let mut tatoeba = build_manifest_from_inputs(&items, false);
    tatoeba.frequency_provenance.source_data_cards = vec![SourceRightsRef {
        card_id: "tatoeba-tanaka-rejected".to_string(),
        data_card_ref: "docs/data-cards/tatoeba-tanaka-rejected.md".to_string(),
        data_card_sha256: Some(sample_sha256('a')),
        license: "CC-BY-2.0-FR".to_string(),
        distribution_mode: DistributionMode::PersonalUseCataloged,
        mit_repo_redistributable: false,
        clearance_status: ClearanceStatus::Cleared,
        snapshot_version: Some("2026-12".to_string()),
        source_sha256: Some(sample_sha256('b')),
        rights_notes: None,
    }];
    let rep_tat = tatoeba.validate();
    assert!(rep_tat.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::RejectedSourceCardProhibited { card_id }
            if card_id == "tatoeba-tanaka-rejected"
    )));
    assert!(rep_tat
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));

    // 3. Missing source_sha256 or mit_repo_redistributable: true on PersonalUseCataloged fires cap 59.
    let mut missing_sha = build_manifest_from_inputs(&items, false);
    missing_sha.frequency_provenance.source_data_cards = vec![SourceRightsRef {
        card_id: "ninjal-cejc".to_string(),
        data_card_ref: "docs/data-cards/cejc.md".to_string(),
        data_card_sha256: None,
        license: "Proprietary-NINJAL-Research-Education".to_string(),
        distribution_mode: DistributionMode::PersonalUseCataloged,
        mit_repo_redistributable: true,
        clearance_status: ClearanceStatus::Cleared,
        snapshot_version: None,
        source_sha256: None,
        rights_notes: None,
    }];
    let rep_sha = missing_sha.validate();
    assert!(rep_sha
        .violations
        .iter()
        .any(|v| matches!(v, ObligationViolation::RedistributableFlagMismatch { .. })));
    assert!(rep_sha
        .violations
        .iter()
        .any(|v| matches!(v, ObligationViolation::UncatalogedPersonalUseSource { .. })));
    assert!(rep_sha
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));

    // 4. On-disk verification fails closed with cap 59 if LICENSING_CONSIDERATIONS.md is missing
    //    or data_card_sha256 is tampered.
    let tmp = tempfile::TempDir::new().unwrap();
    fs::create_dir_all(tmp.path().join("docs/data-cards")).unwrap();
    let fake_card_bytes = b"# fake cejc card\n";
    fs::write(tmp.path().join("docs/data-cards/cejc.md"), fake_card_bytes).unwrap();
    let card_sha = kg_contracts::sha256_hex(fake_card_bytes);

    let mut disk_manifest = build_manifest_from_inputs(&items, false);
    disk_manifest.frequency_provenance.source_data_cards = vec![SourceRightsRef {
        card_id: "ninjal-cejc".to_string(),
        data_card_ref: "docs/data-cards/cejc.md".to_string(),
        data_card_sha256: Some(card_sha),
        license: "Proprietary-NINJAL-Research-Education".to_string(),
        distribution_mode: DistributionMode::PersonalUseCataloged,
        mit_repo_redistributable: false,
        clearance_status: ClearanceStatus::Cleared,
        snapshot_version: Some("cejc-wc".to_string()),
        source_sha256: Some(sample_sha256('e')),
        rights_notes: None,
    }];

    // Missing LICENSING_CONSIDERATIONS.md triggers MissingLicensingCatalogEntry + cap 59.
    let rep_no_cat = disk_manifest.validate_with_repo_root(tmp.path());
    assert!(!rep_no_cat.valid);
    assert!(rep_no_cat.violations.iter().any(|v| matches!(
        v,
        ObligationViolation::MissingLicensingCatalogEntry { card_id, .. }
            if card_id == "ninjal-cejc"
    )));
    assert!(rep_no_cat
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));

    // Adding a catalog file that omits `ninjal-cejc` still fails closed with cap 59.
    fs::write(
        tmp.path().join("LICENSING_CONSIDERATIONS.md"),
        b"# Catalog without cejc\n",
    )
    .unwrap();
    let rep_missing_entry = disk_manifest.validate_with_repo_root(tmp.path());
    assert!(!rep_missing_entry.valid);
    assert!(rep_missing_entry
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));

    // Adding both `ninjal-cejc` and `docs/data-cards/cejc.md` makes on-disk verification pass.
    fs::write(
        tmp.path().join("LICENSING_CONSIDERATIONS.md"),
        b"ninjal-cejc | docs/data-cards/cejc.md\n",
    )
    .unwrap();
    let rep_ok = disk_manifest.validate_with_repo_root(tmp.path());
    assert!(rep_ok.valid, "violations: {:?}", rep_ok.violations);
    assert!(!rep_ok
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo));

    // Helper `parse_and_validate_vocab_obligations_json_with_repo_root` enforces on-disk parity.
    let manifest_json = disk_manifest.to_canonical_json_pretty().unwrap();
    let (_, parsed_ok) =
        kg_corpus::obligations::parse_and_validate_vocab_obligations_json_with_repo_root(
            &manifest_json,
            Some(tmp.path()),
        )
        .expect("valid repo_root must pass parse_and_validate helper");
    assert!(parsed_ok.valid);

    // Tampering the on-disk data card after pinning causes `with_repo_root` helper to fail closed.
    fs::write(tmp.path().join("docs/data-cards/cejc.md"), b"# tampered\n").unwrap();
    assert!(
        kg_corpus::obligations::parse_and_validate_vocab_obligations_json_with_repo_root(
            &manifest_json,
            Some(tmp.path()),
        )
        .is_err()
    );
    let rep_tampered = disk_manifest.validate_with_repo_root(tmp.path());
    assert!(!rep_tampered.valid);
    assert!(rep_tampered
        .active_caps
        .iter()
        .any(|c| c.kind == HardCapKind::UnlicensedContentInRepo && c.kind.cap() == 59));
}

#[test]
fn data_rights_tag_personal_use_cataloged_staging_promotion_and_fail_closed_guards() {
    use kg_corpus::{
        AuthorModelClass, ContentOrigin, CorpusSnapshot, DataRightsTag, DraftCandidate, DraftId,
        EditionId as CorpusEditionId, Formality, HoldoutWall, LinguisticValidity, LpId,
        LpSpanBinding, PoolKind, RejectionReason, ReviewChecklist, SentenceId, SnapshotPolicy,
        SpanRole, StagingQueue, TextSpan, TicketQueue,
    };

    let edition = CorpusEditionId::new("v1.0.0");
    let holdout = HoldoutWall::new();
    let snapshot = CorpusSnapshot::empty(edition.clone(), SnapshotPolicy::ProductionOnly);
    let mut queue = StagingQueue::new();
    let mut tickets = TicketQueue::new();

    let make_candidate = |id: &str, surface: &str, rights: DataRightsTag| DraftCandidate {
        draft_id: DraftId::new(format!("draft-{id}")),
        sentence_id: SentenceId::new(format!("sent-{id}")),
        edition: edition.clone(),
        pool: PoolKind::LiveTraining,
        surface: surface.to_string(),
        anchor_lps: BTreeSet::from([LpId::new("lp:lex.mizu.water")]),
        lp_bindings: vec![LpSpanBinding {
            lp_id: LpId::new("lp:lex.mizu.water"),
            spans: vec![TextSpan::new(0, surface.len(), SpanRole::AnchorPrimary)],
            required: true,
        }],
        formality: Formality::Polite,
        stance_tags: BTreeSet::new(),
        linguistic_validity: LinguisticValidity::VerifiedValid,
        origin: ContentOrigin::AuthoredProduction {
            author_id: "opus-author".to_string(),
            model_class: AuthorModelClass::ClaudeOpus,
        },
        rights,
        ticket_id: None,
    };

    // Valid PersonalUseCataloged entry passes staging and snapshot promotion.
    let valid_rights = DataRightsTag::PersonalUseCataloged {
        source_dataset: "edrdg-jmdict".to_string(),
        catalog_ref: "LICENSING_CONSIDERATIONS.md".to_string(),
        data_card_ref: "docs/data-cards/jmdict-edrdg.md".to_string(),
        source_sha256: sample_sha256('7'),
    };
    assert!(valid_rights.is_promotable(false));
    let good = make_candidate("ok", "水を飲みます。", valid_rights);
    queue.submit_draft(good, &mut tickets).unwrap();
    queue
        .approve_draft(
            &DraftId::new("draft-ok"),
            "independent-reviewer",
            ReviewChecklist::all_passed(),
            &snapshot,
            &holdout,
            &mut tickets,
        )
        .unwrap();
    let (promoted_snap, promo_report) = queue
        .promote_approved(&snapshot, &holdout, &mut tickets)
        .unwrap();
    assert_eq!(promo_report.promoted_sentence_ids.len(), 1);
    assert_eq!(promoted_snap.len(), 1);

    // Uncataloged third-party dataset fails closed at staging and is not promotable.
    let uncat_rights = DataRightsTag::PersonalUseCataloged {
        source_dataset: "uncataloged-scrape".to_string(),
        catalog_ref: "LICENSING_CONSIDERATIONS.md".to_string(),
        data_card_ref: "docs/data-cards/jmdict-edrdg.md".to_string(),
        source_sha256: sample_sha256('7'),
    };
    assert!(!uncat_rights.is_promotable(true));
    let bad_uncat = make_candidate("uncat", "お茶を飲みます。", uncat_rights);
    queue.submit_draft(bad_uncat, &mut tickets).unwrap();
    let err_uncat = queue
        .approve_draft(
            &DraftId::new("draft-uncat"),
            "independent-reviewer",
            ReviewChecklist::all_passed(),
            &promoted_snap,
            &holdout,
            &mut tickets,
        )
        .unwrap_err();
    assert!(matches!(
        err_uncat,
        CorpusError::PromotionBlocked { reasons, .. }
            if reasons.iter().any(|r| matches!(r, RejectionReason::RestrictedDataRights { .. }))
    ));

    // Rejected Tatoeba/Tanaka fails closed even when claiming PersonalUseCataloged.
    let tat_rights = DataRightsTag::PersonalUseCataloged {
        source_dataset: "tatoeba-tanaka".to_string(),
        catalog_ref: "LICENSING_CONSIDERATIONS.md".to_string(),
        data_card_ref: "docs/data-cards/tatoeba-tanaka-rejected.md".to_string(),
        source_sha256: sample_sha256('7'),
    };
    assert!(!tat_rights.is_promotable(true));
    let bad_tat = make_candidate("tat", "本を読みます。", tat_rights);
    queue.submit_draft(bad_tat, &mut tickets).unwrap();
    let err_tat = queue
        .approve_draft(
            &DraftId::new("draft-tat"),
            "independent-reviewer",
            ReviewChecklist::all_passed(),
            &promoted_snap,
            &holdout,
            &mut tickets,
        )
        .unwrap_err();
    assert!(matches!(
        err_tat,
        CorpusError::PromotionBlocked { reasons, .. }
            if reasons.iter().any(|r| matches!(r, RejectionReason::RestrictedDataRights { .. }))
    ));
}
