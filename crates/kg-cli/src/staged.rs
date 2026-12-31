//! Fail-closed, deterministic multi-pack staged LP graph auditor for `kg audit --staged-dir`.
//!
//! Discovers immediate subdirectories containing `lp-graph.json` in lexicographical order,
//! validates each `kotogram-lp/v1` pack (requiring uniform edition posture across all packs),
//! checks zero cross-pack prompt ID collisions, tracks raw vs. unique LP IDs and cross-pack
//! LP overlaps transparently, merges all packs (including union of `external_scaffolds` minus
//! defined LPs), runs per-pack and merged `detect_draft_cycles`, and runs strict-acyclic
//! `audit_graph` verifying zero `UnsatisfiableAndOrCycle`, `AsymmetricConfusable`, and
//! (for ratified packs) `DisallowedScaffold` / `InvalidIntro` blockers.
//!
//! For unratified packs, emits `rubric_eligible: false` and `edition_id: "unratified"` via
//! in-memory simulated approval. For ratified packs, requires matching `edition_id`,
//! matching `edition_digest`, `IntroStatus::Approved` nodes, and `ApprovalStatus::Approved`
//! prompts, and emits `rubric_eligible: report.passed && !has_symbolic`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use kg_contracts::{hex_lower, normalize_sha256, sha256_hex, ContentDigest};
use kg_graph::{
    audit_graph, detect_draft_cycles, ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker,
    ConfusableDirection, ConfusableRelation, DraftStructuralCycle, EditionId, EvidenceKind,
    EvidenceRules, FixtureOrigin, GraduationMode, IntroSpec, IntroStatus, JlptBand, Lineage,
    LpDomain, LpGraph, LpId, LpKind, LpNode, ProductionContrast, PromptId, PromptRecord,
    PromptRole, RegisterProfile, RootKind, ScaffoldId, ScaffoldTrapReason, SolveConfig, SpanKind,
    SpanRequirement, UtilityEstimate, SCHEMA_VERSION,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Canonical output schema identifier for multi-pack staged audit reports.
pub const STAGED_AUDIT_SCHEMA: &str = "kotogram-staged-audit/v1";

/// Always-unratified edition posture emitted by staged audits.
pub const STAGED_UNRATIFIED_EDITION: &str = "unratified";

/// Per-pack summary record emitted inside [`StagedAuditReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedPackSummary {
    pub name: String,
    pub lp_count: usize,
    pub prompt_count: usize,
    pub sha256: String,
    pub draft_structural_cycles_count: usize,
}

/// Cross-pack prompt ID collision record.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PromptCollision {
    pub prompt_id: PromptId,
    pub packs: Vec<String>,
}

/// Asymmetric symmetric-confusable edge detected under simulated approval.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AsymmetricConfusable {
    pub lp: LpId,
    pub target: LpId,
}

/// Deterministic, non-self-certifying `kotogram-staged-audit/v1` report.
///
/// Omits wall-clock timestamps and local filesystem paths so output bytes are identical
/// across runs, machines, and directories.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedAuditReport {
    pub schema: String,
    pub edition_id: String,
    pub rubric_eligible: bool,
    pub passed: bool,
    pub pack_count: usize,
    pub packs: Vec<StagedPackSummary>,
    pub raw_lp_count: usize,
    pub unique_lp_count: usize,
    pub unique_prompt_count: usize,
    pub duplicate_lp_ids: Vec<LpId>,
    pub duplicate_lp_packs: BTreeMap<LpId, Vec<String>>,
    pub prompt_collisions: Vec<PromptCollision>,
    pub band_counts: BTreeMap<JlptBand, usize>,
    pub domain_counts: BTreeMap<LpDomain, usize>,
    pub tail_lp_count: usize,
    pub merged_external_scaffolds_count: usize,
    pub merged_draft_structural_cycles: Vec<DraftStructuralCycle>,
    pub simulated_approved_cycle_count: usize,
    pub simulated_approved_asymmetric_confusable_count: usize,
    pub simulated_approved_asymmetric_confusables: Vec<AsymmetricConfusable>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ratified_audit_blockers: Vec<String>,
    pub combined_packs_sha256: String,
}

impl StagedAuditReport {
    /// Serialize the report as canonical pretty-printed JSON terminated by a newline.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        let mut out = serde_json::to_string_pretty(self)?;
        out.push('\n');
        Ok(out)
    }

    /// Build a concise failure message when `passed == false`.
    pub fn failure_summary(&self) -> String {
        let mut reasons = Vec::new();
        if !self.prompt_collisions.is_empty() {
            let detail: Vec<String> = self
                .prompt_collisions
                .iter()
                .map(|c| format!("{} in [{}]", c.prompt_id, c.packs.join(", ")))
                .collect();
            reasons.push(format!(
                "{} prompt ID collision(s): {}",
                self.prompt_collisions.len(),
                detail.join("; ")
            ));
        }
        let pack_cycle_packs: Vec<String> = self
            .packs
            .iter()
            .filter(|p| p.draft_structural_cycles_count > 0)
            .map(|p| format!("{} ({})", p.name, p.draft_structural_cycles_count))
            .collect();
        if !pack_cycle_packs.is_empty() {
            reasons.push(format!(
                "per-pack draft structural cycle(s) in {}",
                pack_cycle_packs.join(", ")
            ));
        }
        if !self.merged_draft_structural_cycles.is_empty() {
            let detail: Vec<String> = self
                .merged_draft_structural_cycles
                .iter()
                .map(|c| {
                    let members: Vec<&str> = c.members.iter().map(LpId::as_str).collect();
                    format!("[{}]", members.join(" -> "))
                })
                .collect();
            reasons.push(format!(
                "{} merged draft structural cycle(s): {}",
                self.merged_draft_structural_cycles.len(),
                detail.join("; ")
            ));
        }
        if self.simulated_approved_cycle_count > 0 {
            reasons.push(format!(
                "{} simulated-approved unsatisfiable AND/OR cycle(s)",
                self.simulated_approved_cycle_count
            ));
        }
        if self.simulated_approved_asymmetric_confusable_count > 0 {
            let detail: Vec<String> = self
                .simulated_approved_asymmetric_confusables
                .iter()
                .map(|a| format!("{} -> {}", a.lp, a.target))
                .collect();
            reasons.push(format!(
                "{} simulated-approved asymmetric confusable(s): {}",
                self.simulated_approved_asymmetric_confusable_count,
                detail.join("; ")
            ));
        }
        if !self.ratified_audit_blockers.is_empty() {
            reasons.push(format!(
                "{} ratified audit blocker(s): {}",
                self.ratified_audit_blockers.len(),
                self.ratified_audit_blockers.join("; ")
            ));
        }
        format!("staged audit gate failed: {}", reasons.join(" | "))
    }
}

struct DiscoveredPack {
    name: String,
    graph_path: PathBuf,
}

struct LoadedPack {
    name: String,
    sha256: String,
    content_sha256: Option<String>,
    graph: LpGraph,
    draft_cycles: Vec<DraftStructuralCycle>,
}

#[derive(Debug, Clone, Copy)]
struct FrozenCompatibleBasePack {
    pack_name: &'static str,
    base_edition_id: &'static str,
    base_edition_digest_hex: &'static str,
    content_sha256: &'static str,
    lp_graph_sha256: &'static str,
    allowed_target_editions: &'static [&'static str],
}

/// Narrow, fail-closed compatibility allowlist permitting immutable frozen base packs
/// to compose with explicitly allowlisted later ratified editions without altering
/// on-disk files.
const FROZEN_COMPATIBLE_BASE_PACKS: &[FrozenCompatibleBasePack] = &[FrozenCompatibleBasePack {
    pack_name: "bridge-b",
    base_edition_id: "v1.0.0",
    base_edition_digest_hex: "b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf",
    content_sha256: "d41cb3e7cd266a5a70363d6d5515c28375bfddabb5637097d338864b2f94827b",
    lp_graph_sha256: "df515a76962d9280f14d6faaf269c7af91f11f27bde30faff9ab8057f1ab1ca5",
    allowed_target_editions: &["v1.1.0"],
}];

fn find_frozen_compatible_entry(pack_name: &str) -> Option<&'static FrozenCompatibleBasePack> {
    FROZEN_COMPATIBLE_BASE_PACKS
        .iter()
        .find(|entry| entry.pack_name == pack_name)
}

fn read_colocated_content_sha256(pack_name: &str, graph_path: &Path) -> Result<Option<String>> {
    if find_frozen_compatible_entry(pack_name).is_none() {
        return Ok(None);
    }
    let Some(pack_dir) = graph_path.parent() else {
        return Ok(None);
    };
    let content_path = pack_dir.join("content.json");
    match fs::metadata(&content_path) {
        Ok(meta) => {
            if !meta.is_file() {
                bail!(
                    "staged pack {:?} has content.json that is not a regular file",
                    pack_name
                );
            }
            let content_bytes = fs::read(&content_path).with_context(|| {
                format!(
                    "failed to read staged content pack {}",
                    content_path.display()
                )
            })?;
            Ok(Some(sha256_hex(&content_bytes)))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| {
            format!(
                "failed to stat staged content file {}",
                content_path.display()
            )
        }),
    }
}

/// Discover, validate, merge, and audit all `<DIR>/*/lp-graph.json` staged packs.
///
/// Fails closed with `Err` if `dir` is missing/unreadable, contains zero staged packs,
/// contains a malformed or schema-invalid `lp-graph.json`, or redefines an overlapping
/// LP ID with conflicting core identity fields.
///
/// Returns `Ok(report)` when all packs parse and merge cleanly; callers MUST check
/// `report.passed` and exit non-zero when `false` (prompt collisions, draft cycles,
/// simulated-approved cycles, or asymmetric confusables).
pub fn audit_staged_dir(dir: &Path) -> Result<StagedAuditReport> {
    let discovered = discover_staged_packs(dir)?;
    let mut loaded = Vec::with_capacity(discovered.len());

    for pack in discovered {
        let bytes = fs::read(&pack.graph_path)
            .with_context(|| format!("failed to read staged pack {}", pack.graph_path.display()))?;
        let sha256 = sha256_hex(&bytes);
        let content_sha256 = read_colocated_content_sha256(&pack.name, &pack.graph_path)?;
        let graph: LpGraph = serde_json::from_slice(&bytes).with_context(|| {
            format!("failed to parse staged pack {}", pack.graph_path.display())
        })?;
        validate_pack_schema(&pack.name, &graph)
            .with_context(|| format!("invalid staged pack {:?}", pack.name))?;
        let draft_cycles = detect_draft_cycles(&graph);
        loaded.push(LoadedPack {
            name: pack.name,
            sha256,
            content_sha256,
            graph,
            draft_cycles,
        });
    }

    build_report(&loaded)
}

fn discover_staged_packs(dir: &Path) -> Result<Vec<DiscoveredPack>> {
    let entries = fs::read_dir(dir)
        .with_context(|| format!("failed to read staged directory {}", dir.display()))?;
    let mut packs = Vec::new();

    for entry in entries {
        let entry = entry.with_context(|| {
            format!(
                "failed to inspect entry in staged directory {}",
                dir.display()
            )
        })?;
        let path = entry.path();
        let meta = fs::metadata(&path)
            .with_context(|| format!("failed to stat staged entry {}", path.display()))?;
        if !meta.is_dir() {
            continue;
        }
        let os_name = entry.file_name();
        let Some(name) = os_name.to_str() else {
            bail!(
                "staged pack directory name {:?} in {} is not valid UTF-8",
                os_name,
                dir.display()
            );
        };
        let graph_path = path.join("lp-graph.json");
        match fs::metadata(&graph_path) {
            Ok(graph_meta) => {
                if !graph_meta.is_file() {
                    bail!(
                        "staged pack {:?} has lp-graph.json that is not a regular file",
                        name
                    );
                }
                packs.push(DiscoveredPack {
                    name: name.to_owned(),
                    graph_path,
                });
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to stat staged pack file {}", graph_path.display())
                });
            }
        }
    }

    if packs.is_empty() {
        bail!(
            "no staged packs containing lp-graph.json found in {}",
            dir.display()
        );
    }

    packs.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(packs)
}

fn validate_pack_schema(pack_name: &str, graph: &LpGraph) -> Result<()> {
    if graph.schema_version != SCHEMA_VERSION {
        bail!(
            "expected schema_version {:?}, got {:?}",
            SCHEMA_VERSION,
            graph.schema_version
        );
    }
    kg_contracts::EditionId::try_from(&graph.edition_id)
        .with_context(|| format!("invalid edition_id {:?}", graph.edition_id))?;
    let is_ratified = graph.edition_id.is_ratified();
    if is_ratified {
        let raw_digest = graph.edition_digest.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "ratified staged pack {:?} ({:?}) is missing edition_digest",
                pack_name,
                graph.edition_id
            )
        })?;
        ContentDigest::new(raw_digest).with_context(|| {
            format!(
                "ratified staged pack {:?} has invalid edition_digest {:?}",
                pack_name, raw_digest
            )
        })?;
        normalize_sha256(raw_digest).map_err(|reason| {
            anyhow::anyhow!(
                "ratified staged pack {:?} has invalid edition_digest {:?}: {}",
                pack_name,
                raw_digest,
                reason
            )
        })?;
    } else if graph.edition_digest.is_some() {
        bail!(
            "unratified staged pack {:?} ({:?}) must have null edition_digest",
            pack_name,
            graph.edition_id
        );
    }
    if graph.nodes.is_empty() {
        bail!("staged pack {:?} contains zero LP nodes", pack_name);
    }

    for (lp_key, node) in &graph.nodes {
        kg_contracts::LpId::try_from(lp_key)
            .with_context(|| format!("invalid LP id {:?}", lp_key))?;
        if lp_key != &node.id {
            bail!(
                "LP key mismatch: map key {:?} != embedded id {:?}",
                lp_key,
                node.id
            );
        }
        if node.edition != graph.edition_id {
            bail!(
                "LP {:?} edition {:?} does not match pack edition {:?}",
                lp_key,
                node.edition,
                graph.edition_id
            );
        }
        if is_ratified && node.intro_spec.status != IntroStatus::Approved {
            bail!(
                "ratified staged pack {:?} LP {:?} has unapproved intro_spec.status {:?}",
                pack_name,
                lp_key,
                node.intro_spec.status
            );
        }
        if node.slug.is_empty() || node.slug.trim() != node.slug {
            bail!(
                "LP {:?} has empty or untrimmed slug {:?}",
                lp_key,
                node.slug
            );
        }
        if !node.utility.is_valid() {
            bail!("LP {:?} has invalid utility interval", lp_key);
        }
    }

    for (prompt_key, prompt) in &graph.prompts {
        kg_contracts::PromptId::try_from(prompt_key)
            .with_context(|| format!("invalid prompt id {:?}", prompt_key))?;
        if prompt_key != &prompt.id {
            bail!(
                "prompt key mismatch: map key {:?} != embedded id {:?}",
                prompt_key,
                prompt.id
            );
        }
        if is_ratified && prompt.status != ApprovalStatus::Approved {
            bail!(
                "ratified staged pack {:?} prompt {:?} has unapproved status {:?}",
                pack_name,
                prompt_key,
                prompt.status
            );
        }
        for ext in &prompt.external_scaffolds {
            if !graph.external_scaffolds.contains(ext) {
                bail!(
                    "prompt {:?} references undeclared external_scaffold {:?}",
                    prompt_key,
                    ext
                );
            }
        }
    }

    Ok(())
}

fn check_overlap_core_identity(
    lp_id: &LpId,
    existing_pack: &str,
    existing: &LpNode,
    incoming_pack: &str,
    incoming: &LpNode,
) -> Result<()> {
    if existing.slug != incoming.slug {
        bail!(
            "inconsistent redefinition of LP {lp_id} across packs [{existing_pack}, {incoming_pack}]: slug {:?} != {:?}",
            existing.slug,
            incoming.slug
        );
    }
    if existing.domain != incoming.domain {
        bail!(
            "inconsistent redefinition of LP {lp_id} across packs [{existing_pack}, {incoming_pack}]: domain {:?} != {:?}",
            existing.domain,
            incoming.domain
        );
    }
    if existing.kind != incoming.kind {
        bail!(
            "inconsistent redefinition of LP {lp_id} across packs [{existing_pack}, {incoming_pack}]: kind {:?} != {:?}",
            existing.kind,
            incoming.kind
        );
    }
    if existing.band != incoming.band {
        bail!(
            "inconsistent redefinition of LP {lp_id} across packs [{existing_pack}, {incoming_pack}]: band {:?} != {:?}",
            existing.band,
            incoming.band
        );
    }
    if existing.is_tail != incoming.is_tail {
        bail!(
            "inconsistent redefinition of LP {lp_id} across packs [{existing_pack}, {incoming_pack}]: is_tail {} != {}",
            existing.is_tail,
            incoming.is_tail
        );
    }
    if existing.root != incoming.root {
        bail!(
            "inconsistent redefinition of LP {lp_id} across packs [{existing_pack}, {incoming_pack}]: root {:?} != {:?}",
            existing.root,
            incoming.root
        );
    }
    if existing.fixture_origin != incoming.fixture_origin {
        bail!(
            "inconsistent redefinition of LP {lp_id} across packs [{existing_pack}, {incoming_pack}]: fixture_origin {:?} != {:?}",
            existing.fixture_origin,
            incoming.fixture_origin
        );
    }
    Ok(())
}

fn merge_overlapping_node(target: &mut LpNode, incoming: &LpNode, incoming_pack: &str) {
    target.allow_as_temp_scaffold |= incoming.allow_as_temp_scaffold;

    let mut existing_bundle_sets: BTreeSet<BTreeSet<LpId>> =
        target.prereqs.iter().map(|b| b.required.clone()).collect();
    let mut existing_bundle_ids: BTreeSet<String> =
        target.prereqs.iter().map(|b| b.bundle_id.clone()).collect();
    for bundle in &incoming.prereqs {
        if existing_bundle_sets.insert(bundle.required.clone()) {
            let mut cloned = bundle.clone();
            if existing_bundle_ids.contains(&cloned.bundle_id) {
                let mut candidate = format!("{incoming_pack}_{}", cloned.bundle_id);
                let mut suffix = 1usize;
                while existing_bundle_ids.contains(&candidate) {
                    candidate = format!("{incoming_pack}_{}_{suffix}", cloned.bundle_id);
                    suffix += 1;
                }
                cloned.bundle_id = candidate;
            }
            existing_bundle_ids.insert(cloned.bundle_id.clone());
            target.prereqs.push(cloned);
        }
    }

    let mut seen_confusables: BTreeSet<(LpId, ConfusableRelation, ConfusableDirection)> = target
        .confusables
        .iter()
        .map(|c| (c.target.clone(), c.relation, c.direction))
        .collect();
    for link in &incoming.confusables {
        let key = (link.target.clone(), link.relation, link.direction);
        if seen_confusables.insert(key) {
            target.confusables.push(link.clone());
        }
    }

    let mut seen_soft: BTreeSet<LpId> = target
        .soft_sequence
        .iter()
        .map(|h| h.target.clone())
        .collect();
    for hint in &incoming.soft_sequence {
        if seen_soft.insert(hint.target.clone()) {
            target.soft_sequence.push(hint.clone());
        }
    }

    let mut seen_copractice: BTreeSet<(LpId, kg_graph::CoPracticeMode)> = target
        .co_practice
        .iter()
        .map(|c| (c.partner.clone(), c.mode))
        .collect();
    for link in &incoming.co_practice {
        if seen_copractice.insert((link.partner.clone(), link.mode)) {
            target.co_practice.push(link.clone());
        }
    }
}

fn scaffold_matches_defined_lp(scaffold: &ScaffoldId, defined_lps: &BTreeSet<LpId>) -> bool {
    let raw = scaffold.as_str();
    defined_lps.contains(&LpId::from(raw))
        || raw
            .strip_prefix("ext:")
            .is_some_and(|stripped| defined_lps.contains(&LpId::from(stripped)))
}

struct MergedPacks {
    graph: LpGraph,
    lp_packs: BTreeMap<LpId, Vec<String>>,
    prompt_packs: BTreeMap<PromptId, Vec<String>>,
    raw_lp_count: usize,
    unresolved_external_scaffolds_count: usize,
}

fn build_merged_graph(
    loaded: &[LoadedPack],
    agreed_edition: &EditionId,
    agreed_digest: Option<&str>,
) -> Result<MergedPacks> {
    let fixture_origin = if loaded
        .iter()
        .any(|p| p.graph.fixture_origin == FixtureOrigin::SymbolicFixture)
    {
        FixtureOrigin::SymbolicFixture
    } else {
        FixtureOrigin::EditionContent
    };
    let is_ratified = agreed_edition.is_ratified();
    let merged_edition = if is_ratified {
        agreed_edition.clone()
    } else {
        EditionId::from(STAGED_UNRATIFIED_EDITION)
    };
    let mut merged = LpGraph::new(merged_edition.clone(), fixture_origin);
    if is_ratified {
        merged.edition_digest = agreed_digest.map(str::to_owned);
    }
    let mut lp_packs: BTreeMap<LpId, Vec<String>> = BTreeMap::new();
    let mut prompt_packs: BTreeMap<PromptId, Vec<String>> = BTreeMap::new();
    let mut raw_scaffolds: BTreeSet<ScaffoldId> = BTreeSet::new();
    let mut raw_lp_count = 0usize;

    for pack in loaded {
        raw_lp_count += pack.graph.nodes.len();
        raw_scaffolds.extend(pack.graph.external_scaffolds.iter().cloned());

        for (lp_id, node) in &pack.graph.nodes {
            if let Some(existing) = merged.nodes.get_mut(lp_id) {
                let first_pack = lp_packs[lp_id]
                    .first()
                    .map(String::as_str)
                    .unwrap_or("unknown");
                check_overlap_core_identity(lp_id, first_pack, existing, &pack.name, node)?;
                merge_overlapping_node(existing, node, &pack.name);
            } else {
                let mut normalized = node.clone();
                normalized.edition = merged_edition.clone();
                merged.nodes.insert(lp_id.clone(), normalized);
            }
            lp_packs
                .entry(lp_id.clone())
                .or_default()
                .push(pack.name.clone());
        }

        for (prompt_id, prompt) in &pack.graph.prompts {
            prompt_packs
                .entry(prompt_id.clone())
                .or_default()
                .push(pack.name.clone());
            merged
                .prompts
                .entry(prompt_id.clone())
                .or_insert_with(|| prompt.clone());
        }
    }

    let defined_lps: BTreeSet<LpId> = merged.nodes.keys().cloned().collect();
    let mut seen_slugs: BTreeMap<&str, &LpId> = BTreeMap::new();
    for (lp_id, node) in &merged.nodes {
        if let Some(prev_lp) = seen_slugs.insert(node.slug.as_str(), lp_id) {
            bail!(
                "duplicate slug {:?} shared by distinct LPs {prev_lp} and {lp_id}",
                node.slug
            );
        }
    }
    for (prompt_id, prompt) in &merged.prompts {
        if !defined_lps.contains(&prompt.target_lp) {
            bail!(
                "prompt {:?} targets undefined LP {:?}",
                prompt_id,
                prompt.target_lp
            );
        }
    }

    let unresolved_external_scaffolds_count = raw_scaffolds
        .iter()
        .filter(|s| !scaffold_matches_defined_lp(s, &defined_lps))
        .count();
    // Preserve declared per-pack external_scaffolds on the merged graph so prompts
    // anchored solely by a scaffold that happens to be staged in another pack
    // (e.g. a ProvidedScaffold starter noun) are never spuriously dropped as
    // unanchored during cycle analysis. `unresolved_external_scaffolds_count`
    // separately reports the exact remaining external scaffolds minus defined LPs.
    merged.external_scaffolds = raw_scaffolds;

    Ok(MergedPacks {
        graph: merged,
        lp_packs,
        prompt_packs,
        raw_lp_count,
        unresolved_external_scaffolds_count,
    })
}

fn is_simulated_production_prompt(prompt: &PromptRecord) -> bool {
    matches!(
        prompt.status,
        ApprovalStatus::Approved | ApprovalStatus::Draft
    ) && !prompt.is_holdout
        && matches!(
            prompt.role,
            PromptRole::ImmediateProbe | PromptRole::DelayedReview
        )
        && !prompt.scaffolds_target
}

fn make_external_stub_node(id: &LpId, slug: String, fixture_origin: FixtureOrigin) -> LpNode {
    LpNode {
        id: id.clone(),
        slug: slug.clone(),
        edition: EditionId::from(STAGED_UNRATIFIED_EDITION),
        domain: LpDomain::Vocab,
        kind: LpKind::LexemeSense,
        band: kg_graph::Band::Unbanded,
        is_tail: false,
        root: Some(RootKind::AtomicUtterance),
        allow_as_temp_scaffold: true,
        fixture_origin,
        morphology_refs: Vec::new(),
        production_contrast: ProductionContrast {
            contrast_axis: kg_graph::ContrastAxis::Semantic,
            target_choice_tag: format!("sim_ext_{slug}"),
            default_or_distractor_tags: vec!["sim_distractor".to_owned()],
            falsifiable_criterion: "simulated external prereq stub".to_owned(),
        },
        prereqs: Vec::new(),
        soft_sequence: Vec::new(),
        co_practice: Vec::new(),
        confusables: Vec::new(),
        register_profile: RegisterProfile::default(),
        utility: UtilityEstimate {
            point: 0.5,
            lower: 0.4,
            upper: 0.6,
            confidence: 0.9,
            blend_tag: "sim_external_stub".to_owned(),
            provenance: Vec::new(),
        },
        evidence_rules: EvidenceRules {
            required_spans: vec![SpanRequirement {
                role: "target".to_owned(),
                span_kind: SpanKind::Continuous,
                host_required: false,
                attachment_constraint: None,
            }],
            discontinuous_groups: Vec::new(),
            lone_fragment_guard: false,
            register_branch_lock: false,
            accepts_unseen_alt_abstain: true,
            allowed_evidence_outcomes: [EvidenceKind::UnaidedCorrect].into_iter().collect(),
        },
        intro_spec: IntroSpec {
            status: IntroStatus::Approved,
            intro_id: Some(format!("sim-ext-intro:{slug}")),
            content_ref: Some(format!("sim://external/{slug}")),
            author_model_family: Some(AuthorModelFamily::ClaudeOpus),
            author_id: Some("sim-author".to_owned()),
            reviewer_id: Some("sim-verifier".to_owned()),
            distinct_intro_prompt_id: None,
        },
        lineage: Lineage::created(),
        source_provenance: None,
    }
}

/// Build an in-memory simulated-approved graph for strict-acyclic cycle and confusable checks.
///
/// Never mutates on-disk files, always keeps `edition_id: "unratified"` and
/// `edition_digest: None` (`rubric_eligible == false`), preserves all in-graph
/// prerequisite, prompt-support, and confusable edges, and stubs only out-of-graph
/// prerequisite/support references as external atomic roots so partial staged corpora
/// never suffer false cycle positives on cross-pack OR-escapes.
fn build_simulated_approved_graph(merged: &LpGraph) -> LpGraph {
    let mut sim = merged.clone();
    sim.edition_id = EditionId::from(STAGED_UNRATIFIED_EDITION);
    sim.edition_digest = None;

    let real_lps: BTreeSet<LpId> = sim.nodes.keys().cloned().collect();
    let mut external_lp_refs: BTreeSet<LpId> = BTreeSet::new();

    for node in sim.nodes.values() {
        for bundle in &node.prereqs {
            for req in &bundle.required {
                if !real_lps.contains(req) {
                    external_lp_refs.insert(req.clone());
                }
            }
        }
    }
    for prompt in sim.prompts.values() {
        for req in &prompt.required_support {
            if !real_lps.contains(req) {
                external_lp_refs.insert(req.clone());
            }
        }
        for scaff in &prompt.scaffolded_support {
            if !real_lps.contains(scaff) {
                external_lp_refs.insert(scaff.clone());
            }
        }
    }

    let mut anchored_prod_prompts: BTreeMap<LpId, bool> = BTreeMap::new();
    let mut any_prod_prompts: BTreeMap<LpId, bool> = BTreeMap::new();
    for prompt in sim.prompts.values() {
        if is_simulated_production_prompt(prompt) {
            any_prod_prompts.insert(prompt.target_lp.clone(), true);
            if !prompt.required_support.is_empty() || !prompt.external_scaffolds.is_empty() {
                anchored_prod_prompts.insert(prompt.target_lp.clone(), true);
            }
        }
    }

    for node in sim.nodes.values_mut() {
        node.edition = EditionId::from(STAGED_UNRATIFIED_EDITION);
        if node.intro_spec.status == IntroStatus::Draft {
            node.intro_spec.status = IntroStatus::Approved;
        }
        if node.intro_spec.status == IntroStatus::Approved {
            if node
                .intro_spec
                .intro_id
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
            {
                node.intro_spec.intro_id = Some(format!("sim-intro:{}", node.slug));
            }
            if node.intro_spec.author_model_family.is_none() {
                node.intro_spec.author_model_family = Some(AuthorModelFamily::ClaudeOpus);
            }
            let author = match node.intro_spec.author_id.as_deref().map(str::trim) {
                Some(a) if !a.is_empty() => a.to_owned(),
                _ => {
                    let fallback = "sim-author".to_owned();
                    node.intro_spec.author_id = Some(fallback.clone());
                    fallback
                }
            };
            let reviewer_missing_or_same = node
                .intro_spec
                .reviewer_id
                .as_deref()
                .map(str::trim)
                .is_none_or(|r| r.is_empty() || r == author);
            if reviewer_missing_or_same {
                let reviewer = if author == "sim-verifier" {
                    "sim-verifier-alt"
                } else {
                    "sim-verifier"
                };
                node.intro_spec.reviewer_id = Some(reviewer.to_owned());
            }
        }

        // Only retain confusables targeting real staged LPs so cross-pack
        // AsymmetricConfusable defects are caught without false positives against
        // unstaged external stubs.
        node.confusables.retain(|c| real_lps.contains(&c.target));

        // Zero-prereq LPs whose prompts became unanchored only because every external
        // scaffold resolved to a staged LP are promoted to atomic roots in memory.
        // Nodes whose prompts carry required_support are left untouched so pure
        // prompt-support cycles are never suppressed.
        if node.prereqs.is_empty()
            && node.root != Some(RootKind::AtomicUtterance)
            && any_prod_prompts.get(&node.id).copied().unwrap_or(false)
            && !anchored_prod_prompts
                .get(&node.id)
                .copied()
                .unwrap_or(false)
        {
            node.root = Some(RootKind::AtomicUtterance);
        }
    }

    for prompt in sim.prompts.values_mut() {
        if prompt.status == ApprovalStatus::Draft {
            prompt.status = ApprovalStatus::Approved;
        }
    }

    let mut used_slugs: BTreeSet<String> = sim.nodes.values().map(|n| n.slug.clone()).collect();
    for ext_id in external_lp_refs {
        let base_slug = format!(
            "__sim_ext_{}",
            ext_id.as_str().replace([':', '.', '/'], "_")
        );
        let mut slug = base_slug.clone();
        let mut suffix = 1usize;
        while !used_slugs.insert(slug.clone()) {
            slug = format!("{base_slug}_{suffix}");
            suffix += 1;
        }
        let stub = make_external_stub_node(&ext_id, slug, sim.fixture_origin);
        sim.nodes.insert(ext_id.clone(), stub);

        let mut pid = PromptId::from(format!("__sim_ext_probe:{}", ext_id.as_str()));
        let mut suffix = 1usize;
        while sim.prompts.contains_key(&pid) {
            pid = PromptId::from(format!("__sim_ext_probe:{}_{suffix}", ext_id.as_str()));
            suffix += 1;
        }
        sim.prompts.insert(
            pid.clone(),
            PromptRecord {
                id: pid,
                target_lp: ext_id,
                role: PromptRole::ImmediateProbe,
                status: ApprovalStatus::Approved,
                is_holdout: false,
                required_support: BTreeSet::new(),
                scaffolded_support: BTreeSet::new(),
                external_scaffolds: BTreeSet::new(),
                scaffolds_target: false,
            },
        );
    }

    sim
}

fn build_pack_override_variant(
    merged: &LpGraph,
    pack: &LoadedPack,
    duplicate_set: &BTreeSet<LpId>,
) -> LpGraph {
    let mut variant = merged.clone();
    for lp_id in duplicate_set {
        if let Some(pack_node) = pack.graph.nodes.get(lp_id) {
            if let Some(slot) = variant.nodes.get_mut(lp_id) {
                slot.prereqs = pack_node.prereqs.clone();
            }
        }
    }
    variant
}

fn verify_frozen_compatible_staged_pack(
    pack: &LoadedPack,
    entry: &FrozenCompatibleBasePack,
) -> Result<()> {
    if pack.graph.edition_id.as_str() != entry.base_edition_id {
        bail!(
            "frozen-compatible base pack {:?} has edition_id {:?}, expected {:?}",
            pack.name,
            pack.graph.edition_id,
            entry.base_edition_id
        );
    }
    let raw_digest = pack.graph.edition_digest.as_deref().ok_or_else(|| {
        anyhow::anyhow!(
            "frozen-compatible base pack {:?} is missing edition_digest",
            pack.name
        )
    })?;
    let norm_digest = normalize_sha256(raw_digest).map_err(|reason| {
        anyhow::anyhow!(
            "frozen-compatible base pack {:?} has invalid edition_digest: {reason}",
            pack.name
        )
    })?;
    if norm_digest != entry.base_edition_digest_hex {
        bail!(
            "frozen-compatible base pack {:?} has edition_digest {:?}, expected pinned sha256:{}",
            pack.name,
            raw_digest,
            entry.base_edition_digest_hex
        );
    }
    if pack.sha256 != entry.lp_graph_sha256 {
        bail!(
            "frozen-compatible base pack {:?} lp-graph.json SHA-256 {} does not match pinned {}",
            pack.name,
            pack.sha256,
            entry.lp_graph_sha256
        );
    }
    if let Some(content_sha256) = pack.content_sha256.as_deref() {
        if content_sha256 != entry.content_sha256 {
            bail!(
                "frozen-compatible base pack {:?} content.json SHA-256 {} does not match pinned {}",
                pack.name,
                content_sha256,
                entry.content_sha256
            );
        }
    }
    Ok(())
}

fn resolve_agreed_edition(loaded: &[LoadedPack]) -> Result<(EditionId, Option<String>)> {
    let first = loaded
        .first()
        .ok_or_else(|| anyhow::anyhow!("no staged packs loaded"))?;

    let all_same_edition = loaded
        .iter()
        .all(|pack| pack.graph.edition_id == first.graph.edition_id);

    if all_same_edition {
        let agreed_edition = first.graph.edition_id.clone();
        let agreed_digest = first.graph.edition_digest.clone();
        let agreed_digest_norm = agreed_digest
            .as_deref()
            .map(normalize_sha256)
            .transpose()
            .map_err(|reason| anyhow::anyhow!("invalid edition_digest: {reason}"))?;

        for pack in &loaded[1..] {
            if agreed_edition.is_ratified() {
                let pack_digest_norm = pack
                    .graph
                    .edition_digest
                    .as_deref()
                    .map(normalize_sha256)
                    .transpose()
                    .map_err(|reason| anyhow::anyhow!("invalid edition_digest: {reason}"))?;
                if pack_digest_norm != agreed_digest_norm
                    || pack.graph.edition_digest != agreed_digest
                {
                    bail!(
                        "ratified staged packs disagree on edition_digest: pack {:?} has {:?}, pack {:?} has {:?}",
                        first.name,
                        agreed_digest,
                        pack.name,
                        pack.graph.edition_digest
                    );
                }
            }
        }
        return Ok((agreed_edition, agreed_digest));
    }

    // Mixed editions: never ratify or allow mixing if any pack is unratified.
    if let Some(unrat) = loaded.iter().find(|pack| !pack.graph.edition_id.is_ratified()) {
        let other = loaded
            .iter()
            .find(|pack| pack.graph.edition_id != unrat.graph.edition_id)
            .unwrap_or(first);
        bail!(
            "staged packs disagree on edition_id: pack {:?} has {:?}, pack {:?} has {:?}",
            other.name,
            other.graph.edition_id,
            unrat.name,
            unrat.graph.edition_id
        );
    }

    let mut frozen_bases: Vec<(&LoadedPack, &'static FrozenCompatibleBasePack)> = Vec::new();
    let mut remaining: Vec<&LoadedPack> = Vec::new();

    for pack in loaded {
        if let Some(entry) = find_frozen_compatible_entry(&pack.name) {
            if pack.graph.edition_id.as_str() == entry.base_edition_id {
                verify_frozen_compatible_staged_pack(pack, entry).map_err(|err| {
                    anyhow::anyhow!("staged packs disagree on edition_id: {err}")
                })?;
                frozen_bases.push((pack, entry));
                continue;
            }
        }
        remaining.push(pack);
    }

    let target_first = remaining.first().copied().ok_or_else(|| {
        anyhow::anyhow!(
            "staged packs disagree on edition_id: no target-edition packs found alongside frozen-compatible base pack(s)"
        )
    })?;
    let target_edition = target_first.graph.edition_id.clone();
    let target_digest = target_first.graph.edition_digest.clone();
    let target_digest_norm = target_digest
        .as_deref()
        .map(normalize_sha256)
        .transpose()
        .map_err(|reason| anyhow::anyhow!("invalid edition_digest: {reason}"))?;

    for pack in &remaining[1..] {
        if pack.graph.edition_id != target_edition {
            bail!(
                "staged packs disagree on edition_id: pack {:?} has {:?}, pack {:?} has {:?}",
                target_first.name,
                target_edition,
                pack.name,
                pack.graph.edition_id
            );
        }
        let pack_digest_norm = pack
            .graph
            .edition_digest
            .as_deref()
            .map(normalize_sha256)
            .transpose()
            .map_err(|reason| anyhow::anyhow!("invalid edition_digest: {reason}"))?;
        if pack_digest_norm != target_digest_norm || pack.graph.edition_digest != target_digest {
            bail!(
                "ratified staged packs disagree on edition_digest: pack {:?} has {:?}, pack {:?} has {:?}",
                target_first.name,
                target_digest,
                pack.name,
                pack.graph.edition_digest
            );
        }
    }

    for (base_pack, entry) in &frozen_bases {
        if !entry
            .allowed_target_editions
            .contains(&target_edition.as_str())
        {
            bail!(
                "staged packs disagree on edition_id: frozen-compatible base pack {:?} ({:?}) is not allowlisted for target edition {:?}",
                base_pack.name,
                base_pack.graph.edition_id,
                target_edition
            );
        }
    }

    Ok((target_edition, target_digest))
}

fn is_partial_corpus_lp_ref(graph: &LpGraph, field: &str, target_id: &str) -> bool {
    let is_lp_ref_field = matches!(
        field,
        "soft_sequence.target"
            | "co_practice.partner"
            | "confusables.target"
            | "lineage.parents"
            | "lineage.superseded_by"
            | "prompt.required_support"
    ) || (field.starts_with("prereqs[") && field.ends_with("].required"));

    if !is_lp_ref_field {
        return false;
    }

    let id = LpId::from(target_id);
    !id.is_symbolic() && !graph.nodes.contains_key(&id)
}

fn has_partial_corpus_prompt_block(graph: &LpGraph, lp: &LpId) -> bool {
    graph.prompts.values().any(|prompt| {
        prompt.target_lp == *lp
            && prompt.is_production_eligible()
            && (!prompt.external_scaffolds.is_empty()
                || prompt
                    .required_support
                    .iter()
                    .any(|req| !graph.nodes.contains_key(req)))
    })
}

fn reaches_partial_corpus_prompt_block(graph: &LpGraph, start: &LpId) -> bool {
    let mut visited = BTreeSet::new();
    let mut queue = std::collections::VecDeque::new();
    if visited.insert(start.clone()) {
        queue.push_back(start.clone());
    }
    while let Some(cur) = queue.pop_front() {
        if has_partial_corpus_prompt_block(graph, &cur) {
            return true;
        }
        if let Some(node) = graph.nodes.get(&cur) {
            for bundle in &node.prereqs {
                for req in &bundle.required {
                    if !graph.nodes.contains_key(req) {
                        return true;
                    }
                    if visited.insert(req.clone()) {
                        queue.push_back(req.clone());
                    }
                }
            }
        }
        for prompt in graph.prompts.values() {
            if prompt.target_lp == cur
                && prompt.is_production_eligible()
                && prompt.is_unscaffolded()
            {
                for req in &prompt.required_support {
                    if !graph.nodes.contains_key(req) {
                        return true;
                    }
                    if visited.insert(req.clone()) {
                        queue.push_back(req.clone());
                    }
                }
            }
        }
    }
    false
}

fn is_partial_corpus_scaffold_trap(
    graph: &LpGraph,
    lp: &LpId,
    reason: &ScaffoldTrapReason,
) -> bool {
    match reason {
        ScaffoldTrapReason::RequiresMutualBootstrapUnderStrictMode => false,
        ScaffoldTrapReason::NoUnscaffoldedPrompt => has_partial_corpus_prompt_block(graph, lp),
        ScaffoldTrapReason::UnscaffoldedPromptNeedsTrappedSupport { missing } => {
            !missing.is_empty()
                && missing
                    .iter()
                    .all(|dep| reaches_partial_corpus_prompt_block(graph, dep))
        }
        ScaffoldTrapReason::PrereqTrappedInScaffold { trapped } => {
            !trapped.is_empty()
                && trapped
                    .iter()
                    .all(|dep| reaches_partial_corpus_prompt_block(graph, dep))
        }
    }
}

fn collect_ratified_blockers(graph: &LpGraph, blockers: &[Blocker], out: &mut BTreeSet<String>) {
    for blocker in blockers {
        match blocker {
            Blocker::DisallowedScaffold {
                prompt,
                lp,
                scaffold,
            } => {
                out.insert(format!(
                    "DisallowedScaffold(prompt={prompt}, lp={lp}, scaffold={scaffold})"
                ));
            }
            Blocker::InvalidIntro { lp, reason } => {
                out.insert(format!("InvalidIntro(lp={lp}, reason={reason:?})"));
            }
            Blocker::MissingSupportPrompt { lp, reason } => {
                out.insert(format!("MissingSupportPrompt(lp={lp}, reason={reason:?})"));
            }
            Blocker::TargetInRequiredSupport { prompt, lp } => {
                out.insert(format!("TargetInRequiredSupport(prompt={prompt}, lp={lp})"));
            }
            Blocker::ScaffoldNotInRequiredSupport { prompt, scaffold } => {
                out.insert(format!(
                    "ScaffoldNotInRequiredSupport(prompt={prompt}, scaffold={scaffold})"
                ));
            }
            Blocker::EditionMismatch {
                lp,
                expected,
                found,
            } => {
                out.insert(format!(
                    "EditionMismatch(lp={lp}, expected={expected}, found={found})"
                ));
            }
            Blocker::KeyMismatch {
                entity,
                expected_key,
                embedded_id,
            } => {
                out.insert(format!(
                    "KeyMismatch(entity={entity}, expected={expected_key}, embedded={embedded_id})"
                ));
            }
            Blocker::DuplicateSlug { slug, lps } => {
                let ids: Vec<&str> = lps.iter().map(LpId::as_str).collect();
                out.insert(format!(
                    "DuplicateSlug(slug={slug}, lps=[{}])",
                    ids.join(", ")
                ));
            }
            Blocker::InvalidIdentifier {
                entity,
                field,
                value,
                reason,
            } => {
                out.insert(format!(
                    "InvalidIdentifier(entity={entity}, field={field}, value={value}, reason={reason})"
                ));
            }
            Blocker::EmptyPrereqBundle { lp, bundle_id } => {
                out.insert(format!("EmptyPrereqBundle(lp={lp}, bundle={bundle_id})"));
            }
            Blocker::InvalidRootHasPrereqs { lp } => {
                out.insert(format!("InvalidRootHasPrereqs(lp={lp})"));
            }
            Blocker::InvalidUtilityInterval { lp } => {
                out.insert(format!("InvalidUtilityInterval(lp={lp})"));
            }
            Blocker::LineageCycle { field, members } => {
                let ids: Vec<&str> = members.iter().map(LpId::as_str).collect();
                out.insert(format!(
                    "LineageCycle(field={field}, members=[{}])",
                    ids.join(", ")
                ));
            }
            Blocker::InvalidLineage { lp, reason } => {
                out.insert(format!("InvalidLineage(lp={lp}, reason={reason:?})"));
            }
            Blocker::SelfReferenceLink { lp, field } => {
                out.insert(format!("SelfReferenceLink(lp={lp}, field={field})"));
            }
            Blocker::InvalidLinkWeight { lp, field, target } => {
                out.insert(format!(
                    "InvalidLinkWeight(lp={lp}, field={field}, target={target})"
                ));
            }
            Blocker::InvalidConfusable { lp, target, reason } => {
                out.insert(format!(
                    "InvalidConfusable(lp={lp}, target={target}, reason={reason})"
                ));
            }
            Blocker::InvalidSchemaVersion { expected, found } => {
                out.insert(format!(
                    "InvalidSchemaVersion(expected={expected}, found={found})"
                ));
            }
            Blocker::EmptyGraph => {
                out.insert("EmptyGraph".to_owned());
            }
            Blocker::MissingRoot { reason } => {
                out.insert(format!("MissingRoot(reason={reason:?})"));
            }
            Blocker::UndeclaredRoot { lp } => {
                out.insert(format!("UndeclaredRoot(lp={lp})"));
            }
            Blocker::InvalidAtomicRootNeedsSupport { lp } => {
                out.insert(format!("InvalidAtomicRootNeedsSupport(lp={lp})"));
            }
            Blocker::ProvidedScaffoldNeverProduced { lp } => {
                out.insert(format!("ProvidedScaffoldNeverProduced(lp={lp})"));
            }
            Blocker::MissingReference {
                source,
                field,
                target_id,
            } => {
                if !is_partial_corpus_lp_ref(graph, field, target_id) {
                    out.insert(format!(
                        "MissingReference(source={source}, field={field}, target={target_id})"
                    ));
                }
            }
            Blocker::ScaffoldOnlyTrap { lp, reason } => {
                if !is_partial_corpus_scaffold_trap(graph, lp, reason) {
                    out.insert(format!("ScaffoldOnlyTrap(lp={lp}, reason={reason:?})"));
                }
            }
            Blocker::UnsatisfiableAndOrCycle { .. }
            | Blocker::AsymmetricConfusable { .. }
            | Blocker::BlockedByUpstream { .. } => {}
        }
    }
}

fn build_report(loaded: &[LoadedPack]) -> Result<StagedAuditReport> {
    let (agreed_edition, agreed_digest) = resolve_agreed_edition(loaded)?;
    let is_ratified = agreed_edition.is_ratified();

    let MergedPacks {
        graph: merged,
        lp_packs,
        prompt_packs,
        raw_lp_count,
        unresolved_external_scaffolds_count,
    } = build_merged_graph(loaded, &agreed_edition, agreed_digest.as_deref())?;

    let mut packs = Vec::with_capacity(loaded.len());
    let mut hasher = Sha256::new();
    for pack in loaded {
        hasher.update(pack.name.as_bytes());
        hasher.update(b":");
        hasher.update(pack.sha256.as_bytes());
        hasher.update(b"\n");
        packs.push(StagedPackSummary {
            name: pack.name.clone(),
            lp_count: pack.graph.nodes.len(),
            prompt_count: pack.graph.prompts.len(),
            sha256: pack.sha256.clone(),
            draft_structural_cycles_count: pack.draft_cycles.len(),
        });
    }
    let combined_packs_sha256 = hex_lower(&hasher.finalize());

    let mut duplicate_lp_ids = Vec::new();
    let mut duplicate_lp_packs = BTreeMap::new();
    for (lp_id, owners) in &lp_packs {
        if owners.len() > 1 {
            duplicate_lp_ids.push(lp_id.clone());
            duplicate_lp_packs.insert(lp_id.clone(), owners.clone());
        }
    }

    let prompt_collisions: Vec<PromptCollision> = prompt_packs
        .iter()
        .filter(|(_, owners)| owners.len() > 1)
        .map(|(prompt_id, owners)| PromptCollision {
            prompt_id: prompt_id.clone(),
            packs: owners.clone(),
        })
        .collect();

    let mut band_counts: BTreeMap<JlptBand, usize> = BTreeMap::from([
        (JlptBand::N5, 0),
        (JlptBand::N4, 0),
        (JlptBand::N3, 0),
        (JlptBand::N2, 0),
        (JlptBand::N1, 0),
    ]);
    let mut domain_counts: BTreeMap<LpDomain, usize> =
        BTreeMap::from([(LpDomain::Grammar, 0), (LpDomain::Vocab, 0)]);
    let mut tail_lp_count = 0usize;

    for node in merged.nodes.values() {
        let jlpt_band: JlptBand = node.band.into();
        *band_counts.entry(jlpt_band).or_insert(0) += 1;
        *domain_counts.entry(node.domain).or_insert(0) += 1;
        if node.is_tail {
            tail_lp_count += 1;
        }
    }

    let strict_cfg = AuditConfig {
        solve_config: SolveConfig {
            graduation_mode: GraduationMode::StrictAcyclic,
            ..SolveConfig::default()
        },
        starvation_config: None,
    };

    let mut merged_draft_structural_cycles = detect_draft_cycles(&merged);
    let audit_target = if is_ratified {
        merged.clone()
    } else {
        build_simulated_approved_graph(&merged)
    };
    let sim_report = audit_graph(&audit_target, &strict_cfg);

    let mut sim_cycles: BTreeSet<Blocker> = sim_report
        .report
        .blockers
        .iter()
        .filter(|b| matches!(b, Blocker::UnsatisfiableAndOrCycle { .. }))
        .cloned()
        .collect();
    let sim_asym: BTreeSet<AsymmetricConfusable> = sim_report
        .report
        .blockers
        .iter()
        .filter_map(|b| match b {
            Blocker::AsymmetricConfusable { lp, target } => Some(AsymmetricConfusable {
                lp: lp.clone(),
                target: target.clone(),
            }),
            _ => None,
        })
        .collect();
    let mut ratified_blocker_set: BTreeSet<String> = BTreeSet::new();
    if is_ratified {
        collect_ratified_blockers(
            &audit_target,
            &sim_report.report.blockers,
            &mut ratified_blocker_set,
        );
    }

    // When overlapping LPs exist, also audit each overlapping pack's own node
    // definitions against the merged graph so unioning prereq bundles can never
    // mask a cycle present under any individual pack's definition.
    if !duplicate_lp_ids.is_empty() {
        let duplicate_set: BTreeSet<LpId> = duplicate_lp_ids.iter().cloned().collect();
        let overlapping_pack_names: BTreeSet<&str> = duplicate_lp_packs
            .values()
            .flat_map(|owners| owners.iter().map(String::as_str))
            .collect();
        for pack in loaded {
            if !overlapping_pack_names.contains(pack.name.as_str()) {
                continue;
            }
            let variant = build_pack_override_variant(&merged, pack, &duplicate_set);
            merged_draft_structural_cycles.extend(detect_draft_cycles(&variant));
            let variant_target = if is_ratified {
                variant
            } else {
                build_simulated_approved_graph(&variant)
            };
            let variant_report = audit_graph(&variant_target, &strict_cfg);
            for blocker in &variant_report.report.blockers {
                if matches!(blocker, Blocker::UnsatisfiableAndOrCycle { .. }) {
                    sim_cycles.insert(blocker.clone());
                }
            }
            if is_ratified {
                collect_ratified_blockers(
                    &variant_target,
                    &variant_report.report.blockers,
                    &mut ratified_blocker_set,
                );
            }
        }
    }

    merged_draft_structural_cycles.sort();
    merged_draft_structural_cycles.dedup();

    let simulated_approved_cycle_count = sim_cycles.len();
    let simulated_approved_asymmetric_confusables: Vec<AsymmetricConfusable> =
        sim_asym.into_iter().collect();
    let simulated_approved_asymmetric_confusable_count =
        simulated_approved_asymmetric_confusables.len();
    let ratified_audit_blockers: Vec<String> = ratified_blocker_set.into_iter().collect();

    let any_pack_draft_cycles = packs.iter().any(|p| p.draft_structural_cycles_count > 0);
    let passed = prompt_collisions.is_empty()
        && !any_pack_draft_cycles
        && merged_draft_structural_cycles.is_empty()
        && simulated_approved_cycle_count == 0
        && simulated_approved_asymmetric_confusable_count == 0
        && ratified_audit_blockers.is_empty();

    let has_symbolic = merged.fixture_origin == FixtureOrigin::SymbolicFixture
        || merged.nodes.iter().any(|(id, node)| {
            node.fixture_origin == FixtureOrigin::SymbolicFixture || id.is_symbolic()
        });
    let (edition_id, rubric_eligible) = if is_ratified {
        (agreed_edition.as_str().to_owned(), passed && !has_symbolic)
    } else {
        (STAGED_UNRATIFIED_EDITION.to_owned(), false)
    };

    Ok(StagedAuditReport {
        schema: STAGED_AUDIT_SCHEMA.to_owned(),
        edition_id,
        rubric_eligible,
        passed,
        pack_count: packs.len(),
        packs,
        raw_lp_count,
        unique_lp_count: merged.nodes.len(),
        unique_prompt_count: merged.prompts.len(),
        duplicate_lp_ids,
        duplicate_lp_packs,
        prompt_collisions,
        band_counts,
        domain_counts,
        tail_lp_count,
        merged_external_scaffolds_count: unresolved_external_scaffolds_count,
        merged_draft_structural_cycles,
        simulated_approved_cycle_count,
        simulated_approved_asymmetric_confusable_count,
        simulated_approved_asymmetric_confusables,
        ratified_audit_blockers,
        combined_packs_sha256,
    })
}

#[cfg(test)]
mod frozen_compat_tests {
    use super::*;
    use kg_graph::{Band, ContrastAxis};

    const V1_0_0_DIGEST: &str =
        "sha256:b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf";
    const V1_1_0_DIGEST: &str =
        "sha256:1111111111111111111111111111111111111111111111111111111111111111";
    const V2_0_0_DIGEST: &str =
        "sha256:2222222222222222222222222222222222222222222222222222222222222222";

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("resolve workspace root")
    }

    fn copy_real_bridge_b(staged_dir: &Path) {
        let src = repo_root().join("data/staged/bridge-b");
        let dst = staged_dir.join("bridge-b");
        fs::create_dir_all(&dst).expect("create bridge-b dir");
        fs::copy(src.join("lp-graph.json"), dst.join("lp-graph.json"))
            .expect("copy bridge-b lp-graph.json");
        fs::copy(src.join("content.json"), dst.join("content.json"))
            .expect("copy bridge-b content.json");
    }

    fn make_approved_root_graph(
        edition_id: &str,
        edition_digest: Option<&str>,
        lp_id: &str,
        slug: &str,
        prompt_id: &str,
    ) -> LpGraph {
        let is_ratified = EditionId::from(edition_id).is_ratified();
        let mut graph = LpGraph::new(edition_id, FixtureOrigin::EditionContent);
        graph.edition_digest = edition_digest.map(str::to_owned);
        let id = LpId::from(lp_id);
        graph.nodes.insert(
            id.clone(),
            LpNode {
                id: id.clone(),
                slug: slug.to_owned(),
                edition: EditionId::from(edition_id),
                domain: LpDomain::Grammar,
                kind: LpKind::Grammar,
                band: Band::N5,
                is_tail: false,
                root: Some(RootKind::AtomicUtterance),
                allow_as_temp_scaffold: true,
                fixture_origin: FixtureOrigin::EditionContent,
                morphology_refs: Vec::new(),
                production_contrast: ProductionContrast {
                    contrast_axis: ContrastAxis::Syntactic,
                    target_choice_tag: format!("target_{slug}"),
                    default_or_distractor_tags: vec!["distractor_0".to_owned()],
                    falsifiable_criterion: "synthetic criterion".to_owned(),
                },
                prereqs: Vec::new(),
                soft_sequence: Vec::new(),
                co_practice: Vec::new(),
                confusables: Vec::new(),
                register_profile: RegisterProfile::default(),
                utility: UtilityEstimate {
                    point: 0.5,
                    lower: 0.4,
                    upper: 0.6,
                    confidence: 0.9,
                    blend_tag: "synthetic_prior".to_owned(),
                    provenance: Vec::new(),
                },
                evidence_rules: EvidenceRules {
                    required_spans: vec![SpanRequirement {
                        role: "target".to_owned(),
                        span_kind: SpanKind::Continuous,
                        host_required: false,
                        attachment_constraint: None,
                    }],
                    discontinuous_groups: Vec::new(),
                    lone_fragment_guard: false,
                    register_branch_lock: false,
                    accepts_unseen_alt_abstain: true,
                    allowed_evidence_outcomes: [EvidenceKind::UnaidedCorrect].into_iter().collect(),
                },
                intro_spec: IntroSpec {
                    status: if is_ratified {
                        IntroStatus::Approved
                    } else {
                        IntroStatus::Draft
                    },
                    intro_id: Some(format!("intro:{slug}")),
                    content_ref: Some(format!("synthetic://{slug}")),
                    author_model_family: Some(AuthorModelFamily::ClaudeOpus),
                    author_id: Some("synth-author".to_owned()),
                    reviewer_id: Some("synth-reviewer".to_owned()),
                    distinct_intro_prompt_id: None,
                },
                lineage: Lineage::created(),
                source_provenance: None,
            },
        );
        graph.prompts.insert(
            PromptId::from(prompt_id),
            PromptRecord {
                id: PromptId::from(prompt_id),
                target_lp: id,
                role: PromptRole::ImmediateProbe,
                status: if is_ratified {
                    ApprovalStatus::Approved
                } else {
                    ApprovalStatus::Draft
                },
                is_holdout: false,
                required_support: BTreeSet::new(),
                scaffolded_support: BTreeSet::new(),
                external_scaffolds: BTreeSet::new(),
                scaffolds_target: false,
            },
        );
        graph
    }

    fn write_graph_pack(staged_dir: &Path, pack_name: &str, graph: &LpGraph) {
        let dir = staged_dir.join(pack_name);
        fs::create_dir_all(&dir).expect("create pack dir");
        fs::write(
            dir.join("lp-graph.json"),
            serde_json::to_vec_pretty(graph).expect("serialize graph"),
        )
        .expect("write lp-graph.json");
    }

    #[test]
    fn frozen_compat_allows_pinned_bridge_b_with_ratified_v1_1_0() {
        let tmp = tempfile::tempdir().expect("tempdir");
        copy_real_bridge_b(tmp.path());
        write_graph_pack(
            tmp.path(),
            "batch-v110-a",
            &make_approved_root_graph(
                "v1.1.0",
                Some(V1_1_0_DIGEST),
                "lp:gram.synth.v110_root",
                "gram.synth.v110_root",
                "st:synth.v110_root/probe",
            ),
        );
        write_graph_pack(
            tmp.path(),
            "batch-v110-b",
            &make_approved_root_graph(
                "v1.1.0",
                Some(V1_1_0_DIGEST),
                "lp:gram.synth.v110_other",
                "gram.synth.v110_other",
                "st:synth.v110_other/probe",
            ),
        );

        let report = audit_staged_dir(tmp.path()).expect("audit_staged_dir should allow bridge-b + v1.1.0");
        assert_eq!(report.edition_id, "v1.1.0");
        assert!(report.passed, "expected passed=true, got: {:?}", report.ratified_audit_blockers);
        assert!(report.rubric_eligible, "expected rubric_eligible=true");
        assert_eq!(report.pack_count, 3);

        // Verify in-memory merged graph promotes all nodes (including bridge-b) to v1.1.0.
        let bridge_bytes = fs::read(tmp.path().join("bridge-b/lp-graph.json")).unwrap();
        let bridge_graph: LpGraph = serde_json::from_slice(&bridge_bytes).unwrap();
        let v110_graph = make_approved_root_graph(
            "v1.1.0",
            Some(V1_1_0_DIGEST),
            "lp:gram.synth.v110_root",
            "gram.synth.v110_root",
            "st:synth.v110_root/probe",
        );
        let loaded = vec![
            LoadedPack {
                name: "batch-v110-a".to_owned(),
                sha256: "unused".to_owned(),
                content_sha256: None,
                graph: v110_graph,
                draft_cycles: Vec::new(),
            },
            LoadedPack {
                name: "bridge-b".to_owned(),
                sha256: sha256_hex(&bridge_bytes),
                content_sha256: Some(sha256_hex(
                    &fs::read(tmp.path().join("bridge-b/content.json")).unwrap(),
                )),
                graph: bridge_graph,
                draft_cycles: Vec::new(),
            },
        ];
        let (agreed_edition, agreed_digest) =
            resolve_agreed_edition(&loaded).expect("resolve_agreed_edition");
        assert_eq!(agreed_edition.as_str(), "v1.1.0");
        assert_eq!(agreed_digest.as_deref(), Some(V1_1_0_DIGEST));
        let merged = build_merged_graph(&loaded, &agreed_edition, agreed_digest.as_deref())
            .expect("build_merged_graph");
        assert_eq!(merged.graph.edition_id.as_str(), "v1.1.0");
        assert_eq!(merged.graph.edition_digest.as_deref(), Some(V1_1_0_DIGEST));
        assert!(
            merged
                .graph
                .nodes
                .values()
                .all(|node| node.edition == EditionId::from("v1.1.0")),
            "merged in-memory nodes must all carry agreed v1.1.0 edition"
        );
    }

    #[test]
    fn frozen_compat_rejects_tampered_bridge_b_graph_content_and_digest() {
        // 1. 1-byte whitespace tamper on bridge-b/lp-graph.json
        let tmp_graph = tempfile::tempdir().expect("tempdir");
        copy_real_bridge_b(tmp_graph.path());
        write_graph_pack(
            tmp_graph.path(),
            "batch-v110",
            &make_approved_root_graph(
                "v1.1.0",
                Some(V1_1_0_DIGEST),
                "lp:gram.synth.v110_root",
                "gram.synth.v110_root",
                "st:synth.v110_root/probe",
            ),
        );
        let mut graph_bytes = fs::read(tmp_graph.path().join("bridge-b/lp-graph.json")).unwrap();
        graph_bytes.push(b' ');
        fs::write(tmp_graph.path().join("bridge-b/lp-graph.json"), graph_bytes).unwrap();
        let err = audit_staged_dir(tmp_graph.path())
            .expect_err("1-byte tamper on bridge-b/lp-graph.json must fail closed");
        assert!(err.to_string().contains("lp-graph.json SHA-256"), "{err:#}");

        // 2. 1-byte whitespace tamper on co-located bridge-b/content.json
        let tmp_content = tempfile::tempdir().expect("tempdir");
        copy_real_bridge_b(tmp_content.path());
        write_graph_pack(
            tmp_content.path(),
            "batch-v110",
            &make_approved_root_graph(
                "v1.1.0",
                Some(V1_1_0_DIGEST),
                "lp:gram.synth.v110_root",
                "gram.synth.v110_root",
                "st:synth.v110_root/probe",
            ),
        );
        let mut content_bytes = fs::read(tmp_content.path().join("bridge-b/content.json")).unwrap();
        content_bytes.push(b' ');
        fs::write(tmp_content.path().join("bridge-b/content.json"), content_bytes).unwrap();
        let err = audit_staged_dir(tmp_content.path())
            .expect_err("1-byte tamper on bridge-b/content.json must fail closed");
        assert!(err.to_string().contains("content.json SHA-256"), "{err:#}");

        // 3. Wrong edition_digest on bridge-b/lp-graph.json
        let tmp_digest = tempfile::tempdir().expect("tempdir");
        copy_real_bridge_b(tmp_digest.path());
        write_graph_pack(
            tmp_digest.path(),
            "batch-v110",
            &make_approved_root_graph(
                "v1.1.0",
                Some(V1_1_0_DIGEST),
                "lp:gram.synth.v110_root",
                "gram.synth.v110_root",
                "st:synth.v110_root/probe",
            ),
        );
        let mut tampered_doc: serde_json::Value = serde_json::from_slice(
            &fs::read(tmp_digest.path().join("bridge-b/lp-graph.json")).unwrap(),
        )
        .unwrap();
        tampered_doc["edition_digest"] = serde_json::json!(V1_1_0_DIGEST);
        fs::write(
            tmp_digest.path().join("bridge-b/lp-graph.json"),
            serde_json::to_vec_pretty(&tampered_doc).unwrap(),
        )
        .unwrap();
        let err = audit_staged_dir(tmp_digest.path())
            .expect_err("wrong edition_digest on bridge-b must fail closed");
        assert!(err.to_string().contains("edition_digest"), "{err:#}");
    }

    #[test]
    fn frozen_compat_rejects_other_v1_0_0_pack_mixing_with_v1_1_0() {
        let tmp = tempfile::tempdir().expect("tempdir");
        copy_real_bridge_b(tmp.path());
        write_graph_pack(
            tmp.path(),
            "starter",
            &make_approved_root_graph(
                "v1.0.0",
                Some(V1_0_0_DIGEST),
                "lp:gram.synth.v100_other",
                "gram.synth.v100_other",
                "st:synth.v100_other/probe",
            ),
        );
        write_graph_pack(
            tmp.path(),
            "batch-v110",
            &make_approved_root_graph(
                "v1.1.0",
                Some(V1_1_0_DIGEST),
                "lp:gram.synth.v110_root",
                "gram.synth.v110_root",
                "st:synth.v110_root/probe",
            ),
        );

        let err = audit_staged_dir(tmp.path())
            .expect_err("non-allowlisted v1.0.0 pack mixing with v1.1.0 must fail closed");
        assert!(err.to_string().contains("disagree on edition_id"), "{err:#}");
    }

    #[test]
    fn frozen_compat_rejects_unratified_mixing_with_bridge_b_and_v1_1_0() {
        let tmp = tempfile::tempdir().expect("tempdir");
        copy_real_bridge_b(tmp.path());
        write_graph_pack(
            tmp.path(),
            "batch-v110",
            &make_approved_root_graph(
                "v1.1.0",
                Some(V1_1_0_DIGEST),
                "lp:gram.synth.v110_root",
                "gram.synth.v110_root",
                "st:synth.v110_root/probe",
            ),
        );
        write_graph_pack(
            tmp.path(),
            "draft-pack",
            &make_approved_root_graph(
                "unratified",
                None,
                "lp:gram.synth.draft",
                "gram.synth.draft",
                "st:synth.draft/probe",
            ),
        );

        let err = audit_staged_dir(tmp.path())
            .expect_err("unratified pack mixing with bridge-b and v1.1.0 must fail closed");
        assert!(err.to_string().contains("disagree on edition_id"), "{err:#}");
    }

    #[test]
    fn frozen_compat_rejects_unapproved_target_edition_v2_0_0() {
        let tmp = tempfile::tempdir().expect("tempdir");
        copy_real_bridge_b(tmp.path());
        write_graph_pack(
            tmp.path(),
            "batch-v200",
            &make_approved_root_graph(
                "v2.0.0",
                Some(V2_0_0_DIGEST),
                "lp:gram.synth.v200_root",
                "gram.synth.v200_root",
                "st:synth.v200_root/probe",
            ),
        );

        let err = audit_staged_dir(tmp.path())
            .expect_err("bridge-b mixing with non-allowlisted v2.0.0 must fail closed");
        assert!(err.to_string().contains("not allowlisted"), "{err:#}");
    }

    #[test]
    fn frozen_compat_preserves_pure_v1_0_0_synthetic_staged() {
        let tmp = tempfile::tempdir().expect("tempdir");
        copy_real_bridge_b(tmp.path());
        write_graph_pack(
            tmp.path(),
            "batch-v100",
            &make_approved_root_graph(
                "v1.0.0",
                Some(V1_0_0_DIGEST),
                "lp:gram.synth.v100_root",
                "gram.synth.v100_root",
                "st:synth.v100_root/probe",
            ),
        );

        let report = audit_staged_dir(tmp.path())
            .expect("pure v1.0.0 synthetic staged audit");
        assert_eq!(report.edition_id, "v1.0.0");
        assert!(report.passed);
        assert!(report.rubric_eligible);
        assert_eq!(report.pack_count, 2);
    }

    #[test]
    fn frozen_compat_live_data_staged_composes_v1_1_0_with_bridge_b() {
        let root = repo_root();
        assert_eq!(
            sha256_hex(&fs::read(root.join("data/staged/bridge-b/content.json")).unwrap()),
            "d41cb3e7cd266a5a70363d6d5515c28375bfddabb5637097d338864b2f94827b"
        );
        assert_eq!(
            sha256_hex(&fs::read(root.join("data/staged/bridge-b/lp-graph.json")).unwrap()),
            "df515a76962d9280f14d6faaf269c7af91f11f27bde30faff9ab8057f1ab1ca5"
        );
        let report = audit_staged_dir(&root.join("data/staged"))
            .expect("live v1.1.0 data/staged audit composing untouched v1.0.0 bridge-b");
        assert_eq!(report.edition_id, "v1.1.0");
        assert!(report.passed);
        assert!(report.rubric_eligible);
        assert_eq!(report.pack_count, 81);
    }
}
