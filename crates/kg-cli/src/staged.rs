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
use kg_contracts::{
    build_legacy_crosswalk_aliases, hex_lower, normalize_sha256, sha256_hex, ContentDigest,
    LEGACY_ID_CROSSWALK_ALIASES,
};
use kg_graph::{
    audit_graph, detect_draft_cycles, ApprovalStatus, AuditConfig, AuthorModelFamily, Blocker,
    ConfusableDirection, ConfusableRelation, DraftStructuralCycle, EditionId, EvidenceKind,
    EvidenceRules, FixtureOrigin, GraduationMode, IntroSpec, IntroStatus, JlptBand, Lineage,
    LpDomain, LpGraph, LpId, LpKind, LpNode, PrereqBundle, ProductionContrast, PromptId,
    PromptRecord, PromptRole, RegisterProfile, RootKind, ScaffoldId, ScaffoldTrapReason,
    SolveConfig, SpanKind, SpanRequirement, UtilityEstimate, SCHEMA_VERSION,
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

/// Deterministic Row 5 `StrictAcyclic` teachability summary over the merged staged graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedTeachabilitySummary {
    pub total_lps: usize,
    pub bootstrapped_lps: usize,
    pub unscaffolded_lps: usize,
    pub strict_unscaffolded_lps: usize,
    pub grammar_total: usize,
    pub grammar_unscaffolded: usize,
    pub vocab_total: usize,
    pub vocab_unscaffolded: usize,
    pub tail_total: usize,
    pub tail_unscaffolded: usize,
    pub promoted_external_scaffold_refs_count: usize,
    pub promoted_atomic_roots_count: usize,
    pub raw_scaffold_only_trap_count: usize,
    pub non_partial_scaffold_only_trap_count: usize,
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
    pub merged_teachability: StagedTeachabilitySummary,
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
    graph: LpGraph,
    draft_cycles: Vec<DraftStructuralCycle>,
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
    audit_and_merge_staged_dir(dir).map(|(report, _)| report)
}

/// Same as [`audit_staged_dir`], also returning the canonical merged [`LpGraph`] with
/// defined `ext:<lp>` scaffolds promoted into `prompt.required_support`.
pub fn audit_and_merge_staged_dir(dir: &Path) -> Result<(StagedAuditReport, LpGraph)> {
    let discovered = discover_staged_packs(dir)?;
    let mut loaded = Vec::with_capacity(discovered.len());

    for pack in discovered {
        let bytes = fs::read(&pack.graph_path)
            .with_context(|| format!("failed to read staged pack {}", pack.graph_path.display()))?;
        let sha256 = sha256_hex(&bytes);
        let graph: LpGraph = serde_json::from_slice(&bytes).with_context(|| {
            format!("failed to parse staged pack {}", pack.graph_path.display())
        })?;
        validate_pack_schema(&pack.name, &graph)
            .with_context(|| format!("invalid staged pack {:?}", pack.name))?;
        let draft_cycles = detect_draft_cycles(&graph);
        loaded.push(LoadedPack {
            name: pack.name,
            sha256,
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

/// Resolves a scaffold identifier (`<lp>` or `ext:<lp>`) to its defined LP if present,
/// applying `LEGACY_ID_CROSSWALK_ALIASES` when the legacy ID is absent from `defined_lps`.
fn resolve_defined_scaffold_lp(
    scaffold: &ScaffoldId,
    defined_lps: &BTreeSet<LpId>,
    aliases: &BTreeMap<String, String>,
) -> Option<LpId> {
    let raw = scaffold.as_str();
    let direct = LpId::from(raw);
    if defined_lps.contains(&direct) {
        return Some(direct);
    }
    let stripped = raw.strip_prefix("ext:").unwrap_or(raw);
    let candidate = LpId::from(stripped);
    if defined_lps.contains(&candidate) {
        return Some(candidate);
    }
    aliases
        .get(stripped)
        .map(|canonical| LpId::from(canonical.as_str()))
}

fn normalize_lp_id_set(
    lps: &mut BTreeSet<LpId>,
    exclude_lp: &LpId,
    aliases: &BTreeMap<String, String>,
) {
    if aliases.is_empty() {
        return;
    }
    let mut normalized = BTreeSet::new();
    for lp in std::mem::take(lps) {
        let mapped = aliases
            .get(lp.as_str())
            .map(|canonical| LpId::from(canonical.as_str()))
            .unwrap_or(lp);
        if &mapped != exclude_lp {
            normalized.insert(mapped);
        }
    }
    *lps = normalized;
}

fn normalize_prereq_bundles(
    lp_id: &LpId,
    prereqs: &mut Vec<PrereqBundle>,
    aliases: &BTreeMap<String, String>,
) {
    if aliases.is_empty() || prereqs.is_empty() {
        return;
    }
    let mut seen_sets: BTreeSet<BTreeSet<LpId>> = BTreeSet::new();
    let mut out = Vec::with_capacity(prereqs.len());
    for mut bundle in std::mem::take(prereqs) {
        let was_non_empty = !bundle.required.is_empty();
        normalize_lp_id_set(&mut bundle.required, lp_id, aliases);
        if was_non_empty && bundle.required.is_empty() {
            continue;
        }
        if seen_sets.insert(bundle.required.clone()) {
            out.push(bundle);
        }
    }
    *prereqs = out;
}

struct MergedPacks {
    graph: LpGraph,
    crosswalk_aliases: BTreeMap<String, String>,
    lp_packs: BTreeMap<LpId, Vec<String>>,
    prompt_packs: BTreeMap<PromptId, Vec<String>>,
    raw_lp_count: usize,
    unresolved_external_scaffolds_count: usize,
    promoted_external_scaffold_refs_count: usize,
    promoted_atomic_roots_count: usize,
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
    let defined_lp_strings: BTreeSet<String> = defined_lps
        .iter()
        .map(|id| id.as_str().to_owned())
        .collect();
    let crosswalk_aliases = build_legacy_crosswalk_aliases(&defined_lp_strings);
    const _: &[(&str, &str)] = LEGACY_ID_CROSSWALK_ALIASES;

    if !crosswalk_aliases.is_empty() {
        for (lp_id, node) in &mut merged.nodes {
            normalize_prereq_bundles(lp_id, &mut node.prereqs, &crosswalk_aliases);
        }
    }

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

    let mut promoted_external_scaffold_refs_count = 0usize;
    for prompt in merged.prompts.values_mut() {
        normalize_lp_id_set(
            &mut prompt.required_support,
            &prompt.target_lp,
            &crosswalk_aliases,
        );
        normalize_lp_id_set(
            &mut prompt.scaffolded_support,
            &prompt.target_lp,
            &crosswalk_aliases,
        );
        let mut remaining_external = BTreeSet::new();
        for ext in std::mem::take(&mut prompt.external_scaffolds) {
            if let Some(defined_lp) =
                resolve_defined_scaffold_lp(&ext, &defined_lps, &crosswalk_aliases)
            {
                promoted_external_scaffold_refs_count += 1;
                // Avoid creating a TargetInRequiredSupport self-loop when an
                // external_scaffolds entry resolves to the prompt's own target_lp.
                if defined_lp != prompt.target_lp {
                    prompt.required_support.insert(defined_lp);
                }
            } else {
                remaining_external.insert(ext);
            }
        }
        prompt.external_scaffolds = remaining_external;
    }

    // Retain only genuinely unresolved external scaffolds on the merged graph so
    // `merged.external_scaffolds` stays aligned with `prompt.external_scaffolds`.
    merged.external_scaffolds = raw_scaffolds
        .into_iter()
        .filter(|s| resolve_defined_scaffold_lp(s, &defined_lps, &crosswalk_aliases).is_none())
        .collect();
    let unresolved_external_scaffolds_count = merged.external_scaffolds.len();

    // Promote zero-prereq ProvidedScaffold roots to AtomicUtterance once an
    // overlapping pack (e.g. `atomic-roots-v2`) contributes a zero-support
    // unscaffolded production prompt; nodes without one (e.g. held-out
    // `lp:lex.sensei.teacher`) remain ProvidedScaffold.
    let atomic_ready_lps: BTreeSet<LpId> = merged
        .prompts
        .values()
        .filter(|prompt| {
            let role_eligible = if is_ratified {
                prompt.is_production_eligible()
            } else {
                is_simulated_production_prompt(prompt)
            };
            role_eligible && prompt.required_support.is_empty() && prompt.is_unscaffolded()
        })
        .map(|prompt| prompt.target_lp.clone())
        .collect();
    let mut promoted_atomic_roots_count = 0usize;
    for (lp_id, node) in &mut merged.nodes {
        if node.root == Some(RootKind::ProvidedScaffold)
            && node.prereqs.is_empty()
            && atomic_ready_lps.contains(lp_id)
        {
            node.root = Some(RootKind::AtomicUtterance);
            promoted_atomic_roots_count += 1;
        }
    }

    Ok(MergedPacks {
        graph: merged,
        crosswalk_aliases,
        lp_packs,
        prompt_packs,
        raw_lp_count,
        unresolved_external_scaffolds_count,
        promoted_external_scaffold_refs_count,
        promoted_atomic_roots_count,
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
    aliases: &BTreeMap<String, String>,
) -> LpGraph {
    let mut variant = merged.clone();
    for lp_id in duplicate_set {
        if let Some(pack_node) = pack.graph.nodes.get(lp_id) {
            if let Some(slot) = variant.nodes.get_mut(lp_id) {
                slot.prereqs = pack_node.prereqs.clone();
                normalize_prereq_bundles(lp_id, &mut slot.prereqs, aliases);
            }
        }
    }
    variant
}

fn resolve_agreed_edition(loaded: &[LoadedPack]) -> Result<(EditionId, Option<String>)> {
    let first = loaded
        .first()
        .ok_or_else(|| anyhow::anyhow!("no staged packs loaded"))?;

    if let Some(other) = loaded
        .iter()
        .find(|pack| pack.graph.edition_id != first.graph.edition_id)
    {
        bail!(
            "staged packs disagree on edition_id: pack {:?} has {:?}, pack {:?} has {:?}",
            first.name,
            first.graph.edition_id,
            other.name,
            other.graph.edition_id
        );
    }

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

    Ok((agreed_edition, agreed_digest))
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

fn graduated_u_strict_lps(report: &kg_graph::GraphAuditReport) -> BTreeSet<LpId> {
    let trapped: BTreeSet<&LpId> = report
        .report
        .blockers
        .iter()
        .filter_map(|blocker| match blocker {
            Blocker::ScaffoldOnlyTrap { lp, .. } => Some(lp),
            _ => None,
        })
        .collect();
    report
        .report
        .unlock_rounds
        .keys()
        .filter(|lp| !trapped.contains(lp))
        .cloned()
        .collect()
}

fn reaches_partial_corpus_prompt_block(
    graph: &LpGraph,
    graduated_u_strict: &BTreeSet<LpId>,
    start: &LpId,
) -> bool {
    if graduated_u_strict.contains(start) {
        return false;
    }
    let mut visited = BTreeSet::new();
    let mut queue = std::collections::VecDeque::new();
    if visited.insert(start.clone()) {
        queue.push_back(start.clone());
    }
    while let Some(cur) = queue.pop_front() {
        if graduated_u_strict.contains(&cur) {
            continue;
        }
        if has_partial_corpus_prompt_block(graph, &cur) {
            return true;
        }
        if let Some(node) = graph.nodes.get(&cur) {
            let prereq_satisfied_in_u_strict = node.prereqs.iter().any(|bundle| {
                !bundle.required.is_empty()
                    && bundle
                        .required
                        .iter()
                        .all(|req| graduated_u_strict.contains(req))
            });
            if !prereq_satisfied_in_u_strict {
                for bundle in &node.prereqs {
                    for req in &bundle.required {
                        if !graph.nodes.contains_key(req) {
                            return true;
                        }
                        if !graduated_u_strict.contains(req) && visited.insert(req.clone()) {
                            queue.push_back(req.clone());
                        }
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
                    if !graduated_u_strict.contains(req) && visited.insert(req.clone()) {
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
    graduated_u_strict: &BTreeSet<LpId>,
    lp: &LpId,
    reason: &ScaffoldTrapReason,
) -> bool {
    match reason {
        ScaffoldTrapReason::RequiresMutualBootstrapUnderStrictMode => {
            reaches_partial_corpus_prompt_block(graph, graduated_u_strict, lp)
        }
        ScaffoldTrapReason::NoUnscaffoldedPrompt => {
            !graduated_u_strict.contains(lp) && has_partial_corpus_prompt_block(graph, lp)
        }
        ScaffoldTrapReason::UnscaffoldedPromptNeedsTrappedSupport { missing } => {
            !missing.is_empty()
                && missing
                    .iter()
                    .all(|dep| reaches_partial_corpus_prompt_block(graph, graduated_u_strict, dep))
        }
        ScaffoldTrapReason::PrereqTrappedInScaffold { trapped } => {
            !trapped.is_empty()
                && trapped
                    .iter()
                    .all(|dep| reaches_partial_corpus_prompt_block(graph, graduated_u_strict, dep))
        }
    }
}

fn collect_ratified_blockers(
    graph: &LpGraph,
    graduated_u_strict: &BTreeSet<LpId>,
    blockers: &[Blocker],
    out: &mut BTreeSet<String>,
) {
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
                if !is_partial_corpus_scaffold_trap(graph, graduated_u_strict, lp, reason) {
                    out.insert(format!("ScaffoldOnlyTrap(lp={lp}, reason={reason:?})"));
                }
            }
            Blocker::UnsatisfiableAndOrCycle { .. }
            | Blocker::AsymmetricConfusable { .. }
            | Blocker::BlockedByUpstream { .. } => {}
        }
    }
}

fn build_report(loaded: &[LoadedPack]) -> Result<(StagedAuditReport, LpGraph)> {
    let (agreed_edition, agreed_digest) = resolve_agreed_edition(loaded)?;
    let is_ratified = agreed_edition.is_ratified();

    let MergedPacks {
        graph: merged,
        crosswalk_aliases,
        lp_packs,
        prompt_packs,
        raw_lp_count,
        unresolved_external_scaffolds_count,
        promoted_external_scaffold_refs_count,
        promoted_atomic_roots_count,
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

    let sim_graduated_u_strict = graduated_u_strict_lps(&sim_report);
    let raw_scaffold_only_trap_count = sim_report
        .report
        .blockers
        .iter()
        .filter(|b| matches!(b, Blocker::ScaffoldOnlyTrap { .. }))
        .count();
    let non_partial_scaffold_only_trap_count = sim_report
        .report
        .blockers
        .iter()
        .filter(|b| match b {
            Blocker::ScaffoldOnlyTrap { lp, reason } => {
                !is_partial_corpus_scaffold_trap(&audit_target, &sim_graduated_u_strict, lp, reason)
            }
            _ => false,
        })
        .count();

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
            &sim_graduated_u_strict,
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
            let variant =
                build_pack_override_variant(&merged, pack, &duplicate_set, &crosswalk_aliases);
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
                let variant_graduated_u_strict = graduated_u_strict_lps(&variant_report);
                collect_ratified_blockers(
                    &variant_target,
                    &variant_graduated_u_strict,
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

    let summary = &sim_report.report.summary;
    let merged_teachability = StagedTeachabilitySummary {
        total_lps: summary.total_lps,
        bootstrapped_lps: summary.bootstrapped_lps,
        unscaffolded_lps: summary.unscaffolded_lps,
        strict_unscaffolded_lps: summary.strict_unscaffolded_lps,
        grammar_total: summary.grammar_total,
        grammar_unscaffolded: summary.grammar_unscaffolded,
        vocab_total: summary.vocab_total,
        vocab_unscaffolded: summary.vocab_unscaffolded,
        tail_total: summary.tail_total,
        tail_unscaffolded: summary.tail_unscaffolded,
        promoted_external_scaffold_refs_count,
        promoted_atomic_roots_count,
        raw_scaffold_only_trap_count,
        non_partial_scaffold_only_trap_count,
    };

    let report = StagedAuditReport {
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
        merged_teachability,
        merged_draft_structural_cycles,
        simulated_approved_cycle_count,
        simulated_approved_asymmetric_confusable_count,
        simulated_approved_asymmetric_confusables,
        ratified_audit_blockers,
        combined_packs_sha256,
    };
    Ok((report, merged))
}

#[cfg(test)]
mod uniform_edition_tests {
    use super::*;
    use kg_graph::{Band, ContrastAxis};

    const V1_0_0_DIGEST: &str =
        "sha256:b59a5766c0680313c490457faac7a69e6f0198c1dfcc8a81ae341240e352a0cf";
    const V1_1_0_DIGEST: &str =
        "sha256:1111111111111111111111111111111111111111111111111111111111111111";

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("resolve workspace root")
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
    fn uniform_edition_rejects_mixed_v1_0_0_and_unratified_packs() {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_graph_pack(
            tmp.path(),
            "bridge-b",
            &make_approved_root_graph(
                "v1.0.0",
                Some(V1_0_0_DIGEST),
                "lp:gram.synth.v100_bridge",
                "gram.synth.v100_bridge",
                "st:synth.v100_bridge/probe",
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
            .expect_err("after D39 retirement, mixing v1.0.0 bridge-b with v1.1.0 must fail closed");
        assert!(err.to_string().contains("disagree on edition_id"), "{err:#}");

        let tmp_unrat = tempfile::tempdir().expect("tempdir");
        write_graph_pack(
            tmp_unrat.path(),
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
            tmp_unrat.path(),
            "draft-pack",
            &make_approved_root_graph(
                "unratified",
                None,
                "lp:gram.synth.draft",
                "gram.synth.draft",
                "st:synth.draft/probe",
            ),
        );
        let err_unrat = audit_staged_dir(tmp_unrat.path())
            .expect_err("unratified mixing with v1.1.0 must fail closed");
        assert!(
            err_unrat.to_string().contains("disagree on edition_id"),
            "{err_unrat:#}"
        );
    }

    #[test]
    fn live_data_staged_is_uniform_v1_1_0_across_86_packs() {
        let root = repo_root();
        assert_eq!(
            sha256_hex(&fs::read(root.join("data/staged/bridge-b/content.json")).unwrap()),
            "bcfb46394304a45c93186657449bd8e970d1db85a968df6862497b25f72fab37"
        );
        assert_eq!(
            sha256_hex(&fs::read(root.join("data/staged/bridge-b/lp-graph.json")).unwrap()),
            "8cbd8ac7f232231cd32077e9676f86769efaf254e5d0cdfd8b0dc2ba901e8ad9"
        );
        let (report, merged) = audit_and_merge_staged_dir(&root.join("data/staged"))
            .expect("live uniform v1.1.0 93-pack data/staged audit");
        assert_eq!(report.edition_id, "v1.1.0");
        assert!(report.passed);
        assert!(report.rubric_eligible);
        assert_eq!(report.pack_count, 93);
        assert_eq!(report.merged_external_scaffolds_count, 1618);
        assert_eq!(merged.external_scaffolds.len(), 1618);
        assert_eq!(report.simulated_approved_cycle_count, 0);
        assert_eq!(report.merged_teachability.total_lps, 2876);
        assert_eq!(report.merged_teachability.bootstrapped_lps, 2871);
        assert_eq!(report.merged_teachability.unscaffolded_lps, 2707);
        assert_eq!(report.merged_teachability.strict_unscaffolded_lps, 2707);
        assert_eq!(report.merged_teachability.grammar_unscaffolded, 1132);
        assert_eq!(report.merged_teachability.vocab_unscaffolded, 1575);
        assert_eq!(report.merged_teachability.tail_unscaffolded, 199);
        assert_eq!(report.merged_teachability.promoted_atomic_roots_count, 14);
        assert_eq!(
            report
                .merged_teachability
                .promoted_external_scaffold_refs_count,
            74422
        );
        assert_eq!(
            report
                .merged_teachability
                .non_partial_scaffold_only_trap_count,
            0
        );
        assert_eq!(
            merged
                .nodes
                .get(&LpId::from("lp:lex.sensei.teacher"))
                .expect("sensei node")
                .root,
            Some(RootKind::ProvidedScaffold)
        );
        assert_eq!(
            merged
                .nodes
                .get(&LpId::from("lp:lex.mizu.water"))
                .expect("mizu node")
                .root,
            Some(RootKind::AtomicUtterance)
        );
    }

    fn make_ratified_prompt(
        id: &str,
        target_lp: &str,
        required: &[&str],
        external: &[&str],
    ) -> PromptRecord {
        PromptRecord {
            id: PromptId::from(id),
            target_lp: LpId::from(target_lp),
            role: PromptRole::ImmediateProbe,
            status: ApprovalStatus::Approved,
            is_holdout: false,
            required_support: required.iter().map(|s| LpId::from(*s)).collect(),
            scaffolded_support: BTreeSet::new(),
            external_scaffolds: external.iter().map(|s| ScaffoldId::from(*s)).collect(),
            scaffolds_target: false,
        }
    }

    #[test]
    fn ext_promotion_handles_defined_undefined_self_loop_provided_root_and_cycles() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // Pack A: ProvidedScaffold root r0 (with zero-support probe_atomic + self-loop probe)
        // plus ProvidedScaffold root r_held (no zero-support prompt -> stays ProvidedScaffold).
        let mut pack_a =
            make_approved_root_graph("v1.1.0", Some(V1_1_0_DIGEST), "lp:gram.synth.r0", "gram.synth.r0", "st:synth.r0/probe_atomic");
        pack_a
            .nodes
            .get_mut(&LpId::from("lp:gram.synth.r0"))
            .unwrap()
            .root = Some(RootKind::ProvidedScaffold);
        pack_a
            .external_scaffolds
            .insert(ScaffoldId::from("ext:lp:gram.synth.r0"));
        pack_a.prompts.insert(
            PromptId::from("st:synth.r0/self_ext"),
            make_ratified_prompt(
                "st:synth.r0/self_ext",
                "lp:gram.synth.r0",
                &[],
                &["ext:lp:gram.synth.r0"],
            ),
        );

        let mut held_pack = make_approved_root_graph(
            "v1.1.0",
            Some(V1_1_0_DIGEST),
            "lp:lex.synth.held",
            "lex.synth.held",
            "st:synth.held/probe",
        );
        held_pack
            .nodes
            .get_mut(&LpId::from("lp:lex.synth.held"))
            .unwrap()
            .root = Some(RootKind::ProvidedScaffold);
        held_pack
            .external_scaffolds
            .insert(ScaffoldId::from("ext:lp:gram.synth.r0"));
        held_pack
            .prompts
            .get_mut(&PromptId::from("st:synth.held/probe"))
            .unwrap()
            .external_scaffolds
            .insert(ScaffoldId::from("ext:lp:gram.synth.r0"));

        // Pack B: word1 depends on ext:lp:gram.synth.r0 (defined in Pack A) and
        // word2 depends on ext:lp:lex.synth.missing (undefined across all packs).
        let mut pack_b = make_approved_root_graph(
            "v1.1.0",
            Some(V1_1_0_DIGEST),
            "lp:lex.synth.word1",
            "lex.synth.word1",
            "st:synth.word1/probe",
        );
        {
            let w1 = pack_b.nodes.get_mut(&LpId::from("lp:lex.synth.word1")).unwrap();
            w1.domain = LpDomain::Vocab;
            w1.kind = LpKind::LexemeSense;
            w1.root = None;
            w1.prereqs.push(kg_graph::PrereqBundle {
                bundle_id: "b_r0".to_owned(),
                required: [LpId::from("lp:gram.synth.r0")].into_iter().collect(),
                rationale_tag: None,
            });
        }
        pack_b
            .external_scaffolds
            .insert(ScaffoldId::from("ext:lp:gram.synth.r0"));
        pack_b
            .prompts
            .get_mut(&PromptId::from("st:synth.word1/probe"))
            .unwrap()
            .external_scaffolds
            .insert(ScaffoldId::from("ext:lp:gram.synth.r0"));

        let mut w2 = pack_b.nodes[&LpId::from("lp:lex.synth.word1")].clone();
        w2.id = LpId::from("lp:lex.synth.word2");
        w2.slug = "lex.synth.word2".to_owned();
        pack_b.nodes.insert(w2.id.clone(), w2);
        pack_b
            .external_scaffolds
            .insert(ScaffoldId::from("ext:lp:lex.synth.missing"));
        pack_b.prompts.insert(
            PromptId::from("st:synth.word2/probe"),
            make_ratified_prompt(
                "st:synth.word2/probe",
                "lp:lex.synth.word2",
                &["lp:gram.synth.r0"],
                &["ext:lp:gram.synth.r0", "ext:lp:lex.synth.missing"],
            ),
        );

        let clean_dir = tmp.path().join("clean");
        write_graph_pack(&clean_dir, "pack_a", &pack_a);
        write_graph_pack(&clean_dir, "pack_b", &pack_b);
        write_graph_pack(&clean_dir, "pack_c", &held_pack);

        let (report, merged) = audit_and_merge_staged_dir(&clean_dir).expect("clean merged audit");
        assert!(report.passed, "unexpected failure: {}", report.failure_summary());
        assert!(report.rubric_eligible);
        assert_eq!(report.simulated_approved_cycle_count, 0);
        assert_eq!(report.merged_external_scaffolds_count, 1);
        assert_eq!(
            merged.external_scaffolds,
            [ScaffoldId::from("ext:lp:lex.synth.missing")]
                .into_iter()
                .collect()
        );
        // Self-loop guard: ext:lp:gram.synth.r0 on st:synth.r0/self_ext is stripped without
        // inserting lp:gram.synth.r0 into required_support.
        let r0_self = &merged.prompts[&PromptId::from("st:synth.r0/self_ext")];
        assert!(r0_self.required_support.is_empty());
        assert!(r0_self.external_scaffolds.is_empty());
        assert!(r0_self.is_unscaffolded());

        // r0 promotes to AtomicUtterance; r_held (no zero-support prompt) stays ProvidedScaffold
        // yet graduates via promoted required_support -> r0.
        assert_eq!(
            merged.nodes[&LpId::from("lp:gram.synth.r0")].root,
            Some(RootKind::AtomicUtterance)
        );
        assert_eq!(
            merged.nodes[&LpId::from("lp:lex.synth.held")].root,
            Some(RootKind::ProvidedScaffold)
        );

        // Defined promotion: word1 has r0 in required_support and zero external_scaffolds -> unscaffolded.
        let p1 = &merged.prompts[&PromptId::from("st:synth.word1/probe")];
        assert!(p1.external_scaffolds.is_empty());
        assert!(p1.required_support.contains(&LpId::from("lp:gram.synth.r0")));
        assert!(p1.is_unscaffolded());

        // Undefined retention: word2 keeps only ext:lp:lex.synth.missing while promoting r0.
        let p2 = &merged.prompts[&PromptId::from("st:synth.word2/probe")];
        assert_eq!(
            p2.external_scaffolds,
            [ScaffoldId::from("ext:lp:lex.synth.missing")]
                .into_iter()
                .collect()
        );
        assert!(p2.required_support.contains(&LpId::from("lp:gram.synth.r0")));
        assert!(!p2.is_unscaffolded());

        // r0, r_held, word1 all graduate under StrictAcyclic; word2 remains trapped on missing ext.
        assert_eq!(report.merged_teachability.total_lps, 4);
        assert_eq!(report.merged_teachability.strict_unscaffolded_lps, 3);
        assert_eq!(report.merged_teachability.promoted_atomic_roots_count, 1);
        assert_eq!(
            report
                .merged_teachability
                .promoted_external_scaffold_refs_count,
            4
        );
        assert_eq!(
            report
                .merged_teachability
                .non_partial_scaffold_only_trap_count,
            0
        );

        // Cross-pack cycle introduced via promoted ext:<defined_lp> must still fail closed.
        let mut cyc_a = make_approved_root_graph(
            "v1.1.0",
            Some(V1_1_0_DIGEST),
            "lp:gram.synth.ca",
            "gram.synth.ca",
            "st:synth.ca/probe",
        );
        cyc_a.nodes.get_mut(&LpId::from("lp:gram.synth.ca")).unwrap().root = None;
        cyc_a
            .external_scaffolds
            .insert(ScaffoldId::from("ext:lp:gram.synth.cb"));
        cyc_a
            .prompts
            .get_mut(&PromptId::from("st:synth.ca/probe"))
            .unwrap()
            .external_scaffolds
            .insert(ScaffoldId::from("ext:lp:gram.synth.cb"));

        let mut cyc_b = make_approved_root_graph(
            "v1.1.0",
            Some(V1_1_0_DIGEST),
            "lp:gram.synth.cb",
            "gram.synth.cb",
            "st:synth.cb/probe",
        );
        cyc_b.nodes.get_mut(&LpId::from("lp:gram.synth.cb")).unwrap().root = None;
        cyc_b
            .external_scaffolds
            .insert(ScaffoldId::from("ext:lp:gram.synth.ca"));
        cyc_b
            .prompts
            .get_mut(&PromptId::from("st:synth.cb/probe"))
            .unwrap()
            .external_scaffolds
            .insert(ScaffoldId::from("ext:lp:gram.synth.ca"));

        let cyc_dir = tmp.path().join("cycle_via_ext");
        write_graph_pack(&cyc_dir, "pack_r", &pack_a);
        write_graph_pack(&cyc_dir, "pack_ca", &cyc_a);
        write_graph_pack(&cyc_dir, "pack_cb", &cyc_b);
        let cyc_report = audit_staged_dir(&cyc_dir).expect("cycle report");
        assert!(!cyc_report.passed);
        assert!(cyc_report.simulated_approved_cycle_count >= 1);
    }

    #[test]
    fn staged_crosswalk_aliases_promote_ext_scaffolds_and_never_shadow() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // Pack A defines canonical roots: lp:lex.michi.way, lp:disc.arigatou-gozaimashita.thank-you-past,
        // and lp:morph.irreg-suru.plain-neg.
        let mut pack_a = make_approved_root_graph(
            "v1.1.0",
            Some(V1_1_0_DIGEST),
            "lp:lex.michi.way",
            "lex.michi.way",
            "st:synth.michi/probe",
        );
        for (lid, slug, pid) in [
            (
                "lp:disc.arigatou-gozaimashita.thank-you-past",
                "disc.arigatou-gozaimashita.thank-you-past",
                "st:synth.arigatou/probe",
            ),
            (
                "lp:morph.irreg-suru.plain-neg",
                "morph.irreg-suru.plain-neg",
                "st:synth.suru_neg/probe",
            ),
        ] {
            let mut n = pack_a.nodes[&LpId::from("lp:lex.michi.way")].clone();
            n.id = LpId::from(lid);
            n.slug = slug.to_owned();
            pack_a.nodes.insert(n.id.clone(), n);
            pack_a
                .prompts
                .insert(PromptId::from(pid), make_ratified_prompt(pid, lid, &[], &[]));
        }

        // Pack B defines a target LP whose prereq and external_scaffolds use legacy Cat-A IDs.
        let mut pack_b = make_approved_root_graph(
            "v1.1.0",
            Some(V1_1_0_DIGEST),
            "lp:gram.synth.target",
            "gram.synth.target",
            "st:synth.target/probe",
        );
        let target_node = pack_b
            .nodes
            .get_mut(&LpId::from("lp:gram.synth.target"))
            .unwrap();
        target_node.root = None;
        target_node.prereqs.push(kg_graph::PrereqBundle {
            bundle_id: "b0".to_owned(),
            required: [LpId::from("lp:morph.plain-neg.irreg-suru")]
                .into_iter()
                .collect(),
            rationale_tag: None,
        });
        for ext in [
            "ext:lp:lex.michi.road",
            "ext:lp:disc.arigatou-gozaimashita",
        ] {
            pack_b.external_scaffolds.insert(ScaffoldId::from(ext));
        }
        pack_b.prompts.insert(
            PromptId::from("st:synth.target/probe"),
            make_ratified_prompt(
                "st:synth.target/probe",
                "lp:gram.synth.target",
                &[],
                &[
                    "ext:lp:lex.michi.road",
                    "ext:lp:disc.arigatou-gozaimashita",
                ],
            ),
        );

        let dir = tmp.path().join("alias_promote");
        write_graph_pack(&dir, "pack_a", &pack_a);
        write_graph_pack(&dir, "pack_b", &pack_b);
        let (report, merged) = audit_and_merge_staged_dir(&dir).expect("alias promote audit");
        assert!(report.passed, "{}", report.failure_summary());
        assert_eq!(report.merged_external_scaffolds_count, 0);
        assert_eq!(report.merged_teachability.total_lps, 4);
        assert_eq!(report.merged_teachability.strict_unscaffolded_lps, 4);

        let target_prompt = &merged.prompts[&PromptId::from("st:synth.target/probe")];
        assert!(target_prompt.external_scaffolds.is_empty());
        assert!(target_prompt
            .required_support
            .contains(&LpId::from("lp:lex.michi.way")));
        assert!(target_prompt
            .required_support
            .contains(&LpId::from("lp:disc.arigatou-gozaimashita.thank-you-past")));
        assert!(merged.nodes[&LpId::from("lp:gram.synth.target")].prereqs[0]
            .required
            .contains(&LpId::from("lp:morph.irreg-suru.plain-neg")));

        // Never-shadow check: if lp:lex.michi.road is itself defined, it must NOT be rewritten.
        let mut pack_shadow = pack_a.clone();
        let mut road = pack_shadow.nodes[&LpId::from("lp:lex.michi.way")].clone();
        road.id = LpId::from("lp:lex.michi.road");
        road.slug = "lex.michi.road".to_owned();
        pack_shadow.nodes.insert(road.id.clone(), road);
        pack_shadow.prompts.insert(
            PromptId::from("st:synth.road/probe"),
            make_ratified_prompt("st:synth.road/probe", "lp:lex.michi.road", &[], &[]),
        );
        let shadow_dir = tmp.path().join("no_shadow");
        write_graph_pack(&shadow_dir, "pack_a", &pack_shadow);
        write_graph_pack(&shadow_dir, "pack_b", &pack_b);
        let (_, shadow_merged) =
            audit_and_merge_staged_dir(&shadow_dir).expect("no-shadow audit");
        let shadow_prompt = &shadow_merged.prompts[&PromptId::from("st:synth.target/probe")];
        assert!(shadow_prompt
            .required_support
            .contains(&LpId::from("lp:lex.michi.road")));
        assert!(!shadow_prompt
            .required_support
            .contains(&LpId::from("lp:lex.michi.way")));
    }
}
