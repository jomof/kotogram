//! Two-phase AND/OR monotone fixed-point teachability solver and independent witness verifier.
//!
//! - **Phase 0:** Structural integrity & explicit-root validation.
//! - **Phase 1 (LFP):** Compute the bootstrapped/introducible set `B` in exact BFS waves.
//! - **Phase 2 (GFP / LFP):** Compute the unscaffolded graduation set `U ⊆ B`.
//! - **Phase 3 (Residual diagnosis):** Separate intrinsic defects, upstream-blocked nodes,
//!   and exact root-cause unsatisfiable AND/OR cycles (via GFP pruning + iterative Tarjan SCC
//!   + local OR-escape check).
//!
//! All maps/sets use `BTreeMap`/`BTreeSet` so output is strictly deterministic and
//! independent of input insertion order.

use crate::schema::{
    ApprovalStatus, Band, ConfusableDirection, EditionId, FixtureOrigin, IntroSpec, IntroStatus,
    LineageOrigin, LineageStatus, LpDomain, LpGraph, LpId, PromptId, PromptRole, RootKind,
    SCHEMA_VERSION, ScaffoldId,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Schema identifier for serialized `SolveReport` documents.
pub const TEACHABILITY_SCHEMA_VERSION: &str = "kotogram-teachability/v1";

/// Policy for handling mutual-bootstrap clusters during Phase 2 unscaffolded graduation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraduationMode {
    /// Greatest fixed point over `B`: permits finite mutual bootstraps (e.g. `A` introduced
    /// scaffolding `B`, `B` produced unscaffolded with `A`, then `A` produced unscaffolded
    /// with `B`) while reporting them in `mutual_bootstrap_clusters`.
    #[default]
    AllowMutualBootstrap,
    /// Least fixed point over `B`: requires a strictly acyclic unscaffolded graduation order.
    StrictAcyclic,
}

/// Configuration for [`solve_teachability`] and [`verify_witness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolveConfig {
    pub graduation_mode: GraduationMode,
    /// Enforces `AuthorModelFamily ∈ {ClaudeOpus, ClaudeFable}` on approved intros.
    pub enforce_claude_intro_author: bool,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            graduation_mode: GraduationMode::AllowMutualBootstrap,
            enforce_claude_intro_author: true,
        }
    }
}

/// Reason a graph lacks a viable root seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissingRootReason {
    NoDeclaredRoots,
    NoViableRoot,
}

/// Reason an LP fails the introduction gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntroBlockerReason {
    Missing,
    Draft,
    Quarantined,
    MissingIntroId,
    UnapprovedAuthorFamily,
    MissingAuthorOrReviewer,
    ReviewerEqualsAuthor,
    DistinctIntroPromptIsHoldout,
}

/// Reason an LP lacks a locally valid production-eligible prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptBlockerReason {
    NoPrompts,
    DraftOrRejectedOnly,
    HoldoutOnly,
    IntroOrNonProductionOnly,
    TargetScaffoldedOnly,
    AllPromptsLocallyInvalid,
}

/// Reason a bootstrapped LP fails to graduate to unscaffolded production.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "sub_reason", rename_all = "snake_case")]
pub enum ScaffoldTrapReason {
    NoUnscaffoldedPrompt,
    UnscaffoldedPromptNeedsTrappedSupport { missing: Vec<LpId> },
    PrereqTrappedInScaffold { trapped: Vec<LpId> },
    RequiresMutualBootstrapUnderStrictMode,
}

/// Edge types participating in an unsatisfiable AND/OR cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CycleKind {
    Prereq,
    PromptSupport,
    Mixed,
}

/// Reason an LP's lineage metadata violates `docs/spec/lp-schema.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineageBlockerReason {
    UnexpectedParentsForOrigin,
    MissingParentsForOrigin,
    ActiveHasSupersededBy,
    MergedIntoMissingSupersededBy,
    MissingRetiredReason,
}

/// Exact diagnostic blocker emitted by [`solve_teachability`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Blocker {
    InvalidSchemaVersion {
        expected: String,
        found: String,
    },
    EmptyGraph,
    MissingRoot {
        reason: MissingRootReason,
    },
    KeyMismatch {
        entity: String,
        expected_key: String,
        embedded_id: String,
    },
    EditionMismatch {
        lp: LpId,
        expected: EditionId,
        found: EditionId,
    },
    DuplicateSlug {
        slug: String,
        lps: Vec<LpId>,
    },
    MissingReference {
        source: String,
        field: String,
        target_id: String,
    },
    InvalidIdentifier {
        entity: String,
        field: String,
        value: String,
        reason: String,
    },
    SelfReferenceLink {
        lp: LpId,
        field: String,
    },
    InvalidLinkWeight {
        lp: LpId,
        field: String,
        target: LpId,
    },
    InvalidConfusable {
        lp: LpId,
        target: LpId,
        reason: String,
    },
    AsymmetricConfusable {
        lp: LpId,
        target: LpId,
    },
    InvalidLineage {
        lp: LpId,
        reason: LineageBlockerReason,
    },
    LineageCycle {
        field: String,
        members: Vec<LpId>,
    },
    EmptyPrereqBundle {
        lp: LpId,
        bundle_id: String,
    },
    InvalidRootHasPrereqs {
        lp: LpId,
    },
    InvalidUtilityInterval {
        lp: LpId,
    },
    InvalidIntro {
        lp: LpId,
        reason: IntroBlockerReason,
    },
    TargetInRequiredSupport {
        prompt: PromptId,
        lp: LpId,
    },
    ScaffoldNotInRequiredSupport {
        prompt: PromptId,
        scaffold: LpId,
    },
    DisallowedScaffold {
        prompt: PromptId,
        lp: LpId,
        scaffold: LpId,
    },
    MissingSupportPrompt {
        lp: LpId,
        reason: PromptBlockerReason,
    },
    UndeclaredRoot {
        lp: LpId,
    },
    InvalidAtomicRootNeedsSupport {
        lp: LpId,
    },
    ProvidedScaffoldNeverProduced {
        lp: LpId,
    },
    ScaffoldOnlyTrap {
        lp: LpId,
        #[serde(flatten)]
        reason: ScaffoldTrapReason,
    },
    UnsatisfiableAndOrCycle {
        members: Vec<LpId>,
        cycle_kind: CycleKind,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        eliminated_or_blockers: Vec<LpId>,
    },
    BlockedByUpstream {
        lp: LpId,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        missing_prereqs: Vec<LpId>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        missing_prompt_support: Vec<LpId>,
    },
}

/// One step in a deterministic teachability witness ordering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "step", rename_all = "snake_case")]
pub enum WitnessStep {
    Introduce {
        lp: LpId,
        round: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prereq_bundle: Option<String>,
        prompt_id: PromptId,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        used_scaffolds: Vec<LpId>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        external_scaffolds: Vec<ScaffoldId>,
        is_atomic_root: bool,
        already_unscaffolded: bool,
    },
    GraduateUnscaffolded {
        lp: LpId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prereq_bundle: Option<String>,
        prompt_id: PromptId,
    },
}

/// Complete step-by-step witness ordering from zero to unscaffolded production of all LPs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WitnessOrder {
    pub edition: EditionId,
    pub graduation_mode: GraduationMode,
    pub steps: Vec<WitnessStep>,
}

/// Reachability counters for a single difficulty band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BandReachability {
    pub total: usize,
    pub bootstrapped: usize,
    pub unscaffolded: usize,
}

/// Structured summary feeding Scorecard Row 5 without self-certifying or dividing by zero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReachabilitySummary {
    pub total_lps: usize,
    pub bootstrapped_lps: usize,
    pub unscaffolded_lps: usize,
    pub strict_unscaffolded_lps: usize,
    pub grammar_total: usize,
    pub grammar_unscaffolded: usize,
    pub vocab_total: usize,
    pub vocab_unscaffolded: usize,
    /// `0.5 * (grammar_unscaffolded / grammar_total) + 0.5 * (vocab_unscaffolded / vocab_total)`,
    /// or `None` when either domain is empty (no vacuous pass).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub macro_unscaffolded_ratio: Option<f64>,
    pub tail_total: usize,
    pub tail_unscaffolded: usize,
    pub by_band: BTreeMap<Band, BandReachability>,
    pub fixture_origin: FixtureOrigin,
    /// `false` if symbolic fixture, any `lp:sym:` ID is present, or `edition_digest` is `None`.
    pub rubric_eligible: bool,
}

/// Full output of [`solve_teachability`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveReport {
    pub schema_version: String,
    pub edition: EditionId,
    pub graduation_mode: GraduationMode,
    pub teachable: bool,
    pub summary: ReachabilitySummary,
    pub unlock_rounds: BTreeMap<LpId, usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mutual_bootstrap_clusters: Vec<Vec<LpId>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub witness: Option<WitnessOrder>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blockers: Vec<Blocker>,
}

/// Internal compiled view shared with [`crate::starvation`].
pub(crate) struct CompiledBundle {
    pub(crate) owner: usize,
    pub(crate) bundle_id: String,
    pub(crate) required: Vec<usize>,
}

pub(crate) struct CompiledPrompt {
    pub(crate) owner: usize,
    pub(crate) id: PromptId,
    pub(crate) all_required: Vec<usize>,
    pub(crate) unscaffolded_required: Vec<usize>,
    pub(crate) scaffolded_support: Vec<LpId>,
    pub(crate) external_scaffolds: Vec<ScaffoldId>,
    pub(crate) has_provided_scaffold_root: bool,
    pub(crate) is_unscaffolded: bool,
}

impl CompiledPrompt {
    /// Returns `true` iff this prompt is anchored to at least one unscaffolded support,
    /// an explicit `ProvidedScaffold` root, or a registered external scaffold.
    /// (A bare `allow_as_temp_scaffold` non-root cannot mint a disconnected island.)
    pub(crate) fn is_anchored(&self) -> bool {
        !self.unscaffolded_required.is_empty()
            || self.has_provided_scaffold_root
            || !self.external_scaffolds.is_empty()
    }

    pub(crate) fn is_zero_support_unscaffolded(&self) -> bool {
        self.all_required.is_empty() && self.is_unscaffolded
    }
}

pub(crate) struct CompiledGraph {
    pub(crate) ids: Vec<LpId>,
    pub(crate) id_to_idx: BTreeMap<LpId, usize>,
    pub(crate) has_declared_prereqs: Vec<bool>,
    pub(crate) is_atomic_root: Vec<bool>,
    pub(crate) is_provided_scaffold: Vec<bool>,
    pub(crate) is_locally_viable: Vec<bool>,
    pub(crate) bundles: Vec<CompiledBundle>,
    pub(crate) node_bundles: Vec<Vec<usize>>,
    pub(crate) prompts: Vec<CompiledPrompt>,
    pub(crate) node_prompts: Vec<Vec<usize>>,
    pub(crate) rev_bundle: Vec<Vec<usize>>,
    pub(crate) rev_prompt_unscaff: Vec<Vec<usize>>,
    pub(crate) rev_prompt_all: Vec<Vec<usize>>,
}

pub(crate) fn check_intro(
    intro: &IntroSpec,
    enforce_claude: bool,
    graph: &LpGraph,
) -> Result<(), IntroBlockerReason> {
    match intro.status {
        IntroStatus::Missing => return Err(IntroBlockerReason::Missing),
        IntroStatus::Draft => return Err(IntroBlockerReason::Draft),
        IntroStatus::Quarantined => return Err(IntroBlockerReason::Quarantined),
        IntroStatus::Approved => {}
    }
    if intro
        .intro_id
        .as_deref()
        .is_none_or(|s| s.trim().is_empty())
    {
        return Err(IntroBlockerReason::MissingIntroId);
    }
    if enforce_claude
        && !intro
            .author_model_family
            .is_some_and(|f| f.is_authorized_for_learner_prose())
    {
        return Err(IntroBlockerReason::UnapprovedAuthorFamily);
    }
    let author = intro.author_id.as_deref().map(str::trim).unwrap_or("");
    let reviewer = intro.reviewer_id.as_deref().map(str::trim).unwrap_or("");
    if author.is_empty() || reviewer.is_empty() {
        return Err(IntroBlockerReason::MissingAuthorOrReviewer);
    }
    if author == reviewer {
        return Err(IntroBlockerReason::ReviewerEqualsAuthor);
    }
    if let Some(pid) = &intro.distinct_intro_prompt_id
        && let Some(prompt) = graph.prompts.get(pid)
        && (prompt.is_holdout || prompt.role == PromptRole::Holdout)
    {
        return Err(IntroBlockerReason::DistinctIntroPromptIsHoldout);
    }
    Ok(())
}

fn check_non_empty_trimmed(entity: &str, field: &str, value: &str, blockers: &mut Vec<Blocker>) {
    let reason = if value.is_empty() {
        Some("must not be empty")
    } else if value.trim() != value {
        Some("must not have leading or trailing whitespace")
    } else {
        None
    };
    if let Some(reason) = reason {
        blockers.push(Blocker::InvalidIdentifier {
            entity: entity.to_owned(),
            field: field.to_owned(),
            value: value.to_owned(),
            reason: reason.to_owned(),
        });
    }
}

fn validate_graph_envelope_ids(graph: &LpGraph, blockers: &mut Vec<Blocker>) {
    if let Err(err) = kg_contracts::EditionId::try_from(&graph.edition_id) {
        blockers.push(Blocker::InvalidIdentifier {
            entity: "graph".to_owned(),
            field: "edition_id".to_owned(),
            value: graph.edition_id.0.clone(),
            reason: err.to_string(),
        });
    }
    if let Some(digest) = &graph.edition_digest
        && let Err(err) = kg_contracts::ContentDigest::new(digest.as_str())
    {
        blockers.push(Blocker::InvalidIdentifier {
            entity: "graph".to_owned(),
            field: "edition_digest".to_owned(),
            value: digest.clone(),
            reason: err.to_string(),
        });
    }
    for ext in &graph.external_scaffolds {
        check_non_empty_trimmed("external_scaffold", "external_scaffolds", &ext.0, blockers);
    }
}

fn is_valid_unit_weight(weight: f64) -> bool {
    weight.is_finite() && weight > 0.0 && weight <= 1.0
}

fn emit_lineage_cycles(
    field: &str,
    ids: &[LpId],
    edges: &[BTreeSet<usize>],
    blockers: &mut Vec<Blocker>,
) {
    let adj: Vec<Vec<usize>> = edges.iter().map(|s| s.iter().copied().collect()).collect();
    for scc in tarjan_scc(&adj) {
        if scc.len() >= 2 {
            let mut members: Vec<LpId> = scc.into_iter().map(|u| ids[u].clone()).collect();
            members.sort();
            blockers.push(Blocker::LineageCycle {
                field: field.to_owned(),
                members,
            });
        }
    }
}

fn validate_node_links_and_lineage(
    graph: &LpGraph,
    ids: &[LpId],
    id_to_idx: &BTreeMap<LpId, usize>,
    blockers: &mut Vec<Blocker>,
) {
    let n = ids.len();
    let mut parent_edges: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut superseded_edges: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];

    for (u, id) in ids.iter().enumerate() {
        let node = &graph.nodes[id];

        for hint in &node.soft_sequence {
            if !id_to_idx.contains_key(&hint.target) {
                blockers.push(Blocker::MissingReference {
                    source: id.0.clone(),
                    field: "soft_sequence.target".to_owned(),
                    target_id: hint.target.0.clone(),
                });
            } else if &hint.target == id {
                blockers.push(Blocker::SelfReferenceLink {
                    lp: id.clone(),
                    field: "soft_sequence.target".to_owned(),
                });
            }
            if !is_valid_unit_weight(hint.weight) {
                blockers.push(Blocker::InvalidLinkWeight {
                    lp: id.clone(),
                    field: "soft_sequence.weight".to_owned(),
                    target: hint.target.clone(),
                });
            }
        }

        for link in &node.co_practice {
            if !id_to_idx.contains_key(&link.partner) {
                blockers.push(Blocker::MissingReference {
                    source: id.0.clone(),
                    field: "co_practice.partner".to_owned(),
                    target_id: link.partner.0.clone(),
                });
            } else if &link.partner == id {
                blockers.push(Blocker::SelfReferenceLink {
                    lp: id.clone(),
                    field: "co_practice.partner".to_owned(),
                });
            }
            if !is_valid_unit_weight(link.weight) {
                blockers.push(Blocker::InvalidLinkWeight {
                    lp: id.clone(),
                    field: "co_practice.weight".to_owned(),
                    target: link.partner.clone(),
                });
            }
        }

        for link in &node.confusables {
            if !is_valid_unit_weight(link.interference_weight) {
                blockers.push(Blocker::InvalidLinkWeight {
                    lp: id.clone(),
                    field: "confusables.interference_weight".to_owned(),
                    target: link.target.clone(),
                });
            }
            if link.disambiguation_axis.trim().is_empty() {
                blockers.push(Blocker::InvalidConfusable {
                    lp: id.clone(),
                    target: link.target.clone(),
                    reason: "disambiguation_axis must not be empty".to_owned(),
                });
            }
            let Some(target_node) = graph.nodes.get(&link.target) else {
                blockers.push(Blocker::MissingReference {
                    source: id.0.clone(),
                    field: "confusables.target".to_owned(),
                    target_id: link.target.0.clone(),
                });
                continue;
            };
            if &link.target == id {
                blockers.push(Blocker::SelfReferenceLink {
                    lp: id.clone(),
                    field: "confusables.target".to_owned(),
                });
                continue;
            }
            if link.direction == ConfusableDirection::Symmetric {
                let has_reciprocal = target_node.confusables.iter().any(|rev| {
                    &rev.target == id
                        && rev.direction == ConfusableDirection::Symmetric
                        && rev.relation == link.relation
                });
                if !has_reciprocal {
                    blockers.push(Blocker::AsymmetricConfusable {
                        lp: id.clone(),
                        target: link.target.clone(),
                    });
                }
            }
        }

        let lineage = &node.lineage;
        match lineage.origin {
            LineageOrigin::Created | LineageOrigin::DerivedLegacy => {
                if !lineage.parents.is_empty() {
                    blockers.push(Blocker::InvalidLineage {
                        lp: id.clone(),
                        reason: LineageBlockerReason::UnexpectedParentsForOrigin,
                    });
                }
            }
            LineageOrigin::SplitFrom | LineageOrigin::MergedFrom => {
                if lineage.parents.is_empty() {
                    blockers.push(Blocker::InvalidLineage {
                        lp: id.clone(),
                        reason: LineageBlockerReason::MissingParentsForOrigin,
                    });
                }
            }
        }
        match lineage.status {
            LineageStatus::Active => {
                if !lineage.superseded_by.is_empty() {
                    blockers.push(Blocker::InvalidLineage {
                        lp: id.clone(),
                        reason: LineageBlockerReason::ActiveHasSupersededBy,
                    });
                }
            }
            LineageStatus::MergedInto => {
                if lineage.superseded_by.is_empty() {
                    blockers.push(Blocker::InvalidLineage {
                        lp: id.clone(),
                        reason: LineageBlockerReason::MergedIntoMissingSupersededBy,
                    });
                }
                if lineage
                    .retired_reason
                    .as_deref()
                    .is_none_or(|r| r.trim().is_empty())
                {
                    blockers.push(Blocker::InvalidLineage {
                        lp: id.clone(),
                        reason: LineageBlockerReason::MissingRetiredReason,
                    });
                }
            }
            LineageStatus::Retired => {
                if lineage
                    .retired_reason
                    .as_deref()
                    .is_none_or(|r| r.trim().is_empty())
                {
                    blockers.push(Blocker::InvalidLineage {
                        lp: id.clone(),
                        reason: LineageBlockerReason::MissingRetiredReason,
                    });
                }
            }
        }

        for parent in &lineage.parents {
            match id_to_idx.get(parent) {
                None => blockers.push(Blocker::MissingReference {
                    source: id.0.clone(),
                    field: "lineage.parents".to_owned(),
                    target_id: parent.0.clone(),
                }),
                Some(&p_u) if p_u == u => blockers.push(Blocker::SelfReferenceLink {
                    lp: id.clone(),
                    field: "lineage.parents".to_owned(),
                }),
                Some(&p_u) => {
                    parent_edges[u].insert(p_u);
                }
            }
        }
        for replacement in &lineage.superseded_by {
            match id_to_idx.get(replacement) {
                None => blockers.push(Blocker::MissingReference {
                    source: id.0.clone(),
                    field: "lineage.superseded_by".to_owned(),
                    target_id: replacement.0.clone(),
                }),
                Some(&r_u) if r_u == u => blockers.push(Blocker::SelfReferenceLink {
                    lp: id.clone(),
                    field: "lineage.superseded_by".to_owned(),
                }),
                Some(&r_u) => {
                    superseded_edges[u].insert(r_u);
                }
            }
        }
    }

    emit_lineage_cycles("lineage.parents", ids, &parent_edges, blockers);
    emit_lineage_cycles("lineage.superseded_by", ids, &superseded_edges, blockers);
}

pub(crate) fn compile_graph(
    graph: &LpGraph,
    config: &SolveConfig,
    blockers: &mut Vec<Blocker>,
) -> CompiledGraph {
    let ids: Vec<LpId> = graph.nodes.keys().cloned().collect();
    let n = ids.len();
    let mut id_to_idx = BTreeMap::new();
    for (idx, id) in ids.iter().enumerate() {
        id_to_idx.insert(id.clone(), idx);
    }

    let mut in_scaffold_pool = vec![false; n];
    let mut has_declared_prereqs = vec![false; n];
    let mut is_atomic_root = vec![false; n];
    let mut is_provided_scaffold = vec![false; n];
    let mut intro_ok = vec![false; n];
    let mut bundles = Vec::new();
    let mut node_bundles = vec![Vec::new(); n];
    let mut rev_bundle = vec![Vec::new(); n];
    let mut slug_map: BTreeMap<String, Vec<LpId>> = BTreeMap::new();

    for (u, id) in ids.iter().enumerate() {
        let node = &graph.nodes[id];
        if let Err(err) = kg_contracts::LpId::try_from(id) {
            blockers.push(Blocker::InvalidIdentifier {
                entity: "lp".to_owned(),
                field: "id".to_owned(),
                value: id.0.clone(),
                reason: err.to_string(),
            });
        }
        if &node.id != id {
            blockers.push(Blocker::KeyMismatch {
                entity: "lp".to_owned(),
                expected_key: id.0.clone(),
                embedded_id: node.id.0.clone(),
            });
        }
        if let Err(err) = kg_contracts::EditionId::try_from(&node.edition) {
            blockers.push(Blocker::InvalidIdentifier {
                entity: id.0.clone(),
                field: "edition".to_owned(),
                value: node.edition.0.clone(),
                reason: err.to_string(),
            });
        }
        check_non_empty_trimmed(&id.0, "slug", &node.slug, blockers);
        if node.edition != graph.edition_id {
            blockers.push(Blocker::EditionMismatch {
                lp: id.clone(),
                expected: graph.edition_id.clone(),
                found: node.edition.clone(),
            });
        }
        slug_map
            .entry(node.slug.clone())
            .or_default()
            .push(id.clone());

        in_scaffold_pool[u] = node.is_in_scaffold_pool();
        has_declared_prereqs[u] = !node.prereqs.is_empty();
        is_atomic_root[u] = node.root == Some(RootKind::AtomicUtterance);
        is_provided_scaffold[u] = node.root == Some(RootKind::ProvidedScaffold);

        if is_atomic_root[u] && !node.prereqs.is_empty() {
            blockers.push(Blocker::InvalidRootHasPrereqs { lp: id.clone() });
        }
        if !node.utility.is_valid() {
            blockers.push(Blocker::InvalidUtilityInterval { lp: id.clone() });
        }
        match check_intro(&node.intro_spec, config.enforce_claude_intro_author, graph) {
            Ok(()) => intro_ok[u] = true,
            Err(reason) => blockers.push(Blocker::InvalidIntro {
                lp: id.clone(),
                reason,
            }),
        }

        for bundle in &node.prereqs {
            if bundle.required.is_empty() {
                blockers.push(Blocker::EmptyPrereqBundle {
                    lp: id.clone(),
                    bundle_id: bundle.bundle_id.clone(),
                });
                continue;
            }
            let mut req_idx = Vec::with_capacity(bundle.required.len());
            let mut all_found = true;
            for req in &bundle.required {
                if let Some(&r_u) = id_to_idx.get(req) {
                    req_idx.push(r_u);
                } else {
                    all_found = false;
                    blockers.push(Blocker::MissingReference {
                        source: id.0.clone(),
                        field: format!("prereqs[{}].required", bundle.bundle_id),
                        target_id: req.0.clone(),
                    });
                }
            }
            if all_found {
                let b_idx = bundles.len();
                for &r_u in &req_idx {
                    rev_bundle[r_u].push(b_idx);
                }
                bundles.push(CompiledBundle {
                    owner: u,
                    bundle_id: bundle.bundle_id.clone(),
                    required: req_idx,
                });
                node_bundles[u].push(b_idx);
            }
        }
    }

    for (slug, lps) in slug_map {
        if lps.len() > 1 {
            blockers.push(Blocker::DuplicateSlug { slug, lps });
        }
    }

    validate_node_links_and_lineage(graph, &ids, &id_to_idx, blockers);

    let mut prompts_for: Vec<Vec<&crate::schema::PromptRecord>> = vec![Vec::new(); n];
    for (pkey, prompt) in &graph.prompts {
        if let Err(err) = kg_contracts::PromptId::try_from(pkey) {
            blockers.push(Blocker::InvalidIdentifier {
                entity: "prompt".to_owned(),
                field: "id".to_owned(),
                value: pkey.0.clone(),
                reason: err.to_string(),
            });
        }
        if pkey != &prompt.id {
            blockers.push(Blocker::KeyMismatch {
                entity: "prompt".to_owned(),
                expected_key: pkey.0.clone(),
                embedded_id: prompt.id.0.clone(),
            });
        }
        let Some(&owner) = id_to_idx.get(&prompt.target_lp) else {
            blockers.push(Blocker::MissingReference {
                source: pkey.0.clone(),
                field: "prompt.target_lp".to_owned(),
                target_id: prompt.target_lp.0.clone(),
            });
            continue;
        };
        for req in &prompt.required_support {
            if !id_to_idx.contains_key(req) {
                blockers.push(Blocker::MissingReference {
                    source: pkey.0.clone(),
                    field: "prompt.required_support".to_owned(),
                    target_id: req.0.clone(),
                });
            }
        }
        for scaff in &prompt.scaffolded_support {
            if !id_to_idx.contains_key(scaff) {
                blockers.push(Blocker::MissingReference {
                    source: pkey.0.clone(),
                    field: "prompt.scaffolded_support".to_owned(),
                    target_id: scaff.0.clone(),
                });
            }
        }
        for ext in &prompt.external_scaffolds {
            if !graph.external_scaffolds.contains(ext) {
                blockers.push(Blocker::MissingReference {
                    source: pkey.0.clone(),
                    field: "prompt.external_scaffolds".to_owned(),
                    target_id: ext.0.clone(),
                });
            }
        }
        prompts_for[owner].push(prompt);
    }

    let mut prompts = Vec::new();
    let mut node_prompts = vec![Vec::new(); n];
    let mut rev_prompt_unscaff = vec![Vec::new(); n];
    let mut rev_prompt_all = vec![Vec::new(); n];

    for u in 0..n {
        let lp_id = &ids[u];
        for prompt in &prompts_for[u] {
            if !prompt.is_production_eligible() {
                continue;
            }
            let mut valid = true;
            if prompt.scaffolds_target {
                valid = false;
            }
            if prompt.required_support.contains(lp_id) {
                valid = false;
                blockers.push(Blocker::TargetInRequiredSupport {
                    prompt: prompt.id.clone(),
                    lp: lp_id.clone(),
                });
            }
            for scaff in &prompt.scaffolded_support {
                if !prompt.required_support.contains(scaff) {
                    valid = false;
                    blockers.push(Blocker::ScaffoldNotInRequiredSupport {
                        prompt: prompt.id.clone(),
                        scaffold: scaff.clone(),
                    });
                }
                if let Some(&s_u) = id_to_idx.get(scaff) {
                    if !in_scaffold_pool[s_u] {
                        valid = false;
                        blockers.push(Blocker::DisallowedScaffold {
                            prompt: prompt.id.clone(),
                            lp: lp_id.clone(),
                            scaffold: scaff.clone(),
                        });
                    }
                } else {
                    valid = false;
                }
            }
            let mut all_req = Vec::with_capacity(prompt.required_support.len());
            let mut unscaff_req = Vec::new();
            for req in &prompt.required_support {
                if let Some(&r_u) = id_to_idx.get(req) {
                    all_req.push(r_u);
                    if !prompt.scaffolded_support.contains(req) {
                        unscaff_req.push(r_u);
                    }
                } else {
                    valid = false;
                }
            }
            if prompt
                .external_scaffolds
                .iter()
                .any(|e| !graph.external_scaffolds.contains(e))
            {
                valid = false;
            }
            if valid {
                let p_idx = prompts.len();
                for &r_u in &all_req {
                    rev_prompt_all[r_u].push(p_idx);
                }
                for &r_u in &unscaff_req {
                    rev_prompt_unscaff[r_u].push(p_idx);
                }
                let has_provided_scaffold_root = prompt
                    .scaffolded_support
                    .iter()
                    .any(|s| id_to_idx.get(s).is_some_and(|&su| is_provided_scaffold[su]));
                prompts.push(CompiledPrompt {
                    owner: u,
                    id: prompt.id.clone(),
                    all_required: all_req,
                    unscaffolded_required: unscaff_req,
                    scaffolded_support: prompt.scaffolded_support.iter().cloned().collect(),
                    external_scaffolds: prompt.external_scaffolds.iter().cloned().collect(),
                    has_provided_scaffold_root,
                    is_unscaffolded: prompt.is_unscaffolded(),
                });
                node_prompts[u].push(p_idx);
            }
        }
    }

    let mut is_locally_viable = vec![false; n];
    for u in 0..n {
        let lp_id = &ids[u];
        let mut prompt_ok = true;
        if node_prompts[u].is_empty() {
            prompt_ok = false;
            let all_p = &prompts_for[u];
            let reason = if all_p.is_empty() {
                PromptBlockerReason::NoPrompts
            } else if all_p.iter().all(|p| p.status != ApprovalStatus::Approved) {
                PromptBlockerReason::DraftOrRejectedOnly
            } else if all_p
                .iter()
                .filter(|p| p.status == ApprovalStatus::Approved)
                .all(|p| p.is_holdout || p.role == PromptRole::Holdout)
            {
                PromptBlockerReason::HoldoutOnly
            } else if all_p.iter().all(|p| !p.is_production_eligible()) {
                PromptBlockerReason::IntroOrNonProductionOnly
            } else if all_p
                .iter()
                .filter(|p| p.is_production_eligible())
                .all(|p| p.scaffolds_target)
            {
                PromptBlockerReason::TargetScaffoldedOnly
            } else {
                PromptBlockerReason::AllPromptsLocallyInvalid
            };
            blockers.push(Blocker::MissingSupportPrompt {
                lp: lp_id.clone(),
                reason,
            });
        }

        if is_atomic_root[u] {
            let has_zero_prompt = node_prompts[u]
                .iter()
                .any(|&p_idx| prompts[p_idx].is_zero_support_unscaffolded());
            if prompt_ok && !has_zero_prompt {
                blockers.push(Blocker::InvalidAtomicRootNeedsSupport { lp: lp_id.clone() });
            }
            is_locally_viable[u] = intro_ok[u] && !has_declared_prereqs[u] && has_zero_prompt;
        } else {
            let prereq_struct_ok = !has_declared_prereqs[u] || !node_bundles[u].is_empty();
            let anchored = !node_bundles[u].is_empty()
                || node_prompts[u]
                    .iter()
                    .any(|&p_idx| prompts[p_idx].is_anchored());
            if prompt_ok && prereq_struct_ok && !anchored {
                blockers.push(Blocker::UndeclaredRoot { lp: lp_id.clone() });
            }
            is_locally_viable[u] = intro_ok[u] && prereq_struct_ok && prompt_ok && anchored;
        }
    }

    CompiledGraph {
        ids,
        id_to_idx,
        has_declared_prereqs,
        is_atomic_root,
        is_provided_scaffold,
        is_locally_viable,
        bundles,
        node_bundles,
        prompts,
        node_prompts,
        rev_bundle,
        rev_prompt_unscaff,
        rev_prompt_all,
    }
}

/// Returns whether prompt `p_idx` meets the anchoring requirement for its owner `u`.
pub(crate) fn prompt_allowed_for_owner(cg: &CompiledGraph, u: usize, p_idx: usize) -> bool {
    if cg.is_atomic_root[u] {
        cg.prompts[p_idx].is_zero_support_unscaffolded()
    } else if cg.has_declared_prereqs[u] {
        true
    } else {
        cg.prompts[p_idx].is_anchored()
    }
}

fn best_bundle_idx(
    cg: &CompiledGraph,
    u: usize,
    predicate: impl Fn(usize) -> bool,
) -> Option<usize> {
    cg.node_bundles[u]
        .iter()
        .copied()
        .filter(|&b_idx| predicate(b_idx))
        .min_by(|&a, &b| {
            cg.bundles[a]
                .required
                .len()
                .cmp(&cg.bundles[b].required.len())
                .then_with(|| cg.bundles[a].bundle_id.cmp(&cg.bundles[b].bundle_id))
        })
}

pub(crate) fn best_intro_prompt_idx(
    cg: &CompiledGraph,
    u: usize,
    predicate: impl Fn(usize) -> bool,
) -> Option<usize> {
    cg.node_prompts[u]
        .iter()
        .copied()
        .filter(|&p_idx| prompt_allowed_for_owner(cg, u, p_idx) && predicate(p_idx))
        .min_by(|&a, &b| {
            let pa = &cg.prompts[a];
            let pb = &cg.prompts[b];
            (!pa.is_unscaffolded)
                .cmp(&(!pb.is_unscaffolded))
                .then_with(|| {
                    (pa.scaffolded_support.len() + pa.external_scaffolds.len())
                        .cmp(&(pb.scaffolded_support.len() + pb.external_scaffolds.len()))
                })
                .then_with(|| pa.id.cmp(&pb.id))
        })
}

/// Runs the two-phase AND/OR monotone fixed-point teachability solver.
pub fn solve_teachability(graph: &LpGraph, config: &SolveConfig) -> SolveReport {
    let mut blockers = Vec::new();
    if graph.schema_version != SCHEMA_VERSION {
        blockers.push(Blocker::InvalidSchemaVersion {
            expected: SCHEMA_VERSION.to_owned(),
            found: graph.schema_version.clone(),
        });
    }
    validate_graph_envelope_ids(graph, &mut blockers);
    if graph.nodes.is_empty() {
        blockers.push(Blocker::EmptyGraph);
        blockers.sort();
        blockers.dedup();
        let summary = build_summary(graph, &[], &[], &[], &[]);
        return SolveReport {
            schema_version: TEACHABILITY_SCHEMA_VERSION.to_owned(),
            edition: graph.edition_id.clone(),
            graduation_mode: config.graduation_mode,
            teachable: false,
            summary,
            unlock_rounds: BTreeMap::new(),
            mutual_bootstrap_clusters: Vec::new(),
            witness: None,
            blockers,
        };
    }

    let cg = compile_graph(graph, config, &mut blockers);
    let n = cg.ids.len();

    let has_any_declared_root = (0..n).any(|u| cg.is_atomic_root[u] || cg.is_provided_scaffold[u]);
    if !has_any_declared_root {
        blockers.push(Blocker::MissingRoot {
            reason: MissingRootReason::NoDeclaredRoots,
        });
    }

    // --- Phase 1: Round-synchronous LFP for bootstrapped set B ---
    let mut in_b = vec![false; n];
    let mut unlock_round: Vec<Option<usize>> = vec![None; n];
    let mut bundle_rem: Vec<usize> = cg.bundles.iter().map(|b| b.required.len()).collect();
    let mut prompt_rem: Vec<usize> = cg
        .prompts
        .iter()
        .map(|p| p.unscaffolded_required.len())
        .collect();
    let mut sat_bundles = vec![0usize; n];
    let mut sat_prompts = vec![0usize; n];

    for (p_idx, p) in cg.prompts.iter().enumerate() {
        if prompt_rem[p_idx] == 0 && prompt_allowed_for_owner(&cg, p.owner, p_idx) {
            sat_prompts[p.owner] += 1;
        }
    }

    let mut wave: Vec<usize> = Vec::new();
    let mut round1_candidates = BTreeSet::new();
    for (u, &sp) in sat_prompts.iter().enumerate() {
        if !cg.is_locally_viable[u] {
            continue;
        }
        if cg.is_atomic_root[u] {
            wave.push(u);
        } else if !cg.has_declared_prereqs[u] && sp > 0 {
            round1_candidates.insert(u);
        }
    }

    let mut intro_steps: Vec<WitnessStep> = Vec::new();
    let mut intro_was_unscaffolded = vec![false; n];
    let mut intro_prompt_choice: Vec<Option<usize>> = vec![None; n];
    let mut intro_bundle_choice: Vec<Option<usize>> = vec![None; n];

    let mut round = 0usize;
    let mut next_candidates = round1_candidates;
    loop {
        if wave.is_empty() {
            if round == 0 && !next_candidates.is_empty() {
                round = 1;
                wave = next_candidates.into_iter().collect();
                next_candidates = BTreeSet::new();
            } else {
                break;
            }
        }
        wave.sort_unstable();
        for &u in &wave {
            if in_b[u] {
                continue;
            }
            let b_idx = if cg.has_declared_prereqs[u] {
                best_bundle_idx(&cg, u, |bi| bundle_rem[bi] == 0)
            } else {
                None
            };
            let p_idx = best_intro_prompt_idx(&cg, u, |pi| prompt_rem[pi] == 0)
                .expect("queued candidate must have a satisfied prompt");
            let p = &cg.prompts[p_idx];
            in_b[u] = true;
            unlock_round[u] = Some(round);
            intro_was_unscaffolded[u] = p.is_unscaffolded;
            intro_prompt_choice[u] = Some(p_idx);
            intro_bundle_choice[u] = b_idx;
            intro_steps.push(WitnessStep::Introduce {
                lp: cg.ids[u].clone(),
                round,
                prereq_bundle: b_idx.map(|bi| cg.bundles[bi].bundle_id.clone()),
                prompt_id: p.id.clone(),
                used_scaffolds: p.scaffolded_support.clone(),
                external_scaffolds: p.external_scaffolds.clone(),
                is_atomic_root: cg.is_atomic_root[u],
                already_unscaffolded: p.is_unscaffolded,
            });
        }
        for &u in &wave {
            for &bi in &cg.rev_bundle[u] {
                if bundle_rem[bi] > 0 {
                    bundle_rem[bi] -= 1;
                    if bundle_rem[bi] == 0 {
                        let owner = cg.bundles[bi].owner;
                        sat_bundles[owner] += 1;
                        if !in_b[owner]
                            && cg.is_locally_viable[owner]
                            && !cg.is_atomic_root[owner]
                            && sat_prompts[owner] > 0
                        {
                            next_candidates.insert(owner);
                        }
                    }
                }
            }
            for &pi in &cg.rev_prompt_unscaff[u] {
                if prompt_rem[pi] > 0 {
                    prompt_rem[pi] -= 1;
                    let owner = cg.prompts[pi].owner;
                    if prompt_rem[pi] == 0 && prompt_allowed_for_owner(&cg, owner, pi) {
                        sat_prompts[owner] += 1;
                        if !in_b[owner]
                            && cg.is_locally_viable[owner]
                            && !cg.is_atomic_root[owner]
                            && (!cg.has_declared_prereqs[owner] || sat_bundles[owner] > 0)
                        {
                            next_candidates.insert(owner);
                        }
                    }
                }
            }
        }
        if next_candidates.is_empty() {
            break;
        }
        round += 1;
        wave = next_candidates.into_iter().collect();
        next_candidates = BTreeSet::new();
    }

    let bootstrapped_any = in_b.iter().any(|&v| v);
    if !bootstrapped_any && has_any_declared_root {
        blockers.push(Blocker::MissingRoot {
            reason: MissingRootReason::NoViableRoot,
        });
    }

    // --- Phase 2: Unscaffolded graduation U_gfp and U_strict ---
    let in_u_gfp = compute_unscaffolded_gfp(&cg, &in_b);
    let (in_u_strict, strict_order) = compute_unscaffolded_strict_lfp(&cg, &in_u_gfp);
    let mutual_bootstrap_clusters = find_mutual_bootstrap_clusters(&cg, &in_u_gfp, &in_u_strict);

    let in_u_final = match config.graduation_mode {
        GraduationMode::AllowMutualBootstrap => &in_u_gfp,
        GraduationMode::StrictAcyclic => &in_u_strict,
    };

    for u in 0..n {
        if in_b[u] && !in_u_final[u] {
            let reason = if config.graduation_mode == GraduationMode::StrictAcyclic && in_u_gfp[u] {
                ScaffoldTrapReason::RequiresMutualBootstrapUnderStrictMode
            } else {
                let unscaff_prompts: Vec<usize> = cg.node_prompts[u]
                    .iter()
                    .copied()
                    .filter(|&pi| cg.prompts[pi].is_unscaffolded)
                    .collect();
                if unscaff_prompts.is_empty() {
                    ScaffoldTrapReason::NoUnscaffoldedPrompt
                } else if cg.has_declared_prereqs[u]
                    && !cg.node_bundles[u]
                        .iter()
                        .any(|&bi| cg.bundles[bi].required.iter().all(|&r| in_u_final[r]))
                {
                    let mut trapped = BTreeSet::new();
                    for &bi in &cg.node_bundles[u] {
                        for &r in &cg.bundles[bi].required {
                            if in_b[r] && !in_u_final[r] {
                                trapped.insert(cg.ids[r].clone());
                            }
                        }
                    }
                    if trapped.is_empty() {
                        for &bi in &cg.node_bundles[u] {
                            for &r in &cg.bundles[bi].required {
                                if !in_u_final[r] {
                                    trapped.insert(cg.ids[r].clone());
                                }
                            }
                        }
                    }
                    ScaffoldTrapReason::PrereqTrappedInScaffold {
                        trapped: trapped.into_iter().collect(),
                    }
                } else {
                    let mut missing = BTreeSet::new();
                    for pi in unscaff_prompts {
                        for &r in &cg.prompts[pi].all_required {
                            if !in_u_final[r] {
                                missing.insert(cg.ids[r].clone());
                            }
                        }
                    }
                    ScaffoldTrapReason::UnscaffoldedPromptNeedsTrappedSupport {
                        missing: missing.into_iter().collect(),
                    }
                }
            };
            blockers.push(Blocker::ScaffoldOnlyTrap {
                lp: cg.ids[u].clone(),
                reason,
            });
        }
    }

    for (u, &bootstrapped) in in_b.iter().enumerate() {
        if !bootstrapped && cg.is_provided_scaffold[u] {
            blockers.push(Blocker::ProvidedScaffoldNeverProduced {
                lp: cg.ids[u].clone(),
            });
        }
    }

    // --- Phase 3: Residual blocker diagnosis for V \ B ---
    diagnose_residual(&cg, &in_b, &mut blockers);

    blockers.sort();
    blockers.dedup();

    let summary = build_summary(graph, &cg.ids, &in_b, in_u_final, &in_u_strict);
    let unlock_rounds: BTreeMap<LpId, usize> = (0..n)
        .filter_map(|u| unlock_round[u].map(|r| (cg.ids[u].clone(), r)))
        .collect();

    let teachable = blockers.is_empty() && summary.unscaffolded_lps == summary.total_lps;
    let witness = if teachable {
        let mut steps = intro_steps;
        match config.graduation_mode {
            GraduationMode::AllowMutualBootstrap => {
                for (u, &was_unscaff) in intro_was_unscaffolded.iter().enumerate() {
                    if was_unscaff {
                        continue;
                    }
                    let b_idx = if cg.has_declared_prereqs[u] {
                        best_bundle_idx(&cg, u, |bi| {
                            cg.bundles[bi].required.iter().all(|&r| in_u_final[r])
                        })
                    } else {
                        None
                    };
                    let p_idx = best_unscaffolded_prompt_idx(&cg, u, in_u_final)
                        .expect("graduated node must have unscaffolded prompt");
                    steps.push(WitnessStep::GraduateUnscaffolded {
                        lp: cg.ids[u].clone(),
                        prereq_bundle: b_idx.map(|bi| cg.bundles[bi].bundle_id.clone()),
                        prompt_id: cg.prompts[p_idx].id.clone(),
                    });
                }
            }
            GraduationMode::StrictAcyclic => {
                let mut graduated_at_intro = vec![false; n];
                let mut grad_so_far = vec![false; n];
                for step in &steps {
                    if let WitnessStep::Introduce {
                        lp,
                        already_unscaffolded: true,
                        ..
                    } = step
                    {
                        let u = cg.id_to_idx[lp];
                        let pi = intro_prompt_choice[u].unwrap();
                        let b_ok = match intro_bundle_choice[u] {
                            None => true,
                            Some(bi) => cg.bundles[bi].required.iter().all(|&r| grad_so_far[r]),
                        };
                        let p_ok = cg.prompts[pi].all_required.iter().all(|&r| grad_so_far[r]);
                        if b_ok && p_ok {
                            grad_so_far[u] = true;
                            graduated_at_intro[u] = true;
                        }
                    }
                }
                for (u, b_idx, p_idx) in strict_order {
                    if graduated_at_intro[u] {
                        continue;
                    }
                    steps.push(WitnessStep::GraduateUnscaffolded {
                        lp: cg.ids[u].clone(),
                        prereq_bundle: b_idx.map(|bi| cg.bundles[bi].bundle_id.clone()),
                        prompt_id: cg.prompts[p_idx].id.clone(),
                    });
                }
            }
        }
        Some(WitnessOrder {
            edition: graph.edition_id.clone(),
            graduation_mode: config.graduation_mode,
            steps,
        })
    } else {
        None
    };

    SolveReport {
        schema_version: TEACHABILITY_SCHEMA_VERSION.to_owned(),
        edition: graph.edition_id.clone(),
        graduation_mode: config.graduation_mode,
        teachable,
        summary,
        unlock_rounds,
        mutual_bootstrap_clusters,
        witness,
        blockers,
    }
}

fn best_unscaffolded_prompt_idx(cg: &CompiledGraph, u: usize, allowed: &[bool]) -> Option<usize> {
    cg.node_prompts[u]
        .iter()
        .copied()
        .filter(|&pi| {
            let p = &cg.prompts[pi];
            p.is_unscaffolded && p.all_required.iter().all(|&r| allowed[r])
        })
        .min_by(|&a, &b| cg.prompts[a].id.cmp(&cg.prompts[b].id))
}

fn compute_unscaffolded_gfp(cg: &CompiledGraph, in_b: &[bool]) -> Vec<bool> {
    let n = cg.ids.len();
    let mut in_u = in_b.to_vec();
    let mut bundle_alive = vec![false; cg.bundles.len()];
    let mut prompt_alive = vec![false; cg.prompts.len()];
    let mut u_bundles = vec![0usize; n];
    let mut u_prompts = vec![0usize; n];

    for (bi, b) in cg.bundles.iter().enumerate() {
        if in_u[b.owner] && b.required.iter().all(|&r| in_u[r]) {
            bundle_alive[bi] = true;
            u_bundles[b.owner] += 1;
        }
    }
    for (pi, p) in cg.prompts.iter().enumerate() {
        if in_u[p.owner] && p.is_unscaffolded && p.all_required.iter().all(|&r| in_u[r]) {
            prompt_alive[pi] = true;
            u_prompts[p.owner] += 1;
        }
    }

    let mut queue = VecDeque::new();
    for u in 0..n {
        if in_u[u] && ((cg.has_declared_prereqs[u] && u_bundles[u] == 0) || u_prompts[u] == 0) {
            in_u[u] = false;
            queue.push_back(u);
        }
    }

    while let Some(x) = queue.pop_front() {
        for &bi in &cg.rev_bundle[x] {
            if bundle_alive[bi] {
                bundle_alive[bi] = false;
                let owner = cg.bundles[bi].owner;
                u_bundles[owner] -= 1;
                if in_u[owner] && cg.has_declared_prereqs[owner] && u_bundles[owner] == 0 {
                    in_u[owner] = false;
                    queue.push_back(owner);
                }
            }
        }
        for &pi in &cg.rev_prompt_all[x] {
            if prompt_alive[pi] {
                prompt_alive[pi] = false;
                let owner = cg.prompts[pi].owner;
                u_prompts[owner] -= 1;
                if in_u[owner] && u_prompts[owner] == 0 {
                    in_u[owner] = false;
                    queue.push_back(owner);
                }
            }
        }
    }
    in_u
}

type StrictGradChoice = (usize, Option<usize>, usize);

fn compute_unscaffolded_strict_lfp(
    cg: &CompiledGraph,
    in_u_gfp: &[bool],
) -> (Vec<bool>, Vec<StrictGradChoice>) {
    let n = cg.ids.len();
    let mut in_strict = vec![false; n];
    let mut order = Vec::new();
    let mut bundle_rem: Vec<usize> = cg.bundles.iter().map(|b| b.required.len()).collect();
    let mut prompt_rem: Vec<usize> = cg.prompts.iter().map(|p| p.all_required.len()).collect();
    let mut sat_bundles = vec![0usize; n];
    let mut sat_prompts = vec![0usize; n];

    for (pi, p) in cg.prompts.iter().enumerate() {
        if in_u_gfp[p.owner] && p.is_unscaffolded && prompt_rem[pi] == 0 {
            sat_prompts[p.owner] += 1;
        }
    }

    let mut ready = BTreeSet::new();
    for u in 0..n {
        if in_u_gfp[u] && (!cg.has_declared_prereqs[u] || sat_bundles[u] > 0) && sat_prompts[u] > 0
        {
            ready.insert(u);
        }
    }

    while let Some(u) = ready.pop_first() {
        if in_strict[u] {
            continue;
        }
        let b_idx = if cg.has_declared_prereqs[u] {
            best_bundle_idx(cg, u, |bi| bundle_rem[bi] == 0)
        } else {
            None
        };
        let Some(p_idx) = best_unscaffolded_prompt_idx(cg, u, &in_strict) else {
            continue;
        };
        in_strict[u] = true;
        order.push((u, b_idx, p_idx));
        for &bi in &cg.rev_bundle[u] {
            if bundle_rem[bi] > 0 {
                bundle_rem[bi] -= 1;
                if bundle_rem[bi] == 0 {
                    let owner = cg.bundles[bi].owner;
                    sat_bundles[owner] += 1;
                    if in_u_gfp[owner] && !in_strict[owner] && sat_prompts[owner] > 0 {
                        ready.insert(owner);
                    }
                }
            }
        }
        for &pi in &cg.rev_prompt_all[u] {
            let p = &cg.prompts[pi];
            if p.is_unscaffolded && prompt_rem[pi] > 0 {
                prompt_rem[pi] -= 1;
                if prompt_rem[pi] == 0 {
                    let owner = p.owner;
                    sat_prompts[owner] += 1;
                    if in_u_gfp[owner]
                        && !in_strict[owner]
                        && (!cg.has_declared_prereqs[owner] || sat_bundles[owner] > 0)
                    {
                        ready.insert(owner);
                    }
                }
            }
        }
    }

    (in_strict, order)
}

fn find_mutual_bootstrap_clusters(
    cg: &CompiledGraph,
    in_u_gfp: &[bool],
    in_u_strict: &[bool],
) -> Vec<Vec<LpId>> {
    let nodes: Vec<usize> = (0..cg.ids.len())
        .filter(|&u| in_u_gfp[u] && !in_u_strict[u])
        .collect();
    if nodes.is_empty() {
        return Vec::new();
    }
    let pos: BTreeMap<usize, usize> = nodes.iter().enumerate().map(|(i, &u)| (u, i)).collect();
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); nodes.len()];
    for (i, &u) in nodes.iter().enumerate() {
        if cg.has_declared_prereqs[u] {
            for &bi in &cg.node_bundles[u] {
                if cg.bundles[bi].required.iter().all(|&r| in_u_gfp[r]) {
                    for &r in &cg.bundles[bi].required {
                        if let Some(&j) = pos.get(&r) {
                            adj[i].insert(j);
                        }
                    }
                }
            }
        }
        for &pi in &cg.node_prompts[u] {
            let p = &cg.prompts[pi];
            if p.is_unscaffolded && p.all_required.iter().all(|&r| in_u_gfp[r]) {
                for &r in &p.all_required {
                    if let Some(&j) = pos.get(&r) {
                        adj[i].insert(j);
                    }
                }
            }
        }
    }
    let adj_vec: Vec<Vec<usize>> = adj.into_iter().map(|s| s.into_iter().collect()).collect();
    let mut clusters = Vec::new();
    for scc in tarjan_scc(&adj_vec) {
        let has_self = scc.len() == 1 && adj_vec[scc[0]].binary_search(&scc[0]).is_ok();
        if scc.len() >= 2 || has_self {
            let mut members: Vec<LpId> =
                scc.into_iter().map(|i| cg.ids[nodes[i]].clone()).collect();
            members.sort();
            clusters.push(members);
        }
    }
    clusters.sort();
    clusters
}

pub(crate) fn diagnose_residual(cg: &CompiledGraph, in_b: &[bool], blockers: &mut Vec<Blocker>) {
    let n = cg.ids.len();
    let mut in_l = vec![false; n];
    for u in 0..n {
        if !in_b[u] && cg.is_locally_viable[u] && !cg.is_atomic_root[u] {
            in_l[u] = true;
        }
    }
    if in_l.iter().all(|&v| !v) {
        return;
    }

    // GFP K ⊆ L: drop nodes whose every bundle or every allowed prompt references outside B ∪ K.
    let mut in_k = in_l.clone();
    let in_bk = |x: usize, k: &[bool]| in_b[x] || k[x];

    let mut bundle_alive = vec![false; cg.bundles.len()];
    let mut prompt_alive = vec![false; cg.prompts.len()];
    let mut k_bundles = vec![0usize; n];
    let mut k_prompts = vec![0usize; n];

    for (bi, b) in cg.bundles.iter().enumerate() {
        if in_k[b.owner] && b.required.iter().all(|&r| in_bk(r, &in_k)) {
            bundle_alive[bi] = true;
            k_bundles[b.owner] += 1;
        }
    }
    for (pi, p) in cg.prompts.iter().enumerate() {
        if in_k[p.owner]
            && prompt_allowed_for_owner(cg, p.owner, pi)
            && p.unscaffolded_required.iter().all(|&r| in_bk(r, &in_k))
        {
            prompt_alive[pi] = true;
            k_prompts[p.owner] += 1;
        }
    }
    let _ = in_bk;

    let mut queue = VecDeque::new();
    for u in 0..n {
        if in_k[u] && ((cg.has_declared_prereqs[u] && k_bundles[u] == 0) || k_prompts[u] == 0) {
            in_k[u] = false;
            queue.push_back(u);
        }
    }
    while let Some(x) = queue.pop_front() {
        for &bi in &cg.rev_bundle[x] {
            if bundle_alive[bi] {
                bundle_alive[bi] = false;
                let owner = cg.bundles[bi].owner;
                k_bundles[owner] -= 1;
                if in_k[owner] && cg.has_declared_prereqs[owner] && k_bundles[owner] == 0 {
                    in_k[owner] = false;
                    queue.push_back(owner);
                }
            }
        }
        for &pi in &cg.rev_prompt_unscaff[x] {
            if prompt_alive[pi] {
                prompt_alive[pi] = false;
                let owner = cg.prompts[pi].owner;
                k_prompts[owner] -= 1;
                if in_k[owner] && k_prompts[owner] == 0 {
                    in_k[owner] = false;
                    queue.push_back(owner);
                }
            }
        }
    }

    // L \ K: deterministically blocked by intrinsic local defects upstream.
    for u in 0..n {
        if in_l[u] && !in_k[u] {
            blockers.push(make_upstream_blocker(cg, u, in_b));
        }
    }

    let k_nodes: Vec<usize> = (0..n).filter(|&u| in_k[u]).collect();
    if k_nodes.is_empty() {
        return;
    }

    let k_pos: BTreeMap<usize, usize> = k_nodes.iter().enumerate().map(|(i, &u)| (u, i)).collect();
    let m = k_nodes.len();
    let mut adj: Vec<BTreeMap<usize, u8>> = vec![BTreeMap::new(); m]; // bit 1 = prereq, bit 2 = prompt

    for (i, &u) in k_nodes.iter().enumerate() {
        let prereq_sat_in_b = !cg.has_declared_prereqs[u]
            || cg.node_bundles[u]
                .iter()
                .any(|&bi| cg.bundles[bi].required.iter().all(|&r| in_b[r]));
        let prompt_sat_in_b = cg.node_prompts[u].iter().any(|&pi| {
            prompt_allowed_for_owner(cg, u, pi)
                && cg.prompts[pi]
                    .unscaffolded_required
                    .iter()
                    .all(|&r| in_b[r])
        });

        if !prereq_sat_in_b {
            for &bi in &cg.node_bundles[u] {
                if !bundle_alive[bi] {
                    continue;
                }
                for &r in &cg.bundles[bi].required {
                    if let Some(&j) = k_pos.get(&r) {
                        *adj[i].entry(j).or_insert(0) |= 1;
                    }
                }
            }
        }
        if !prompt_sat_in_b {
            for &pi in &cg.node_prompts[u] {
                if !prompt_alive[pi] {
                    continue;
                }
                for &r in &cg.prompts[pi].unscaffolded_required {
                    if let Some(&j) = k_pos.get(&r) {
                        *adj[i].entry(j).or_insert(0) |= 2;
                    }
                }
            }
        }
    }

    let adj_vec: Vec<Vec<usize>> = adj.iter().map(|mp| mp.keys().copied().collect()).collect();
    let sccs = tarjan_scc(&adj_vec);

    for scc in sccs {
        let in_scc: BTreeSet<usize> = scc.iter().copied().collect();
        let has_self = scc.len() == 1 && adj[scc[0]].contains_key(&scc[0]);
        if scc.len() == 1 && !has_self {
            blockers.push(make_upstream_blocker(cg, k_nodes[scc[0]], in_b));
            continue;
        }
        let is_sink = scc
            .iter()
            .all(|&i| adj[i].keys().all(|j| in_scc.contains(j)));

        let cycle_indices: Vec<usize> = if is_sink {
            scc.clone()
        } else {
            // Test whether S resolves via OR-escape if all of K \ S were hypothetically satisfied.
            let mut assumed = in_b.to_vec();
            for &ku in &k_nodes {
                if !in_scc.contains(&k_pos[&ku]) {
                    assumed[ku] = true;
                }
            }
            let mut changed = true;
            while changed {
                changed = false;
                for &i in &scc {
                    let u = k_nodes[i];
                    if assumed[u] {
                        continue;
                    }
                    let p_ok = !cg.has_declared_prereqs[u]
                        || cg.node_bundles[u]
                            .iter()
                            .any(|&bi| cg.bundles[bi].required.iter().all(|&r| assumed[r]));
                    let pr_ok = cg.node_prompts[u].iter().any(|&pi| {
                        prompt_allowed_for_owner(cg, u, pi)
                            && cg.prompts[pi]
                                .unscaffolded_required
                                .iter()
                                .all(|&r| assumed[r])
                    });
                    if p_ok && pr_ok {
                        assumed[u] = true;
                        changed = true;
                    }
                }
            }
            let mut dead = Vec::new();
            for &i in &scc {
                if assumed[k_nodes[i]] {
                    blockers.push(make_upstream_blocker(cg, k_nodes[i], in_b));
                } else {
                    dead.push(i);
                }
            }
            dead
        };

        if cycle_indices.is_empty() {
            continue;
        }
        let dead_set: BTreeSet<usize> = cycle_indices.iter().copied().collect();
        let mut edge_mask = 0u8;
        for &i in &cycle_indices {
            for (&j, &mask) in &adj[i] {
                if dead_set.contains(&j) {
                    edge_mask |= mask;
                }
            }
        }
        let cycle_kind = match edge_mask {
            1 => CycleKind::Prereq,
            2 => CycleKind::PromptSupport,
            _ => CycleKind::Mixed,
        };
        let mut eliminated = BTreeSet::new();
        for &i in &cycle_indices {
            let u = k_nodes[i];
            for &bi in &cg.node_bundles[u] {
                if !bundle_alive[bi] {
                    for &r in &cg.bundles[bi].required {
                        if !in_b[r] && !in_k[r] {
                            eliminated.insert(cg.ids[r].clone());
                        }
                    }
                }
            }
            for &pi in &cg.node_prompts[u] {
                if prompt_allowed_for_owner(cg, u, pi) && !prompt_alive[pi] {
                    for &r in &cg.prompts[pi].unscaffolded_required {
                        if !in_b[r] && !in_k[r] {
                            eliminated.insert(cg.ids[r].clone());
                        }
                    }
                }
            }
        }
        let mut members: Vec<LpId> = cycle_indices
            .into_iter()
            .map(|i| cg.ids[k_nodes[i]].clone())
            .collect();
        members.sort();
        blockers.push(Blocker::UnsatisfiableAndOrCycle {
            members,
            cycle_kind,
            eliminated_or_blockers: eliminated.into_iter().collect(),
        });
    }
}

fn make_upstream_blocker(cg: &CompiledGraph, u: usize, in_b: &[bool]) -> Blocker {
    let mut missing_prereqs = BTreeSet::new();
    let prereq_sat = !cg.has_declared_prereqs[u]
        || cg.node_bundles[u]
            .iter()
            .any(|&bi| cg.bundles[bi].required.iter().all(|&r| in_b[r]));
    if !prereq_sat {
        for &bi in &cg.node_bundles[u] {
            for &r in &cg.bundles[bi].required {
                if !in_b[r] {
                    missing_prereqs.insert(cg.ids[r].clone());
                }
            }
        }
    }
    let mut missing_prompt_support = BTreeSet::new();
    let prompt_sat = cg.node_prompts[u].iter().any(|&pi| {
        prompt_allowed_for_owner(cg, u, pi)
            && cg.prompts[pi]
                .unscaffolded_required
                .iter()
                .all(|&r| in_b[r])
    });
    if !prompt_sat {
        for &pi in &cg.node_prompts[u] {
            if prompt_allowed_for_owner(cg, u, pi) {
                for &r in &cg.prompts[pi].unscaffolded_required {
                    if !in_b[r] {
                        missing_prompt_support.insert(cg.ids[r].clone());
                    }
                }
            }
        }
    }
    Blocker::BlockedByUpstream {
        lp: cg.ids[u].clone(),
        missing_prereqs: missing_prereqs.into_iter().collect(),
        missing_prompt_support: missing_prompt_support.into_iter().collect(),
    }
}

/// Iterative Tarjan's strongly connected components (avoids recursion overflow on deep graphs).
fn tarjan_scc(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = adj.len();
    let mut index_counter = 0usize;
    let mut index: Vec<Option<usize>> = vec![None; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut sccs = Vec::new();
    let mut call_stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..n {
        if index[start].is_some() {
            continue;
        }
        index[start] = Some(index_counter);
        lowlink[start] = index_counter;
        index_counter += 1;
        stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, next_edge)) = call_stack.last_mut() {
            let v = *v;
            if *next_edge < adj[v].len() {
                let w = adj[v][*next_edge];
                *next_edge += 1;
                if index[w].is_none() {
                    index[w] = Some(index_counter);
                    lowlink[w] = index_counter;
                    index_counter += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(index[w].unwrap());
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
                if lowlink[v] == index[v].unwrap() {
                    let mut comp = Vec::new();
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    comp.sort_unstable();
                    sccs.push(comp);
                }
            }
        }
    }
    sccs
}

fn build_summary(
    graph: &LpGraph,
    ids: &[LpId],
    in_b: &[bool],
    in_u: &[bool],
    in_u_strict: &[bool],
) -> ReachabilitySummary {
    let mut grammar_total = 0;
    let mut grammar_unscaffolded = 0;
    let mut vocab_total = 0;
    let mut vocab_unscaffolded = 0;
    let mut tail_total = 0;
    let mut tail_unscaffolded = 0;
    let mut bootstrapped_lps = 0;
    let mut unscaffolded_lps = 0;
    let mut strict_unscaffolded_lps = 0;
    let mut by_band: BTreeMap<Band, BandReachability> = BTreeMap::new();
    let mut has_symbolic = graph.fixture_origin == FixtureOrigin::SymbolicFixture;

    for (u, id) in ids.iter().enumerate() {
        let node = &graph.nodes[id];
        if node.fixture_origin == FixtureOrigin::SymbolicFixture || id.is_symbolic() {
            has_symbolic = true;
        }
        let b = in_b[u];
        let us = in_u[u];
        let st = in_u_strict[u];
        if b {
            bootstrapped_lps += 1;
        }
        if us {
            unscaffolded_lps += 1;
        }
        if st {
            strict_unscaffolded_lps += 1;
        }
        match node.domain {
            LpDomain::Grammar => {
                grammar_total += 1;
                if us {
                    grammar_unscaffolded += 1;
                }
            }
            LpDomain::Vocab => {
                vocab_total += 1;
                if us {
                    vocab_unscaffolded += 1;
                }
            }
        }
        if node.is_tail {
            tail_total += 1;
            if us {
                tail_unscaffolded += 1;
            }
        }
        let entry = by_band.entry(node.band).or_default();
        entry.total += 1;
        if b {
            entry.bootstrapped += 1;
        }
        if us {
            entry.unscaffolded += 1;
        }
    }

    let macro_unscaffolded_ratio = if grammar_total > 0 && vocab_total > 0 {
        Some(
            0.5 * (grammar_unscaffolded as f64 / grammar_total as f64)
                + 0.5 * (vocab_unscaffolded as f64 / vocab_total as f64),
        )
    } else {
        None
    };

    let has_valid_digest = graph
        .edition_digest
        .as_deref()
        .is_some_and(|d| !d.trim().is_empty() && d.trim() == d);

    ReachabilitySummary {
        total_lps: ids.len(),
        bootstrapped_lps,
        unscaffolded_lps,
        strict_unscaffolded_lps,
        grammar_total,
        grammar_unscaffolded,
        vocab_total,
        vocab_unscaffolded,
        macro_unscaffolded_ratio,
        tail_total,
        tail_unscaffolded,
        by_band,
        fixture_origin: graph.fixture_origin,
        rubric_eligible: !has_symbolic
            && graph.edition_id.is_ratified()
            && has_valid_digest
            && !ids.is_empty(),
    }
}

/// Independently verifies that `witness` is a sound, complete, zero-to-edition
/// teachability ordering for `graph` under `config`.
pub fn verify_witness(
    graph: &LpGraph,
    witness: &WitnessOrder,
    config: &SolveConfig,
) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    if witness.edition != graph.edition_id {
        errors.push(format!(
            "edition mismatch: witness `{}` != graph `{}`",
            witness.edition, graph.edition_id
        ));
    }
    if witness.graduation_mode != config.graduation_mode {
        errors.push("graduation_mode mismatch between witness and config".to_owned());
    }
    if graph.nodes.is_empty() {
        errors.push("cannot witness an empty graph".to_owned());
        return Err(errors);
    }

    let mut introduced = BTreeSet::new();
    let mut graduated = BTreeSet::new();
    let mut grad_deps: Vec<(LpId, Option<String>, PromptId)> = Vec::new();

    for (step_idx, step) in witness.steps.iter().enumerate() {
        match step {
            WitnessStep::Introduce {
                lp,
                prereq_bundle,
                prompt_id,
                already_unscaffolded,
                ..
            } => {
                let Some(node) = graph.nodes.get(lp) else {
                    errors.push(format!("step {step_idx}: unknown LP `{lp}`"));
                    continue;
                };
                if introduced.contains(lp) {
                    errors.push(format!("step {step_idx}: duplicate introduction of `{lp}`"));
                    continue;
                }
                if let Err(reason) =
                    check_intro(&node.intro_spec, config.enforce_claude_intro_author, graph)
                {
                    errors.push(format!(
                        "step {step_idx}: `{lp}` failed intro gate: {reason:?}"
                    ));
                }
                let mut prereq_ok_in_grad = true;
                if node.prereqs.is_empty() {
                    if prereq_bundle.is_some() {
                        errors.push(format!(
                            "step {step_idx}: `{lp}` has no prereqs but witness cited a bundle"
                        ));
                    }
                } else {
                    match prereq_bundle {
                        None => {
                            errors.push(format!("step {step_idx}: `{lp}` requires a prereq bundle"))
                        }
                        Some(bid) => match node.prereqs.iter().find(|b| &b.bundle_id == bid) {
                            None => errors
                                .push(format!("step {step_idx}: `{lp}` unknown bundle `{bid}`")),
                            Some(bundle) => {
                                if bundle.required.is_empty() {
                                    errors.push(format!(
                                        "step {step_idx}: `{lp}` bundle `{bid}` is empty"
                                    ));
                                }
                                for req in &bundle.required {
                                    if !introduced.contains(req) {
                                        errors.push(format!(
                                                "step {step_idx}: `{lp}` prereq `{req}` not yet introduced"
                                            ));
                                    }
                                    if !graduated.contains(req) {
                                        prereq_ok_in_grad = false;
                                    }
                                }
                            }
                        },
                    }
                }
                let Some(prompt) = graph.prompts.get(prompt_id) else {
                    errors.push(format!("step {step_idx}: unknown prompt `{prompt_id}`"));
                    continue;
                };
                if &prompt.target_lp != lp {
                    errors.push(format!(
                        "step {step_idx}: prompt `{prompt_id}` targets `{}`, not `{lp}`",
                        prompt.target_lp
                    ));
                }
                if !prompt.is_production_eligible() {
                    errors.push(format!(
                        "step {step_idx}: prompt `{prompt_id}` is not production-eligible"
                    ));
                }
                if prompt.scaffolds_target {
                    errors.push(format!(
                        "step {step_idx}: prompt `{prompt_id}` scaffolds its own target `{lp}`"
                    ));
                }
                if prompt.required_support.contains(lp) {
                    errors.push(format!(
                        "step {step_idx}: prompt `{prompt_id}` lists target `{lp}` in required_support"
                    ));
                }
                if prompt.is_unscaffolded() != *already_unscaffolded {
                    errors.push(format!(
                        "step {step_idx}: already_unscaffolded flag disagrees with prompt `{prompt_id}`"
                    ));
                }
                for ext in &prompt.external_scaffolds {
                    if !graph.external_scaffolds.contains(ext) {
                        errors.push(format!(
                            "step {step_idx}: unregistered external scaffold `{ext}`"
                        ));
                    }
                }
                for scaff in &prompt.scaffolded_support {
                    if !prompt.required_support.contains(scaff) {
                        errors.push(format!(
                            "step {step_idx}: scaffold `{scaff}` not in required_support"
                        ));
                    }
                    if graph
                        .nodes
                        .get(scaff)
                        .is_none_or(|n| !n.is_in_scaffold_pool())
                    {
                        errors.push(format!(
                            "step {step_idx}: disallowed scaffold `{scaff}` on `{prompt_id}`"
                        ));
                    }
                }
                let mut prompt_ok_in_grad = prompt.is_unscaffolded();
                for req in &prompt.required_support {
                    if !introduced.contains(req) && !prompt.scaffolded_support.contains(req) {
                        errors.push(format!(
                            "step {step_idx}: prompt `{prompt_id}` requires unintroduced, unscaffolded `{req}`"
                        ));
                    }
                    if !graduated.contains(req) {
                        prompt_ok_in_grad = false;
                    }
                }
                if node.root == Some(RootKind::AtomicUtterance) {
                    if !node.prereqs.is_empty()
                        || !prompt.required_support.is_empty()
                        || !prompt.is_unscaffolded()
                    {
                        errors.push(format!(
                            "step {step_idx}: atomic root `{lp}` must have empty prereqs and zero-support unscaffolded prompt"
                        ));
                    }
                } else {
                    let has_unscaff_req = prompt
                        .required_support
                        .iter()
                        .any(|r| !prompt.scaffolded_support.contains(r));
                    let has_scaff_root = prompt.scaffolded_support.iter().any(|s| {
                        graph
                            .nodes
                            .get(s)
                            .is_some_and(|n| n.root == Some(RootKind::ProvidedScaffold))
                    });
                    let anchored = !node.prereqs.is_empty()
                        || has_unscaff_req
                        || has_scaff_root
                        || !prompt.external_scaffolds.is_empty();
                    if !anchored {
                        errors.push(format!(
                            "step {step_idx}: non-root `{lp}` is not anchored to any prior LP or declared scaffold root"
                        ));
                    }
                }
                introduced.insert(lp.clone());
                if prompt.is_unscaffolded() {
                    match config.graduation_mode {
                        GraduationMode::AllowMutualBootstrap => {
                            graduated.insert(lp.clone());
                            grad_deps.push((lp.clone(), prereq_bundle.clone(), prompt_id.clone()));
                        }
                        GraduationMode::StrictAcyclic => {
                            if prereq_ok_in_grad && prompt_ok_in_grad {
                                graduated.insert(lp.clone());
                                grad_deps.push((
                                    lp.clone(),
                                    prereq_bundle.clone(),
                                    prompt_id.clone(),
                                ));
                            }
                        }
                    }
                }
            }
            WitnessStep::GraduateUnscaffolded {
                lp,
                prereq_bundle,
                prompt_id,
            } => {
                let Some(node) = graph.nodes.get(lp) else {
                    errors.push(format!("step {step_idx}: unknown LP `{lp}`"));
                    continue;
                };
                if !introduced.contains(lp) {
                    errors.push(format!(
                        "step {step_idx}: `{lp}` graduated before introduction"
                    ));
                }
                let Some(prompt) = graph.prompts.get(prompt_id) else {
                    errors.push(format!("step {step_idx}: unknown prompt `{prompt_id}`"));
                    continue;
                };
                if &prompt.target_lp != lp
                    || !prompt.is_production_eligible()
                    || !prompt.is_unscaffolded()
                {
                    errors.push(format!(
                        "step {step_idx}: graduation prompt `{prompt_id}` is invalid or scaffolded"
                    ));
                }
                if !node.prereqs.is_empty() {
                    let Some(bid) = prereq_bundle else {
                        errors.push(format!(
                            "step {step_idx}: graduation of `{lp}` missing prereq_bundle"
                        ));
                        continue;
                    };
                    if let Some(bundle) = node.prereqs.iter().find(|b| &b.bundle_id == bid) {
                        for req in &bundle.required {
                            if !introduced.contains(req) {
                                errors.push(format!(
                                    "step {step_idx}: graduation prereq `{req}` not introduced"
                                ));
                            }
                            if config.graduation_mode == GraduationMode::StrictAcyclic
                                && !graduated.contains(req)
                            {
                                errors.push(format!(
                                    "step {step_idx}: strict graduation prereq `{req}` not yet graduated"
                                ));
                            }
                        }
                    } else {
                        errors.push(format!(
                            "step {step_idx}: graduation unknown bundle `{bid}`"
                        ));
                    }
                }
                for req in &prompt.required_support {
                    if !introduced.contains(req) {
                        errors.push(format!(
                            "step {step_idx}: graduation support `{req}` not introduced"
                        ));
                    }
                    if config.graduation_mode == GraduationMode::StrictAcyclic
                        && !graduated.contains(req)
                    {
                        errors.push(format!(
                            "step {step_idx}: strict graduation support `{req}` not yet graduated"
                        ));
                    }
                }
                graduated.insert(lp.clone());
                grad_deps.push((lp.clone(), prereq_bundle.clone(), prompt_id.clone()));
            }
        }
    }

    for id in graph.nodes.keys() {
        if !introduced.contains(id) {
            errors.push(format!("LP `{id}` was never introduced"));
        }
        if !graduated.contains(id) {
            errors.push(format!("LP `{id}` never graduated unscaffolded"));
        }
    }
    for (lp, bid, pid) in grad_deps {
        if let Some(node) = graph.nodes.get(&lp)
            && let Some(bid) = bid
            && let Some(bundle) = node.prereqs.iter().find(|b| b.bundle_id == bid)
        {
            for req in &bundle.required {
                if !graduated.contains(req) {
                    errors.push(format!(
                        "graduation closure violation: `{lp}` prereq `{req}` not graduated"
                    ));
                }
            }
        }
        if let Some(prompt) = graph.prompts.get(&pid) {
            for req in &prompt.required_support {
                if !graduated.contains(req) {
                    errors.push(format!(
                        "graduation closure violation: `{lp}` prompt `{pid}` support `{req}` not graduated"
                    ));
                }
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}
