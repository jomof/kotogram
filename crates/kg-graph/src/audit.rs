//! Audit report entry points linking `kg-graph` teachability solving, independent
//! witness verification, and `kg-contracts` hard-cap signals for `kg audit`.

use crate::draft_cycles::{DraftStructuralCycle, detect_draft_cycles};
use crate::schema::{EditionId, FixtureOrigin, LpGraph};
use crate::solver::{SolveConfig, SolveReport, solve_teachability, verify_witness};
use crate::starvation::{StarvationConfig, StarvationReport, simulate_frontier_starvation};
use kg_contracts::{ActiveCap, HardCapKind, HardCapSignal};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};

/// Schema identifier for serialized [`GraphAuditReport`] JSON payloads.
pub const GRAPH_AUDIT_SCHEMA_VERSION: &str = "kotogram-graph-audit/v1";

/// Outcome of independently checking the witness emitted by [`solve_teachability`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WitnessVerificationStatus {
    /// Solver emitted a witness and [`verify_witness`] accepted it.
    Verified,
    /// Graph was not teachable, so no witness was emitted.
    SkippedNotTeachable,
    /// Solver marked the graph teachable without returning a witness (fail-closed).
    MissingWitness,
    /// Solver emitted a witness that failed [`verify_witness`] (fail-closed).
    Failed,
}

/// Configuration for [`audit_graph`] and its JSON/file helpers.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AuditConfig {
    pub solve_config: SolveConfig,
    /// When set, also runs the static bounded-frontier starvation check and embeds it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub starvation_config: Option<StarvationConfig>,
}

/// Structured audit report ready for serialization by `kg audit`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphAuditReport {
    pub schema_version: String,
    pub edition: EditionId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edition_digest: Option<String>,
    pub fixture_origin: FixtureOrigin,
    /// `true` iff the graph is non-symbolic, ratified, and carries a valid edition digest.
    pub rubric_eligible: bool,
    /// `true` iff `report.teachable` holds and `witness_verification == Verified`.
    /// Optional static `starvation` status is reported separately on `starvation`.
    pub passed: bool,
    pub witness_verification: WitnessVerificationStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub witness_errors: Vec<String>,
    pub blocker_count: usize,
    /// Structured cap signals compatible with `kg_contracts::EvidenceBundle::hard_caps`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hard_caps: Vec<HardCapSignal>,
    /// Deduplicated active caps compatible with `kg_contracts::evaluate_evidence_bundles`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_caps: Vec<ActiveCap>,
    pub report: SolveReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub starvation: Option<StarvationReport>,
    /// Unsatisfiable AND/OR cycles detected across all LP nodes regardless of
    /// `IntroStatus::Draft` / `ApprovalStatus::Draft` gates (purely diagnostic;
    /// never grants teachability, witness, or rubric credit).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub draft_structural_cycles: Vec<DraftStructuralCycle>,
}

impl GraphAuditReport {
    /// Serializes this audit report as compact JSON.
    pub fn to_json(&self) -> Result<String, GraphAuditError> {
        serde_json::to_string(self).map_err(|err| GraphAuditError::SerializeJson {
            message: err.to_string(),
        })
    }

    /// Serializes this audit report as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, GraphAuditError> {
        serde_json::to_string_pretty(self).map_err(|err| GraphAuditError::SerializeJson {
            message: err.to_string(),
        })
    }

    /// Returns `true` when any emitted cap holds the scorecard at or below 89.
    pub fn fires_cap_89(&self) -> bool {
        self.active_caps.iter().any(|cap| cap.cap <= 89)
    }

    /// Returns `true` when the `unresolved_reachability_blocker` (cap 89) signal fired.
    pub fn has_reachability_blocker_cap(&self) -> bool {
        self.hard_caps
            .iter()
            .any(|sig| sig.kind == HardCapKind::UnresolvedReachabilityBlocker)
    }
}

/// Failure loading, parsing, or serializing a graph audit payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphAuditError {
    Io { path: PathBuf, message: String },
    ParseJson { message: String },
    SerializeJson { message: String },
}

impl fmt::Display for GraphAuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => {
                write!(f, "failed to read LP graph `{}`: {message}", path.display())
            }
            Self::ParseJson { message } => write!(f, "failed to parse LP graph JSON: {message}"),
            Self::SerializeJson { message } => {
                write!(f, "failed to serialize graph audit report JSON: {message}")
            }
        }
    }
}

impl std::error::Error for GraphAuditError {}

/// Runs [`solve_teachability`], independently verifies any emitted witness, and
/// derives `kg-contracts` hard-cap signals (including cap 89 on blockers or
/// unverified witnesses). Performs zero I/O and is strictly deterministic.
pub fn audit_graph(graph: &LpGraph, config: &AuditConfig) -> GraphAuditReport {
    let report = solve_teachability(graph, &config.solve_config);
    let (witness_verification, witness_errors) = if !report.teachable {
        (WitnessVerificationStatus::SkippedNotTeachable, Vec::new())
    } else if let Some(witness) = report.witness.as_ref() {
        match verify_witness(graph, witness, &config.solve_config) {
            Ok(()) => (WitnessVerificationStatus::Verified, Vec::new()),
            Err(errors) => (WitnessVerificationStatus::Failed, errors),
        }
    } else {
        (
            WitnessVerificationStatus::MissingWitness,
            vec!["solver marked graph teachable without emitting a witness".to_owned()],
        )
    };

    let starvation = config
        .starvation_config
        .as_ref()
        .map(|sc| simulate_frontier_starvation(graph, sc));
    let draft_structural_cycles = detect_draft_cycles(graph);

    let passed = report.teachable && witness_verification == WitnessVerificationStatus::Verified;
    let blocker_count = report.blockers.len();

    let mut hard_caps = Vec::new();
    let has_valid_digest = graph
        .edition_digest
        .as_deref()
        .is_some_and(|d| !d.trim().is_empty() && d.trim() == d);
    if !graph.edition_id.is_ratified() || !has_valid_digest {
        let detail = if !graph.edition_id.is_ratified() {
            format!("edition `{}` is not ratified", graph.edition_id)
        } else {
            format!(
                "edition `{}` is missing a valid edition_digest",
                graph.edition_id
            )
        };
        hard_caps.push(HardCapSignal {
            kind: HardCapKind::ContentEditionUnratified,
            detail: Some(detail),
            evidence_uri: None,
        });
    }
    if !passed {
        let detail = if !report.teachable {
            format!(
                "{blocker_count} blocker(s); {}/{} LPs reachable unscaffolded",
                report.summary.unscaffolded_lps, report.summary.total_lps
            )
        } else {
            format!(
                "witness verification failed with {} error(s)",
                witness_errors.len()
            )
        };
        hard_caps.push(HardCapSignal {
            kind: HardCapKind::UnresolvedReachabilityBlocker,
            detail: Some(detail),
            evidence_uri: None,
        });
    }

    let active_caps: Vec<ActiveCap> = hard_caps
        .iter()
        .map(|sig| sig.kind.to_active_cap())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    GraphAuditReport {
        schema_version: GRAPH_AUDIT_SCHEMA_VERSION.to_owned(),
        edition: graph.edition_id.clone(),
        edition_digest: graph.edition_digest.clone(),
        fixture_origin: graph.fixture_origin,
        rubric_eligible: report.summary.rubric_eligible,
        passed,
        witness_verification,
        witness_errors,
        blocker_count,
        hard_caps,
        active_caps,
        report,
        starvation,
        draft_structural_cycles,
    }
}

/// Parses a `kotogram-lp/v1` JSON string and audits the decoded graph.
pub fn audit_graph_json_str(
    input_json: &str,
    config: &AuditConfig,
) -> Result<GraphAuditReport, GraphAuditError> {
    let graph: LpGraph =
        serde_json::from_str(input_json).map_err(|err| GraphAuditError::ParseJson {
            message: err.to_string(),
        })?;
    Ok(audit_graph(&graph, config))
}

/// Reads a `kotogram-lp/v1` JSON manifest from disk and audits the decoded graph.
pub fn audit_graph_file(
    path: impl AsRef<Path>,
    config: &AuditConfig,
) -> Result<GraphAuditReport, GraphAuditError> {
    let path = path.as_ref();
    let raw = std::fs::read_to_string(path).map_err(|err| GraphAuditError::Io {
        path: path.to_path_buf(),
        message: err.to_string(),
    })?;
    audit_graph_json_str(&raw, config)
}

/// Audits `graph` and emits a serialized `kotogram-graph-audit/v1` JSON document.
pub fn emit_audit_report_json(
    graph: &LpGraph,
    config: &AuditConfig,
    pretty: bool,
) -> Result<String, GraphAuditError> {
    let report = audit_graph(graph, config);
    if pretty {
        report.to_json_pretty()
    } else {
        report.to_json()
    }
}

/// Reads, audits, and serializes a `kotogram-lp/v1` JSON manifest on disk.
pub fn emit_audit_report_json_from_file(
    path: impl AsRef<Path>,
    config: &AuditConfig,
    pretty: bool,
) -> Result<String, GraphAuditError> {
    let report = audit_graph_file(path, config)?;
    if pretty {
        report.to_json_pretty()
    } else {
        report.to_json()
    }
}
