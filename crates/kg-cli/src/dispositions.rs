//! Fail-closed, deterministic multi-batch Row 1 disposition aggregator for `kg audit`.
//!
//! Reads `batch<N>.json` (`kotogram-legacy-dispositions/v1`) manifests in ascending
//! numeric batch order, cross-checks every summary counter and exclusion against `files[]`,
//! verifies segregation of duties and zero overlap by exact UTF-8 `file`, `rel_path`, and
//! lowercase 64-hex `sha256`, and produces a canonical `kotogram-combined-dispositions/v1`
//! report suitable for pinning inside an independent `kotogram-evidence-bundle/v1`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use kg_contracts::{
    hex_lower, normalize_sha256, sha256_hex, EditionId, ExclusionApproval, ExclusionKind,
    LEGACY_YAML_DENOMINATOR,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Required input schema identifier for per-batch legacy disposition manifests.
pub const LEGACY_DISPOSITIONS_SCHEMA: &str = "kotogram-legacy-dispositions/v1";

/// Canonical output schema identifier for combined multi-batch disposition summaries.
pub const COMBINED_DISPOSITIONS_SCHEMA: &str = "kotogram-combined-dispositions/v1";

const ROW1_DISPOSITION_WEIGHT_CP: u128 = 350;
const ROW1_IMPORT_WEIGHT_CP: u128 = 150;
const ROW1_MAX_CP: u128 = 500;

const VALID_DISPOSITIONS: [&str; 5] = [
    "imported",
    "split_imported",
    "merged_into",
    "excluded_redundant",
    "excluded_invalid",
];

/// Per-batch digest and summary record emitted inside [`CombinedDispositionsReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchDispositionDigest {
    pub batch_file: String,
    pub batch_sha256: String,
    pub audited_dispositions: u64,
    pub quarantined: u64,
    pub excluded_approved: u64,
    pub split_sources_total: u64,
}

/// Deterministic, non-self-certifying `kotogram-combined-dispositions/v1` summary.
///
/// Omits wall-clock timestamps and local filesystem paths so output bytes are identical
/// across runs, machines, and directories. `combined_batches_sha256` is the lowercase
/// SHA-256 hex digest of `"{batch_file}:{batch_sha256}\n"` concatenated across `batches`
/// in ascending numeric batch order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CombinedDispositionsReport {
    pub schema: String,
    pub edition: EditionId,
    pub batch_count: u64,
    pub batches: Vec<BatchDispositionDigest>,
    pub denominator: u64,
    pub total_files_processed: u64,
    pub audited_dispositions: u64,
    pub quarantined: u64,
    pub excluded_approved: u64,
    pub required_import_total: u64,
    pub strict_imported_complete: u64,
    pub split_sources_total: u64,
    pub split_sources_complete: u64,
    pub author_ids: Vec<String>,
    pub reviewer_ids: Vec<String>,
    pub exclusions: Vec<ExclusionApproval>,
    pub combined_batches_sha256: String,
    pub rubric_eligible: bool,
    pub points_preview_note: String,
}

impl CombinedDispositionsReport {
    /// Serialize the report as canonical pretty-printed JSON terminated by a newline.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        let mut out = serde_json::to_string_pretty(self)?;
        out.push('\n');
        Ok(out)
    }
}

#[derive(Debug, Deserialize)]
struct BatchManifest {
    schema: String,
    batch: String,
    edition: String,
    staged_content_rubric_eligible: bool,
    provenance: BatchProvenance,
    summary: BatchSummary,
    #[serde(default)]
    exclusions: Vec<ExclusionApproval>,
    files: Vec<BatchFileEntry>,
}

#[derive(Debug, Deserialize)]
struct BatchProvenance {
    author_ids: Vec<String>,
    reviewer_id: String,
}

#[derive(Debug, Deserialize)]
struct BatchSummary {
    denominator: u64,
    batch_files_total: u64,
    audited_dispositions: u64,
    quarantined: u64,
    excluded_approved: u64,
    required_import_total: u64,
    strict_imported_complete: u64,
    split_sources_total: u64,
    split_sources_complete: u64,
    #[serde(default)]
    counts_by_disposition: Option<BTreeMap<String, u64>>,
    #[serde(default)]
    counts_by_disposition_accepted: Option<BTreeMap<String, u64>>,
    #[serde(default)]
    counts_by_disposition_quarantined: Option<BTreeMap<String, u64>>,
}

#[derive(Debug, Deserialize)]
struct BatchFileEntry {
    file: String,
    rel_path: String,
    sha256: String,
    disposition: String,
    status: String,
    #[serde(default)]
    exclusion_approval: Option<ExclusionApproval>,
    author_ids: Vec<String>,
    reviewer_id: String,
}

#[derive(Debug)]
struct BatchCandidate {
    index: u64,
    file_name: String,
    path: PathBuf,
}

#[derive(Default)]
struct AggregateState {
    batches: Vec<BatchDispositionDigest>,
    seen_files: BTreeMap<String, String>,
    seen_rel_paths: BTreeMap<String, String>,
    seen_shas: BTreeMap<String, String>,
    seen_exclusion_files: BTreeMap<String, String>,
    author_ids: BTreeSet<String>,
    reviewer_ids: BTreeSet<String>,
    exclusions: Vec<ExclusionApproval>,
    total_files_processed: u64,
    audited_dispositions: u64,
    quarantined: u64,
    excluded_approved: u64,
    strict_imported_complete: u64,
    split_sources_total: u64,
    split_sources_complete: u64,
}

/// Discover, validate, and aggregate all `batch<N>.json` manifests in `dir`.
///
/// Fails closed if `dir` is unreadable, contains zero matching batch files, contains a
/// non-canonical `batch*.json` filename, fails JSON parsing or contract validation,
/// violates segregation of duties, tampers with summary counts, or overlaps on any legacy
/// `file`, `rel_path`, or `sha256` (compared by exact UTF-8 bytes without normalization).
pub fn aggregate_dispositions_dir(
    dir: &Path,
    expected_edition: &EditionId,
) -> Result<CombinedDispositionsReport> {
    let candidates = discover_batch_files(dir)?;
    let mut state = AggregateState::default();

    for candidate in &candidates {
        let bytes = fs::read(&candidate.path).with_context(|| {
            format!(
                "failed to read disposition manifest {}",
                candidate.path.display()
            )
        })?;
        let batch_sha256 = sha256_hex(&bytes);
        let manifest: BatchManifest = serde_json::from_slice(&bytes).with_context(|| {
            format!(
                "failed to parse disposition manifest {}",
                candidate.path.display()
            )
        })?;
        ingest_batch(
            candidate,
            &batch_sha256,
            manifest,
            expected_edition,
            &mut state,
        )
        .with_context(|| format!("invalid disposition manifest {}", candidate.file_name))?;
    }

    finalize_report(expected_edition, state)
}

fn discover_batch_files(dir: &Path) -> Result<Vec<BatchCandidate>> {
    let entries = fs::read_dir(dir)
        .with_context(|| format!("failed to read dispositions directory {}", dir.display()))?;
    let mut candidates = Vec::new();

    for entry in entries {
        let entry = entry.with_context(|| {
            format!(
                "failed to inspect entry in dispositions directory {}",
                dir.display()
            )
        })?;
        let os_name = entry.file_name();
        let Some(file_name) = os_name.to_str() else {
            continue;
        };
        let Some(stem) = file_name
            .strip_prefix("batch")
            .and_then(|rest| rest.strip_suffix(".json"))
        else {
            continue;
        };

        let index = parse_canonical_batch_index(stem, file_name)?;
        let file_type = entry.file_type().with_context(|| {
            format!(
                "failed to stat disposition entry {}",
                entry.path().display()
            )
        })?;
        if !file_type.is_file() {
            bail!("{file_name:?} matches batch*.json but is not a regular file");
        }
        candidates.push(BatchCandidate {
            index,
            file_name: file_name.to_owned(),
            path: entry.path(),
        });
    }

    if candidates.is_empty() {
        bail!(
            "no batch*.json disposition manifests found in {}",
            dir.display()
        );
    }

    candidates.sort_by_key(|c| c.index);
    Ok(candidates)
}

fn parse_canonical_batch_index(stem: &str, file_name: &str) -> Result<u64> {
    let has_leading_zero = stem.len() > 1 && stem.starts_with('0');
    if stem.is_empty() || has_leading_zero || !stem.bytes().all(|b| b.is_ascii_digit()) {
        bail!(
            "disposition filename {file_name:?} must match batch<N>.json with a canonical non-negative integer index"
        );
    }
    stem.parse::<u64>()
        .with_context(|| format!("batch index overflow in filename {file_name:?}"))
}

fn ingest_batch(
    candidate: &BatchCandidate,
    batch_sha256: &str,
    manifest: BatchManifest,
    expected_edition: &EditionId,
    state: &mut AggregateState,
) -> Result<()> {
    if manifest.schema != LEGACY_DISPOSITIONS_SCHEMA {
        bail!(
            "expected schema {LEGACY_DISPOSITIONS_SCHEMA:?}, got {:?}",
            manifest.schema
        );
    }
    let expected_batch_name = format!("batch{}", candidate.index);
    if manifest.batch != expected_batch_name {
        bail!(
            "batch field {:?} does not match filename stem {:?}",
            manifest.batch,
            expected_batch_name
        );
    }

    let edition = EditionId::new(manifest.edition).context("invalid edition")?;
    if edition != *expected_edition {
        bail!("edition mismatch: expected {expected_edition:?}, got {edition:?}");
    }
    if !edition.is_ratified() && manifest.staged_content_rubric_eligible {
        bail!("staged_content_rubric_eligible must be false while edition is {edition:?}");
    }

    let summary = &manifest.summary;
    if !edition.is_ratified()
        && (summary.strict_imported_complete > 0 || summary.split_sources_complete > 0)
    {
        bail!(
            "strict_imported_complete ({}) and split_sources_complete ({}) must be 0 while edition is {edition:?}",
            summary.strict_imported_complete,
            summary.split_sources_complete
        );
    }

    let batch_reviewer =
        require_trimmed_non_empty(&manifest.provenance.reviewer_id, "provenance.reviewer_id")?;
    let mut batch_author_norms = BTreeSet::new();
    let mut batch_authors = BTreeSet::new();
    validate_authors(
        &manifest.provenance.author_ids,
        "provenance.author_ids",
        &mut batch_authors,
        &mut batch_author_norms,
    )?;
    check_sod(
        batch_reviewer,
        "provenance.reviewer_id",
        &batch_author_norms,
    )?;

    if summary.denominator != LEGACY_YAML_DENOMINATOR {
        bail!(
            "denominator mismatch: expected {LEGACY_YAML_DENOMINATOR}, got {}",
            summary.denominator
        );
    }
    let file_count = u64::try_from(manifest.files.len()).context("file count overflow")?;
    if summary.batch_files_total != file_count {
        bail!(
            "summary.batch_files_total ({}) does not match files.len() ({file_count})",
            summary.batch_files_total
        );
    }
    let exclusions_len =
        u64::try_from(manifest.exclusions.len()).context("exclusions length overflow")?;
    if summary.excluded_approved != exclusions_len {
        bail!(
            "summary.excluded_approved ({}) does not match exclusions.len() ({exclusions_len})",
            summary.excluded_approved
        );
    }
    let expected_required = LEGACY_YAML_DENOMINATOR
        .checked_sub(summary.excluded_approved)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "summary.excluded_approved ({}) exceeds denominator {LEGACY_YAML_DENOMINATOR}",
                summary.excluded_approved
            )
        })?;
    if summary.required_import_total != expected_required {
        bail!(
            "summary.required_import_total ({}) must equal {LEGACY_YAML_DENOMINATOR} - excluded_approved ({}) = {expected_required}",
            summary.required_import_total,
            summary.excluded_approved
        );
    }

    let mut exclusions_by_file: BTreeMap<String, &ExclusionApproval> = BTreeMap::new();
    for ex in &manifest.exclusions {
        let ex_file = require_trimmed_non_empty(&ex.file, "exclusions[].file")?;
        require_trimmed_non_empty(&ex.reason, "exclusions[].reason")?;
        let approver = require_trimmed_non_empty(&ex.approved_by, "exclusions[].approved_by")?;
        check_sod(approver, "exclusions[].approved_by", &batch_author_norms)?;
        if exclusions_by_file.insert(ex_file.to_owned(), ex).is_some() {
            bail!("duplicate exclusion entry for {ex_file:?}");
        }
        if let Some(prior) = state.seen_exclusion_files.get(ex_file) {
            bail!("duplicate exclusion entry for {ex_file:?} (already in {prior})");
        }
    }

    let mut accepted = 0_u64;
    let mut quarantined = 0_u64;
    let mut excluded_accepted = 0_u64;
    let mut split_sources_total = 0_u64;
    let mut counts_all: BTreeMap<&str, u64> = BTreeMap::new();
    let mut counts_acc: BTreeMap<&str, u64> = BTreeMap::new();
    let mut counts_quar: BTreeMap<&str, u64> = BTreeMap::new();
    let mut batch_reviewers = BTreeSet::new();
    batch_reviewers.insert(batch_reviewer.to_owned());
    let mut matched_exclusions: BTreeSet<&str> = BTreeSet::new();

    for entry in &manifest.files {
        let file = require_trimmed_non_empty(&entry.file, "files[].file")?;
        if file == "." || file == ".." || file.contains(['/', '\\', '\0']) {
            bail!("invalid legacy filename {file:?}: must be a bare filename");
        }
        let rel_path = require_trimmed_non_empty(&entry.rel_path, "files[].rel_path")?;
        validate_rel_path(rel_path, file)?;
        validate_lower_sha256(&entry.sha256, file)?;

        if let Some(prior) = state.seen_files.get(file) {
            bail!(
                "duplicate legacy file {file:?} in {} (already seen in {prior})",
                candidate.file_name
            );
        }
        if let Some(prior) = state.seen_rel_paths.get(rel_path) {
            bail!(
                "duplicate legacy rel_path {rel_path:?} in {} (already seen in {prior})",
                candidate.file_name
            );
        }
        if let Some(prior) = state.seen_shas.get(&entry.sha256) {
            bail!(
                "duplicate legacy sha256 {} for {file:?} in {} (already seen in {prior})",
                entry.sha256,
                candidate.file_name
            );
        }

        let entry_reviewer = require_trimmed_non_empty(&entry.reviewer_id, "files[].reviewer_id")?;
        validate_authors(
            &entry.author_ids,
            "files[].author_ids",
            &mut batch_authors,
            &mut batch_author_norms,
        )?;
        batch_reviewers.insert(entry_reviewer.to_owned());

        let disp = entry.disposition.as_str();
        if !VALID_DISPOSITIONS.contains(&disp) {
            bail!("unsupported disposition {disp:?} on {file:?}");
        }
        let is_accepted = match entry.status.as_str() {
            "accepted" => true,
            "quarantined" => false,
            other => bail!("unsupported status {other:?} on {file:?}"),
        };

        if disp == "split_imported" {
            split_sources_total = checked_inc(split_sources_total, "split_sources_total")?;
        }
        let entry_key = disp;
        *counts_all.entry(entry_key).or_insert(0) += 1;
        if is_accepted {
            accepted = checked_inc(accepted, "accepted")?;
            *counts_acc.entry(entry_key).or_insert(0) += 1;
        } else {
            quarantined = checked_inc(quarantined, "quarantined")?;
            *counts_quar.entry(entry_key).or_insert(0) += 1;
        }

        let expected_excl_kind = match disp {
            "excluded_redundant" => Some(ExclusionKind::Redundant),
            "excluded_invalid" => Some(ExclusionKind::Invalid),
            _ => None,
        };
        match (expected_excl_kind, is_accepted) {
            (Some(kind), true) => {
                excluded_accepted = checked_inc(excluded_accepted, "excluded_accepted")?;
                let top_ex = exclusions_by_file.get(rel_path).copied().ok_or_else(|| {
                    anyhow::anyhow!(
                        "accepted excluded file {rel_path:?} ({disp}) is missing from exclusions[]"
                    )
                })?;
                if top_ex.classification != kind {
                    bail!(
                        "exclusion classification mismatch for {rel_path:?}: disposition {disp} expects {kind:?}, got {:?}",
                        top_ex.classification
                    );
                }
                if let Some(ref inline_ex) = entry.exclusion_approval {
                    if inline_ex != top_ex {
                        bail!(
                            "inline exclusion_approval for {rel_path:?} does not match top-level exclusions[] entry"
                        );
                    }
                }
                matched_exclusions.insert(top_ex.file.as_str());
            }
            (None, _) => {
                if entry.exclusion_approval.is_some() {
                    bail!(
                        "non-excluded file {rel_path:?} ({disp}) must not carry exclusion_approval"
                    );
                }
            }
            (Some(_), false) => {}
        }

        state
            .seen_files
            .insert(file.to_owned(), candidate.file_name.clone());
        state
            .seen_rel_paths
            .insert(rel_path.to_owned(), candidate.file_name.clone());
        state
            .seen_shas
            .insert(entry.sha256.clone(), candidate.file_name.clone());
    }

    check_sod(
        batch_reviewer,
        "provenance.reviewer_id",
        &batch_author_norms,
    )?;
    for reviewer in &batch_reviewers {
        check_sod(reviewer, "files[].reviewer_id", &batch_author_norms)?;
    }

    for ex in &manifest.exclusions {
        check_sod(
            &ex.approved_by,
            "exclusions[].approved_by",
            &batch_author_norms,
        )?;
        if !matched_exclusions.contains(ex.file.as_str()) {
            bail!(
                "exclusions[] entry {:?} does not match any accepted excluded file in files[]",
                ex.file
            );
        }
    }

    if summary.audited_dispositions != accepted {
        bail!(
            "summary.audited_dispositions ({}) does not match accepted files count ({accepted})",
            summary.audited_dispositions
        );
    }
    if summary.quarantined != quarantined {
        bail!(
            "summary.quarantined ({}) does not match quarantined files count ({quarantined})",
            summary.quarantined
        );
    }
    if summary.excluded_approved != excluded_accepted {
        bail!(
            "summary.excluded_approved ({}) does not match accepted excluded files count ({excluded_accepted})",
            summary.excluded_approved
        );
    }
    if summary.split_sources_total != split_sources_total {
        bail!(
            "summary.split_sources_total ({}) does not match split_imported files count ({split_sources_total})",
            summary.split_sources_total
        );
    }

    if let Some(ref declared) = summary.counts_by_disposition {
        verify_disposition_counts(declared, &counts_all, "summary.counts_by_disposition")?;
    }
    if let Some(ref declared) = summary.counts_by_disposition_accepted {
        verify_disposition_counts(
            declared,
            &counts_acc,
            "summary.counts_by_disposition_accepted",
        )?;
    }
    if let Some(ref declared) = summary.counts_by_disposition_quarantined {
        verify_disposition_counts(
            declared,
            &counts_quar,
            "summary.counts_by_disposition_quarantined",
        )?;
    }

    validate_row1_bounds(
        summary.audited_dispositions,
        summary.quarantined,
        summary.excluded_approved,
        summary.required_import_total,
        summary.strict_imported_complete,
        summary.split_sources_total,
        summary.split_sources_complete,
    )?;

    for ex in manifest.exclusions {
        state
            .seen_exclusion_files
            .insert(ex.file.clone(), candidate.file_name.clone());
        state.exclusions.push(ex);
    }
    state.author_ids.extend(batch_authors);
    state.reviewer_ids.extend(batch_reviewers);
    state.total_files_processed = checked_add(
        state.total_files_processed,
        file_count,
        "total_files_processed",
    )?;
    state.audited_dispositions = checked_add(
        state.audited_dispositions,
        summary.audited_dispositions,
        "audited_dispositions",
    )?;
    state.quarantined = checked_add(state.quarantined, summary.quarantined, "quarantined")?;
    state.excluded_approved = checked_add(
        state.excluded_approved,
        summary.excluded_approved,
        "excluded_approved",
    )?;
    state.strict_imported_complete = checked_add(
        state.strict_imported_complete,
        summary.strict_imported_complete,
        "strict_imported_complete",
    )?;
    state.split_sources_total = checked_add(
        state.split_sources_total,
        summary.split_sources_total,
        "split_sources_total",
    )?;
    state.split_sources_complete = checked_add(
        state.split_sources_complete,
        summary.split_sources_complete,
        "split_sources_complete",
    )?;

    state.batches.push(BatchDispositionDigest {
        batch_file: candidate.file_name.clone(),
        batch_sha256: batch_sha256.to_owned(),
        audited_dispositions: summary.audited_dispositions,
        quarantined: summary.quarantined,
        excluded_approved: summary.excluded_approved,
        split_sources_total: summary.split_sources_total,
    });

    Ok(())
}

fn finalize_report(
    expected_edition: &EditionId,
    mut state: AggregateState,
) -> Result<CombinedDispositionsReport> {
    let required_import_total = LEGACY_YAML_DENOMINATOR
        .checked_sub(state.excluded_approved)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "combined excluded_approved ({}) exceeds denominator {LEGACY_YAML_DENOMINATOR}",
                state.excluded_approved
            )
        })?;
    validate_row1_bounds(
        state.audited_dispositions,
        state.quarantined,
        state.excluded_approved,
        required_import_total,
        state.strict_imported_complete,
        state.split_sources_total,
        state.split_sources_complete,
    )
    .context("combined Row 1 totals violate contract bounds")?;

    let combined_author_norms: BTreeSet<String> = state
        .author_ids
        .iter()
        .map(|a| a.to_ascii_lowercase())
        .collect();
    for ex in &state.exclusions {
        if combined_author_norms.contains(&ex.approved_by.to_ascii_lowercase()) {
            bail!(
                "segregation of duties violation across combined batches: exclusion approver {:?} for {:?} is in combined author_ids",
                ex.approved_by,
                ex.file
            );
        }
    }

    state.exclusions.sort_by(|a, b| a.file.cmp(&b.file));

    let mut hasher = Sha256::new();
    for batch in &state.batches {
        hasher.update(batch.batch_file.as_bytes());
        hasher.update(b":");
        hasher.update(batch.batch_sha256.as_bytes());
        hasher.update(b"\n");
    }
    let combined_batches_sha256 = hex_lower(&hasher.finalize());

    let disp_cp = (ROW1_DISPOSITION_WEIGHT_CP * u128::from(state.audited_dispositions))
        / u128::from(LEGACY_YAML_DENOMINATOR);
    let import_cp = if required_import_total == 0 {
        0
    } else {
        (ROW1_IMPORT_WEIGHT_CP * u128::from(state.strict_imported_complete))
            / u128::from(required_import_total)
    };
    let total_cp = (disp_cp + import_cp).min(ROW1_MAX_CP);
    let points_preview_note = format!(
        "Informational only (rubric_eligible=false; NOT self-certified into ScorecardSnapshot). \
         Row 1 preview if independently verified: {}.{:02}/5.00 \
         (floor(350*{}/{}) + floor(150*{}/{}) = {} cp). \
         Pass this report and its SHA-256 inside an independent kotogram-evidence-bundle/v1 \
         to `kg audit --evidence` to score Row 1.",
        total_cp / 100,
        total_cp % 100,
        state.audited_dispositions,
        LEGACY_YAML_DENOMINATOR,
        state.strict_imported_complete,
        required_import_total,
        total_cp
    );

    let batch_count = u64::try_from(state.batches.len()).context("batch count overflow")?;
    Ok(CombinedDispositionsReport {
        schema: COMBINED_DISPOSITIONS_SCHEMA.to_owned(),
        edition: expected_edition.clone(),
        batch_count,
        batches: state.batches,
        denominator: LEGACY_YAML_DENOMINATOR,
        total_files_processed: state.total_files_processed,
        audited_dispositions: state.audited_dispositions,
        quarantined: state.quarantined,
        excluded_approved: state.excluded_approved,
        required_import_total,
        strict_imported_complete: state.strict_imported_complete,
        split_sources_total: state.split_sources_total,
        split_sources_complete: state.split_sources_complete,
        author_ids: state.author_ids.into_iter().collect(),
        reviewer_ids: state.reviewer_ids.into_iter().collect(),
        exclusions: state.exclusions,
        combined_batches_sha256,
        rubric_eligible: false,
        points_preview_note,
    })
}

fn require_trimmed_non_empty<'a>(value: &'a str, field: &str) -> Result<&'a str> {
    if value.is_empty() || value.trim() != value {
        bail!("{field} must be non-empty with no leading or trailing whitespace");
    }
    Ok(value)
}

fn validate_authors(
    authors: &[String],
    field: &str,
    out_raw: &mut BTreeSet<String>,
    out_norm: &mut BTreeSet<String>,
) -> Result<()> {
    if authors.is_empty() {
        bail!("{field} must not be empty");
    }
    for author in authors {
        let trimmed = require_trimmed_non_empty(author, field)?;
        out_raw.insert(trimmed.to_owned());
        out_norm.insert(trimmed.to_ascii_lowercase());
    }
    Ok(())
}

fn check_sod(reviewer: &str, field: &str, author_norms: &BTreeSet<String>) -> Result<()> {
    if author_norms.contains(&reviewer.to_ascii_lowercase()) {
        bail!("segregation of duties violation: {field} {reviewer:?} appears in author_ids");
    }
    Ok(())
}

fn validate_rel_path(rel_path: &str, file: &str) -> Result<()> {
    if rel_path.starts_with('/')
        || rel_path.ends_with('/')
        || rel_path.contains(['\\', '\0'])
        || rel_path.contains("//")
    {
        bail!("invalid rel_path {rel_path:?} for {file:?}: must be a clean relative POSIX path");
    }
    let mut last = None;
    for segment in rel_path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            bail!(
                "invalid rel_path {rel_path:?} for {file:?}: disallowed path segment {segment:?}"
            );
        }
        last = Some(segment);
    }
    if last != Some(file) {
        bail!("rel_path {rel_path:?} basename does not match file {file:?}");
    }
    Ok(())
}

fn validate_lower_sha256(digest: &str, file: &str) -> Result<()> {
    let normalized = normalize_sha256(digest)
        .map_err(|reason| anyhow::anyhow!("invalid sha256 for {file:?}: {reason}"))?;
    if digest != normalized {
        bail!("sha256 for {file:?} must be bare lowercase 64-hex (got {digest:?})");
    }
    Ok(())
}

fn verify_disposition_counts(
    declared: &BTreeMap<String, u64>,
    actual: &BTreeMap<&str, u64>,
    label: &str,
) -> Result<()> {
    for (key, &declared_count) in declared {
        if !VALID_DISPOSITIONS.contains(&key.as_str()) {
            bail!("{label} contains unsupported disposition key {key:?}");
        }
        let actual_count = actual.get(key.as_str()).copied().unwrap_or(0);
        if declared_count != actual_count {
            bail!(
                "{label}[{key:?}] ({declared_count}) does not match files[] count ({actual_count})"
            );
        }
    }
    for (&key, &actual_count) in actual {
        let declared_count = declared.get(key).copied().unwrap_or(0);
        if declared_count != actual_count {
            bail!(
                "{label}[{key:?}] ({declared_count}) does not match files[] count ({actual_count})"
            );
        }
    }
    Ok(())
}

fn validate_row1_bounds(
    audited: u64,
    quarantined: u64,
    excluded_approved: u64,
    required_import_total: u64,
    strict_imported_complete: u64,
    split_sources_total: u64,
    split_sources_complete: u64,
) -> Result<()> {
    let total = checked_add(audited, quarantined, "audited + quarantined")?;
    if total > LEGACY_YAML_DENOMINATOR {
        bail!(
            "audited ({audited}) + quarantined ({quarantined}) = {total} exceeds denominator {LEGACY_YAML_DENOMINATOR}"
        );
    }
    if excluded_approved > audited {
        bail!("excluded_approved ({excluded_approved}) exceeds audited_dispositions ({audited})");
    }
    let accounted = checked_add(
        required_import_total,
        excluded_approved,
        "required_import_total + excluded_approved",
    )?;
    if accounted > LEGACY_YAML_DENOMINATOR {
        bail!(
            "required_import_total ({required_import_total}) + excluded_approved ({excluded_approved}) exceeds denominator {LEGACY_YAML_DENOMINATOR}"
        );
    }
    if accounted < audited {
        bail!(
            "required_import_total ({required_import_total}) + excluded_approved ({excluded_approved}) is below audited_dispositions ({audited})"
        );
    }
    if strict_imported_complete > required_import_total {
        bail!(
            "strict_imported_complete ({strict_imported_complete}) exceeds required_import_total ({required_import_total})"
        );
    }
    let audited_non_excluded = audited - excluded_approved;
    if strict_imported_complete > audited_non_excluded {
        bail!(
            "strict_imported_complete ({strict_imported_complete}) exceeds non-excluded audited ({audited_non_excluded})"
        );
    }
    if split_sources_total > required_import_total {
        bail!(
            "split_sources_total ({split_sources_total}) exceeds required_import_total ({required_import_total})"
        );
    }
    if split_sources_complete > split_sources_total {
        bail!(
            "split_sources_complete ({split_sources_complete}) exceeds split_sources_total ({split_sources_total})"
        );
    }
    if strict_imported_complete < split_sources_complete {
        bail!(
            "strict_imported_complete ({strict_imported_complete}) is below split_sources_complete ({split_sources_complete})"
        );
    }
    let incomplete_splits = split_sources_total - split_sources_complete;
    let max_completable = required_import_total - incomplete_splits;
    if strict_imported_complete > max_completable {
        bail!(
            "strict_imported_complete ({strict_imported_complete}) counts incomplete splits (max {max_completable})"
        );
    }
    Ok(())
}

fn checked_inc(value: u64, label: &str) -> Result<u64> {
    value
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("{label} overflow"))
}

fn checked_add(a: u64, b: u64, label: &str) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| anyhow::anyhow!("{label} overflow"))
}
