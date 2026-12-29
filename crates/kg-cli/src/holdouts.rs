//! Fail-closed `kotogram-holdout-manifest/v1` validator, zero-prose commitment generator,
//! and `kg audit --holdouts` leak/overlap verifier.
//!
//! Enforces strict segregation between held-out transfer evaluation prompts and learner-facing
//! staged/compiled packs, checks per-LP coverage across `G ∪ V`, enforces Segregation of Duties
//! (`reviewer_id != author_id`), and attaches `HardCapKind::AnswerOrHoldoutLeak` (`cap: 59`) on
//! any ID, surface, reading, or prompt overlap.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use kg_contracts::{
    normalize_sha256, sha256_hex, ActiveCap, ContentDigest, EditionId, HardCapKind, LpId,
};
use kg_core::VocabItemSpec;
use kg_corpus::{
    canonical_content_hash, load_grammar_obligations_file, load_vocab_obligations_file,
    EditionId as CorpusEditionId, HoldoutEntry, HoldoutWall, LpId as CorpusLpId, SentenceId,
};
use kg_grade::{RealizationLattice, SentenceAlternative};
use serde::{Deserialize, Serialize};

use crate::pack_compiler::reject_duplicate_json_keys;

/// Canonical schema identifier for sealed `kotogram-holdout-manifest/v1` documents.
pub const HOLDOUT_MANIFEST_SCHEMA: &str = "kotogram-holdout-manifest/v1";

/// Canonical schema identifier for zero-prose MIT-safe `kotogram-holdout-commitment/v1` digests.
pub const HOLDOUT_COMMITMENT_SCHEMA: &str = "kotogram-holdout-commitment/v1";

/// Canonical output schema identifier for `kg audit --holdouts` verification reports.
pub const HOLDOUT_AUDIT_SCHEMA: &str = "kotogram-holdouts-audit/v1";

/// Default maximum same-LP surface character 3-gram Jaccard similarity (`65.00%`).
pub const DEFAULT_MAX_SURFACE_3GRAM_JACCARD_BPS: u32 = 6_500;

/// Default maximum same-LP English prompt token Jaccard similarity (`70.00%`).
pub const DEFAULT_MAX_PROMPT_EN_TOKEN_JACCARD_BPS: u32 = 7_000;

const fn default_true() -> bool {
    true
}

const fn default_max_surface_3gram_jaccard_bps() -> u32 {
    DEFAULT_MAX_SURFACE_3GRAM_JACCARD_BPS
}

const fn default_max_prompt_en_token_jaccard_bps() -> u32 {
    DEFAULT_MAX_PROMPT_EN_TOKEN_JACCARD_BPS
}

/// Deterministic overlap tolerance thresholds (in basis points, `0..=10000`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlapPolicy {
    #[serde(default = "default_true")]
    pub normalize_whitespace_and_punct: bool,
    #[serde(default = "default_max_surface_3gram_jaccard_bps")]
    pub max_surface_char_3gram_jaccard_bps: u32,
    #[serde(default = "default_max_prompt_en_token_jaccard_bps")]
    pub max_prompt_en_token_jaccard_bps: u32,
    #[serde(default = "default_true")]
    pub forbid_exact_content_hash: bool,
    #[serde(default = "default_true")]
    pub forbid_exact_prompt_en_hash: bool,
}

impl Default for OverlapPolicy {
    fn default() -> Self {
        Self {
            normalize_whitespace_and_punct: true,
            max_surface_char_3gram_jaccard_bps: DEFAULT_MAX_SURFACE_3GRAM_JACCARD_BPS,
            max_prompt_en_token_jaccard_bps: DEFAULT_MAX_PROMPT_EN_TOKEN_JACCARD_BPS,
            forbid_exact_content_hash: true,
            forbid_exact_prompt_en_hash: true,
        }
    }
}

/// Single sealed holdout transfer prompt entry inside `kotogram-holdout-manifest/v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HoldoutManifestEntry {
    pub id: String,
    pub target_lp: String,
    pub domain: String,
    pub band: String,
    pub form_id: String,
    pub japanese: String,
    pub reading: String,
    pub prompt_en: String,
    pub content_hash: String,
    #[serde(default)]
    pub required_support: Vec<String>,
    pub formality: String,
    pub linguistic_validity: String,
    pub rights: String,
    pub author_id: String,
    pub reviewer_id: String,
}

/// Sealed `kotogram-holdout-manifest/v1` JSON document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HoldoutManifest {
    pub schema: String,
    pub edition_id: String,
    #[serde(default)]
    pub edition_digest: Option<String>,
    pub rubric_eligible: bool,
    #[serde(default)]
    pub grammar_obligations_sha256: Option<String>,
    #[serde(default)]
    pub vocab_obligations_sha256: Option<String>,
    #[serde(default)]
    pub author_ids: Vec<String>,
    #[serde(default)]
    pub reviewer_id: Option<String>,
    #[serde(default)]
    pub overlap_policy: OverlapPolicy,
    #[serde(default)]
    pub entries: Vec<HoldoutManifestEntry>,
}

/// Zero-prose commitment record for one holdout item inside `kotogram-holdout-commitment/v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoldoutCommitmentEntry {
    pub id: String,
    pub target_lp: String,
    pub form_id: String,
    pub content_hash: String,
    pub prompt_en_sha256: String,
}

/// Zero-prose MIT-safe commitment digest manifest (`kotogram-holdout-commitment/v1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoldoutCommitment {
    pub schema: String,
    pub edition_id: String,
    pub edition_digest: Option<String>,
    pub manifest_sha256: String,
    pub entry_count: usize,
    pub covered_lp_ids: Vec<String>,
    pub entries: Vec<HoldoutCommitmentEntry>,
}

/// Exact ID, content-hash, normalized-surface, or prompt collision with training/pack items.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct HoldoutLeakViolation {
    pub kind: String,
    pub holdout_id: String,
    pub holdout_lp: String,
    pub collided_source: String,
    pub collided_item_id: String,
    pub collided_lp: String,
}

/// Same-LP lexical/n-gram overlap exceeding [`OverlapPolicy`] thresholds.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct HoldoutOverlapViolation {
    pub kind: String,
    pub holdout_id: String,
    pub lp_id: String,
    pub collided_source: String,
    pub collided_item_id: String,
    pub similarity_bps: u32,
    pub max_allowed_bps: u32,
}

/// Inputs to [`audit_holdout_manifest`].
#[derive(Debug, Clone, Default)]
pub struct HoldoutAuditOptions {
    pub manifest_path: Option<PathBuf>,
    pub staged_dir: Option<PathBuf>,
    pub pack_path: Option<PathBuf>,
    pub grammar_manifest_path: Option<PathBuf>,
    pub vocab_manifest_path: Option<PathBuf>,
    pub expected_edition: Option<EditionId>,
    pub expected_edition_digest: Option<ContentDigest>,
}

/// Deterministic, non-self-certifying `kotogram-holdouts-audit/v1` report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoldoutAuditReport {
    pub schema: String,
    pub manifest_schema: String,
    pub edition_id: String,
    pub edition_digest: Option<String>,
    pub rubric_eligible: bool,
    pub passed: bool,
    pub scaffold_empty: bool,
    pub authored_holdouts: usize,
    pub expected_lp_count: usize,
    pub covered_lp_count: usize,
    pub missing_lps: Vec<String>,
    pub leaks: Vec<HoldoutLeakViolation>,
    pub overlap_violations: Vec<HoldoutOverlapViolation>,
    pub rct_form_collisions: Vec<String>,
    pub pack_holdout_flag_leaks: Vec<String>,
    pub active_caps: Vec<ActiveCap>,
    pub manifest_sha256: String,
    pub commitment_sha256: String,
}

impl HoldoutAuditReport {
    /// Serialize the report as canonical pretty-printed JSON terminated by a newline.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        let mut out = serde_json::to_string_pretty(self)?;
        out.push('\n');
        Ok(out)
    }

    /// Build a concise failure summary when `passed == false`.
    pub fn failure_summary(&self) -> String {
        let mut reasons = Vec::new();
        if !self.pack_holdout_flag_leaks.is_empty() {
            reasons.push(format!(
                "{} holdout-flagged item(s) leaked into compiled pack: {}",
                self.pack_holdout_flag_leaks.len(),
                self.pack_holdout_flag_leaks.join(", ")
            ));
        }
        if !self.leaks.is_empty() {
            reasons.push(format!(
                "{} holdout/training leak(s) detected (first: {} vs {})",
                self.leaks.len(),
                self.leaks[0].holdout_id,
                self.leaks[0].collided_item_id
            ));
        }
        if !self.overlap_violations.is_empty() {
            reasons.push(format!(
                "{} lexical overlap violation(s) (first: {} vs {} @ {} bps > {} bps)",
                self.overlap_violations.len(),
                self.overlap_violations[0].holdout_id,
                self.overlap_violations[0].collided_item_id,
                self.overlap_violations[0].similarity_bps,
                self.overlap_violations[0].max_allowed_bps
            ));
        }
        if !self.rct_form_collisions.is_empty() {
            reasons.push(format!(
                "{} RCT form_b/form_c collision(s)",
                self.rct_form_collisions.len()
            ));
        }
        if !self.missing_lps.is_empty() && !self.scaffold_empty {
            reasons.push(format!(
                "missing holdout coverage for {} LP(s) (first: {})",
                self.missing_lps.len(),
                self.missing_lps[0]
            ));
        }
        if reasons.is_empty() {
            "holdout audit gate failed".to_owned()
        } else {
            format!("holdout audit gate failed: {}", reasons.join(" | "))
        }
    }
}

/// Construct the canonical `0`-authored-holdout unratified scaffold manifest.
pub fn empty_scaffold_manifest() -> HoldoutManifest {
    HoldoutManifest {
        schema: HOLDOUT_MANIFEST_SCHEMA.to_owned(),
        edition_id: EditionId::UNRATIFIED.to_owned(),
        edition_digest: None,
        rubric_eligible: false,
        grammar_obligations_sha256: None,
        vocab_obligations_sha256: None,
        author_ids: Vec::new(),
        reviewer_id: None,
        overlap_policy: OverlapPolicy::default(),
        entries: Vec::new(),
    }
}

impl HoldoutManifest {
    /// Convert manifest entries into a `kg_corpus::HoldoutWall` and verify its integrity.
    pub fn to_holdout_wall(&self) -> Result<HoldoutWall> {
        let edition = CorpusEditionId::new(&self.edition_id);
        let mut wall = HoldoutWall::new();
        for entry in &self.entries {
            let sid = SentenceId::new(&entry.id);
            let mut lps = BTreeSet::new();
            lps.insert(CorpusLpId::new(&entry.target_lp));
            for sup in &entry.required_support {
                lps.insert(CorpusLpId::new(sup));
            }
            wall.insert_holdout(HoldoutEntry::new(
                sid,
                edition.clone(),
                entry.japanese.clone(),
                lps,
            ));
        }
        wall.verify_integrity()
            .map_err(|err| anyhow!("constructed HoldoutWall failed integrity check: {err}"))?;
        Ok(wall)
    }

    /// Build the zero-prose `kotogram-holdout-commitment/v1` digest structure.
    pub fn to_commitment(&self, manifest_sha256: &str) -> Result<HoldoutCommitment> {
        let normalized_manifest_sha =
            normalize_sha256(manifest_sha256).map_err(|e| anyhow!("{e}"))?;
        let normalized_edition_digest = self
            .edition_digest
            .as_deref()
            .map(normalize_sha256)
            .transpose()
            .map_err(|e| anyhow!("{e}"))?;

        let mut covered_lp_ids = BTreeSet::new();
        let mut entries = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            covered_lp_ids.insert(entry.target_lp.clone());
            entries.push(HoldoutCommitmentEntry {
                id: entry.id.clone(),
                target_lp: entry.target_lp.clone(),
                form_id: entry.form_id.clone(),
                content_hash: entry.content_hash.clone(),
                prompt_en_sha256: sha256_hex(normalize_prompt_en(&entry.prompt_en).as_bytes()),
            });
        }
        entries.sort_by(|a, b| a.id.cmp(&b.id));

        Ok(HoldoutCommitment {
            schema: HOLDOUT_COMMITMENT_SCHEMA.to_owned(),
            edition_id: self.edition_id.clone(),
            edition_digest: normalized_edition_digest,
            manifest_sha256: normalized_manifest_sha,
            entry_count: entries.len(),
            covered_lp_ids: covered_lp_ids.into_iter().collect(),
            entries,
        })
    }
}

/// Validate a `kotogram-holdout-manifest/v1` file (or empty scaffold when `manifest_path` is
/// `None`) and check coverage, Segregation of Duties, RCT form disjointness, and zero-leak
/// / overlap against staged training content and/or compiled runtime pack.
pub fn audit_holdout_manifest(opts: &HoldoutAuditOptions) -> Result<HoldoutAuditReport> {
    let (raw_bytes, raw_text) = match opts.manifest_path.as_deref() {
        Some(path) => {
            let bytes = fs::read(path)
                .with_context(|| format!("failed to read holdout manifest {}", path.display()))?;
            let text = std::str::from_utf8(&bytes)
                .map_err(|e| anyhow!("holdout manifest is not valid UTF-8: {e}"))?
                .to_owned();
            (bytes, text)
        }
        None => {
            let scaffold = empty_scaffold_manifest();
            let mut text = serde_json::to_string_pretty(&scaffold)
                .context("failed to serialize empty holdout scaffold")?;
            text.push('\n');
            (text.as_bytes().to_vec(), text)
        }
    };

    reject_duplicate_json_keys(&raw_text, "holdout manifest")?;
    let manifest: HoldoutManifest =
        serde_json::from_str(&raw_text).context("failed to parse holdout manifest JSON")?;
    let manifest_sha256 = sha256_hex(&raw_bytes);

    let (expected_lps, obligation_digests) = load_expected_lps(
        opts.grammar_manifest_path.as_deref(),
        opts.vocab_manifest_path.as_deref(),
        opts.staged_dir.as_deref(),
        &manifest.edition_id,
        manifest.edition_digest.as_deref(),
    )?;

    validate_manifest_structure(
        &manifest,
        opts.expected_edition.as_ref(),
        opts.expected_edition_digest.as_ref(),
        &expected_lps,
        &obligation_digests,
    )?;

    let _wall = manifest.to_holdout_wall()?;
    let commitment = manifest.to_commitment(&manifest_sha256)?;
    let mut commitment_json = serde_json::to_string_pretty(&commitment)
        .context("failed to serialize holdout commitment")?;
    commitment_json.push('\n');
    let commitment_sha256 = sha256_hex(commitment_json.as_bytes());

    let mut training_records = Vec::new();
    if let Some(staged_dir) = opts.staged_dir.as_deref() {
        collect_staged_training_records(staged_dir, &mut training_records)?;
    }

    let mut pack_holdout_flag_leaks = Vec::new();
    if let Some(pack_path) = opts.pack_path.as_deref() {
        collect_compiled_pack_records(
            pack_path,
            &mut training_records,
            &mut pack_holdout_flag_leaks,
        )?;
    }

    let (leaks, overlap_violations) = scan_leaks_and_overlaps(&manifest, &training_records)?;
    let rct_form_collisions = check_rct_form_disjointness(&manifest);

    let covered_lps: BTreeSet<String> = manifest
        .entries
        .iter()
        .map(|e| e.target_lp.clone())
        .collect();
    let missing_lps: Vec<String> = expected_lps
        .iter()
        .filter(|lp| !covered_lps.contains(*lp))
        .cloned()
        .collect();

    let edition = EditionId::new(&manifest.edition_id).context("invalid manifest edition_id")?;
    let scaffold_empty =
        manifest.entries.is_empty() && !edition.is_ratified() && !manifest.rubric_eligible;

    let mut active_caps = Vec::new();
    if !leaks.is_empty() || !overlap_violations.is_empty() || !pack_holdout_flag_leaks.is_empty() {
        active_caps.push(HardCapKind::AnswerOrHoldoutLeak.to_active_cap());
    }

    let coverage_ok = scaffold_empty || missing_lps.is_empty();
    let passed = leaks.is_empty()
        && overlap_violations.is_empty()
        && pack_holdout_flag_leaks.is_empty()
        && rct_form_collisions.is_empty()
        && coverage_ok;

    Ok(HoldoutAuditReport {
        schema: HOLDOUT_AUDIT_SCHEMA.to_owned(),
        manifest_schema: manifest.schema,
        edition_id: manifest.edition_id,
        edition_digest: manifest
            .edition_digest
            .as_deref()
            .and_then(|d| normalize_sha256(d).ok()),
        rubric_eligible: manifest.rubric_eligible
            && passed
            && !scaffold_empty
            && !expected_lps.is_empty(),
        passed,
        scaffold_empty,
        authored_holdouts: manifest.entries.len(),
        expected_lp_count: expected_lps.len(),
        covered_lp_count: covered_lps.intersection(&expected_lps).count(),
        missing_lps,
        leaks,
        overlap_violations,
        rct_form_collisions,
        pack_holdout_flag_leaks,
        active_caps,
        manifest_sha256,
        commitment_sha256,
    })
}

#[derive(Default)]
struct ObligationDigests {
    grammar_sha256: Option<String>,
    vocab_sha256: Option<String>,
}

fn load_expected_lps(
    grammar_path: Option<&Path>,
    vocab_path: Option<&Path>,
    staged_dir: Option<&Path>,
    manifest_edition: &str,
    manifest_digest: Option<&str>,
) -> Result<(BTreeSet<String>, ObligationDigests)> {
    let mut expected_lps = BTreeSet::new();
    let mut digests = ObligationDigests::default();

    if let Some(path) = grammar_path {
        let bytes = fs::read(path)
            .with_context(|| format!("failed to read grammar obligations {}", path.display()))?;
        digests.grammar_sha256 = Some(sha256_hex(&bytes));
        let (gm, _) = load_grammar_obligations_file(path)
            .with_context(|| format!("failed to load grammar obligations {}", path.display()))?;
        if gm.edition_id != manifest_edition {
            bail!(
                "grammar obligations edition_id {:?} does not match holdout manifest edition_id {:?}",
                gm.edition_id,
                manifest_edition
            );
        }
        if EditionId::new(&gm.edition_id).is_ok_and(|e| e.is_ratified()) {
            let gm_dig = gm
                .edition_digest
                .as_deref()
                .map(normalize_sha256)
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let mf_dig = manifest_digest
                .map(normalize_sha256)
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            if gm_dig != mf_dig {
                bail!("grammar obligations edition_digest does not match holdout manifest");
            }
        }
        for entry in gm.obligations {
            expected_lps.insert(entry.lp_id);
        }
    }

    if let Some(path) = vocab_path {
        let bytes = fs::read(path)
            .with_context(|| format!("failed to read vocab obligations {}", path.display()))?;
        digests.vocab_sha256 = Some(sha256_hex(&bytes));
        let (vm, _) = load_vocab_obligations_file(path)
            .with_context(|| format!("failed to load vocab obligations {}", path.display()))?;
        if vm.edition_id != manifest_edition {
            bail!(
                "vocab obligations edition_id {:?} does not match holdout manifest edition_id {:?}",
                vm.edition_id,
                manifest_edition
            );
        }
        if EditionId::new(&vm.edition_id).is_ok_and(|e| e.is_ratified()) {
            let vm_dig = vm
                .edition_digest
                .as_deref()
                .map(normalize_sha256)
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let mf_dig = manifest_digest
                .map(normalize_sha256)
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            if vm_dig != mf_dig {
                bail!("vocab obligations edition_digest does not match holdout manifest");
            }
        }
        for entry in vm.obligations {
            expected_lps.insert(entry.lp_id);
        }
    }

    if expected_lps.is_empty() {
        if let Some(dir) = staged_dir {
            for pack_path in discover_staged_content_files(dir)? {
                let doc = read_staged_content_file(&pack_path)?;
                for lp in doc.learning_points {
                    if lp.is_holdout != Some(true) {
                        expected_lps.insert(lp.id);
                    }
                }
            }
        }
    }

    Ok((expected_lps, digests))
}

fn validate_manifest_structure(
    manifest: &HoldoutManifest,
    expected_edition: Option<&EditionId>,
    expected_edition_digest: Option<&ContentDigest>,
    expected_lps: &BTreeSet<String>,
    obligation_digests: &ObligationDigests,
) -> Result<()> {
    if manifest.schema != HOLDOUT_MANIFEST_SCHEMA {
        bail!(
            "unsupported holdout manifest schema {:?}, expected {:?}",
            manifest.schema,
            HOLDOUT_MANIFEST_SCHEMA
        );
    }
    let edition = EditionId::new(&manifest.edition_id).context("invalid holdout edition_id")?;
    if let Some(exp) = expected_edition {
        if edition.as_str() != exp.as_str() {
            bail!(
                "holdout manifest edition_id {:?} does not match expected {:?}",
                edition.as_str(),
                exp.as_str()
            );
        }
    }

    if edition.is_ratified() {
        let raw_digest = manifest.edition_digest.as_deref().ok_or_else(|| {
            anyhow!(
                "ratified holdout manifest {:?} must provide edition_digest",
                edition.as_str()
            )
        })?;
        let norm_digest = normalize_sha256(raw_digest).map_err(|e| anyhow!("{e}"))?;
        if let Some(exp_dig) = expected_edition_digest {
            let norm_exp = normalize_sha256(exp_dig.as_str()).map_err(|e| anyhow!("{e}"))?;
            if norm_digest != norm_exp {
                bail!("holdout manifest edition_digest does not match --edition-digest");
            }
        }
        if manifest.entries.is_empty() {
            bail!("ratified holdout manifest must contain at least one entry");
        }
    } else {
        if manifest.edition_digest.is_some() {
            bail!("unratified holdout manifest must have edition_digest: null");
        }
        if manifest.rubric_eligible {
            bail!("unratified holdout manifest must have rubric_eligible: false");
        }
        if let Some(exp_dig) = expected_edition_digest {
            bail!(
                "unexpected --edition-digest {:?} for unratified holdout manifest",
                exp_dig.as_str()
            );
        }
    }

    if let Some(ref raw) = manifest.grammar_obligations_sha256 {
        let norm = normalize_sha256(raw).map_err(|e| anyhow!("{e}"))?;
        if let Some(ref actual) = obligation_digests.grammar_sha256 {
            if &norm != actual {
                bail!(
                    "holdout manifest grammar_obligations_sha256 does not match --holdouts-grammar"
                );
            }
        }
    }
    if let Some(ref raw) = manifest.vocab_obligations_sha256 {
        let norm = normalize_sha256(raw).map_err(|e| anyhow!("{e}"))?;
        if let Some(ref actual) = obligation_digests.vocab_sha256 {
            if &norm != actual {
                bail!("holdout manifest vocab_obligations_sha256 does not match --holdouts-vocab");
            }
        }
    }

    if manifest.overlap_policy.max_surface_char_3gram_jaccard_bps > 10_000 {
        bail!("overlap_policy.max_surface_char_3gram_jaccard_bps must be <= 10000");
    }
    if manifest.overlap_policy.max_prompt_en_token_jaccard_bps > 10_000 {
        bail!("overlap_policy.max_prompt_en_token_jaccard_bps must be <= 10000");
    }

    let requires_sod =
        !manifest.entries.is_empty() || manifest.rubric_eligible || edition.is_ratified();
    let mut manifest_authors = BTreeSet::new();
    for author in &manifest.author_ids {
        let trimmed = require_clean_non_empty("author_ids[]", author)?;
        manifest_authors.insert(trimmed.to_ascii_lowercase());
    }
    let manifest_reviewer = manifest
        .reviewer_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    if let Some(ref rev) = manifest.reviewer_id {
        if rev.trim().is_empty() && requires_sod {
            bail!("holdout manifest reviewer_id must not be empty");
        }
        if rev.chars().any(char::is_control) {
            bail!("holdout manifest reviewer_id contains control characters");
        }
    }
    if requires_sod {
        if manifest_authors.is_empty() {
            bail!("holdout manifest must declare at least one author_id");
        }
        let reviewer = manifest_reviewer
            .as_deref()
            .ok_or_else(|| anyhow!("holdout manifest must declare reviewer_id"))?;
        if manifest_authors.contains(&reviewer.to_ascii_lowercase()) {
            bail!("segregation of duties violation: manifest reviewer_id matches author_ids");
        }
    }

    let mut seen_ids = BTreeSet::new();
    for (idx, entry) in manifest.entries.iter().enumerate() {
        let prefix = format!("entries[{idx}]");
        let id = require_clean_non_empty(&format!("{prefix}.id"), &entry.id)?;
        if !seen_ids.insert(id.to_owned()) {
            bail!("duplicate holdout entry id {id:?}");
        }
        let target_lp = require_clean_non_empty(&format!("{prefix}.target_lp"), &entry.target_lp)?;
        let parsed_lp = LpId::new(target_lp)
            .map_err(|e| anyhow!("invalid {prefix}.target_lp {target_lp:?}: {e}"))?;

        if (manifest.rubric_eligible || edition.is_ratified())
            && (parsed_lp.is_symbolic_prefix()
                || id.starts_with("SYM_")
                || id.contains("sym.")
                || id.contains("symbolic"))
        {
            bail!(
                "symbolic fixture {id:?} is forbidden in rubric-eligible/ratified holdout manifest"
            );
        }

        let domain = require_clean_non_empty(&format!("{prefix}.domain"), &entry.domain)?;
        if domain != "grammar" && domain != "vocab" {
            bail!("{prefix}.domain must be \"grammar\" or \"vocab\", got {domain:?}");
        }
        require_clean_non_empty(&format!("{prefix}.band"), &entry.band)?;
        require_clean_non_empty(&format!("{prefix}.form_id"), &entry.form_id)?;
        let japanese = require_clean_non_empty(&format!("{prefix}.japanese"), &entry.japanese)?;
        require_clean_non_empty(&format!("{prefix}.reading"), &entry.reading)?;
        require_clean_non_empty(&format!("{prefix}.prompt_en"), &entry.prompt_en)?;
        require_clean_non_empty(&format!("{prefix}.formality"), &entry.formality)?;
        let validity = require_clean_non_empty(
            &format!("{prefix}.linguistic_validity"),
            &entry.linguistic_validity,
        )?;
        if (manifest.rubric_eligible || edition.is_ratified()) && validity != "verified_valid" {
            bail!("{prefix}.linguistic_validity must be \"verified_valid\"");
        }
        require_clean_non_empty(&format!("{prefix}.rights"), &entry.rights)?;

        let expected_hash = canonical_content_hash(japanese);
        let actual_hash =
            normalize_sha256(&entry.content_hash).map_err(|e| anyhow!("{prefix}: {e}"))?;
        if actual_hash != expected_hash.as_str() {
            bail!(
                "{prefix}.content_hash mismatch: expected {}, got {}",
                expected_hash.as_str(),
                actual_hash
            );
        }

        for (s_idx, sup) in entry.required_support.iter().enumerate() {
            let sup_trimmed =
                require_clean_non_empty(&format!("{prefix}.required_support[{s_idx}]"), sup)?;
            LpId::new(sup_trimmed)
                .map_err(|e| anyhow!("invalid {prefix}.required_support[{s_idx}]: {e}"))?;
            if sup_trimmed == target_lp {
                bail!("{prefix}.required_support must not contain target_lp {target_lp:?}");
            }
            if !expected_lps.is_empty() && !expected_lps.contains(sup_trimmed) {
                bail!("{prefix}.required_support {sup_trimmed:?} is not in G ∪ V");
            }
        }

        let entry_author =
            require_clean_non_empty(&format!("{prefix}.author_id"), &entry.author_id)?;
        let entry_reviewer =
            require_clean_non_empty(&format!("{prefix}.reviewer_id"), &entry.reviewer_id)?;
        if entry_author.eq_ignore_ascii_case(entry_reviewer)
            || manifest_authors
                .iter()
                .any(|a| a.eq_ignore_ascii_case(entry_reviewer))
        {
            bail!("{prefix} segregation of duties violation: reviewer_id matches author");
        }
        if let Some(ref m_rev) = manifest_reviewer {
            if m_rev.eq_ignore_ascii_case(entry_author) {
                bail!("{prefix} segregation of duties violation: manifest reviewer_id matches entry author_id");
            }
        }
    }

    Ok(())
}

fn require_clean_non_empty<'a>(field: &str, value: &'a str) -> Result<&'a str> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        bail!("{field} must not be empty");
    }
    if value.chars().any(char::is_control) {
        bail!("{field} must not contain control characters");
    }
    Ok(trimmed)
}

fn check_rct_form_disjointness(manifest: &HoldoutManifest) -> Vec<String> {
    let mut collisions = Vec::new();
    let form_b: Vec<&HoldoutManifestEntry> = manifest
        .entries
        .iter()
        .filter(|e| e.form_id.eq_ignore_ascii_case("form_b"))
        .collect();
    let form_c: Vec<&HoldoutManifestEntry> = manifest
        .entries
        .iter()
        .filter(|e| e.form_id.eq_ignore_ascii_case("form_c"))
        .collect();

    for b in &form_b {
        let b_norm_surf = strip_punct_and_ws(&b.japanese);
        let b_norm_read = strip_punct_and_ws(&b.reading);
        let b_norm_prompt = normalize_prompt_en(&b.prompt_en);
        for c in &form_c {
            if b.id == c.id
                || b.content_hash == c.content_hash
                || (!b_norm_surf.is_empty() && b_norm_surf == strip_punct_and_ws(&c.japanese))
                || (!b_norm_read.is_empty() && b_norm_read == strip_punct_and_ws(&c.reading))
                || (!b_norm_prompt.is_empty() && b_norm_prompt == normalize_prompt_en(&c.prompt_en))
            {
                collisions.push(format!("{} vs {}", b.id, c.id));
            }
        }
    }
    collisions
}

struct TrainingTextRecord {
    source: String,
    item_id: String,
    lp_id: String,
    surfaces: Vec<String>,
    prompts: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct StagedScanFile {
    #[serde(default)]
    learning_points: Vec<StagedScanLp>,
}

#[derive(Debug, Deserialize)]
struct StagedScanLp {
    id: String,
    #[serde(default)]
    is_holdout: Option<bool>,
    #[serde(default)]
    sentences: Vec<StagedScanSentence>,
    #[serde(default)]
    contrast_near_misses: Vec<StagedScanNearMiss>,
}

#[derive(Debug, Deserialize)]
struct StagedScanSentence {
    id: String,
    #[serde(default)]
    japanese: String,
    #[serde(default)]
    reading: String,
    #[serde(default)]
    prompt_en: String,
    #[serde(default)]
    valid_alternatives: Vec<StagedScanAlt>,
}

#[derive(Debug, Deserialize)]
struct StagedScanAlt {
    #[serde(default)]
    japanese: String,
    #[serde(default)]
    reading: String,
}

#[derive(Debug, Deserialize)]
struct StagedScanNearMiss {
    #[serde(default)]
    japanese: String,
    #[serde(default)]
    reading: String,
}

fn discover_staged_content_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = fs::read_dir(dir)
        .with_context(|| format!("failed to read staged directory {}", dir.display()))?;
    let mut dirs = Vec::new();
    for entry in entries {
        let entry = entry.with_context(|| format!("failed to inspect {}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            let content_path = path.join("content.json");
            if content_path.is_file() {
                dirs.push(content_path);
            }
        }
    }
    dirs.sort();
    if dirs.is_empty() {
        bail!(
            "staged directory {} contains zero */content.json packs",
            dir.display()
        );
    }
    Ok(dirs)
}

fn read_staged_content_file(path: &Path) -> Result<StagedScanFile> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read staged content {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse staged content {}", path.display()))
}

fn collect_staged_training_records(
    staged_dir: &Path,
    out: &mut Vec<TrainingTextRecord>,
) -> Result<()> {
    for content_path in discover_staged_content_files(staged_dir)? {
        let pack_name = content_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("staged")
            .to_owned();
        let source = format!("staged:{pack_name}");
        let doc = read_staged_content_file(&content_path)?;

        for lp in doc.learning_points {
            let mut nm_surfaces = Vec::new();
            for nm in lp.contrast_near_misses {
                push_non_empty(&mut nm_surfaces, &nm.japanese);
                push_non_empty(&mut nm_surfaces, &nm.reading);
            }
            if !nm_surfaces.is_empty() {
                out.push(TrainingTextRecord {
                    source: source.clone(),
                    item_id: format!("{}#near_miss", lp.id),
                    lp_id: lp.id.clone(),
                    surfaces: nm_surfaces,
                    prompts: Vec::new(),
                });
            }
            for sent in lp.sentences {
                let mut surfaces = Vec::new();
                push_non_empty(&mut surfaces, &sent.japanese);
                push_non_empty(&mut surfaces, &sent.reading);
                for alt in sent.valid_alternatives {
                    push_non_empty(&mut surfaces, &alt.japanese);
                    push_non_empty(&mut surfaces, &alt.reading);
                }
                let mut prompts = Vec::new();
                push_non_empty(&mut prompts, &sent.prompt_en);
                out.push(TrainingTextRecord {
                    source: source.clone(),
                    item_id: sent.id,
                    lp_id: lp.id.clone(),
                    surfaces,
                    prompts,
                });
            }
        }
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct CompiledPackScan {
    items: Vec<CompiledPackItemScan>,
    #[serde(default)]
    vocab_items: Vec<VocabItemSpec>,
}

#[derive(Debug, Deserialize)]
struct CompiledPackItemScan {
    id: String,
    target_lp: String,
    prompt: String,
    answer: String,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    is_holdout: Option<bool>,
    #[serde(default)]
    sentence_alternatives: Vec<SentenceAlternative>,
    lattice: RealizationLattice,
}

fn collect_compiled_pack_records(
    pack_path: &Path,
    out: &mut Vec<TrainingTextRecord>,
    pack_holdout_flag_leaks: &mut Vec<String>,
) -> Result<()> {
    let raw = fs::read_to_string(pack_path)
        .with_context(|| format!("failed to read compiled pack {}", pack_path.display()))?;
    reject_duplicate_json_keys(&raw, "compiled pack")?;
    let pack: CompiledPackScan = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse compiled pack {}", pack_path.display()))?;

    for item in pack.items {
        if item.is_holdout == Some(true)
            || item
                .role
                .as_deref()
                .is_some_and(|r| r.trim().eq_ignore_ascii_case("holdout"))
        {
            pack_holdout_flag_leaks.push(item.id.clone());
        }
        let mut surfaces = Vec::new();
        push_non_empty(&mut surfaces, &item.answer);
        for slot in &item.lattice.slots {
            for real in &slot.realizations {
                if !real.is_contrast_near_miss {
                    push_non_empty(&mut surfaces, &real.canonical_display);
                    for s in &real.accepted_surfaces {
                        push_non_empty(&mut surfaces, s);
                    }
                }
            }
        }
        for alt in &item.sentence_alternatives {
            push_non_empty(&mut surfaces, &alt.canonical_display);
            for s in &alt.accepted_surfaces {
                push_non_empty(&mut surfaces, s);
            }
        }
        let mut prompts = Vec::new();
        push_non_empty(&mut prompts, &item.prompt);
        out.push(TrainingTextRecord {
            source: "pack:items".to_owned(),
            item_id: item.id,
            lp_id: item.target_lp,
            surfaces,
            prompts,
        });
    }

    for vi in pack.vocab_items {
        if vi.is_holdout {
            pack_holdout_flag_leaks.push(vi.vocab_item_id.as_str().to_owned());
        }
        let mut surfaces = Vec::new();
        push_non_empty(&mut surfaces, &vi.canonical_display);
        if let Some(ref rd) = vi.canonical_reading {
            push_non_empty(&mut surfaces, rd);
        }
        for s in &vi.accepted_surfaces {
            push_non_empty(&mut surfaces, s);
        }
        for r in &vi.accepted_readings {
            push_non_empty(&mut surfaces, r);
        }
        let mut prompts = Vec::new();
        push_non_empty(&mut prompts, &vi.prompt_token);
        out.push(TrainingTextRecord {
            source: "pack:vocab_items".to_owned(),
            item_id: vi.vocab_item_id.as_str().to_owned(),
            lp_id: vi.lp_id.as_str().to_owned(),
            surfaces,
            prompts,
        });
    }

    Ok(())
}

fn push_non_empty(dst: &mut Vec<String>, s: &str) {
    let trimmed = s.trim();
    if !trimmed.is_empty() {
        dst.push(trimmed.to_owned());
    }
}

fn scan_leaks_and_overlaps(
    manifest: &HoldoutManifest,
    training_records: &[TrainingTextRecord],
) -> Result<(Vec<HoldoutLeakViolation>, Vec<HoldoutOverlapViolation>)> {
    let mut leaks = BTreeSet::new();
    let mut overlaps = BTreeSet::new();
    let policy = &manifest.overlap_policy;

    for entry in &manifest.entries {
        let entry_jp_hash = canonical_content_hash(&entry.japanese);
        let entry_jp_norm = strip_punct_and_ws(&entry.japanese);
        let entry_rd_norm = strip_punct_and_ws(&entry.reading);
        let entry_prompt_norm = normalize_prompt_en(&entry.prompt_en);
        let entry_3grams = char_3grams(&entry_jp_norm);
        let entry_prompt_tokens = ascii_word_tokens(&entry_prompt_norm);

        for rec in training_records {
            if entry.id == rec.item_id {
                leaks.insert(HoldoutLeakViolation {
                    kind: "exact_id_leak".to_owned(),
                    holdout_id: entry.id.clone(),
                    holdout_lp: entry.target_lp.clone(),
                    collided_source: rec.source.clone(),
                    collided_item_id: rec.item_id.clone(),
                    collided_lp: rec.lp_id.clone(),
                });
            }

            let same_lp = entry.target_lp == rec.lp_id;
            for surf in &rec.surfaces {
                if policy.forbid_exact_content_hash && canonical_content_hash(surf) == entry_jp_hash
                {
                    leaks.insert(HoldoutLeakViolation {
                        kind: "exact_content_hash_leak".to_owned(),
                        holdout_id: entry.id.clone(),
                        holdout_lp: entry.target_lp.clone(),
                        collided_source: rec.source.clone(),
                        collided_item_id: rec.item_id.clone(),
                        collided_lp: rec.lp_id.clone(),
                    });
                    continue;
                }

                let surf_norm = strip_punct_and_ws(surf);
                if policy.normalize_whitespace_and_punct
                    && !surf_norm.is_empty()
                    && (surf_norm == entry_jp_norm || surf_norm == entry_rd_norm)
                {
                    leaks.insert(HoldoutLeakViolation {
                        kind: "normalized_surface_leak".to_owned(),
                        holdout_id: entry.id.clone(),
                        holdout_lp: entry.target_lp.clone(),
                        collided_source: rec.source.clone(),
                        collided_item_id: rec.item_id.clone(),
                        collided_lp: rec.lp_id.clone(),
                    });
                    continue;
                }

                if same_lp && !entry_3grams.is_empty() {
                    let rec_3grams = char_3grams(&surf_norm);
                    let bps = jaccard_bps(&entry_3grams, &rec_3grams);
                    if bps > policy.max_surface_char_3gram_jaccard_bps {
                        overlaps.insert(HoldoutOverlapViolation {
                            kind: "surface_char_3gram_overlap".to_owned(),
                            holdout_id: entry.id.clone(),
                            lp_id: entry.target_lp.clone(),
                            collided_source: rec.source.clone(),
                            collided_item_id: rec.item_id.clone(),
                            similarity_bps: bps,
                            max_allowed_bps: policy.max_surface_char_3gram_jaccard_bps,
                        });
                    }
                }
            }

            for prompt in &rec.prompts {
                let prompt_norm = normalize_prompt_en(prompt);
                if policy.forbid_exact_prompt_en_hash
                    && !prompt_norm.is_empty()
                    && prompt_norm == entry_prompt_norm
                {
                    leaks.insert(HoldoutLeakViolation {
                        kind: "exact_prompt_en_leak".to_owned(),
                        holdout_id: entry.id.clone(),
                        holdout_lp: entry.target_lp.clone(),
                        collided_source: rec.source.clone(),
                        collided_item_id: rec.item_id.clone(),
                        collided_lp: rec.lp_id.clone(),
                    });
                    continue;
                }

                if same_lp && !entry_prompt_tokens.is_empty() {
                    let rec_tokens = ascii_word_tokens(&prompt_norm);
                    let bps = jaccard_bps(&entry_prompt_tokens, &rec_tokens);
                    if bps > policy.max_prompt_en_token_jaccard_bps {
                        overlaps.insert(HoldoutOverlapViolation {
                            kind: "prompt_en_token_overlap".to_owned(),
                            holdout_id: entry.id.clone(),
                            lp_id: entry.target_lp.clone(),
                            collided_source: rec.source.clone(),
                            collided_item_id: rec.item_id.clone(),
                            similarity_bps: bps,
                            max_allowed_bps: policy.max_prompt_en_token_jaccard_bps,
                        });
                    }
                }
            }
        }
    }

    Ok((leaks.into_iter().collect(), overlaps.into_iter().collect()))
}

fn strip_punct_and_ws(raw: &str) -> String {
    raw.chars()
        .filter(|ch| {
            !ch.is_whitespace()
                && !matches!(
                    ch,
                    '。' | '、'
                        | '？'
                        | '！'
                        | '?'
                        | '!'
                        | '.'
                        | ','
                        | '・'
                        | '「'
                        | '」'
                        | '『'
                        | '』'
                )
        })
        .collect()
}

fn normalize_prompt_en(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn char_3grams(text: &str) -> BTreeSet<[char; 3]> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 3 {
        return BTreeSet::new();
    }
    chars.windows(3).map(|w| [w[0], w[1], w[2]]).collect()
}

fn ascii_word_tokens(normalized_lower: &str) -> BTreeSet<String> {
    normalized_lower
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '\'')
        .filter(|tok| !tok.is_empty())
        .map(str::to_owned)
        .collect()
}

fn jaccard_bps<T: Ord>(a: &BTreeSet<T>, b: &BTreeSet<T>) -> u32 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let inter = a.intersection(b).count() as u64;
    let union = a.union(b).count() as u64;
    if union == 0 {
        return 0;
    }
    ((inter * 10_000) / union) as u32
}
