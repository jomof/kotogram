use crate::error::CorpusError;
use crate::types::{
    canonical_content_hash, validate_span_bindings, ContentHash, EditionId, Formality,
    LinguisticValidity, LpId, LpSpanBinding, PoolKind, Provenance, SentenceId, SnapshotDigest,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// Policy governing whether a snapshot accepts symbolic test fixtures or strictly production content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotPolicy {
    /// Production snapshots reject all `SymbolicFixture` candidates and restricted rights.
    ProductionOnly,
    /// Test/smoke snapshots explicitly allow `SymbolicFixture` entries (0 rubric points).
    AllowSymbolicFixtures,
}

impl SnapshotPolicy {
    pub fn allows_symbolic_fixtures(self) -> bool {
        matches!(self, Self::AllowSymbolicFixtures)
    }
}

/// An approved sentence stored inside an immutable `CorpusSnapshot`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovedSentence {
    pub id: SentenceId,
    pub edition: EditionId,
    pub pool: PoolKind,
    pub surface: String,
    pub content_hash: ContentHash,
    pub anchor_lps: BTreeSet<LpId>,
    pub lp_bindings: Vec<LpSpanBinding>,
    pub formality: Formality,
    pub stance_tags: BTreeSet<String>,
    pub linguistic_validity: LinguisticValidity,
    pub provenance: Provenance,
}

impl ApprovedSentence {
    /// Returns the binding for a given `lp_id`, if present.
    pub fn binding_for(&self, lp_id: &LpId) -> Option<&LpSpanBinding> {
        self.lp_bindings.iter().find(|b| &b.lp_id == lp_id)
    }

    /// Returns all required LPs referenced in this sentence's bindings.
    pub fn required_lps(&self) -> impl Iterator<Item = &LpId> {
        self.lp_bindings
            .iter()
            .filter(|b| b.required)
            .map(|b| &b.lp_id)
    }

    /// Returns all LPs (required or optional) bound in this sentence.
    pub fn all_bound_lps(&self) -> impl Iterator<Item = &LpId> {
        self.lp_bindings.iter().map(|b| &b.lp_id)
    }
}

/// An evaluation/transfer holdout item strictly segregated from the live pool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoldoutEntry {
    pub id: SentenceId,
    pub edition: EditionId,
    pub surface: String,
    pub content_hash: ContentHash,
    pub target_lps: BTreeSet<LpId>,
}

impl HoldoutEntry {
    pub fn new(
        id: SentenceId,
        edition: EditionId,
        surface: impl Into<String>,
        target_lps: BTreeSet<LpId>,
    ) -> Self {
        let surface = surface.into();
        let content_hash = canonical_content_hash(&surface);
        Self {
            id,
            edition,
            surface,
            content_hash,
            target_lps,
        }
    }
}

/// Strictly segregated holdout wall preventing evaluation prompts from leaking
/// into live staging, snapshots, or `select_or_request` responses.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HoldoutWall {
    entries: BTreeMap<SentenceId, HoldoutEntry>,
    content_hashes: BTreeSet<ContentHash>,
}

impl HoldoutWall {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_entries(entries: impl IntoIterator<Item = HoldoutEntry>) -> Self {
        let mut wall = Self::new();
        for entry in entries {
            wall.insert_holdout(entry);
        }
        wall
    }

    pub fn insert_holdout(&mut self, entry: HoldoutEntry) {
        self.content_hashes.insert(entry.content_hash.clone());
        self.entries.insert(entry.id.clone(), entry);
    }

    /// Returns true if a live candidate collides with any holdout sentence by ID or normalized text.
    pub fn contains_leak(&self, sentence_id: &SentenceId, content_hash: &ContentHash) -> bool {
        self.entries.contains_key(sentence_id) || self.content_hashes.contains(content_hash)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Read-only access for segregated evaluation harnesses (never called by live selection).
    pub fn evaluation_entries(&self) -> impl Iterator<Item = &HoldoutEntry> {
        self.entries.values()
    }

    /// Verifies that map keys, stored content hashes, and the hash index match entry surfaces.
    pub fn verify_integrity(&self) -> Result<(), CorpusError> {
        let mut expected_hashes = BTreeSet::new();
        for (id, entry) in &self.entries {
            if id != &entry.id {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "holdout_wall",
                    detail: format!("map key `{id}` does not match entry.id `{}`", entry.id),
                });
            }
            let recomputed = canonical_content_hash(&entry.surface);
            if recomputed != entry.content_hash {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "holdout_wall",
                    detail: format!("entry `{id}` stored content_hash does not match surface"),
                });
            }
            expected_hashes.insert(entry.content_hash.clone());
        }
        if self.content_hashes != expected_hashes {
            return Err(CorpusError::PersistenceIntegrityFailed {
                artifact: "holdout_wall",
                detail: "content_hashes index does not match holdout entries".to_string(),
            });
        }
        Ok(())
    }
}

/// Immutable, versioned corpus snapshot served to `select_or_request`.
///
/// Once constructed, a `CorpusSnapshot` cannot be mutated in place. New approved
/// sentences enter only by publishing a new snapshot (`version + 1`) via the single publisher.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusSnapshot {
    version: u64,
    edition: EditionId,
    policy: SnapshotPolicy,
    digest: SnapshotDigest,
    sentences: BTreeMap<SentenceId, ApprovedSentence>,
    by_anchor: BTreeMap<LpId, Vec<SentenceId>>,
    content_hashes: BTreeMap<ContentHash, SentenceId>,
}

impl CorpusSnapshot {
    /// Creates an empty version-0 snapshot (used both for genuine bootstrap starts
    /// and for testing zero-content misconfiguration detection).
    pub fn empty(edition: EditionId, policy: SnapshotPolicy) -> Self {
        let sentences = BTreeMap::new();
        let digest = compute_snapshot_digest(0, &edition, policy, &sentences);
        Self {
            version: 0,
            edition,
            policy,
            digest,
            sentences,
            by_anchor: BTreeMap::new(),
            content_hashes: BTreeMap::new(),
        }
    }

    /// Constructs a validated immutable snapshot from approved sentences.
    pub fn build(
        version: u64,
        edition: EditionId,
        policy: SnapshotPolicy,
        input: Vec<ApprovedSentence>,
        holdout: &HoldoutWall,
    ) -> Result<Self, CorpusError> {
        let mut sentences = BTreeMap::new();
        let mut by_anchor: BTreeMap<LpId, Vec<SentenceId>> = BTreeMap::new();
        let mut content_hashes = BTreeMap::new();

        for sentence in input {
            validate_sentence_for_snapshot(&sentence, &edition, policy, holdout)?;
            if sentences.contains_key(&sentence.id) {
                return Err(CorpusError::SnapshotIntegrityFailed {
                    detail: format!("duplicate sentence_id `{}`", sentence.id),
                });
            }
            if let Some(existing) = content_hashes.get(&sentence.content_hash) {
                return Err(CorpusError::SnapshotIntegrityFailed {
                    detail: format!(
                        "sentence `{}` duplicates content hash of `{existing}`",
                        sentence.id
                    ),
                });
            }
            for anchor in &sentence.anchor_lps {
                by_anchor
                    .entry(anchor.clone())
                    .or_default()
                    .push(sentence.id.clone());
            }
            content_hashes.insert(sentence.content_hash.clone(), sentence.id.clone());
            sentences.insert(sentence.id.clone(), sentence);
        }

        for ids in by_anchor.values_mut() {
            ids.sort();
        }

        let digest = compute_snapshot_digest(version, &edition, policy, &sentences);
        Ok(Self {
            version,
            edition,
            policy,
            digest,
            sentences,
            by_anchor,
            content_hashes,
        })
    }

    /// Produces a brand-new immutable snapshot at `self.version + 1` containing
    /// all existing sentences plus `newly_approved`. Leaves `self` untouched.
    pub fn with_promoted(
        &self,
        newly_approved: Vec<ApprovedSentence>,
        holdout: &HoldoutWall,
    ) -> Result<Self, CorpusError> {
        let mut combined: Vec<ApprovedSentence> = self.sentences.values().cloned().collect();
        combined.extend(newly_approved);
        Self::build(
            self.version.saturating_add(1),
            self.edition.clone(),
            self.policy,
            combined,
            holdout,
        )
    }

    /// Verifies cryptographic digest, span proofs, policy compliance, and holdout isolation.
    pub fn verify_integrity(&self, holdout: &HoldoutWall) -> Result<(), CorpusError> {
        let expected_digest =
            compute_snapshot_digest(self.version, &self.edition, self.policy, &self.sentences);
        if expected_digest != self.digest {
            return Err(CorpusError::SnapshotIntegrityFailed {
                detail: format!(
                    "digest mismatch: expected {}, stored {}",
                    expected_digest, self.digest
                ),
            });
        }
        let mut expected_by_anchor: BTreeMap<LpId, Vec<SentenceId>> = BTreeMap::new();
        let mut expected_content_hashes: BTreeMap<ContentHash, SentenceId> = BTreeMap::new();
        for (id, sentence) in &self.sentences {
            if id != &sentence.id {
                return Err(CorpusError::SnapshotIntegrityFailed {
                    detail: format!(
                        "map key `{id}` does not match sentence.id `{}`",
                        sentence.id
                    ),
                });
            }
            validate_sentence_for_snapshot(sentence, &self.edition, self.policy, holdout)?;
            if expected_content_hashes
                .insert(sentence.content_hash.clone(), id.clone())
                .is_some()
            {
                return Err(CorpusError::SnapshotIntegrityFailed {
                    detail: format!("duplicate content hash in snapshot for `{id}`"),
                });
            }
            for anchor in &sentence.anchor_lps {
                expected_by_anchor
                    .entry(anchor.clone())
                    .or_default()
                    .push(id.clone());
            }
        }
        for ids in expected_by_anchor.values_mut() {
            ids.sort();
        }
        if self.by_anchor != expected_by_anchor {
            return Err(CorpusError::SnapshotIntegrityFailed {
                detail: "by_anchor index does not match snapshot sentences".to_string(),
            });
        }
        if self.content_hashes != expected_content_hashes {
            return Err(CorpusError::SnapshotIntegrityFailed {
                detail: "content_hashes index does not match snapshot sentences".to_string(),
            });
        }
        Ok(())
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn edition(&self) -> &EditionId {
        &self.edition
    }

    pub fn policy(&self) -> SnapshotPolicy {
        self.policy
    }

    pub fn digest(&self) -> &SnapshotDigest {
        &self.digest
    }

    pub fn len(&self) -> usize {
        self.sentences.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sentences.is_empty()
    }

    pub fn get(&self, id: &SentenceId) -> Option<&ApprovedSentence> {
        self.sentences.get(id)
    }

    pub fn find_by_content_hash(&self, hash: &ContentHash) -> Option<&SentenceId> {
        self.content_hashes.get(hash)
    }

    pub fn candidates_for_anchor(&self, anchor_lp: &LpId) -> Vec<&ApprovedSentence> {
        self.by_anchor
            .get(anchor_lp)
            .map(|ids| ids.iter().filter_map(|id| self.sentences.get(id)).collect())
            .unwrap_or_default()
    }

    pub fn all_sentences(&self) -> impl Iterator<Item = &ApprovedSentence> {
        self.sentences.values()
    }
}

pub(crate) fn validate_sentence_for_snapshot(
    sentence: &ApprovedSentence,
    expected_edition: &EditionId,
    policy: SnapshotPolicy,
    holdout: &HoldoutWall,
) -> Result<(), CorpusError> {
    if &sentence.edition != expected_edition {
        return Err(CorpusError::SnapshotIntegrityFailed {
            detail: format!(
                "sentence `{}` edition `{}` != snapshot edition `{expected_edition}`",
                sentence.id, sentence.edition
            ),
        });
    }
    if sentence.pool != PoolKind::LiveTraining {
        return Err(CorpusError::HoldoutWallViolation {
            sentence_id: sentence.id.clone(),
            reason: "sentence pool is HoldoutEvaluation".to_string(),
        });
    }
    let recomputed_hash = canonical_content_hash(&sentence.surface);
    if recomputed_hash != sentence.content_hash {
        return Err(CorpusError::SnapshotIntegrityFailed {
            detail: format!(
                "sentence `{}` stored content_hash does not match normalized surface",
                sentence.id
            ),
        });
    }
    if holdout.contains_leak(&sentence.id, &sentence.content_hash) {
        return Err(CorpusError::HoldoutWallViolation {
            sentence_id: sentence.id.clone(),
            reason: "sentence ID or normalized surface collides with HoldoutWall".to_string(),
        });
    }
    if sentence.linguistic_validity != LinguisticValidity::VerifiedValid {
        return Err(CorpusError::SnapshotIntegrityFailed {
            detail: format!(
                "sentence `{}` is not VerifiedValid ({:?})",
                sentence.id, sentence.linguistic_validity
            ),
        });
    }
    if !policy.allows_symbolic_fixtures() && sentence.provenance.origin.is_symbolic_fixture() {
        return Err(CorpusError::SnapshotIntegrityFailed {
            detail: format!(
                "symbolic fixture `{}` forbidden in ProductionOnly snapshot",
                sentence.id
            ),
        });
    }
    if !sentence
        .provenance
        .rights
        .is_promotable(policy.allows_symbolic_fixtures())
    {
        return Err(CorpusError::SnapshotIntegrityFailed {
            detail: format!(
                "sentence `{}` has non-promotable data rights {:?}",
                sentence.id, sentence.provenance.rights
            ),
        });
    }
    if sentence.provenance.reviewer_id.trim().is_empty()
        || sentence.provenance.reviewer_id == sentence.provenance.origin.author_id()
    {
        return Err(CorpusError::SnapshotIntegrityFailed {
            detail: format!(
                "sentence `{}` lacks independent reviewer (author == reviewer or empty)",
                sentence.id
            ),
        });
    }
    if !sentence
        .provenance
        .review_checks
        .missing_checks()
        .is_empty()
    {
        return Err(CorpusError::SnapshotIntegrityFailed {
            detail: format!("sentence `{}` has incomplete review checklist", sentence.id),
        });
    }
    validate_span_bindings(
        &sentence.surface,
        &sentence.anchor_lps,
        &sentence.lp_bindings,
    )
    .map_err(|detail| CorpusError::InvalidSpanProof {
        sentence_id: sentence.id.clone(),
        detail,
    })?;
    Ok(())
}

fn compute_snapshot_digest(
    version: u64,
    edition: &EditionId,
    policy: SnapshotPolicy,
    sentences: &BTreeMap<SentenceId, ApprovedSentence>,
) -> SnapshotDigest {
    let mut hasher = Sha256::new();
    hasher.update(b"kotogram-snapshot/v1\0");
    hasher.update(version.to_be_bytes());
    hasher.update(b"\0");
    hasher.update(edition.as_str().as_bytes());
    hasher.update(b"\0");
    hasher.update(match policy {
        SnapshotPolicy::ProductionOnly => b"production_only".as_slice(),
        SnapshotPolicy::AllowSymbolicFixtures => b"allow_symbolic_fixtures".as_slice(),
    });
    hasher.update(b"\0");
    for (id, sentence) in sentences {
        let id_bytes = id.as_str().as_bytes();
        hasher.update((id_bytes.len() as u64).to_be_bytes());
        hasher.update(id_bytes);
        // Hash the full canonical sentence so tampering with formality, spans,
        // stance tags, or anchor bindings invalidates the digest.
        let sentence_bytes =
            serde_json::to_vec(sentence).expect("ApprovedSentence serialization is infallible");
        hasher.update((sentence_bytes.len() as u64).to_be_bytes());
        hasher.update(&sentence_bytes);
    }
    SnapshotDigest(hex::encode(hasher.finalize()))
}
