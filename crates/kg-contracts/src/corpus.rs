use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{ContractError, EditionRef, FixtureKind, LpId, RegisterFormality, TicketId};

/// Schema identifier for serialized `CorpusTicket` records.
pub const CORPUS_TICKET_SCHEMA: &str = "kotogram-corpus-ticket/v1";

/// Optional due LP weighted in exact basis points (`0..=10_000`) to guarantee
/// deterministic canonical serialization and deduplication across platforms.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WeightedLp {
    pub lp_id: LpId,
    pub weight_bps: u32,
}

/// Permitted constraint relaxation levels (Plan §9).
///
/// Intentionally omits any variant that relaxes untaught prerequisites,
/// required register, or linguistic validity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelaxationLevel {
    Strict,
    RelaxedOptionalDue,
    RelaxedNovelty,
}

/// Lifecycle state of a corpus generation ticket in the staging/promotion queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorpusTicketStatus {
    Queued,
    Drafted,
    Rejected,
    Approved,
    Superseded,
}

/// Canonical privacy-safe abstract sentence need (zero learner PII).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusNeed {
    pub edition: EditionRef,
    pub anchor_lp: LpId,
    pub optional_weighted_due: BTreeMap<LpId, u32>,
    pub allowed_support: BTreeSet<LpId>,
    pub forbidden_untaught: BTreeSet<LpId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required_register: Option<RegisterFormality>,
    pub constraints: BTreeMap<String, String>,
    pub relaxation_level: RelaxationLevel,
}

impl CorpusNeed {
    /// Compute the deterministic lowercase SHA-256 hex deduplication key over
    /// the canonical JSON encoding of this abstract need.
    pub fn canonical_dedup_key(&self) -> Result<String, ContractError> {
        // Because all collections inside `CorpusNeed` are BTreeMap/BTreeSet and
        // struct fields serialize in declaration order with no floats, `serde_json`
        // produces a byte-identical canonical representation.
        let bytes = serde_json::to_vec(self).map_err(|e| ContractError::InvalidFormat {
            field: "corpus_need",
            reason: e.to_string(),
        })?;
        let mut hasher = Sha256::new();
        hasher.update(CORPUS_TICKET_SCHEMA.as_bytes());
        hasher.update(b":");
        hasher.update(&bytes);
        let digest = hasher.finalize();
        Ok(hex_lower(&digest))
    }
}

/// Deduplicated, privacy-safe sentence generation ticket returned on corpus miss (Plan §9).
///
/// Must never carry `user_id`, `profile_id`, raw learner text, or other PII.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusTicket {
    pub schema: String,
    pub ticket_id: TicketId,
    pub dedup_key: String,
    pub status: CorpusTicketStatus,
    pub fixture_kind: FixtureKind,
    pub created_at_ms: i64,
    pub need: CorpusNeed,
}

impl CorpusTicket {
    pub fn new_queued(
        need: CorpusNeed,
        fixture_kind: FixtureKind,
        created_at_ms: i64,
    ) -> Result<Self, ContractError> {
        let dedup_key = need.canonical_dedup_key()?;
        let ticket_id = TicketId::new(format!("tkt_{}", &dedup_key[..16]))?;
        Ok(Self {
            schema: CORPUS_TICKET_SCHEMA.to_string(),
            ticket_id,
            dedup_key,
            status: CorpusTicketStatus::Queued,
            fixture_kind,
            created_at_ms,
            need,
        })
    }

    pub fn validate(&self) -> Result<(), ContractError> {
        if self.schema != CORPUS_TICKET_SCHEMA {
            return Err(ContractError::InvalidSchema {
                expected: CORPUS_TICKET_SCHEMA,
                actual: self.schema.clone(),
            });
        }
        let expected_key = self.need.canonical_dedup_key()?;
        if self.dedup_key != expected_key {
            return Err(ContractError::InvalidFormat {
                field: "dedup_key",
                reason: format!("expected {expected_key}, got {}", self.dedup_key),
            });
        }
        Ok(())
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}
