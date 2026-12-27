use crate::error::CorpusError;
use crate::types::{DraftId, EditionId, LpId, SentenceConstraints, SentenceId, TicketId};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// Maximum number of `co_target_lps` carried on a single [`CanonicalNeed`].
///
/// Paired with the single `anchor_lp`, a ticket targets 1–3 LPs together
/// (`1` anchor plus up to `2` co-targets) while keeping dedup keys bounded.
pub const MAX_CO_TARGET_LPS: usize = 2;

/// Sanitizes candidate co-target LPs: strips `anchor_lp` and any LP in
/// `forbidden_untaught`, keeps deterministic `BTreeSet` ordering, and truncates
/// to [`MAX_CO_TARGET_LPS`].
pub fn sanitize_co_target_lps(
    anchor_lp: &LpId,
    co_target_lps: &BTreeSet<LpId>,
    forbidden_untaught: &BTreeSet<LpId>,
) -> BTreeSet<LpId> {
    co_target_lps
        .iter()
        .filter(|lp| *lp != anchor_lp && !forbidden_untaught.contains(*lp))
        .take(MAX_CO_TARGET_LPS)
        .cloned()
        .collect()
}

/// Abstract, non-PII reason a generation ticket was created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TicketReason {
    AnchorPoolEmpty,
    NoHardConstraintMatch,
    LowDiversitySupply,
}

/// Canonical, privacy-safe abstract linguistic need used to key deduplicated tickets.
///
/// By construction this type contains ZERO learner identifiers, session IDs,
/// wall-clock timestamps, raw `novelty_history` sentence IDs, or per-learner due weights.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CanonicalNeed {
    pub edition: EditionId,
    pub anchor_lp: LpId,
    /// Sorted, bounded (`<= MAX_CO_TARGET_LPS`) co-target LPs to cover alongside `anchor_lp`
    /// (with `anchor_lp` and `forbidden_untaught` stripped; zero learner PII or weights).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub co_target_lps: BTreeSet<LpId>,
    /// Sorted effective allowed support LPs (with forbidden_untaught and anchor_lp stripped).
    pub allowed_support: BTreeSet<LpId>,
    /// Sorted untaught LPs strictly barred from appearing in the generated sentence.
    pub forbidden_untaught: BTreeSet<LpId>,
    /// Hard register and structural constraints (never relaxed).
    pub constraints: SentenceConstraints,
    pub reason: TicketReason,
}

impl CanonicalNeed {
    pub fn new(
        edition: EditionId,
        anchor_lp: LpId,
        allowed_support: &BTreeSet<LpId>,
        forbidden_untaught: &BTreeSet<LpId>,
        constraints: SentenceConstraints,
        reason: TicketReason,
    ) -> Self {
        Self::new_with_co_targets(
            edition,
            anchor_lp,
            &BTreeSet::new(),
            allowed_support,
            forbidden_untaught,
            constraints,
            reason,
        )
    }

    /// Constructs a canonical need with optional bounded `co_target_lps` (1–3 total target LPs).
    ///
    /// `anchor_lp` is stripped from both `co_target_lps` and `allowed_support`,
    /// `forbidden_untaught` always overrides both, and `co_target_lps` is deterministically
    /// bounded to [`MAX_CO_TARGET_LPS`].
    pub fn new_with_co_targets(
        edition: EditionId,
        anchor_lp: LpId,
        co_target_lps: &BTreeSet<LpId>,
        allowed_support: &BTreeSet<LpId>,
        forbidden_untaught: &BTreeSet<LpId>,
        constraints: SentenceConstraints,
        reason: TicketReason,
    ) -> Self {
        let sanitized_co = sanitize_co_target_lps(&anchor_lp, co_target_lps, forbidden_untaught);
        // Sanitize: forbidden_untaught ALWAYS overrides allowed_support, and anchor_lp
        // is represented explicitly in `anchor_lp`.
        let sanitized_allowed: BTreeSet<LpId> = allowed_support
            .iter()
            .filter(|lp| *lp != &anchor_lp && !forbidden_untaught.contains(*lp))
            .cloned()
            .collect();

        Self {
            edition,
            anchor_lp,
            co_target_lps: sanitized_co,
            allowed_support: sanitized_allowed,
            forbidden_untaught: forbidden_untaught.clone(),
            constraints,
            reason,
        }
    }

    /// Returns a copy of this need with sanitized, bounded `co_target_lps` attached.
    pub fn with_co_target_lps(self, co_target_lps: &BTreeSet<LpId>) -> Self {
        Self::new_with_co_targets(
            self.edition,
            self.anchor_lp,
            co_target_lps,
            &self.allowed_support,
            &self.forbidden_untaught,
            self.constraints,
            self.reason,
        )
    }

    /// Returns the canonicalized copy of this need (useful if constructed via struct literal).
    pub fn sanitized(&self) -> Self {
        Self::new_with_co_targets(
            self.edition.clone(),
            self.anchor_lp.clone(),
            &self.co_target_lps,
            &self.allowed_support,
            &self.forbidden_untaught,
            self.constraints.clone(),
            self.reason,
        )
    }

    /// Returns all requested target LPs (`{anchor_lp} ∪ co_target_lps`) in sorted order.
    pub fn target_lps(&self) -> BTreeSet<LpId> {
        let mut all = sanitize_co_target_lps(
            &self.anchor_lp,
            &self.co_target_lps,
            &self.forbidden_untaught,
        );
        all.insert(self.anchor_lp.clone());
        all
    }

    /// Computes a deterministic, collision-resistant ticket ID from the canonical need.
    pub fn compute_ticket_id(&self) -> TicketId {
        let mut hasher = Sha256::new();
        hasher.update(b"kotogram-ticket/v1\0");
        hash_str(&mut hasher, self.edition.as_str());
        hash_str(&mut hasher, self.anchor_lp.as_str());

        hasher.update((self.allowed_support.len() as u64).to_be_bytes());
        for lp in &self.allowed_support {
            hash_str(&mut hasher, lp.as_str());
        }

        hasher.update((self.forbidden_untaught.len() as u64).to_be_bytes());
        for lp in &self.forbidden_untaught {
            hash_str(&mut hasher, lp.as_str());
        }

        // Canonical JSON over `SentenceConstraints` whose collections are all `BTreeSet`.
        let constraints_bytes = serde_json::to_vec(&self.constraints).unwrap_or_default();
        hasher.update((constraints_bytes.len() as u64).to_be_bytes());
        hasher.update(&constraints_bytes);

        hash_str(
            &mut hasher,
            match self.reason {
                TicketReason::AnchorPoolEmpty => "anchor_pool_empty",
                TicketReason::NoHardConstraintMatch => "no_hard_constraint_match",
                TicketReason::LowDiversitySupply => "low_diversity_supply",
            },
        );

        // Domain-separated tail appended only when non-empty so single-LP ticket IDs remain
        // 100% backwards-compatible while remaining strictly injective (all prior fields are
        // length-prefixed).
        let sanitized_co = sanitize_co_target_lps(
            &self.anchor_lp,
            &self.co_target_lps,
            &self.forbidden_untaught,
        );
        if !sanitized_co.is_empty() {
            hasher.update(b"co_targets/v1\0");
            hasher.update((sanitized_co.len() as u64).to_be_bytes());
            for lp in &sanitized_co {
                hash_str(&mut hasher, lp.as_str());
            }
        }

        let digest = hex::encode(hasher.finalize());
        TicketId(format!("tkt_{}", &digest[..24]))
    }
}

fn hash_str(hasher: &mut Sha256, s: &str) {
    hasher.update((s.len() as u64).to_be_bytes());
    hasher.update(s.as_bytes());
}

/// Lifecycle state of a deduplicated generation ticket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum TicketStatus {
    Open,
    InStaging {
        draft_ids: Vec<DraftId>,
    },
    Fulfilled {
        sentence_id: SentenceId,
        promoted_version: u64,
    },
    Closed,
}

/// A deduplicated, privacy-safe request for asynchronous sentence generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationTicket {
    pub id: TicketId,
    pub need: CanonicalNeed,
    pub status: TicketStatus,
    /// Aggregate count of deduplicated misses matching this canonical need (no learner identity).
    pub demand_count: u64,
    /// Monotonic logical sequence number assigned on creation (zero wall-clock dependency).
    pub created_seq: u64,
}

impl GenerationTicket {
    /// Returns all requested target LPs (`{anchor_lp} ∪ co_target_lps`) in sorted order.
    pub fn target_lps(&self) -> BTreeSet<LpId> {
        self.need.target_lps()
    }

    /// Returns the bounded co-target LPs on this ticket (excluding `anchor_lp`).
    pub fn co_target_lps(&self) -> &BTreeSet<LpId> {
        &self.need.co_target_lps
    }

    /// Returns `true` when this ticket targets more than one LP (`co_target_lps` non-empty).
    pub fn is_multi_lp(&self) -> bool {
        !self.need.co_target_lps.is_empty()
    }
}

/// Mutable queue storing deduplicated generation tickets.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketQueue {
    next_seq: u64,
    tickets: BTreeMap<TicketId, GenerationTicket>,
}

impl TicketQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueues a canonical need or increments demand on an existing active ticket.
    ///
    /// Returns `(ticket, newly_created)`. If a prior ticket for the exact same canonical
    /// need was `Fulfilled` or `Closed`, it is reopened cleanly when a new miss occurs.
    pub fn enqueue_or_dedup(&mut self, need: CanonicalNeed) -> (GenerationTicket, bool) {
        let need = need.sanitized();
        let id = need.compute_ticket_id();
        if let Some(existing) = self.tickets.get_mut(&id) {
            existing.demand_count = existing.demand_count.saturating_add(1);
            let reopened = matches!(
                existing.status,
                TicketStatus::Fulfilled { .. } | TicketStatus::Closed
            );
            if reopened {
                existing.status = TicketStatus::Open;
            }
            return (existing.clone(), reopened);
        }

        self.next_seq = self.next_seq.saturating_add(1);
        let ticket = GenerationTicket {
            id: id.clone(),
            need,
            status: TicketStatus::Open,
            demand_count: 1,
            created_seq: self.next_seq,
        };
        self.tickets.insert(id, ticket.clone());
        (ticket, true)
    }

    pub fn get(&self, id: &TicketId) -> Option<&GenerationTicket> {
        self.tickets.get(id)
    }

    pub fn len(&self) -> usize {
        self.tickets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tickets.is_empty()
    }

    pub fn open_tickets(&self) -> Vec<&GenerationTicket> {
        self.tickets
            .values()
            .filter(|t| {
                matches!(
                    t.status,
                    TicketStatus::Open | TicketStatus::InStaging { .. }
                )
            })
            .collect()
    }

    pub fn all_tickets(&self) -> impl Iterator<Item = &GenerationTicket> {
        self.tickets.values()
    }

    /// Verifies that map keys, deterministic ticket IDs, sequence numbers, and demand counts
    /// are internally consistent (for example after loading from disk).
    pub fn verify_integrity(&self) -> Result<(), CorpusError> {
        let mut seen_seqs = BTreeSet::new();
        for (key, ticket) in &self.tickets {
            if key != &ticket.id {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "ticket_queue",
                    detail: format!("map key `{key}` does not match ticket.id `{}`", ticket.id),
                });
            }
            let expected_id = ticket.need.compute_ticket_id();
            if expected_id != ticket.id {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "ticket_queue",
                    detail: format!(
                        "ticket `{}` does not match canonical need digest `{expected_id}`",
                        ticket.id
                    ),
                });
            }
            if ticket.need.co_target_lps.len() > MAX_CO_TARGET_LPS {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "ticket_queue",
                    detail: format!(
                        "ticket `{}` co_target_lps length {} exceeds maximum {}",
                        ticket.id,
                        ticket.need.co_target_lps.len(),
                        MAX_CO_TARGET_LPS
                    ),
                });
            }
            if ticket.need.co_target_lps.contains(&ticket.need.anchor_lp)
                || !ticket
                    .need
                    .co_target_lps
                    .is_disjoint(&ticket.need.forbidden_untaught)
            {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "ticket_queue",
                    detail: format!(
                        "ticket `{}` co_target_lps contains anchor_lp or forbidden_untaught LP",
                        ticket.id
                    ),
                });
            }
            if ticket.created_seq == 0 || ticket.created_seq > self.next_seq {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "ticket_queue",
                    detail: format!(
                        "ticket `{}` created_seq {} out of range 1..={}",
                        ticket.id, ticket.created_seq, self.next_seq
                    ),
                });
            }
            if !seen_seqs.insert(ticket.created_seq) {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "ticket_queue",
                    detail: format!("duplicate ticket created_seq {}", ticket.created_seq),
                });
            }
            if ticket.demand_count == 0 {
                return Err(CorpusError::PersistenceIntegrityFailed {
                    artifact: "ticket_queue",
                    detail: format!("ticket `{}` has zero demand_count", ticket.id),
                });
            }
        }
        Ok(())
    }

    pub(crate) fn attach_draft(&mut self, ticket_id: &TicketId, draft_id: DraftId) {
        if let Some(ticket) = self.tickets.get_mut(ticket_id) {
            match &mut ticket.status {
                TicketStatus::Open => {
                    ticket.status = TicketStatus::InStaging {
                        draft_ids: vec![draft_id],
                    };
                }
                TicketStatus::InStaging { draft_ids } => {
                    if !draft_ids.contains(&draft_id) {
                        draft_ids.push(draft_id);
                    }
                }
                TicketStatus::Fulfilled { .. } | TicketStatus::Closed => {}
            }
        }
    }

    pub(crate) fn on_draft_rejected(&mut self, ticket_id: &TicketId, draft_id: &DraftId) {
        if let Some(ticket) = self.tickets.get_mut(ticket_id) {
            if let TicketStatus::InStaging { draft_ids } = &mut ticket.status {
                draft_ids.retain(|id| id != draft_id);
                if draft_ids.is_empty() {
                    ticket.status = TicketStatus::Open;
                }
            }
        }
    }

    pub(crate) fn mark_fulfilled(
        &mut self,
        ticket_id: &TicketId,
        sentence_id: SentenceId,
        promoted_version: u64,
    ) -> bool {
        if let Some(ticket) = self.tickets.get_mut(ticket_id) {
            ticket.status = TicketStatus::Fulfilled {
                sentence_id,
                promoted_version,
            };
            true
        } else {
            false
        }
    }
}
