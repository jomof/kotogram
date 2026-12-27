//! Verified bridge conversions between `kg-corpus` domain types and `kg-contracts` DTOs.
//!
//! Structural differences between the two crates are surfaced explicitly rather than
//! silently flattened:
//! - `kg_contracts::RelaxationLevel` has three variants (`Strict`, `RelaxedOptionalDue`,
//!   `RelaxedNovelty`) and omits `RelaxationApplied::OptionalDueAndNoveltyRelaxed`, so
//!   `TryFrom<RelaxationApplied>` returns `Err(CorpusError::ContractMappingFailed)` for
//!   the combined variant instead of silently dropping one axis.
//! - `kg_corpus::CanonicalNeed::compute_ticket_id` uses a 24-hex binary `kotogram-ticket/v1`
//!   digest, while `kg_contracts::CorpusNeed::canonical_dedup_key` uses a 64-hex JSON
//!   `kotogram-corpus-ticket/v1` digest truncated to 16 hex chars in `CorpusTicket::ticket_id`.
//! - `CanonicalNeed::to_contract_need` always writes an empty `optional_weighted_due` map so
//!   per-learner due weights never enter `CorpusNeed::canonical_dedup_key`.
//! - `TicketStatus::to_contract_status` maps data-carrying states onto the unit
//!   `kg_contracts::CorpusTicketStatus` enum (dropping `draft_ids`, `sentence_id`, and
//!   `promoted_version`).

use crate::error::CorpusError;
use crate::selector::RelaxationApplied;
use crate::ticket::{
    CanonicalNeed, GenerationTicket, TicketReason, TicketStatus, MAX_CO_TARGET_LPS,
};
use crate::types::{ContentOrigin, EditionId, Formality, LpId, SentenceConstraints};
use std::collections::{BTreeMap, BTreeSet};

const KEY_ALLOWED_FORMALITIES: &str = "kg.allowed_formalities";
const KEY_REQUIRED_STANCE_TAGS: &str = "kg.required_stance_tags";
const KEY_FORBIDDEN_STANCE_TAGS: &str = "kg.forbidden_stance_tags";
const KEY_MIN_CHAR_LEN: &str = "kg.min_char_len";
const KEY_MAX_CHAR_LEN: &str = "kg.max_char_len";
const KEY_REQUIRE_DISCONTINUOUS_ANCHOR: &str = "kg.require_discontinuous_anchor";
const KEY_TICKET_REASON: &str = "kg.ticket_reason";
const KEY_CO_TARGET_LPS: &str = "kg.co_target_lps";

fn map_err(field: &'static str, detail: impl ToString) -> CorpusError {
    CorpusError::ContractMappingFailed {
        field,
        detail: detail.to_string(),
    }
}

impl From<Formality> for kg_contracts::RegisterFormality {
    fn from(value: Formality) -> Self {
        match value {
            Formality::Casual => Self::Casual,
            Formality::Polite => Self::Polite,
            Formality::Formal => Self::Formal,
            Formality::Written => Self::Written,
            Formality::Kenjougo => Self::Kenjougo,
            Formality::Sonkeigo => Self::Sonkeigo,
        }
    }
}

impl From<kg_contracts::RegisterFormality> for Formality {
    fn from(value: kg_contracts::RegisterFormality) -> Self {
        match value {
            kg_contracts::RegisterFormality::Casual => Self::Casual,
            kg_contracts::RegisterFormality::Polite => Self::Polite,
            kg_contracts::RegisterFormality::Formal => Self::Formal,
            kg_contracts::RegisterFormality::Written => Self::Written,
            kg_contracts::RegisterFormality::Kenjougo => Self::Kenjougo,
            kg_contracts::RegisterFormality::Sonkeigo => Self::Sonkeigo,
        }
    }
}

impl From<kg_contracts::RelaxationLevel> for RelaxationApplied {
    fn from(value: kg_contracts::RelaxationLevel) -> Self {
        match value {
            kg_contracts::RelaxationLevel::Strict => Self::None,
            kg_contracts::RelaxationLevel::RelaxedOptionalDue => Self::OptionalDueRelaxed,
            kg_contracts::RelaxationLevel::RelaxedNovelty => Self::NoveltyRelaxed,
        }
    }
}

impl TryFrom<RelaxationApplied> for kg_contracts::RelaxationLevel {
    type Error = CorpusError;

    fn try_from(value: RelaxationApplied) -> Result<Self, Self::Error> {
        match value {
            RelaxationApplied::None => Ok(Self::Strict),
            RelaxationApplied::OptionalDueRelaxed => Ok(Self::RelaxedOptionalDue),
            RelaxationApplied::NoveltyRelaxed => Ok(Self::RelaxedNovelty),
            RelaxationApplied::OptionalDueAndNoveltyRelaxed => Err(map_err(
                "relaxation_level",
                "kg-contracts::RelaxationLevel has no variant for optional_due_and_novelty_relaxed",
            )),
        }
    }
}

impl From<&ContentOrigin> for kg_contracts::FixtureKind {
    fn from(value: &ContentOrigin) -> Self {
        match value {
            ContentOrigin::AuthoredProduction { .. } => Self::Production,
            ContentOrigin::SymbolicFixture { .. } => Self::SymbolicFixture,
        }
    }
}

impl TryFrom<&EditionId> for kg_contracts::EditionId {
    type Error = CorpusError;

    fn try_from(value: &EditionId) -> Result<Self, Self::Error> {
        kg_contracts::EditionId::new(value.as_str()).map_err(|e| map_err("edition", e))
    }
}

impl From<&kg_contracts::EditionId> for EditionId {
    fn from(value: &kg_contracts::EditionId) -> Self {
        EditionId::new(value.as_str())
    }
}

impl TryFrom<&LpId> for kg_contracts::LpId {
    type Error = CorpusError;

    fn try_from(value: &LpId) -> Result<Self, Self::Error> {
        kg_contracts::LpId::new(value.as_str()).map_err(|e| map_err("lp_id", e))
    }
}

impl From<&kg_contracts::LpId> for LpId {
    fn from(value: &kg_contracts::LpId) -> Self {
        LpId::new(value.as_str())
    }
}

impl TicketStatus {
    /// Projects the data-carrying `TicketStatus` onto the unit `kg_contracts::CorpusTicketStatus`.
    pub fn to_contract_status(&self) -> kg_contracts::CorpusTicketStatus {
        match self {
            Self::Open => kg_contracts::CorpusTicketStatus::Queued,
            Self::InStaging { .. } => kg_contracts::CorpusTicketStatus::Drafted,
            Self::Fulfilled { .. } => kg_contracts::CorpusTicketStatus::Approved,
            Self::Closed => kg_contracts::CorpusTicketStatus::Superseded,
        }
    }
}

fn encode_constraints(
    constraints: &SentenceConstraints,
    reason: TicketReason,
    co_target_lps: &BTreeSet<LpId>,
) -> Result<BTreeMap<String, String>, CorpusError> {
    let mut map = BTreeMap::new();
    if !constraints.allowed_formalities.is_empty() {
        let json = serde_json::to_string(&constraints.allowed_formalities)
            .map_err(|e| map_err(KEY_ALLOWED_FORMALITIES, e))?;
        map.insert(KEY_ALLOWED_FORMALITIES.to_string(), json);
    }
    if !constraints.required_stance_tags.is_empty() {
        let json = serde_json::to_string(&constraints.required_stance_tags)
            .map_err(|e| map_err(KEY_REQUIRED_STANCE_TAGS, e))?;
        map.insert(KEY_REQUIRED_STANCE_TAGS.to_string(), json);
    }
    if !constraints.forbidden_stance_tags.is_empty() {
        let json = serde_json::to_string(&constraints.forbidden_stance_tags)
            .map_err(|e| map_err(KEY_FORBIDDEN_STANCE_TAGS, e))?;
        map.insert(KEY_FORBIDDEN_STANCE_TAGS.to_string(), json);
    }
    if let Some(min_len) = constraints.min_char_len {
        map.insert(KEY_MIN_CHAR_LEN.to_string(), min_len.to_string());
    }
    if let Some(max_len) = constraints.max_char_len {
        map.insert(KEY_MAX_CHAR_LEN.to_string(), max_len.to_string());
    }
    if constraints.require_discontinuous_anchor {
        map.insert(
            KEY_REQUIRE_DISCONTINUOUS_ANCHOR.to_string(),
            "true".to_string(),
        );
    }
    let reason_str = match reason {
        TicketReason::AnchorPoolEmpty => "anchor_pool_empty",
        TicketReason::NoHardConstraintMatch => "no_hard_constraint_match",
        TicketReason::LowDiversitySupply => "low_diversity_supply",
    };
    map.insert(KEY_TICKET_REASON.to_string(), reason_str.to_string());
    if !co_target_lps.is_empty() {
        let mut validated = BTreeSet::new();
        for lp in co_target_lps {
            let cid = kg_contracts::LpId::try_from(lp)
                .map_err(|_| map_err("co_target_lps", format!("invalid LP `{lp}`")))?;
            validated.insert(cid.as_str().to_string());
        }
        let json = serde_json::to_string(&validated).map_err(|e| map_err(KEY_CO_TARGET_LPS, e))?;
        map.insert(KEY_CO_TARGET_LPS.to_string(), json);
    }
    Ok(map)
}

fn decode_constraints(
    required_register: Option<kg_contracts::RegisterFormality>,
    raw: &BTreeMap<String, String>,
) -> Result<(SentenceConstraints, TicketReason, BTreeSet<LpId>), CorpusError> {
    let mut constraints = SentenceConstraints {
        required_formality: required_register.map(Formality::from),
        ..SentenceConstraints::default()
    };
    let mut reason = TicketReason::NoHardConstraintMatch;
    let mut co_target_lps = BTreeSet::new();

    for (key, value) in raw {
        match key.as_str() {
            KEY_ALLOWED_FORMALITIES => {
                constraints.allowed_formalities =
                    serde_json::from_str(value).map_err(|e| map_err(KEY_ALLOWED_FORMALITIES, e))?;
            }
            KEY_REQUIRED_STANCE_TAGS => {
                constraints.required_stance_tags = serde_json::from_str(value)
                    .map_err(|e| map_err(KEY_REQUIRED_STANCE_TAGS, e))?;
            }
            KEY_FORBIDDEN_STANCE_TAGS => {
                constraints.forbidden_stance_tags = serde_json::from_str(value)
                    .map_err(|e| map_err(KEY_FORBIDDEN_STANCE_TAGS, e))?;
            }
            KEY_MIN_CHAR_LEN => {
                constraints.min_char_len = Some(
                    value
                        .parse::<usize>()
                        .map_err(|e| map_err(KEY_MIN_CHAR_LEN, e))?,
                );
            }
            KEY_MAX_CHAR_LEN => {
                constraints.max_char_len = Some(
                    value
                        .parse::<usize>()
                        .map_err(|e| map_err(KEY_MAX_CHAR_LEN, e))?,
                );
            }
            KEY_REQUIRE_DISCONTINUOUS_ANCHOR => match value.as_str() {
                "true" => constraints.require_discontinuous_anchor = true,
                "false" => constraints.require_discontinuous_anchor = false,
                other => {
                    return Err(map_err(
                        KEY_REQUIRE_DISCONTINUOUS_ANCHOR,
                        format!("expected `true` or `false`, got `{other}`"),
                    ));
                }
            },
            KEY_TICKET_REASON => {
                reason = match value.as_str() {
                    "anchor_pool_empty" => TicketReason::AnchorPoolEmpty,
                    "no_hard_constraint_match" => TicketReason::NoHardConstraintMatch,
                    "low_diversity_supply" => TicketReason::LowDiversitySupply,
                    other => {
                        return Err(map_err(
                            KEY_TICKET_REASON,
                            format!("unknown ticket reason `{other}`"),
                        ));
                    }
                };
            }
            KEY_CO_TARGET_LPS => {
                let raw_lps: Vec<String> =
                    serde_json::from_str(value).map_err(|e| map_err(KEY_CO_TARGET_LPS, e))?;
                let mut parsed = BTreeSet::new();
                for raw_lp in raw_lps {
                    let cid = kg_contracts::LpId::new(&raw_lp).map_err(|_| {
                        map_err(KEY_CO_TARGET_LPS, format!("invalid LP `{raw_lp}`"))
                    })?;
                    parsed.insert(LpId::from(&cid));
                }
                if parsed.len() > MAX_CO_TARGET_LPS {
                    return Err(map_err(
                        KEY_CO_TARGET_LPS,
                        format!(
                            "co_target_lps length {} exceeds maximum {}",
                            parsed.len(),
                            MAX_CO_TARGET_LPS
                        ),
                    ));
                }
                co_target_lps = parsed;
            }
            unknown => {
                return Err(map_err(
                    "constraints",
                    format!("unsupported hard constraint key `{unknown}`"),
                ));
            }
        }
    }

    Ok((constraints, reason, co_target_lps))
}

impl CanonicalNeed {
    /// Converts this sanitized need into a privacy-safe `kg_contracts::CorpusNeed`.
    ///
    /// Always strips `anchor_lp` and `forbidden_untaught` from `allowed_support` and leaves
    /// `optional_weighted_due` empty so learner due weights cannot affect deduplication keys.
    pub fn to_contract_need(
        &self,
        edition_digest: Option<&str>,
        relaxation_level: kg_contracts::RelaxationLevel,
    ) -> Result<kg_contracts::CorpusNeed, CorpusError> {
        let sanitized = self.sanitized();

        let edition_id = kg_contracts::EditionId::try_from(&sanitized.edition)?;
        let digest = match edition_digest {
            Some(raw) => Some(
                kg_contracts::ContentDigest::new(raw).map_err(|e| map_err("edition.digest", e))?,
            ),
            None => None,
        };
        let anchor_lp = kg_contracts::LpId::try_from(&sanitized.anchor_lp)?;

        let mut allowed_support = BTreeSet::new();
        for lp in &sanitized.allowed_support {
            allowed_support.insert(
                kg_contracts::LpId::try_from(lp)
                    .map_err(|_| map_err("allowed_support", format!("invalid LP `{lp}`")))?,
            );
        }

        let mut forbidden_untaught = BTreeSet::new();
        for lp in &sanitized.forbidden_untaught {
            forbidden_untaught.insert(
                kg_contracts::LpId::try_from(lp)
                    .map_err(|_| map_err("forbidden_untaught", format!("invalid LP `{lp}`")))?,
            );
        }

        let constraints = encode_constraints(
            &sanitized.constraints,
            sanitized.reason,
            &sanitized.co_target_lps,
        )?;

        Ok(kg_contracts::CorpusNeed {
            edition: kg_contracts::EditionRef {
                edition: edition_id,
                digest,
            },
            anchor_lp,
            optional_weighted_due: BTreeMap::new(),
            allowed_support,
            forbidden_untaught,
            required_register: sanitized
                .constraints
                .required_formality
                .map(kg_contracts::RegisterFormality::from),
            constraints,
            relaxation_level,
        })
    }

    /// Reconstructs a sanitized `CanonicalNeed` from a `kg_contracts::CorpusNeed`.
    ///
    /// Ignores `optional_weighted_due` and fails closed on unknown `constraints` keys.
    pub fn from_contract_need(need: &kg_contracts::CorpusNeed) -> Result<Self, CorpusError> {
        let edition = EditionId::from(&need.edition.edition);
        let anchor_lp = LpId::from(&need.anchor_lp);
        let allowed_support: BTreeSet<LpId> = need.allowed_support.iter().map(LpId::from).collect();
        let forbidden_untaught: BTreeSet<LpId> =
            need.forbidden_untaught.iter().map(LpId::from).collect();
        let (constraints, reason, co_target_lps) =
            decode_constraints(need.required_register, &need.constraints)?;

        Ok(CanonicalNeed::new_with_co_targets(
            edition,
            anchor_lp,
            &co_target_lps,
            &allowed_support,
            &forbidden_untaught,
            constraints,
            reason,
        ))
    }

    /// Computes the canonical `kg-contracts` SHA-256 deduplication key for this need.
    pub fn contract_dedup_key(
        &self,
        edition_digest: Option<&str>,
        relaxation_level: kg_contracts::RelaxationLevel,
    ) -> Result<String, CorpusError> {
        self.to_contract_need(edition_digest, relaxation_level)?
            .canonical_dedup_key()
            .map_err(|e| map_err("dedup_key", e))
    }
}

impl GenerationTicket {
    /// Converts this ticket into a validated `kg_contracts::CorpusTicket`.
    ///
    /// The caller supplies `edition_digest`, `fixture_kind`, and `created_at_ms` explicitly
    /// so `kg-corpus` remains free of hidden wall-clock reads.
    pub fn to_contract_ticket(
        &self,
        edition_digest: Option<&str>,
        fixture_kind: kg_contracts::FixtureKind,
        created_at_ms: i64,
    ) -> Result<kg_contracts::CorpusTicket, CorpusError> {
        let need = self
            .need
            .to_contract_need(edition_digest, kg_contracts::RelaxationLevel::Strict)?;
        let mut ticket = kg_contracts::CorpusTicket::new_queued(need, fixture_kind, created_at_ms)
            .map_err(|e| map_err("corpus_ticket", e))?;
        ticket.status = self.status.to_contract_status();
        Ok(ticket)
    }
}
