//! Shared contract-aligned types for the constrained realization lattice grader.
//!
//! All feedback is emitted as structured machine-readable codes (zero
//! learner-facing prose; human-facing copy is owned exclusively by Claude
//! Opus/Fable UX/Writer layers).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub use kg_contracts::{
    ContractError, EvidenceKind, EvidenceRecord, FixtureKind, RegisterFormality,
};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Immutable Learning Point identifier (aligned with `kg-contracts`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct LpId(pub String);

impl LpId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Construct from a validated shared [`kg_contracts::LpId`].
    pub fn from_contract(id: &kg_contracts::LpId) -> Self {
        Self(id.as_str().to_string())
    }

    /// Validate and convert into a shared [`kg_contracts::LpId`] (fail-closed on
    /// empty strings or leading/trailing whitespace).
    pub fn to_contract(&self) -> Result<kg_contracts::LpId, ContractError> {
        kg_contracts::LpId::new(self.0.clone())
    }

    /// Returns `true` if this identifier uses the canonical `sym.` symbolic fixture prefix.
    pub fn is_symbolic_prefix(&self) -> bool {
        self.0.starts_with("sym.")
    }
}

impl From<kg_contracts::LpId> for LpId {
    fn from(id: kg_contracts::LpId) -> Self {
        Self::from_contract(&id)
    }
}

impl From<&kg_contracts::LpId> for LpId {
    fn from(id: &kg_contracts::LpId) -> Self {
        Self::from_contract(id)
    }
}

impl TryFrom<LpId> for kg_contracts::LpId {
    type Error = ContractError;

    fn try_from(id: LpId) -> Result<Self, Self::Error> {
        kg_contracts::LpId::new(id.0)
    }
}

impl TryFrom<&LpId> for kg_contracts::LpId {
    type Error = ContractError;

    fn try_from(id: &LpId) -> Result<Self, Self::Error> {
        id.to_contract()
    }
}

impl PartialEq<kg_contracts::LpId> for LpId {
    fn eq(&self, other: &kg_contracts::LpId) -> bool {
        self.0 == other.as_str()
    }
}

impl PartialEq<LpId> for kg_contracts::LpId {
    fn eq(&self, other: &LpId) -> bool {
        self.as_str() == other.0
    }
}

impl From<&str> for LpId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

impl From<String> for LpId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl fmt::Display for LpId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Identifier for a morphological/constituent slot in a realization lattice.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct SlotId(pub String);

impl SlotId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for SlotId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

impl fmt::Display for SlotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Identifier for one concrete realization option of a slot.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct RealizationId(pub String);

impl RealizationId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

impl From<&str> for RealizationId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

/// Sociolinguistic register classification for Japanese realizations (D11; graded neutrally unless prompted).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Register {
    Casual,
    Plain,
    Polite,
    Formal,
    Written,
    Kenjougo,
    Sonkeigo,
}

impl Register {
    pub fn as_branch_value(self) -> &'static str {
        match self {
            Register::Casual => "casual",
            Register::Plain => "plain",
            Register::Polite => "polite",
            Register::Formal => "formal",
            Register::Written => "written",
            Register::Kenjougo => "kenjougo",
            Register::Sonkeigo => "sonkeigo",
        }
    }

    /// Losslessly convert from the shared [`RegisterFormality`] axis.
    pub const fn from_contract(register: RegisterFormality) -> Self {
        match register {
            RegisterFormality::Casual => Self::Casual,
            RegisterFormality::Polite => Self::Polite,
            RegisterFormality::Formal => Self::Formal,
            RegisterFormality::Written => Self::Written,
            RegisterFormality::Kenjougo => Self::Kenjougo,
            RegisterFormality::Sonkeigo => Self::Sonkeigo,
        }
    }

    /// Convert to the shared [`RegisterFormality`] axis, failing closed on
    /// [`Register::Plain`] (which has no distinct variant in `kg-contracts`).
    pub fn to_contract(self) -> Result<RegisterFormality, ContractError> {
        match self {
            Self::Casual => Ok(RegisterFormality::Casual),
            Self::Polite => Ok(RegisterFormality::Polite),
            Self::Formal => Ok(RegisterFormality::Formal),
            Self::Written => Ok(RegisterFormality::Written),
            Self::Kenjougo => Ok(RegisterFormality::Kenjougo),
            Self::Sonkeigo => Ok(RegisterFormality::Sonkeigo),
            Self::Plain => Err(ContractError::InvalidFormat {
                field: "register",
                reason: "Register::Plain has no distinct kg_contracts::RegisterFormality variant"
                    .to_string(),
            }),
        }
    }
}

impl From<RegisterFormality> for Register {
    fn from(register: RegisterFormality) -> Self {
        Self::from_contract(register)
    }
}

impl TryFrom<Register> for RegisterFormality {
    type Error = ContractError;

    fn try_from(register: Register) -> Result<Self, Self::Error> {
        register.to_contract()
    }
}

impl PartialEq<RegisterFormality> for Register {
    fn eq(&self, other: &RegisterFormality) -> bool {
        *self == Self::from_contract(*other)
    }
}

impl PartialEq<Register> for RegisterFormality {
    fn eq(&self, other: &Register) -> bool {
        Register::from_contract(*self) == *other
    }
}

/// Prompt-level register requirement policy.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "kind", rename_all = "snake_case"))]
pub enum RegisterPolicy {
    /// Any register allowed; first register-tagged fill still locks cross-slot consistency.
    #[default]
    Any,
    /// Preferred register earns target LP credit; listed alternates are accepted as valid
    /// meaning (`meaning_ok`) with ZERO credit for preferred-only target LPs.
    PreferredAllowAlternate {
        preferred: Register,
        allowed_alternates: Vec<Register>,
        preferred_target_lps: Vec<LpId>,
    },
    /// Strict register requirement: mismatched registers are rejected and record
    /// `UnaidedError` on `required_target_lps`.
    Required {
        required: Register,
        required_target_lps: Vec<LpId>,
    },
}

/// Convert a deterministic per-LP evidence map into validated shared [`EvidenceRecord`]s.
///
/// Fails closed if any [`LpId`] is empty or contains leading/trailing whitespace.
pub fn evidence_map_to_contract_records(
    evidence: &BTreeMap<LpId, EvidenceKind>,
    slot_id: Option<&SlotId>,
    tick_ms: i64,
) -> Result<Vec<EvidenceRecord>, ContractError> {
    let slot = slot_id.map(|s| s.as_str().to_string());
    evidence
        .iter()
        .map(|(lp_id, &kind)| {
            Ok(EvidenceRecord {
                lp_id: lp_id.to_contract()?,
                kind,
                slot_id: slot.clone(),
                tick_ms,
            })
        })
        .collect()
}

/// Directed ordering edge: in a single-turn multi-slot utterance, `before` must precede `after`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OrderingConstraint {
    pub before: SlotId,
    pub after: SlotId,
}

/// One candidate realization of a lattice slot.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Realization {
    pub id: RealizationId,
    /// Accepted NFC surface realizations (e.g. `["きのう", "昨日"]`).
    pub accepted_surfaces: Vec<String>,
    /// Canonical surface rendered in the partial-fill display once filled.
    pub canonical_display: String,
    /// Optional register tag; locks branch key `"register"` when chosen.
    #[cfg_attr(feature = "serde", serde(default))]
    pub register: Option<Register>,
    /// Additional branch constraints locked when this realization is chosen.
    #[cfg_attr(feature = "serde", serde(default))]
    pub branch_constraints: BTreeMap<String, String>,
    /// Explicitly marks this realization as a non-target alternate meaning.
    #[cfg_attr(feature = "serde", serde(default))]
    pub is_alternate_only: bool,
    /// LPs directly probed when this realization is produced.
    #[cfg_attr(feature = "serde", serde(default))]
    pub probed_lps: Vec<LpId>,
    /// LPs exposed (not required) when this realization is chosen.
    #[cfg_attr(feature = "serde", serde(default))]
    pub exposed_lps: Vec<LpId>,
    /// When `true`, matching this realization never fills the slot; instead it is
    /// rejected as a known contrast near-miss attributing `UnaidedError` to `contrast_failed_lps`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub is_contrast_near_miss: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    pub contrast_failed_lps: Vec<LpId>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub contrast_code: Option<String>,
}

/// One morphological or syntactic slot in a realization lattice.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SlotSpec {
    pub id: SlotId,
    /// Canonical left-to-right display order for partial-fill rendering (`きのう ＿＿ のみました`).
    pub display_order: usize,
    /// Optional slots may remain unfilled when all required slots complete.
    #[cfg_attr(feature = "serde", serde(default))]
    pub optional: bool,
    /// Blank placeholder displayed while unfilled (defaults to `"＿＿"`).
    pub placeholder: String,
    /// Lone-fragment guard: when `true`, `validate()` forbids bare particles/detached
    /// auxiliaries as accepted realizations of this slot.
    #[cfg_attr(feature = "serde", serde(default = "default_true"))]
    pub requires_bound_host: bool,
    /// Candidate realizations (primary, alternate, or contrast near-miss).
    pub realizations: Vec<Realization>,
}

#[cfg(feature = "serde")]
fn default_true() -> bool {
    true
}

/// Optional host-stem partial-placement metadata for a merged host+particle slot
/// (e.g. placing bare noun `友達` / `ともだち` while leaving its bound particle blank).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct HostStemPartial {
    pub slot_id: SlotId,
    /// Accepted NFC host-only surfaces (e.g. `["ともだち", "友達"]`).
    pub host_surfaces: Vec<String>,
    /// Canonical display for the placed host stem before the particle is filled.
    pub host_display: String,
}

/// Side-table alternative path for multi-slot, reordered, extra-slot, omitted-slot,
/// or single-slot-colliding `valid_alternatives` that cannot be represented as an
/// independent single-slot `Realization` without causing false cross-product
/// over-generation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SentenceAlternative {
    pub id: RealizationId,
    /// Accepted whole-sentence NFC surfaces (typically kana reading and kanji text).
    pub accepted_surfaces: Vec<String>,
    /// Slot-segmented kana surfaces used for `diff.rs` alignment and fragment display
    /// without crossing slot boundaries mid-word.
    #[cfg_attr(feature = "serde", serde(default))]
    pub slot_readings: Vec<String>,
    /// Canonical display string rendered when this alternative completes the sentence.
    pub canonical_display: String,
    /// Optional register tag checked against `RegisterPolicy` and locked branches.
    #[cfg_attr(feature = "serde", serde(default))]
    pub register: Option<Register>,
    /// Marks non-target / reduced-credit alternates (`meaning_ok_no_target_credit`, etc.).
    #[cfg_attr(feature = "serde", serde(default))]
    pub is_alternate_only: bool,
    /// LPs credited when this alternative is accepted.
    #[cfg_attr(feature = "serde", serde(default))]
    pub probed_lps: Vec<LpId>,
    /// LPs marked `ExposedOnly` when this alternative is accepted.
    #[cfg_attr(feature = "serde", serde(default))]
    pub exposed_lps: Vec<LpId>,
}

/// Multi-slot (including discontinuous) LP span binding.
///
/// For discontinuous constructions such as `[Clause]と言っても過言ではない`,
/// `lp_id` only resolves to `UnaidedCorrect` once ALL `required_slots` have
/// been filled unaided on a branch compatible with `required_branch`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LpSpanBinding {
    pub lp_id: LpId,
    pub required_slots: Vec<SlotId>,
    /// Optional branch key/value requirements (e.g. `register = polite`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub required_branch: BTreeMap<String, String>,
}

/// Constrained realization lattice representing one target sentence prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RealizationLattice {
    pub lattice_id: String,
    /// Explicitly marks technical fixtures (`true` -> 0 rubric pts).
    #[cfg_attr(feature = "serde", serde(default))]
    pub is_symbolic_fixture: bool,
    pub register_policy: RegisterPolicy,
    /// Punctuation appended to rendered sentence once complete (e.g. `"。"`).
    pub terminal_punctuation: String,
    pub slots: Vec<SlotSpec>,
    /// Directed DAG edges governing valid single-turn multi-slot linear ordering.
    #[cfg_attr(feature = "serde", serde(default))]
    pub ordering: Vec<OrderingConstraint>,
    /// Single-slot or discontinuous multi-slot LP span bindings.
    #[cfg_attr(feature = "serde", serde(default))]
    pub lp_bindings: Vec<LpSpanBinding>,
}

/// Validation errors returned by [`RealizationLattice::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum LatticeValidationError {
    NoSlots,
    DuplicateSlotId(SlotId),
    DuplicateRealizationId(RealizationId),
    SlotHasNoFillableRealization(SlotId),
    EmptyAcceptedSurface {
        slot_id: SlotId,
        realization_id: RealizationId,
    },
    UnknownSlotInOrdering(SlotId),
    OrderingCycleDetected,
    UnknownSlotInLpBinding {
        lp_id: LpId,
        slot_id: SlotId,
    },
    /// An LP span binding references a slot marked `optional: true`; closing the
    /// session once all non-optional slots are filled would leave the bound LP `Unobserved`.
    OptionalSlotInLpBinding {
        lp_id: LpId,
        slot_id: SlotId,
    },
    EmptyLpBinding(LpId),
    /// Structural lone-fragment guard violation: a bound slot accepts a bare particle alone.
    BareParticleAcceptedInBoundSlot {
        slot_id: SlotId,
        realization_id: RealizationId,
        surface: String,
    },
    /// Invalid host-stem partial-placement metadata.
    InvalidHostPartial {
        slot_id: SlotId,
    },
    /// Invalid sentence-level alternative side-table entry.
    InvalidSentenceAlternative {
        id: RealizationId,
    },
}

/// Built-in bare Japanese particle/detached-auxiliary token class guarded by the
/// prompt-independent lone-fragment filter (same reply for every bare particle/auxiliary
/// so the grader never acts as a per-prompt answer oracle).
pub const BARE_PARTICLES: &[&str] = &[
    "を",
    "が",
    "は",
    "に",
    "で",
    "へ",
    "と",
    "も",
    "の",
    "よ",
    "ね",
    "か",
    "から",
    "まで",
    "より",
    "けど",
    "けれど",
    "ので",
    "のに",
    "でも",
    "ば",
    "て",
    "た",
    "だ",
    "です",
    "ます",
    "ました",
    "ません",
    "ない",
    "なかった",
    "れる",
    "られる",
    "せる",
    "させる",
];

/// Returns `true` if `s` belongs to the prompt-independent bare particle / detached
/// auxiliary token class.
pub fn is_bare_particle(s: &str) -> bool {
    BARE_PARTICLES.contains(&s)
}

impl RealizationLattice {
    /// Map [`Self::is_symbolic_fixture`] to the canonical shared [`FixtureKind`].
    pub const fn fixture_kind(&self) -> FixtureKind {
        if self.is_symbolic_fixture {
            FixtureKind::SymbolicFixture
        } else {
            FixtureKind::Production
        }
    }

    /// Validate lattice structural invariants:
    /// - Unique slot & realization IDs
    /// - Valid DAG ordering edges with zero cycles
    /// - Valid LP span bindings (non-empty, known, non-optional slots)
    /// - Structural lone-fragment guard (no bound slot may accept a bare particle alone)
    pub fn validate(&self) -> Result<(), LatticeValidationError> {
        if self.slots.is_empty() {
            return Err(LatticeValidationError::NoSlots);
        }

        let mut slot_ids = BTreeSet::new();
        let mut optional_slot_ids = BTreeSet::new();
        let mut real_ids = BTreeSet::new();

        for slot in &self.slots {
            if !slot_ids.insert(slot.id.clone()) {
                return Err(LatticeValidationError::DuplicateSlotId(slot.id.clone()));
            }
            if slot.optional {
                optional_slot_ids.insert(slot.id.clone());
            }
            let mut fillable_count = 0usize;
            for real in &slot.realizations {
                if !real_ids.insert(real.id.clone()) {
                    return Err(LatticeValidationError::DuplicateRealizationId(
                        real.id.clone(),
                    ));
                }
                if !real.is_contrast_near_miss {
                    fillable_count += 1;
                }
                if real.accepted_surfaces.is_empty() {
                    return Err(LatticeValidationError::EmptyAcceptedSurface {
                        slot_id: slot.id.clone(),
                        realization_id: real.id.clone(),
                    });
                }
                for surf in &real.accepted_surfaces {
                    if surf.trim().is_empty() {
                        return Err(LatticeValidationError::EmptyAcceptedSurface {
                            slot_id: slot.id.clone(),
                            realization_id: real.id.clone(),
                        });
                    }
                    if slot.requires_bound_host
                        && !real.is_contrast_near_miss
                        && is_bare_particle(surf.trim())
                    {
                        return Err(LatticeValidationError::BareParticleAcceptedInBoundSlot {
                            slot_id: slot.id.clone(),
                            realization_id: real.id.clone(),
                            surface: surf.clone(),
                        });
                    }
                }
            }
            if fillable_count == 0 {
                return Err(LatticeValidationError::SlotHasNoFillableRealization(
                    slot.id.clone(),
                ));
            }
        }

        // Validate ordering edges and run Kahn's algorithm to reject cycles.
        let mut indegree: BTreeMap<&SlotId, usize> =
            slot_ids.iter().map(|id| (id, 0usize)).collect();
        let mut adj: BTreeMap<&SlotId, Vec<&SlotId>> = BTreeMap::new();

        for edge in &self.ordering {
            if !slot_ids.contains(&edge.before) {
                return Err(LatticeValidationError::UnknownSlotInOrdering(
                    edge.before.clone(),
                ));
            }
            if !slot_ids.contains(&edge.after) {
                return Err(LatticeValidationError::UnknownSlotInOrdering(
                    edge.after.clone(),
                ));
            }
            if edge.before == edge.after {
                return Err(LatticeValidationError::OrderingCycleDetected);
            }
            adj.entry(&edge.before).or_default().push(&edge.after);
            *indegree.entry(&edge.after).or_insert(0) += 1;
        }

        let mut queue: Vec<&SlotId> = indegree
            .iter()
            .filter_map(|(&id, &deg)| if deg == 0 { Some(id) } else { None })
            .collect();
        let mut visited = 0usize;
        while let Some(u) = queue.pop() {
            visited += 1;
            if let Some(neighbors) = adj.get(u) {
                for &v in neighbors {
                    if let Some(deg) = indegree.get_mut(v) {
                        *deg -= 1;
                        if *deg == 0 {
                            queue.push(v);
                        }
                    }
                }
            }
        }
        if visited != slot_ids.len() {
            return Err(LatticeValidationError::OrderingCycleDetected);
        }

        for binding in &self.lp_bindings {
            if binding.required_slots.is_empty() {
                return Err(LatticeValidationError::EmptyLpBinding(
                    binding.lp_id.clone(),
                ));
            }
            for sid in &binding.required_slots {
                if !slot_ids.contains(sid) {
                    return Err(LatticeValidationError::UnknownSlotInLpBinding {
                        lp_id: binding.lp_id.clone(),
                        slot_id: sid.clone(),
                    });
                }
                if optional_slot_ids.contains(sid) {
                    return Err(LatticeValidationError::OptionalSlotInLpBinding {
                        lp_id: binding.lp_id.clone(),
                        slot_id: sid.clone(),
                    });
                }
            }
        }

        Ok(())
    }

    /// Validate optional [`HostStemPartial`] entries against this lattice.
    pub fn validate_host_partials(
        &self,
        host_partials: &[HostStemPartial],
    ) -> Result<(), LatticeValidationError> {
        for partial in host_partials {
            let Some(slot) = self.slots.iter().find(|s| s.id == partial.slot_id) else {
                return Err(LatticeValidationError::InvalidHostPartial {
                    slot_id: partial.slot_id.clone(),
                });
            };
            let disp = partial.host_display.trim();
            if disp.is_empty() || is_bare_particle(disp) || partial.host_surfaces.is_empty() {
                return Err(LatticeValidationError::InvalidHostPartial {
                    slot_id: partial.slot_id.clone(),
                });
            }
            for surf in &partial.host_surfaces {
                let s = surf.trim();
                if s.is_empty() || is_bare_particle(s) {
                    return Err(LatticeValidationError::InvalidHostPartial {
                        slot_id: partial.slot_id.clone(),
                    });
                }
            }
            let has_compatible_real = slot.realizations.iter().any(|real| {
                !real.is_contrast_near_miss
                    && real.accepted_surfaces.iter().any(|rs| {
                        partial.host_surfaces.iter().any(|hs| {
                            let h = hs.trim();
                            rs.len() > h.len() && rs.starts_with(h)
                        })
                    })
            });
            if !has_compatible_real {
                return Err(LatticeValidationError::InvalidHostPartial {
                    slot_id: partial.slot_id.clone(),
                });
            }
        }
        Ok(())
    }

    /// Validate optional [`SentenceAlternative`] entries against this lattice.
    pub fn validate_sentence_alternatives(
        &self,
        sentence_alts: &[SentenceAlternative],
    ) -> Result<(), LatticeValidationError> {
        let mut seen_ids: BTreeSet<&str> = self
            .slots
            .iter()
            .flat_map(|s| s.realizations.iter().map(|r| r.id.0.as_str()))
            .collect();
        for alt in sentence_alts {
            if alt.id.0.trim().is_empty() || !seen_ids.insert(alt.id.0.as_str()) {
                return Err(LatticeValidationError::InvalidSentenceAlternative {
                    id: alt.id.clone(),
                });
            }
            let disp = alt.canonical_display.trim();
            if disp.is_empty() || is_bare_particle(disp) || alt.accepted_surfaces.is_empty() {
                return Err(LatticeValidationError::InvalidSentenceAlternative {
                    id: alt.id.clone(),
                });
            }
            for surf in &alt.accepted_surfaces {
                let s = surf.trim();
                if s.is_empty() || is_bare_particle(s) {
                    return Err(LatticeValidationError::InvalidSentenceAlternative {
                        id: alt.id.clone(),
                    });
                }
            }
            for seg in &alt.slot_readings {
                if seg.trim().is_empty() {
                    return Err(LatticeValidationError::InvalidSentenceAlternative {
                        id: alt.id.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Collect all target LPs declared across required slots, register policy, and LP bindings.
    pub fn all_target_lps(&self) -> BTreeSet<LpId> {
        let mut out = BTreeSet::new();
        for binding in &self.lp_bindings {
            out.insert(binding.lp_id.clone());
        }
        match &self.register_policy {
            RegisterPolicy::Any => {}
            RegisterPolicy::PreferredAllowAlternate {
                preferred_target_lps,
                ..
            } => {
                for lp in preferred_target_lps {
                    out.insert(lp.clone());
                }
            }
            RegisterPolicy::Required {
                required_target_lps,
                ..
            } => {
                for lp in required_target_lps {
                    out.insert(lp.clone());
                }
            }
        }
        for slot in &self.slots {
            if slot.optional {
                continue;
            }
            for real in &slot.realizations {
                if real.is_contrast_near_miss || real.is_alternate_only {
                    continue;
                }
                let matches_primary_register = match &self.register_policy {
                    RegisterPolicy::Any => true,
                    RegisterPolicy::PreferredAllowAlternate { preferred, .. } => {
                        real.register.is_none() || real.register == Some(*preferred)
                    }
                    RegisterPolicy::Required { required, .. } => {
                        real.register.is_none() || real.register == Some(*required)
                    }
                };
                if !matches_primary_register {
                    continue;
                }
                for lp in &real.probed_lps {
                    out.insert(lp.clone());
                }
            }
        }
        out
    }
}
