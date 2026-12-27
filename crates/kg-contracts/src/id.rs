use std::fmt;

use serde::{Deserialize, Serialize};

use crate::ContractError;

macro_rules! string_id {
    ($(#[$meta:meta])* $name:ident, $field:literal) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            /// Construct a validated non-empty identifier (no leading/trailing whitespace).
            pub fn new(value: impl Into<String>) -> Result<Self, ContractError> {
                let s = value.into();
                if s.is_empty() {
                    return Err(ContractError::EmptyField { field: $field });
                }
                if s.trim() != s {
                    return Err(ContractError::InvalidFormat {
                        field: $field,
                        reason: "must not have leading or trailing whitespace".to_string(),
                    });
                }
                Ok(Self(s))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

string_id!(
    /// Immutable Learning Point (LP) identifier (ULID or slug).
    /// Symbolic technical fixtures use the `sym.` prefix in addition to `FixtureKind::SymbolicFixture`.
    LpId,
    "lp_id"
);

impl LpId {
    pub fn is_symbolic_prefix(&self) -> bool {
        self.0.starts_with("sym.")
    }
}

string_id!(
    /// Versioned completeness edition identifier (e.g. `"unratified"`, `"v1.0.0"`).
    EditionId,
    "edition"
);

impl EditionId {
    pub const UNRATIFIED: &'static str = "unratified";

    pub fn unratified() -> Self {
        Self(Self::UNRATIFIED.to_string())
    }

    pub fn is_ratified(&self) -> bool {
        self.0 != Self::UNRATIFIED
    }
}

string_id!(
    /// Immutable content digest (e.g. `"sha256:<hex>"`).
    ContentDigest,
    "content_digest"
);

string_id!(
    /// Session identifier.
    SessionId,
    "session_id"
);

string_id!(
    /// Attempt identifier within a session.
    AttemptId,
    "attempt_id"
);

string_id!(
    /// Prompt identifier in the immutable corpus snapshot or symbolic catalog.
    PromptId,
    "prompt_id"
);

string_id!(
    /// Standalone vocabulary quiz item identifier.
    VocabItemId,
    "vocab_item_id"
);

string_id!(
    /// Deduplicated corpus generation ticket identifier.
    TicketId,
    "ticket_id"
);

/// UUID string used for optimistic idempotency on mutating requests.
/// Validated against canonical 8-4-4-4-12 hyphenated ASCII hex format (RFC 9562).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct RequestId(String);

impl RequestId {
    pub fn new(value: impl Into<String>) -> Result<Self, ContractError> {
        let s = value.into();
        if !is_canonical_uuid(&s) {
            return Err(ContractError::InvalidFormat {
                field: "request_id",
                reason: "expected canonical lowercase/uppercase UUID (8-4-4-4-12 hex)".to_string(),
            });
        }
        Ok(Self(s.to_ascii_lowercase()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for RequestId {
    type Error = ContractError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<RequestId> for String {
    fn from(value: RequestId) -> Self {
        value.0
    }
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn is_canonical_uuid(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (idx, &b) in bytes.iter().enumerate() {
        let is_dash = matches!(idx, 8 | 13 | 18 | 23);
        if is_dash {
            if b != b'-' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Monotonic optimistic-concurrency revision counter for a learner session.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct SessionRev(pub u64);

impl SessionRev {
    pub fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    pub fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for SessionRev {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Explicit logical/virtual clock reading in milliseconds since the Unix epoch.
/// Core code must accept `ClockTick` explicitly and never call `SystemTime::now()`.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct ClockTick(pub i64);

impl ClockTick {
    pub fn as_millis(self) -> i64 {
        self.0
    }
}

/// Explicit deterministic PRNG seed passed into the reducer.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct Seed(pub u64);

impl Seed {
    pub fn value(self) -> u64 {
        self.0
    }
}

/// Versioned content edition plus optional immutable digest (null while unratified).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EditionRef {
    pub edition: EditionId,
    pub digest: Option<ContentDigest>,
}

impl EditionRef {
    pub fn unratified() -> Self {
        Self {
            edition: EditionId::unratified(),
            digest: None,
        }
    }

    pub fn is_ratified(&self) -> bool {
        self.edition.is_ratified() && self.digest.is_some()
    }
}

/// Typed Learning Point classification (Plan §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LpKind {
    Grammar,
    LexemeSense,
    MorphologyRule,
    LexicalException,
    RegisterChoice,
    Discourse,
    Collocation,
    Orthography,
}

impl LpKind {
    /// Whether this LP belongs to the vocabulary (`V`) domain eligible for
    /// standalone vocabulary quiz/review (`docs/spec/standalone-vocab-mode.md` §2.1).
    pub const fn is_vocab(self) -> bool {
        matches!(
            self,
            Self::LexemeSense | Self::Collocation | Self::Orthography
        )
    }
}

/// JLPT / cross-level band classification (Plan §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum JlptBand {
    N5,
    N4,
    N3,
    N2,
    N1,
    #[serde(rename = "cross")]
    Cross,
    #[serde(rename = "unbanded")]
    Unbanded,
}

/// Register formality axis (Plan §3; never encodes hardcoded gender stereotypes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegisterFormality {
    Casual,
    Polite,
    Formal,
    Written,
    Kenjougo,
    Sonkeigo,
}

/// Distinguishes audited production content from non-scoring technical fixtures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FixtureKind {
    /// Approved human-facing production content (authored by Claude Opus/Fable, independently reviewed).
    Production,
    /// Technical test fixture using opaque symbolic tokens; earns strictly 0 rubric points.
    SymbolicFixture,
}

impl FixtureKind {
    pub fn rubric_points_eligible(self) -> bool {
        matches!(self, Self::Production)
    }
}

/// Thin shared reference to a Learning Point (full typed LP schema lives in `kg-graph`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LpRef {
    pub id: LpId,
    pub edition: EditionRef,
    pub kind: LpKind,
    pub band: JlptBand,
    pub fixture_kind: FixtureKind,
    pub rubric_points_eligible: bool,
}

impl LpRef {
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.fixture_kind == FixtureKind::SymbolicFixture && self.rubric_points_eligible {
            return Err(ContractError::InvalidFormat {
                field: "rubric_points_eligible",
                reason: "symbolic_fixture entries must never be rubric_points_eligible".to_string(),
            });
        }
        Ok(())
    }
}
