use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::ContractError;

/// Legacy `id_crosswalk` pre-rename and Cat-A duplicate LP IDs mapped to their
/// canonical defined LP IDs.
///
/// Activated per engine/compiler/auditor only when `legacy` is absent from the
/// defined LPs (`target_lps ∪ vocab_lps`) and `canonical` is present.
pub const LEGACY_ID_CROSSWALK_ALIASES: &[(&str, &str)] = &[
    // Existing pre-rename crosswalk aliases:
    ("lp:lex.sensei", "lp:lex.sensei.teacher"),
    (
        "lp:lex.shiranai-hito.stranger",
        "lp:colloc.shiranai-hito.stranger",
    ),
    (
        "lp:gram.ja-nai.copula-negative",
        "lp:gram.de-wa-nai.copula-negative",
    ),
    (
        "lp:gram.to-iu-no-wa.as-for-what-is-called",
        "lp:gram.to-iu-no-wa.definition",
    ),
    ("lp:lex.ageru.give", "lp:gram.juju.ageru-yaru"),
    ("lp:lex.renraku.message", "lp:lex.renraku.contact"),
    ("lp:disc.sumimasen", "lp:disc.sumimasen.excuse-me-sorry"),
    ("lp:lex.hoka.other", "lp:lex.hoka-ni.besides"),
    ("lp:lex.hoka.others", "lp:lex.hoka-ni.besides"),
    ("lp:lex.matawa.or", "lp:gram.matawa.or-formal"),
    ("lp:lex.riyou.making-use", "lp:lex.riyou-suru.make-use-of"),
    // Verified structural / same-sense non-JMdict-pair Cat-A aliases:
    (
        "lp:disc.arigatou-gozaimashita",
        "lp:disc.arigatou-gozaimashita.thank-you-past",
    ),
    (
        "lp:morph.plain-neg.irreg-suru",
        "lp:morph.irreg-suru.plain-neg",
    ),
    ("lp:lex.kata.person-respectful", "lp:lex.kata.person-polite"),
    // Verified exact JMdict `(ent_seq, sense_index)` same-sense Cat-A aliases:
    ("lp:lex.anzen.safety", "lp:lex.anzen.safe"),
    ("lp:lex.asu.tomorrow-formal", "lp:lex.ashita.tomorrow"),
    ("lp:lex.chigau.be-different", "lp:lex.chigau.differ"),
    (
        "lp:lex.chuumon-suru.place-order",
        "lp:lex.chuumon.order-goods",
    ),
    ("lp:lex.dekakeru.set-off", "lp:lex.dekakeru.go-out"),
    (
        "lp:lex.denwa-suru.phone",
        "lp:lex.denwa-suru.phone-someone",
    ),
    ("lp:lex.deru.go-out", "lp:lex.deru.leave"),
    ("lp:lex.doryoku-suru.make-effort", "lp:lex.doryoku.effort"),
    ("lp:lex.ekiin.station-staff", "lp:lex.ekiin-san.station-staff"),
    ("lp:lex.enki.postponement", "lp:lex.enki-suru.postpone"),
    ("lp:lex.genki.well", "lp:lex.genki.lively"),
    ("lp:lex.gogo.afternoon", "lp:lex.gogo.pm"),
    ("lp:lex.gohan.cooked-rice", "lp:lex.gohan.rice-meal"),
    ("lp:lex.gyuunyuu.cows-milk", "lp:lex.gyuunyuu.milk"),
    (
        "lp:lex.hazukashii.embarrassed",
        "lp:lex.hazukashii.embarrassing",
    ),
    ("lp:lex.henkou.change", "lp:lex.henkou-suru.change-formal"),
    ("lp:lex.hiyou.expense", "lp:lex.hiyou.expenses"),
    ("lp:lex.kakunin.checking", "lp:lex.kakunin-suru.check"),
    ("lp:lex.kakureru.hide", "lp:lex.kakureru.hide-oneself"),
    ("lp:lex.keisan-suru.calculate", "lp:lex.keisan.calculation"),
    ("lp:lex.kekkon.marriage", "lp:lex.kekkon-suru.marry"),
    ("lp:lex.kenkou.healthy", "lp:lex.kenkou.health"),
    ("lp:lex.kibishii.harsh", "lp:lex.kibishii.strict"),
    ("lp:lex.kiken.danger", "lp:lex.kiken.dangerous"),
    ("lp:lex.kizu.wound", "lp:lex.kizu.scratch"),
    ("lp:lex.kuwashii.knowledgeable", "lp:lex.kuwashii.detailed"),
    ("lp:lex.kyaku.guest", "lp:lex.kyaku.audience"),
    ("lp:lex.machigaeru.mistake-for", "lp:lex.machigaeru.get-wrong"),
    ("lp:lex.mairu.go-humble", "lp:lex.mairu.come-go-humble"),
    ("lp:lex.michi.road", "lp:lex.michi.way"),
    ("lp:lex.minasan.everyone", "lp:lex.minasan.everyone-polite"),
    ("lp:lex.mondai.question-problem", "lp:lex.mondai.problem"),
    ("lp:lex.muku.face-toward", "lp:lex.muku.turn-towards"),
    ("lp:lex.musuko.son", "lp:lex.musuko.my-son"),
    ("lp:lex.nabe.cooking-pot", "lp:lex.nabe.pot"),
    ("lp:lex.otaku.home-respectful", "lp:lex.otaku.your-house"),
    ("lp:lex.rokuon.recording", "lp:lex.rokuon-suru.record"),
    ("lp:lex.ryouri-suru.cook", "lp:lex.ryouri.cooking"),
    ("lp:lex.sanka.participation", "lp:lex.sanka-suru.take-part"),
    ("lp:lex.shinpai.worry-noun", "lp:lex.shinpai.worried"),
    ("lp:lex.shippai-suru.fail", "lp:lex.shippai.failure"),
    ("lp:lex.shiraberu.investigate", "lp:lex.shiraberu.look-up"),
    ("lp:lex.taishoku-suru.retire", "lp:lex.taishoku.retirement"),
    ("lp:lex.tooku.far-off", "lp:lex.tooku.far-away"),
    ("lp:lex.tsukuru.build", "lp:lex.tsukuru.make"),
    ("lp:lex.tsumu.pile-up", "lp:lex.tsumu.load"),
    ("lp:lex.tsumu.stack", "lp:lex.tsumu.load"),
    ("lp:lex.yakusoku-suru.promise", "lp:lex.yakusoku.promise"),
    ("lp:lex.yameru.give-up-plan", "lp:lex.yameru.stop-doing"),
    ("lp:lex.yoyaku-suru.book", "lp:lex.yoyaku-suru.book-ahead"),
    ("lp:lex.yoyaku.booking", "lp:lex.yoyaku-suru.book-ahead"),
    (
        "lp:lex.yuushou-suru.win-title",
        "lp:lex.yuushou.win-championship",
    ),
];

/// Build the active `(legacy -> canonical)` alias map for a given defined-LP set.
///
/// Only activates entries where `legacy` is absent from `defined_lps` (never
/// shadows live LPs) and `canonical` is present in `defined_lps`.
pub fn build_legacy_crosswalk_aliases(defined_lps: &BTreeSet<String>) -> BTreeMap<String, String> {
    let mut aliases = BTreeMap::new();
    for &(legacy, canonical) in LEGACY_ID_CROSSWALK_ALIASES {
        if !defined_lps.contains(legacy) && defined_lps.contains(canonical) {
            aliases.insert(legacy.to_owned(), canonical.to_owned());
        }
    }
    aliases
}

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
