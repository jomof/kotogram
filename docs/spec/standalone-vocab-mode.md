# Kotogram Standalone Vocabulary Quiz & Review Mode Specification

- **Status:** Draft v1 (engineering & design specification — Principal Ruling D10, 2026-12-27; edition `G ∪ V` unratified, `rubric_points: 0`)
- **Scope:** Session mode contract, `kg-contracts`/`kg-core`/`kg-schedule` integration, FSRS-7 dual-track memory semantics, anti-leak invariants, Day-1 `AtomicUtterance` root composition, and CLI/Web/Sidecar UI affordance contracts for quizzing and reviewing individual vocabulary items alongside contextual sentence production.
- **Authorship & Zero-Prose Rule:** This specification contains **zero learner-facing Japanese or English UI copy, glosses, or example sentences**. All concrete instances use opaque symbolic identifiers (`lp:sym:*`, `st:sym:*`, `VOCAB_*` technical codes) with `fixture_origin: symbolic_fixture` (`rubric_points: 0`). Any future learner-visible labels, prompts, mode descriptions, hints, or feedback copy MUST be authored exclusively by an authorized Claude Opus / Fable UX or curator role (`uxdesign-*` / `curator-*`) and independently reviewed prior to release.

---

## 1. Governance Basis & Premise Checks

Principal Ruling **D10 (2026-12-27)** ratified two complementary Day-1 and lexical-acquisition capabilities:
1. The narrow Day-1 starter-word exception (`acceptance-gates.md` §1 Variety, Option 1) permitting `probe_atomic` 5th non-variety prompts strictly on `root: true` (`AtomicUtterance`) LPs (`14/15` staged from `atomic-roots-overlay-v2`; `lp:lex.sensei` held for human native-JP and register-taxonomy review).
2. A **standalone vocabulary quiz/review affordance** enabling learners to drill and review individual vocabulary LPs directly alongside Kotogram's primary contextual sentence-production loop.

Before specifying wire types or scheduler hooks, five architectural premises were checked against `docs/spec/lp-schema.md`, `docs/spec/srs-scheduler.md`, `crates/kg-contracts`, `crates/kg-core`, `crates/kg-schedule`, and `crates/kg-graph`:

| # | Implicit Premise | Verified Architectural Reality | Binding Resolution |
| :--- | :--- | :--- | :--- |
| **P1** | Standalone vocab requires a separate vocabulary graph or shadow LP IDs alongside `G ∪ V`. | `docs/spec/lp-schema.md` §3 unifies `G` and `V` in one typed `LpGraph`. Minting shadow IDs would corrupt Row 3 (`|V|`) and Row 5 (`|G ∪ V|`) denominators and split learner history. | Standalone vocab operates strictly over existing `LpDomain::Vocab` (`kind ∈ {lexeme_sense, collocation, orthography}`) nodes in the active edition. **Zero** denominator changes. |
| **P2** | Passing a standalone word quiz proves mastery of the lexical LP and satisfies contextual production requirements. | Single-word recall verifies isolated form-meaning retrieval without syntactic, morphological, collocation, or register integration. | Standalone recall **never** grants `MasteryStatus::Durable`, **never** satisfies `kg-graph` Phase 2 unscaffolded graduation, and **never** substitutes for contextual sentence production. |
| **P3** | Standalone recall can write directly into the primary FSRS-7 `LpRecord` using `EvidenceKind::UnaidedCorrect`. | `kg_contracts::EvidenceKind` currently has 6 variants (`UnaidedCorrect`, `UnaidedError`, `AssistedOrHint`, `ExposedOnly`, `Unobserved`, `AbstainUnseenAlt`), and `EvidenceIngestor` updates a single `LpRecord` per LP. Mixing 3-second isolated drills into contextual `LpRecord` would inflate contextual `s90` ("flashcard farming") and corrupt Row 8 calibration logs. | Separate lexical standalone evidence (`VocabStandaloneRecall` / `VocabStandaloneError`) from contextual production evidence (`UnaidedCorrect` / `UnaidedError`) into a decoupled dual-track FSRS-7 state (§4). |
| **P4** | Standalone vocab replaces `probe_atomic` Day-1 roots in `kg-graph`. | `kg-graph::solve_teachability` requires approved `ImmediateProbe` / `DelayedReview` production prompts with explicit scene, register policy, alternatives, and contrast near-misses to verify from-zero teachability. | `probe_atomic` remains the structural Day-1 unlock witness for `root: true` LPs under the narrow §1 exception; standalone vocab quizzes **never** enter `LpGraph.prompts` as teachability graduation witnesses (§6). |
| **P5** | Adding `VocabStandaloneRecall` directly into `kg_contracts::EvidenceKind::ALL` is safe without touching frozen tests. | Frozen tests assert the exact 6-variant contextual `EvidenceKind::ALL` contract (`acceptance.rs`, `determinism_and_flow.rs`). | Specify explicit channel separation (`EvidenceChannel::SentenceProduction` vs `EvidenceChannel::VocabStandalone`) alongside typed `VocabStandaloneRecall` / `VocabStandaloneError` records so existing 6-variant contextual contracts remain 100% backwards-compatible until a coordinated contract revision (§3–§4). |

---

## 2. Session Mode Contract (`kg-contracts` & `kg-core`)

### 2.1 Activity Modes & Eligibility

Kotogram separates **turn lifecycle state** (`kg_contracts::SessionMode`: `Idle | ActiveAttempt | CompletedAttempt | NoApprovedContent`) from **study activity mode** (`StudyActivityMode`):

```rust
/// High-level learner study mode controlling item selection and grading channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudyActivityMode {
    /// Default Kotogram loop: full contextual sentence production (G ∪ V).
    SentenceProduction,
    /// Standalone single-LP vocabulary quiz and review (V only; zero sentence-mastery substitution).
    VocabStandalone,
    /// Interleaved session alternating contextual sentence turns with bounded standalone vocab
    /// warm-ups/reviews under the shared active-time budget.
    MixedInterleaved,
}
```

**Item eligibility rules for `VocabStandalone`:**
1. **Domain filter:** Target LP MUST have `domain == LpDomain::Vocab` (`kind ∈ {LpKind::LexemeSense, LpKind::Collocation, LpKind::Orthography}`), `lineage.status == LineageStatus::Active`, and non-quarantined approval status (or explicit dev-preview opt-in under `edition_id == "unratified"`, `rubric_points: 0`).
2. **No surprise untaught leaks:** By default, `VocabStandalone` draws from:
   - Already-introduced `V` LPs (due or rusty on Track L, or flagged via recent contextual Track P lapses),
   - Declared Day-1 `root: true` `V` LPs eligible for from-zero introduction, and
   - Unlocked `V` LPs whose prerequisites are satisfied and within `n_new_cap` when the learner explicitly requests new-word intake.
   If zero approved `V` items are installed, the session MUST surface `SessionMode::NoApprovedContent` (deployment failure, never silent fallback to holdouts or unreviewed prose).
3. **Quiz prompt kinds (`VocabQuizKind`):**
   - `MeaningToSurface` *(default)*: given an authored sense cue + optional register/domain tag (zero answer tokens), learner types the target Japanese surface (kana or kanji via `kg-input` romaji/IME).
   - `SurfaceToReading`: given an orthographic form requiring reading recall (`kind == Orthography` or kanji-bearing `LexemeSense`), learner types the kana reading.
   - `ConfusableDisambiguation`: given a contrastive sense cue distinguishing `lp_v` from a linked `ConfusableLink` sibling `lp_sib` (`relation ∈ {NearSynonym, Homophone, FalseFriend, TransitivityPair}`), learner produces the target word; supplying the confusable sibling emits a structured contrast-near-miss rejection (`VocabStandaloneError`) rather than silent failure.
   - Passive multiple-choice recognition is **explicitly non-default** and, if ever piloted as a scaffolded accessibility assist, MUST emit `VocabStandaloneAssisted` (zero FSRS stability gain).

### 2.2 Pure Reducer Integration (`kg-contracts` & `kg-core`)

`kg-core` retains its pure deterministic reducer signature `(state, cmd, clock, seed, edition) -> (events, view)` with zero wall-clock reads, zero OS entropy, and deterministic `BTreeMap`/`BTreeSet` iteration.

**Additive command extensions (zero client trust — no client grades, keys, or timestamps):**

| Command | Payload | Semantics |
| :--- | :--- | :--- |
| `SessionSetActivityMode` | `{ mode: StudyActivityMode }` | Atomically switches future `SessionNext` deals between `SentenceProduction`, `VocabStandalone`, and `MixedInterleaved`. If an active attempt is in progress, does not silently forfeit or penalize it; takes effect on the next deal (or immediately when `Idle`/`CompletedAttempt`). |
| `SessionNext` | *(existing; optional `activity_override: Option<StudyActivityMode>`)* | Deals the next turn according to the active `StudyActivityMode` and deterministic `kg-schedule` selection. |
| `AttemptApply` / `AttemptSubmit` | `{ input: String }` *(existing)* | Grades typed input through `kg-input` + `kg-grade` surface normalization. For `VocabStandalone`, enforces whole-word matching (no bare-particle credit), exact reading/orthography acceptance table, and contrast near-miss detection on linked confusables. |
| `SessionHint` / `SessionGiveUp` | *(existing)* | Reveals progressive cue or canonical form. Marks the attempt assisted (`VocabStandaloneAssisted`) or revealed (`VocabStandaloneExposed`) without erasing any prior `VocabStandaloneError`. |
| `FeedbackSubmit` | `{ category: FeedbackCategory, note: Option<String> }` *(existing)* | `UnseenValidAlt` records neutral `VocabStandaloneAbstain` (zero penalty, queues curator adjudication ticket). |

**Additive domain events (append-only in `kg-store`):**
- `ActivityModeChanged { session_rev, request_id, tick_ms, mode: StudyActivityMode }`
- `VocabQuizDealt { session_rev, request_id, tick_ms, edition, attempt_id, vocab_item_id, quiz_kind: VocabQuizKind, fixture_kind, seed }`
- `VocabAttemptGraded { session_rev, request_id, tick_ms, attempt_id, lp_id, evidence: VocabEvidenceKind, first_attempt_clean: bool, assisted: bool, elapsed_active_ms: u64 }`
- Existing `AttemptRejected`, `AttemptNoOp`, `HintIssued`, `AttemptGivenUp`, `FeedbackRecorded`, and `SessionResumed` remain unified across modes; `AttemptRejected.submitted_input` stays strictly private inside the learner event log (`redb` / RLS-protected `PostgresEventStore`).

**Projected `View` extensions (strictly learner-safe):**
- `View.activity_mode: StudyActivityMode`
- `PromptView.activity_channel: EvidenceChannel` (`sentence_production` | `vocab_standalone`)
- `PromptView.vocab_quiz_kind: Option<VocabQuizKind>` (present iff `vocab_standalone`)
- `PromptView.collapsed_partial: String` (per Principal Ruling D9: single unspaced `___` for unfilled gap; for single-slot standalone vocab before placement, `"___"`).
- `ProfileSummary` reports `vocab_standalone_completed_count` and `vocab_standalone_unaided_count` **separately** from contextual `completed_attempts` and `first_attempt_clean_count` so learner progress indicators never conflate flashcard volume with sentence-production mastery.

---

## 3. Evidence Taxonomy & Wire-Safety Contract

To preserve 100% compatibility with Kotogram's existing 6-variant contextual `EvidenceKind` (`crates/kg-contracts/src/evidence.rs`, `crates/kg-schedule/src/types.rs`) while cleanly modeling standalone vocabulary recall, evidence is explicitly typed by **evidence channel** and **standalone outcome**:

| Conceptual Evidence Label | Wire Representation | Updates Track P (Sentence FSRS-7)? | Updates Track L (Vocab FSRS-7)? | Counts Toward `MasteryStatus::Durable`? |
| :--- | :--- | :---: | :---: | :---: |
| Contextual pass (`UnaidedPass` / `UnaidedCorrect`) | `channel: SentenceProduction`, `kind: EvidenceKind::UnaidedCorrect` | **Yes** (`Rating::Good = 3`) | Soft freshness hook only (§4.3) | **Yes** (if non-intro & `counts_as_distinct_sentence != false`) |
| Contextual error | `channel: SentenceProduction`, `kind: EvidenceKind::UnaidedError` | **Yes** (`Rating::Again = 1`) | No (may raise Track L review priority) | **Yes** (rusty demotion if delayed) |
| **`VocabStandaloneRecall`** | `channel: VocabStandalone`, `vocab_kind: VocabEvidenceKind::VocabStandaloneRecall` | **NO (strictly forbidden)** | **Yes** (`Rating::Good = 3`) | **NO (strictly forbidden)** |
| **`VocabStandaloneError`** | `channel: VocabStandalone`, `vocab_kind: VocabEvidenceKind::VocabStandaloneError` | **NO (strictly forbidden)** | **Yes** (`Rating::Again = 1`) | **NO** |
| `VocabStandaloneAssisted` | `channel: VocabStandalone`, `vocab_kind: VocabEvidenceKind::VocabStandaloneAssisted` | **NO** | **NO** (telemetry only) | **NO** |
| `VocabStandaloneExposed` | `channel: VocabStandalone`, `vocab_kind: VocabEvidenceKind::VocabStandaloneExposed` | **NO** | **NO** (telemetry only) | **NO** |
| `VocabStandaloneAbstain` | `channel: VocabStandalone`, `vocab_kind: VocabEvidenceKind::VocabStandaloneAbstain` | **NO** | **NO** (neutral pending adjudication) | **NO** |

### Immutable Evidence Invariants
1. **First-attempt immutability (no retry laundering):** Once `(opportunity_id, lp_id, VocabStandalone)` records `VocabStandaloneError`, any subsequent repair, hint, or correct re-entry within the same attempt emits telemetry only and NEVER overwrites or upgrades the error to `VocabStandaloneRecall`.
2. **Idempotency:** Deduplication keys are `(opportunity_id, lp_id, channel)` in `kg-schedule` and `request_id` (checked before `session_rev`) in `kg-store` / `kg-rpc`. Replaying the same request produces zero duplicate FSRS updates and zero double credit.
3. **One-shot credit discipline (Principal Ruling D9):** `VocabStandaloneRecall` requires a clean, unaided, first-attempt full match on the target word (before any hint, reveal, or partial-fill display). Multi-turn repaired or assisted completions emit `VocabStandaloneAssisted` (or preserve prior `VocabStandaloneError`).
4. **Frozen-test boundary:** Introducing `EvidenceChannel` and `VocabEvidenceKind` as additive types (rather than mutating `EvidenceKind::ALL` in place) preserves every frozen contract test (`acceptance.rs`, `determinism_and_flow.rs`, `lattice_grading.rs`) untouched.

---

## 4. FSRS-7 Memory-State & Scheduler Integration (`kg-schedule`)

### 4.1 Dual-Track State Representation

Every active `LpDomain::Vocab` LP maintains **two disjoint memory records** keyed by `LpId` in the learner projection:

```rust
pub struct VocabDualMemoryState {
    /// Track P: Primary contextual sentence-production state (updated ONLY by
    /// `EvidenceChannel::SentenceProduction` `UnaidedCorrect` / `UnaidedError`).
    pub production: Option<LpRecord>,
    /// Track L: Standalone lexical recall state (updated ONLY by
    /// `EvidenceChannel::VocabStandalone` `VocabStandaloneRecall` / `VocabStandaloneError`).
    pub standalone_vocab: Option<LpRecord>,
    /// Advisory freshness timestamp of the latest contextual `UnaidedCorrect`
    /// on this LP (used strictly to suppress redundant standalone nags, never to
    /// fabricate Track L ratings).
    pub last_contextual_unaided_correct_at: Option<ClockTick>,
}
```

Both tracks share the verified `fsrs = "=7.0.0"` adapter rules from `docs/spec/srs-scheduler.md` §1.4:
- Fractional elapsed days via `((now_sec - last_review_sec).max(0) as f64 / 86_400.0) as f32` passed exclusively to `FSRS::next_states_with_elapsed_days` (never integer-day `next_states`).
- Exact interval inversion via `FSRS::next_interval_for_state` and `FSRS::s90` (never scalar `next_interval` or equating `state.stability` with `s90`).
- Retrievability via method `FSRS::current_retrievability` (never the free function).
- Owned `MemoryStateDto` with finiteness validation (`serde::Serialize + Deserialize`).
- Scheduling-layer minimum same-day cooldown `t_min_same_day = 120 s [prov]` (`DEFAULT_T_MIN_SAME_DAY_SECS`) and `>= 2` intervening turns when other eligible items exist.
- Binary default rating mapping (`VocabStandaloneRecall -> Rating::Good (3)`, `VocabStandaloneError -> Rating::Again (1)`); `Hard(2)` and `Easy(4)` remain off by default pending gated offline ablation.

### 4.2 Strict Non-Substitution Invariants (Hard Guards)

The following invariants MUST be enforced by unit and property tests in `kg-schedule`:
1. **Zero mastery leakage:** `MasteryState::record` MUST reject or ignore any observation with `channel == EvidenceChannel::VocabStandalone`. Completing 100 standalone recalls over 365 days MUST leave `MasteryStatus == Learning`, `unaided_correct_count == 0`, and `distinct_non_intro_contexts.is_empty() == true` until the learner produces the word in contextual sentences.
2. **Zero Track P inflation:** Ingesting `VocabStandaloneRecall` MUST leave `production: Option<LpRecord>` bit-for-bit identical (`s90`, `stability`, `difficulty`, `stability_fast`, `raw_due_at`, `review_count` unchanged).
3. **Zero contextual review deferral:** Passing a standalone vocab quiz MUST NOT push back `production.raw_due_at` or remove LP `v` from the due contextual sentence queue.
4. **Separate offline calibration (`eval.rs`):** `ChronologicalDataset` and `ThreeArmBenchmarkReport` MUST partition Track P and Track L prefixes into separate evaluation strata so standalone flashcard accuracy never artificially lowers contextual sentence log loss or Brier score.

### 4.3 Bounded Cross-Track Coupling (`[prov]`, Non-Laundering)

To keep the two modes feeling cohesive rather than repetitive without violating §4.2:
1. **Contextual-to-Standalone De-duplication (suppression only):** If `last_contextual_unaided_correct_at` is within `max(24 h, 0.5 * standalone_vocab.last_interval_days)` `[prov]` of `t_now`, the standalone scheduler suppresses redundant due cards for LP `v` in `MixedInterleaved` mode (marking `suppressed_by_recent_production = true` in selection trace) without fabricating a Track L FSRS review.
2. **Standalone-to-Contextual Reinforcement Hint (priority boost only):** If Track L records `>= 2` consecutive `VocabStandaloneError` lapses on an already-introduced LP `v`, the sentence selector MAY apply a bounded additive reinforcement bonus (`+0.15 * u_v [prov]`, capped below overdue safety bounds) to contextual sentences containing LP `v` as target, without mutating Track P's `MemoryState`.
3. **Interference Guard:** Track L standalone drills respect the same `ConfusableLink` `48 h [prov]` interference spacing window (`srs-scheduler.md` §5.1) unless the learner explicitly enters `VocabQuizKind::ConfusableDisambiguation` after `>= 2` delayed recalls on at least one sibling.

### 4.4 Shared Active Budget, Debt Damping & Tail Fairness

- **Debt accounting:** Projected 7-day debt sums both channels:
  `D_7,total = D_7,sentence + D_7,vocab_standalone`
  where standalone vocab items use a lower empirical expected active time `t_hat_vocab ≈ 5.0 s [prov]` (vs `12.0 s` for contextual sentences).
- **New-LP intake cap:** `n_new_cap` computed by `DebtDampingConfig::evaluate` governs **combined** new LP introductions across both modes. Standalone vocab mode MUST NEVER bypass `n_new_cap == 0` under high review debt (`rho >= rho_stop`) or lapse spikes (`lambda >= lambda_stop`).
- **Voluntary drill safety:** When a learner manually launches `VocabStandalone` while `n_new_cap == 0` or during `BacklogRecovery`, the mode serves strictly already-introduced due/rusty `V` LPs (or voluntary contrast/stabilization drills tagged `optional_practice = true`, zero forced intake, clean immediate exit).
- **Tail fairness preservation:** `TailFairnessCursor` (`G`/`V` deficit round-robin, `q_tail = 0.10 [prov]`) operates over *contextual* new-LP slots so standalone vocabulary drilling cannot consume `V` tail reservations without also delivering contextual sentence practice, and cannot starve `G` tail slots.

---

## 5. Anti-Leak & Security Invariants

Standalone vocab mode inherits all Kotogram security and anti-leak boundaries (`cap <= 59` enforcement):

1. **Zero pre-close key leakage:** Prior to `VocabAttemptGraded` completion or explicit `SessionGiveUp` reveal, no field of `View`, `PromptView`, JSON-RPC `result`, HTTP response, DOM attribute, ARIA label, terminal output, or error message may contain:
   - the canonical Japanese target string,
   - canonical kana reading(s) or romaji transcription,
   - alternate accepted surfaces or contrast near-miss keys,
   - internal `lp_id` or `prompt_id` strings (opaque `attempt_id` only),
   - internal `RealizationLattice` / `SlotId` identifiers.
2. **Holdout wall:** Holdout prompts (`is_holdout == true` or `PromptRole::Holdout`) and quarantined/unreviewed entries (including `lp:lex.sensei`'s held `probe_atomic`) are **unreachable** from `VocabStandalone` item catalogs, hint generators, distractor pools, and fallback paths.
3. **No raw dictionary dumps or unlicensed leakage:** Standalone vocab cue cards derive strictly from authorized, provenance-tracked Kotogram content (or locally cataloged personal-use sources under `LICENSING_CONSIDERATIONS.md` / D12 with zero uncataloged payloads committed to Git).
4. **Private learner state isolation:** Typed inputs, lapse counts, and standalone review logs live exclusively in the private per-profile `EventStore` (`redb` outside any Git repo, or RLS-enforced `PostgresEventStore` with per-profile DEK encryption). Zero learner inputs flow into `CorpusTicket` or Git/LFS.

---

## 6. Composition with Day-1 `AtomicUtterance` Roots (`root: true`) & Denominators

Day-1 starter-word `probe_atomic` prompts (`data/staged/atomic-roots-v2/`, `14/15` staged; `lp:lex.sensei` held) and `VocabStandalone` serve **distinct, non-overlapping roles**:

| Dimension | Day-1 `probe_atomic` (`root: true`) | `VocabStandalone` Quiz/Review | Contextual Sentences (`intro`/`probe`/`delayed_1`/`delayed_2`) |
| :--- | :--- | :--- | :--- |
| **Graph role (`kg-graph`)** | Unscaffolded zero-support witness unlocking `--strict-acyclic` graduation | **None** (never enters `LpGraph.prompts`) | Primary teachability, support, and transfer graph |
| **Communicative scene & register** | Required (distinct scene, register policy, valid alts, near misses) | Lexical sense cue / disambiguation axis only | Full multi-LP contextual scene & register contract |
| **Counts toward `acceptance-gates.md` §1 4-sentence variety?** | **No** (`counts_as_distinct_sentence: false`, `repeats_intro_answer: true`) | **No** | **Yes** (`4` distinct sentences per LP) |
| **Updates Track P (contextual FSRS-7)?** | Yes (contextual `UnaidedCorrect`/`UnaidedError`, deduplicated; zero double-credit with `intro`) | **No** (Track L only: `VocabStandaloneRecall`/`Error`) | Yes (Track P) |
| **Counts toward `MasteryStatus::Durable` distinct contexts?** | **No** (`counts_as_distinct_sentence: false` excluded from `distinct_non_intro_contexts`) | **No** (Track L excluded from `MasteryState`) | **Yes** (`>= 2` distinct non-intro contexts, `>= 1` delayed) |
| **Alters Row 2 (`|G|`), Row 3 (`|V|`), or Row 5 (`|G ∪ V|`) denominators?** | **No** (`0` new LPs added; overlays existing `root: true` LPs) | **No** (`0` new LPs added; filters existing `V` LPs) | Defines edition supply over ratified `G ∪ V` |
| **Holdout eligible?** | **No** (`is_holdout: false` permanently) | **No** | Separate unseen holdout pool only |

**Day-1 learner journey composition:**
1. A brand-new learner starting from zero can enter either `SentenceProduction` (bootstrapping via the `14` staged Day-1 starter roots using their `intro` + zero-support `probe_atomic`, then unlocking multi-word sentences) OR `VocabStandalone` (drilling isolated Day-1/unlocked vocabulary recall on Track L).
2. Completing `VocabStandalone` drills builds Track L lexical familiarity and surfaces difficult words for reinforcement, while `SentenceProduction` (starting from Day-1 `root: true` utterances and expanding along the acyclic witness order) remains the sole path to contextual `MasteryStatus::Durable` and edition progress.
3. Because `probe_atomic` carries `counts_as_distinct_sentence: false` and `repeats_intro_answer: true`, the reducer/mastery layer MUST tag `probe_atomic` observations with `counts_as_distinct_context = false` so a learner cannot reach `MasteryStatus::Durable` by repeating a single-word root without also demonstrating the word across its varied delayed sentences.

---

## 7. CLI, Web, and Sidecar UI Affordance Contracts

> **Opus / Fable UX Copy Gate (Mandatory):** All learner-facing labels, button captions, mode names, status descriptions, prompt headers, help text, and error messages for standalone vocab mode MUST be authored by an authorized Claude Opus/Fable UX role (`uxdesign-*`) and independently reviewed. The contracts below define strictly technical command names, JSON-RPC fields, state codes, and accessibility invariants.

### 7.1 CLI Surface (`kg play` / `kg-cli`)

- **Launch & in-session switching (technical tokens only):**
  - Startup flag: `kg play --mode <sentence|vocab|mixed>` (default: `sentence`, preserving full backwards compatibility with all existing CLI tests).
  - In-session commands: `:mode vocab`, `:mode sentence`, `:mode mixed` alongside existing `:hint`, `:giveup`, `:challenge`, `:next`, `:quit`.
- **Accessibility & determinism (`CLI-01..24`):**
  - Full `kg-input` romaji-to-kana conversion; in `--linear` / `KG_UI=linear` mode, preserves `CLI-08` kana confirmation on empty Enter before grading.
  - Zero ANSI escape bytes and zero Braille spinners under `--linear`, `NO_COLOR`, `TERM=dumb`, or non-TTY stdout (`CLI-06`, `CLI-10`).
  - Clean immediate exit on `:quit` or `EOF` with state flushed and zero forced extra items (`acceptance-gates.md` §4).
  - Status/feedback rendered using color-independent role prefixes mapped from technical codes (never color-only or symbol-only signaling).

### 7.2 JSON-RPC 2.0 Surface (`kg-rpc` / `kg serve`)

- **Protocol invariants:** Strict JSON-RPC 2.0 (`jsonrpc: "2.0"`), `MutationParams { request_id, session_rev }` on every mutating call, `SESSION_REV_CONFLICT` (`-32001`), `IDEMPOTENCY_CONFLICT` (`-32002`), and `rubric_points: 0` while `edition_id == "unratified"`.
- **Method contract:**
  - `session.set_mode` *(new mutating method)*: params `{ request_id, session_rev, session_id, activity_mode: "sentence_production" | "vocab_standalone" | "mixed_interleaved" }` -> returns updated `View` with echoed `request_id` and incremented `session_rev`.
  - `session.next`, `attempt.apply`, `attempt.submit`, `session.hint`, `session.give_up`, `session.resume`, `feedback.submit`: unchanged method names; responses include `activity_mode`, `activity_channel`, and (when in `vocab_standalone`) `vocab_quiz_kind` + collapsed gap `collapsed_partial: "___"` without leaking answers.
  - `profile.summary` *(read-only)*: returns disjoint contextual counters (`completed_attempts`, `first_attempt_clean_count`) alongside standalone vocab counters (`vocab_standalone_completed_count`, `vocab_standalone_unaided_count`, `vocab_due_count`).
- **Technical feedback codes (mapped to Opus-authored labels by UI packs):**
  `VOCAB_MODE_ACTIVE`, `VOCAB_RECALL_CORRECT`, `VOCAB_RECALL_ERROR`, `VOCAB_CONFUSABLE_NEAR_MISS`, `VOCAB_ASSISTED_COMPLETE`, `VOCAB_ABSTAIN_CHALLENGED`, `VOCAB_NO_ELIGIBLE_ITEMS`.

### 7.3 Web Component & Jetski Sidecar (`web/kg-play.js` & `sidecar/sidecars/kotogram/kg-play.js`)

- **Byte-identical parity (`SC-05`):** Any future implementation of the standalone vocab UI affordance in `web/kg-play.js` MUST remain byte-identical with `sidecar/sidecars/kotogram/kg-play.js` and adhere to the sandboxed `sidecar.json` policy (zero network egress, local loopback RPC bridge only).
- **UI affordance contract (`WEB-01..20`, `SC-01..08`):**
  - Explicit keyboard-accessible mode switcher control (roving `tabindex` / radiogroup with ARIA `aria-checked` state, switchable without mouse) letting the learner toggle between contextual sentences, standalone vocab, and mixed mode at any safe boundary.
  - Clear visual and screen-reader distinction (`aria-live="polite"` status announcement using Opus-authored labels) between **Contextual Sentence** turns and **Standalone Vocab** turns so learners always know which mastery track an item updates.
  - Input field supports both native OS Japanese IME (`compositionstart`/`compositionupdate`/`compositionend`, zero grading during active composition) and built-in `kg-input` romaji conversion.
  - Strictly zero pre-close leakage into DOM text, `data-*` attributes, `aria-label`, `title`, console logs, or RPC payloads.

---

## 8. Acceptance & Verification Gates Before Enabling in Production

Before flipping standalone vocab mode from specification to shipped implementation (separate from `rubric_points: 0` dev preview):
1. **Contract & reducer tests (`kg-contracts`, `kg-core`, `kg-store`):** Round-trip serde, idempotency replay, `SESSION_REV_CONFLICT`, and zero-leak serialization assertions across all `VocabStandalone` states (zero edits to any of the 6 frozen tests).
2. **Scheduler & anti-laundering tests (`kg-schedule`):** Property tests proving `0` Track P mutations from `VocabStandaloneRecall`, `0` `MasteryStatus::Durable` promotions without contextual sentences, separate Track P vs Track L offline log-loss/Brier reporting, and `D_7,total` budget + `n_new_cap` enforcement.
3. **Graph & denominator invariants (`kg-graph`, `kg-corpus`):** Zero changes to `|G|`, `|V|`, `|G ∪ V|`, and zero `VocabStandalone` items admitted as `LpGraph.prompts` graduation witnesses.
4. **Opus UX copy & a11y sign-off:** Independent review of all Opus/Fable-authored mode labels/copy plus `CLI-01..24`, `WEB-01..20`, and `SC-01..08` verification (including `SC-05` byte-identical parity).
5. **Efficacy honesty:** Any claim that adding standalone vocab practice accelerates delayed contextual sentence production requires preregistered comparative evidence under `docs/spec/human-study-prereg.md` (not simulated traces or Track L flashcard accuracy).
