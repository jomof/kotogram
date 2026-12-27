# Kotogram Typed Learning Point (LP) Schema & Teachability Specification

- **Schema version:** `kotogram-lp/v1` (companion prompt stub: `kotogram-prompt/v1`, teachability report: `kotogram-teachability/v1`)
- **Status:** Draft v1 (engineering & curriculum specification — **edition `G ∪ V` unratified**)
- **Owner:** Curriculum Designer (`crates/kg-graph/`, `docs/spec/lp-schema.md`, `docs/spec/morphology-grid.md`)
- **Authorship rule:** This specification contains **zero learner-facing Japanese prose**, explanations, quiz prompts, or example sentences. All concrete schema instances below are explicitly marked `symbolic_fixture` (`rubric_points: 0`). Learner-facing prose referenced by `intro_spec` or prompt artifacts may be authored exclusively by authorized Claude Opus / Fable roles and approved by an independent reviewer.

---

## 1. Premises Challenged & Design Resolutions

Before freezing the schema and solver contract, nine implicit or imprecise assumptions in the brief, shared plan, and legacy data were examined and resolved:

1. **Flat register enum collapses orthogonal axes (updated per Principal Ruling D11, 2026-12-27).** The plan originally listed `casual | polite | formal | written | kenjougo | sonkeigo` as a single axis, and legacy YAML mixes `teineigo (polite)` with `formal` and a binary learner-identity tag `speaker_gender: female`. In Japanese, **addressee politeness** (`plain` vs `desu/masu` vs `gozaimasu`), **formality/medium** (`intimate`..`literary_written`), **referent honorification** (`none` vs `sonkeigo` vs `kenjougo_i`/`ii` vs `bikago`), **speaker stance**, and **gender-indexed sociolinguistic register** are orthogonal (e.g., plain + `sonkeigo` co-occur, as do polite + non-honorific). Section 3.7 models these axes separately — omitting any binary `speaker_gender` learner-identity gate while explicitly teaching real Japanese gendered/gender-indexed speech distinctions as sociolinguistic register and speaker-stance pragmatics, graded neutrally unless a prompt specifies a persona or register.
2. **Zero-anaphora is not a pronoun variant.** Collapsing subject omission (pro-drop) with overt first-person pronoun selection (`私` vs `僕`) conflates a discourse/syntactic omission choice with a lexical/stance choice that has opposite L2 error transfer (over-production of overt pronouns). Zero-anaphora is a separate `discourse` LP.
3. **Single fixed-point admission misses scaffold-only traps.** Merging scaffolded admission and unscaffolded admission into one monotone set `A` lets an LP whose *only* prompt relies on scaffolding enter `A` and unlock dependents indefinitely. Section 5 splits teachability into **two coupled monotone phases**: Phase 1 LFP (`B`, bootstrapped/introducible) and Phase 2 GFP-over-`B` (`U`, unscaffolded graduation), with an optional `StrictAcyclic` LFP mode (`U_strict`) and explicit reporting of mutual-bootstrap clusters.
4. **Empty `prereqs` cannot silently mint roots.** If a non-root LP with `prereqs: []` and a zero-support prompt were accepted from `∅`, an orphan LP or a graph with zero declared roots would pass silently. Non-root LPs must be anchored via a non-empty satisfied prerequisite bundle or a non-empty prompt support/scaffold; starter LPs must declare `root` explicitly.
5. **Holdout and draft prompts must not count toward teachability.** Only prompts with `status == approved`, `is_holdout == false`, and `role ∈ {immediate_probe, delayed_review}` can witness independent production. Counting holdout prompts violates the holdout wall; counting `intro_only` prompts counts passive exposure as production.
6. **"SCC with an escape edge" requires hyperedge (AND/OR) semantics, not plain graph semantics.** An SCC `{A, B}` with `A: [[B], [R]]` (OR-escape to satisfied `R`) IS satisfiable, whereas `A: [[B, R]]` (AND with `R`) is NOT despite having an edge from outside the SCC. Likewise, a downstream cycle `{C, D}` with `C: [[D], [A]]` where `{A, B}` is dead should be classified `BlockedByUpstream` rather than blamed as an independent root-cause cycle, whereas `C: [[D, A]]` *is* an independent root-cause cycle. Cycles can also be purely `prompt_support` or `mixed` (prereq + prompt).
7. **Static starvation check ≠ dynamic scheduler proof.** A static graph solver cannot prove the live FSRS scheduler will not starve a rare-tail LP under forgetting, lapses, and review-debt damping. `kg-graph` provides a **static bounded-frontier policy simulation** (comparing unreserved greedy utility ordering against fair-reserved tail scheduling) plus structural bottleneck metrics; dynamic proof belongs to `kg-sim`.
8. **Scorecard Row 5 formula typo & empty-set guard.** The scorecard prints `5 × (reachable_unscaffolded_lps / |G ∪ V|)` while specifying `Macro 50% G : 50% V`. `kg-graph` emits exact numerator/denominator counts partitioned by `domain` (`grammar` vs `vocab`) and computes the macro ratio `0.5 * (u_g / n_g) + 0.5 * (u_v / n_v)` as `None` (`unmeasured`) whenever `n_g == 0` or `n_v == 0` — never dividing by zero or emitting rubric points directly.
9. **Legacy YAML pitfalls observed (read-only) & standalone crate hygiene.**
   - Legacy `learn_before` mixes example-specific vocabulary with grammar prerequisites; it is untrusted triage input only.
   - Legacy `competing_grammar` mixes genuinely valid overlapping alternates with invalid forms; `kotogram-prompt/v1` separates `alternate_valid`, `contrast_near_miss`, and `negative_invalid`.
   - Legacy `matcher` strings are executable regex-like feature expressions (and can contain syntax defects such as unmatched delimiters); they are never executed verbatim and must be replaced by declarative span/lattice rules.
   - Root `.gitignore` currently omits `target/` and `Cargo.lock` (Python/TS carryover). Because `kg-graph` owns only `crates/kg-graph/`, `crates/kg-graph/Cargo.toml` is a standalone manifest without a `[workspace]` table (so it builds standalone today and joins a root workspace cleanly on merge), and no `target/` or `Cargo.lock` is committed.
   - `kg-graph` defines self-contained wire types aligned to `kg-contracts` (Section 6) so `integrator` can swap newtypes in one place without blocking parallel work.

---

## 2. Governance, Identity, Editioning & Lineage

### 2.1 Immutable IDs
Every LP carries an immutable, globally unique identifier `id` that **never changes** when a slug, gloss, band, or utility score is edited.

- **Production format:** `lp:<ulid>` (26-char Crockford Base32 ULID, lowercase, e.g. `lp:01jfk9x2m4q7p8r0s1t2v3w4xy`).
- **Symbolic test-fixture format:** `lp:sym:<ascii_slug>` (e.g. `lp:sym:root_0`). Edition builders **MUST reject** any `lp:sym:*` ID or `fixture_origin == symbolic_fixture` when assembling a ratified edition.
- **Display/lookup `slug`:** Mutable, unique-within-edition ASCII/kebab-case technical key (e.g. `morph-godan-k-ta`, `prt-ni-passive-agent`). Slugs are for human engineers; graph edges, events, SRS state, and prompts reference `id` only.

### 2.2 Edition Envelope (`LpGraph`)
An edition is a frozen, immutable snapshot over `G ∪ V`:

| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `schema_version` | `string` | Must equal `"kotogram-lp/v1"`. |
| `edition_id` | `string` | SemVer tag (e.g. `"v1.0.0"`) or `"unratified-<tag>"`. |
| `edition_digest` | `string \| null` | SHA-256 hex digest over canonical sorted JSON of `nodes + external_scaffolds` (null while unratified). |
| `fixture_origin` | `enum` | `edition_content` or `symbolic_fixture`. `symbolic_fixture` earns `0` rubric points. |
| `external_scaffolds` | `set<ScaffoldId>` | Registered non-scored instructional scaffolds *outside* `G ∪ V` (never allowed in unscaffolded graduation prompts). |
| `nodes` | `map<LpId, LpNode>` | Canonical sorted map; key MUST equal `node.id`. |
| `prompts` | `map<PromptId, PromptRecord>` | Canonical sorted map; key MUST equal `prompt.id`. |

Future out-of-scope discoveries (proper names, archaic/historical forms, ultra-specialized jargon, regional dialects, transient neologisms) are logged in a separate Expansion Register rather than silently altering a ratified edition denominator.

### 2.3 Lineage & Conservative Evidence Migration
Every LP carries a `lineage` object recording immutable provenance:

```text
Lineage {
  origin: "created" | "split_from" | "merged_from" | "derived_legacy",
  parents: Vec<LpId>,                 // empty for created/derived_legacy; non-empty for split_from/merged_from
  status: "active" | "merged_into" | "retired",
  superseded_by: Vec<LpId>,           // empty while active; >=1 when merged_into or replaced
  retired_reason: Option<String>,     // required when status != active
  review_ticket: Option<String>,      // independent review reference (author != reviewer)
}
```

**Learner-evidence migration rules across edition upgrades:**
- **Split (`P -> C1, C2`):** Existing `unaided_correct` events on `P` do **NOT** automatically grant durable mastery on `C1` and `C2`. Prior events remain readable as weak `exposed_only` / prior-shrinkage signals unless re-matched against `C1`/`C2` span proofs on archived attempt payloads.
- **Merge (`A, B -> M`):** Retained evidence takes the conservative minimum (lower stability / higher uncertainty) unless both `A` and `B` independently satisfy `M`'s span proof.
- **Retire (`P -> ∅`):** Preserve historical events immutably for audit/replay; exclude `P` from active scheduling and the new edition denominator.
- **Scorecard denominator:** Any edition change updates `edition_digest` and marks prior scorecard snapshots `stale: true` until re-verified.

---

## 3. Complete Typed `LpNode` Schema

Vocabulary and grammar share **one** typed graph — there is no binary "vocab day vs. grammar day" partition.

### 3.1 Core Identity & Classification
| Field | Type | Required | Rules |
| :--- | :--- | :---: | :--- |
| `id` | `LpId` | yes | Immutable ID (Section 2.1). |
| `slug` | `string` | yes | Unique within edition; non-empty. |
| `edition` | `EditionId` | yes | Must match enclosing `LpGraph.edition_id`. |
| `domain` | `LpDomain` | yes | `grammar` \| `vocab`. Used for Scorecard Row 5 macro `50% G : 50% V`. |
| `kind` | `LpKind` | yes | See Section 3.2. |
| `band` | `Band` | yes | `n5` \| `n4` \| `n3` \| `n2` \| `n1` \| `cross` \| `unbanded`. |
| `is_tail` | `bool` | yes | Marks rare-tail / low-frequency required obligation for fairness audits. |
| `root` | `RootKind \| null` | no | `null` (normal LP), `atomic_utterance`, or `provided_scaffold`. |
| `allow_as_temp_scaffold` | `bool` | yes | Default `false`. Automatically permitted when `root == provided_scaffold`. Controls whether *other* LPs' prompts may scaffold this LP during Phase 1 admission. |
| `fixture_origin` | `FixtureOrigin` | yes | `edition_content` \| `symbolic_fixture`. |
| `morphology_refs` | `Vec<MorphCellId>` | no | Links to canonical cells in `docs/spec/morphology-grid.md` (e.g. `morph:godan_k:ta`). |
| `source_provenance` | `SourceProvenance \| null` | no | Legacy SHA-256 hash, disposition, data-card ref, license tag. |

### 3.2 `LpKind` & Single-LP vs. Separate-LP Rule
| `LpKind` | Default `domain` | Scope |
| :--- | :---: | :--- |
| `grammar` | `grammar` | Syntactic/semantic constructions, particles (per disambiguated role), clause linkers, modals, quantifiers. |
| `morphology_rule` | `grammar` | Productive inflectional/agglutinative rule cell or auxiliary-chain attachment (see `morphology-grid.md`). |
| `lexical_exception` | `grammar` | Irregular inflectional behavior or class-membership exception attached to specific lexeme(s) (e.g. `行く` `て/た`, `ある` neg, `くれる` imp, godan-r `-iru/-eru` traps). |
| `register_choice` | `grammar` | Explicit contrast along politeness, formality, referent honorification, or speaker stance. |
| `discourse` | `grammar` | Information structure, zero-anaphora, ellipsis, turn-taking/pragmatic routines, sentence-final particles. |
| `lexeme_sense` | `vocab` | Contemporary **lexeme × sense × reading/use** (never raw kanji spelling or productive inflection alone). |
| `collocation` | `vocab` | Semi-idiomatic lexical combination whose meaning or choice is not predictably compositional. |
| `orthography` | `vocab` | Distinct reading/script/homophone contrast when separately probed (e.g. `来る` stem readings `こ/き/く`, historical kana particles). |

**Decision rule (Single LP vs. Separate LPs):** Split two candidates into distinct LPs iff they involve **(a) an independent productive choice** and **(b) distinct error-transfer / cue conditions**. Keep as one LP (with `alternate_valid` lattice branches) when interchangeable in the prompted contrast.
- *Separate:* `godan-w` (`-う`, neg `-わ-`) vs `godan-t` vs `godan-r` (distinct stem rules even where `促音便` matches); `に` passive-agent vs `に` transfer-source; direct vs adversative passive; overt pronoun selection vs zero-anaphora; gender-indexed/stance-distinct first-person pronouns (`私` vs `わたくし` vs `僕` vs `俺` vs `あたし`) and sentence-final particles (`わ`, `ぞ`, `ぜ`, `かしら`) when sociolinguistic register or speaker stance differs; `ところを` narrative-timing vs apologetic-formula.
- *Single LP + orthogonal register LP:* Constructions that differ *only* in `plain` vs `polite` vs `formal` copula/predicate ending share one construction LP and compose with the register LP in the realization lattice.

### 3.3 `production_contrast`
Every LP is a **falsifiable hypothesis about a productive skill**:

```text
ProductionContrast {
  contrast_axis: "semantic" | "syntactic" | "morphological" | "pragmatic" | "register" | "lexical_sense" | "orthographic" | "discourse",
  target_choice_tag: String,          // concise non-learner machine/technical label
  default_or_distractor_tags: Vec<String>, // >= 1 competing choice the learner must reject/distinguish
  falsifiable_criterion: String,      // observable condition under which the hypothesis fails
}
```

*Invariant:* `target_choice_tag` and `falsifiable_criterion` are non-empty; `default_or_distractor_tags` has length `>= 1`.

### 3.4 `prereqs` (AND/OR DNF Bundles)
```text
PrereqBundle {
  bundle_id: String,                  // unique within the LP node
  required: BTreeSet<LpId>,           // non-empty AND-conjunction of hard prerequisites
  rationale_tag: Option<String>,      // e.g. "plain_entry" | "polite_entry" | "morph_stem"
}
```
- `prereqs: Vec<PrereqBundle>` is a **disjunction (OR)** of **conjunctions (AND)**: satisfied iff *at least one* bundle has every `id ∈ required` already admitted.
- `prereqs == []` means **no hard structural prerequisite** (must still satisfy the explicit-root anchoring gate in Section 5.2).
- `bundle.required == []` is a **schema error** (`EmptyPrereqBundle`) so an author cannot accidentally write `[[]]` to bypass all prerequisites.
- Example-sentence vocabulary that is *not* structurally required by the construction does **NOT** belong in `prereqs`; it belongs in the individual prompt's `required_support`.

### 3.5 `soft_sequence` & `co_practice`
Strictly **advisory** — never block static teachability or grading:
- `soft_sequence: Vec<SoftSequenceHint>` (`{ target: LpId, weight: f64, reason_tag: String }`): suggests introducing `target` before `self` when feasible (consumed by scheduler/ranking tie-breakers, `0.0 < weight <= 1.0`).
- `co_practice: Vec<CoPracticeLink>` (`{ partner: LpId, mode: "interleave_contrast" | "paired_drill" | "compositional_chain", weight: f64 }`): pairs LPs that benefit from interleaved scheduling (e.g., `godan-k` with `行く`, `は` with `が`, transitive/intransitive pairs).

### 3.6 `confusables`
```text
ConfusableLink {
  target: LpId,
  relation: "near_synonym" | "false_friend" | "homophone" | "morphological_syncretism"
          | "particle_role_overlap" | "register_mismatch" | "transitivity_pair" | "l1_transfer",
  direction: "symmetric" | "unidirectional", // if unidirectional, self is easily confused with target
  interference_weight: f64,           // (0.0, 1.0], feeds scheduler interference penalty
  disambiguation_axis: String,        // technical tag distinguishing the two
}
```

### 3.7 `register_profile` (Orthogonal Sociolinguistic Register & Speaker-Stance Pragmatics — D11)
```text
RegisterProfile {
  addressee_politeness: "unmarked" | "plain" | "polite_desu_masu" | "hyperpolite_gozaimasu",
  formality_medium: "unmarked" | "intimate" | "casual" | "neutral" | "formal" | "literary_written",
  referent_honorification: "unmarked" | "none" | "sonkeigo" | "kenjougo_i" | "kenjougo_ii" | "bikago",
  speaker_stance: "unmarked" | "neutral" | "soft_empathic" | "brisk_casual"
                | "assertive_blunt" | "deferential" | "authoritative" | "playful",
  domain_setting: "unmarked" | "everyday" | "workplace" | "academic" | "service"
                | "broadcast" | "legal_official" | "fiction",
  region: "unmarked" | "standard" | "kansai" | { other: String },
  register_gating: "required_exact" | "required_min_politeness" | "flexible_alternate_meaning",
  nonstandard_colloquial: bool,       // e.g. ra-nuki (見れる), i-nuki (食べてる)
  sociolinguistic_tags: BTreeSet<String>, // sociolinguistic register & indexing tags (e.g. "masculine_indexed", "feminine_indexed", "gender_neutral", "persona_indexed", "generational_older", "formulaic")
}
```

**Sociolinguistic Register & Gender-Indexed Speech Policy (Principal Ruling D11, 2026-12-27):**
- **Teach real Japanese gender-indexed speech explicitly:** Real Japanese gendered/gender-indexed speech distinctions — including first-person pronouns (`私`, `わたくし`, `僕`, `俺`, `あたし`, `うち`, `自分`), sentence-final particles (`わ`, `ぞ`, `ぜ`, `の`, `かしら`), and gender-indexed lexical nuance — are taught explicitly as **sociolinguistic register and speaker-stance pragmatics**, never omitted or flattened behind "avoid gendered speech" guidance.
- **No binary learner-identity gate:** `RegisterProfile` MUST NOT contain `speaker_gender`, `male_only`, `female_only`, or any binary rule restricting forms by a learner's personal gender identity. Instead, forms are characterized orthogonally via `addressee_politeness`, `formality_medium`, `speaker_stance`, `region`, and `sociolinguistic_tags` (such as `masculine_indexed`, `feminine_indexed`, `gender_neutral`, `persona_indexed`, `generational_older`).
- **Neutral grading default:** Grading MUST remain neutral across valid interchangeable register/pronoun/particle realizations unless a prompt explicitly specifies a target persona, speaker stance, or sociolinguistic register. When a prompt does specify a persona or register (e.g., cuing a specific stance-marked pronoun or sentence-final particle), the lattice enforces that target register per `register_gating` and Section 3.9; otherwise interchangeable valid forms are accepted without penalizing the learner's identity (recording zero credit for any untested register LP).

### 3.8 `utility` (Uncertainty-Aware, Never a Naked Point Estimate)
```text
UtilityEstimate {
  point: f64,                         // normalized utility score (finite)
  lower: f64,                         // lower interval bound (lower <= point)
  upper: f64,                         // upper interval bound (point <= upper)
  confidence: f64,                    // e.g. 0.90 or 0.95; strictly in (0.0, 1.0]
  blend_tag: String,                  // e.g. "spoken70_written30_v1" or "symbolic_prior"
  provenance: Vec<UtilitySourceWeight>,
}

UtilitySourceWeight {
  source_id: String,                  // e.g. "cejc_v1", "bccwj_v1", "symbolic"
  data_card_ref: String,              // e.g. "docs/data-cards/cejc.md"
  weight: f64,                        // non-negative finite
  normalized_value: f64,              // finite within-source log-normalized score
  dispersion: Option<f64>,            // speaker/setting/genre dispersion in [0.0, 1.0]
}
```
*Invariant:* All floats finite; `lower <= point <= upper`; `0.0 < confidence <= 1.0`. Prerequisite fan-out (graph unlock value) is computed dynamically by the graph/scheduler rather than baked into `point` so it cannot go stale.

### 3.9 `evidence_rules` (Declarative Span & Lattice Rules)
```text
EvidenceRules {
  required_spans: Vec<SpanRequirement>,      // >= 1
  discontinuous_groups: Vec<DiscontinuousGroup>, // links separated spans (e.g. X...Y)
  lone_fragment_guard: bool,                 // MUST be true for relational particles/auxiliaries
  register_branch_lock: bool,                // if true, matching commits the prompt's register branch
  accepts_unseen_alt_abstain: bool,          // default true; routes to neutral abstain_unseen_alt
  allowed_evidence_outcomes: BTreeSet<EvidenceKind>, // subset of canonical 6-value enum
}

SpanRequirement {
  role: String,                              // e.g. "target_particle", "host_np", "wrapper_open", "wrapper_close"
  span_kind: "continuous" | "wrapper_clause" | "bound_morpheme",
  host_required: bool,                       // cannot be credited without bound host/dependent
  attachment_constraint: Option<String>,     // e.g. "plain_clause", "verb_renyoukei", "noun_or_na_adj"
}

DiscontinuousGroup {
  group_id: String,
  member_roles: Vec<String>,                 // >= 2 distinct roles from required_spans
  ordered: bool,                             // whether member_roles must appear in sequence
}
```

**Canonical `EvidenceKind` (aligned with `kg-contracts`):**
`unaided_correct` | `unaided_error` | `assisted_or_hint` | `exposed_only` | `unobserved` | `abstain_unseen_alt`.
- A later retry in the same prompt **MUST NEVER** overwrite or erase an `unaided_error`.
- When `register_gating == flexible_alternate_meaning`, producing a valid alternate register records `exposed_only` or `unobserved` (zero credit) for an untested target register LP, never `unaided_correct`.
- Legacy executable `matcher` strings are forbidden in `EvidenceRules`.

### 3.10 `intro_spec`
```text
IntroSpec {
  status: "missing" | "draft" | "approved" | "quarantined",
  intro_id: Option<String>,
  content_ref: Option<String>,        // path/digest to external audited artifact
  author_model_family: Option<"claude_opus" | "claude_fable" | "other_unapproved">,
  author_id: Option<String>,
  reviewer_id: Option<String>,
  distinct_intro_prompt_id: Option<PromptId>, // MUST NOT be a holdout prompt
}
```
An LP passes the solver's **intro gate** iff:
1. `status == approved`,
2. `intro_id` is non-empty,
3. `author_model_family ∈ {claude_opus, claude_fable}` (for `edition_content`; for `symbolic_fixture`, callers may still verify this gate explicitly via boolean flags in unit tests),
4. `author_id` and `reviewer_id` are both present, non-empty, and `author_id != reviewer_id`.

---

## 4. Companion Prompt Stub (`kotogram-prompt/v1`)

`kg-graph` does not store learner-facing prompt text; it consumes only the structural metadata needed to verify reachability and holdout isolation:

| Field | Type | Rules |
| :--- | :--- | :--- |
| `id` | `PromptId` | Immutable unique ID. |
| `target_lp` | `LpId` | The LP independently probed by this prompt. |
| `role` | `PromptRole` | `intro_only` \| `immediate_probe` \| `delayed_review` \| `holdout` \| `alternate_valid` \| `contrast_near_miss` \| `negative_invalid`. |
| `status` | `ApprovalStatus` | `draft` \| `approved` \| `quarantined` \| `rejected`. |
| `is_holdout` | `bool` | MUST be `true` when `role == holdout`. Excluded from teachability witnesses. |
| `required_support` | `BTreeSet<LpId>` | Non-target LPs required to realize this prompt. MUST NOT contain `target_lp`. |
| `scaffolded_support` | `BTreeSet<LpId>` | Subset of `required_support` temporarily supplied on screen as non-scored scaffolds. Each member must be in `scaffold_pool` (`root == provided_scaffold` or `allow_as_temp_scaffold == true`). |
| `external_scaffolds` | `BTreeSet<ScaffoldId>` | Subset of `LpGraph.external_scaffolds` temporarily supplied on screen (never allowed in unscaffolded graduation). |
| `scaffolds_target` | `bool` | If `true`, the target LP itself is supplied rather than independently produced; disqualified as a production witness. |

A prompt `p` is **unscaffolded** iff `!p.scaffolds_target && p.scaffolded_support.is_empty() && p.external_scaffolds.is_empty()`.
A prompt `p` is **production-eligible** iff `p.status == approved && !p.is_holdout && p.role ∈ {immediate_probe, delayed_review}`.

### 4.1 Plain Prompt Text (`prompt_en`, Principal Ruling D14, 2026-12-27)

The learner-facing text lives in each pack's `content.json` as `prompt_en`. Principal, on a riddle prompt for `水`: *"It's fine to say "water" or whatever needs to be translated."*

- **Say what to express.** A prompt MUST state in plain English what the learner has to translate or express. Naming the target English word is allowed and usually best.
- **No riddles.** A prompt MUST NOT hide basic vocabulary or grammar behind clues, descriptions or an elided verb. The prompt tests whether the learner can say it in Japanese, not whether they can guess what "it" is.
- **Speech acts count.** For set phrases, naming the everyday act (greet, thank, apologise, get someone's attention) is a plain statement of the meaning.
- **Context only where it matters.** Include a short situation only where politeness, speaker stance or nuance depends on it.

| Riddle or evasive (rejected) | Plain (accepted) |
| :--- | :--- |
| `Name what's in the glass. It's cold and clear.` | `Say "water".` |
| `… asks who drank it. Say politely that your friend did, using the verb.` | `… asks who drank it. Say politely that your friend drank it.` |

---

## 5. Two-Phase AND/OR Teachability Contract

Let `V` be the set of all LP IDs in `LpGraph.nodes`, and `S_pool = { v ∈ V | v.root == provided_scaffold ∨ v.allow_as_temp_scaffold }`.

### 5.1 Pre-Checks (Structural Integrity)
Before or alongside solving, validate per node and prompt:
- `MissingReference`: dangling `LpId` in `prereqs`, `target_lp`, `required_support`, `scaffolded_support`, or unregistered `ScaffoldId` in `external_scaffolds`.
- `EmptyPrereqBundle`: any `PrereqBundle.required` is empty.
- `TargetInRequiredSupport`: `p.target_lp ∈ p.required_support`.
- `ScaffoldNotInRequiredSupport`: `p.scaffolded_support ⊈ p.required_support`.
- `InvalidUtilityInterval`: non-finite float, `!(lower <= point <= upper)`, or `!(0.0 < confidence <= 1.0)`.
- `InvalidRootHasPrereqs`: `root == atomic_utterance` with non-empty `prereqs`.
- `MissingRoot`: `V ≠ ∅` and zero nodes declare `root ∈ {atomic_utterance, provided_scaffold}` (or zero nodes enter `B` in Phase 1).

### 5.2 Phase 1 — Monotone LFP Bootstrapped Set `B`
1. **Round 0 (atomic roots):** For each `v` with `v.root == atomic_utterance`, admit `v` to `B` iff `v.prereqs.is_empty()`, `v` passes the intro gate, and there exists a locally valid production-eligible prompt `p` targeting `v` with `p.required_support.is_empty() && p.scaffolded_support.is_empty() && p.external_scaffolds.is_empty()`.
2. **Round `k >= 1` (synchronous wave):** For each `v ∈ V \ B` with `v.root != atomic_utterance`, admit `v` to `B_next` iff:
   - `v` passes the intro gate;
   - either `v.prereqs.is_empty()` (`has_prereq = false`) or there exists a valid bundle `b ∈ v.prereqs` with `b.required ⊆ B` (`has_prereq = true`);
   - there exists a locally valid production-eligible prompt `p` targeting `v` such that every `r ∈ p.required_support` satisfies `r ∈ B ∨ (r ∈ p.scaffolded_support ∧ r ∈ S_pool)`;
   - **root-anchoring:** `has_prereq` ∨ (`p.required_support \ p.scaffolded_support ≠ ∅`) ∨ (`∃ s ∈ p.scaffolded_support` with `s.root == provided_scaffold`) ∨ `!p.external_scaffolds.is_empty()`. (A bare `allow_as_temp_scaffold` non-root cannot mint a disconnected island without a declared root or prerequisite.)
3. Set `B ← B ∪ B_next` and repeat until `B_next = ∅`.

### 5.3 Phase 2 — Unscaffolded Graduation `U ⊆ B`
- **`GraduationMode::AllowMutualBootstrap` (default):** Compute the **greatest fixed point** `U_gfp ⊆ B` retaining `v ∈ U` iff:
  - `v.prereqs.is_empty()` or some valid bundle `b ∈ v.prereqs` satisfies `b.required ⊆ U`; AND
  - there exists a locally valid, **unscaffolded**, production-eligible prompt `p` targeting `v` with `p.required_support ⊆ U`.
  - This accepts legitimate mutual bootstraps (e.g., `A` introduced with `B` scaffolded, `B` introduced unscaffolded with `A`, then `A` produced unscaffolded with `B`) while rejecting every permanent scaffold trap (no unscaffolded prompt, or unscaffolded prompt depending on a trapped/unreachable LP).
  - Separately compute `U_strict ⊆ U_gfp` (least fixed point) and emit any SCCs in `U_gfp \ U_strict` as `mutual_bootstrap_clusters` for explicit human audit.
- **`GraduationMode::StrictAcyclic`:** Sets `U = U_strict` (requires a strictly acyclic unscaffolded graduation order; mutual bootstraps are reported as `ScaffoldOnlyTrap`).
- Every `v ∈ B \ U` is emitted as `ScaffoldOnlyTrap` with an exact sub-reason (`no_unscaffolded_prompt`, `unscaffolded_prompt_needs_trapped_support`, `prereq_trapped_in_scaffold`, or `requires_mutual_bootstrap_under_strict_mode`).

### 5.4 Phase 3 — Exact Residual Blocker Diagnosis (`V \ B`)
1. Emit intrinsic local blockers for nodes in `V \ B` (`MissingIntro`, `MissingSupportPrompt`, `TargetScaffoldedOnly`, `HoldoutOnlyPrompts`, `DraftOnlyPrompts`, `DisallowedScaffold`, `UndeclaredRoot`, `InvalidAtomicRootNeedsSupport`, `ProvidedScaffoldNeverProduced`, plus structural defects).
2. Let `L ⊆ V \ B` be locally viable nodes. Compute the GFP `K ⊆ L` of nodes retaining at least one prereq bundle (if non-empty) and at least one locally valid prompt inside `B ∪ K`.
   - Every node in `L \ K` is transitively blocked by a local defect → `BlockedByUpstream` (citing minimal upstream blockers).
3. Run Tarjan's SCC over `K` using unsatisfied residual dependency edges (`prereq` and `prompt_support`).
   - Every **sink SCC** in `K` is a root-cause `UnsatisfiableAndOrCycle` (tagged `prereq | prompt_support | mixed`).
   - Every **non-sink SCC** `S` with `|S| >= 2` (or self-loop) is tested with `K \ S` temporarily assumed satisfied: if `S` *still* has no LFP admission into `B ∪ (K \ S)`, emit `UnsatisfiableAndOrCycle`; otherwise emit `BlockedByUpstream` (an OR-escape edge exists once upstream is fixed).
   - Every singleton non-self-loop SCC in `K` is `BlockedByUpstream`.

### 5.5 Witness Ordering & Independent Verification
When `U == V`, the solver emits a deterministic `WitnessOrder` consisting of `Introduce` steps (ordered by BFS wave and `LpId`) plus `GraduateUnscaffolded` steps (for any LP whose `Introduce` prompt used scaffolding). `verify_witness(&graph, &witness)` independently validates every step and closure invariant.

---

## 6. Contract Alignment with `kg-contracts`

To avoid blocking parallel development on `integrator`'s branch, `kg-graph` defines thin, serde-compatible types mapped 1:1 to `kg-contracts`:

| `kg-graph` type | Planned `kg-contracts` equivalent | Wire representation |
| :--- | :--- | :--- |
| `LpId(String)` | `kg_contracts::LpId` | transparent JSON string |
| `EditionId(String)` | `kg_contracts::EditionId` | transparent JSON string |
| `PromptId(String)` | `kg_contracts::PromptId` | transparent JSON string |
| `EvidenceKind` | `kg_contracts::EvidenceKind` | `snake_case` string enum (6 variants) |
| `ReachabilitySummary` | `kg_contracts::ScorecardRow` input | JSON counts (`grammar_total/unscaffolded`, `vocab_total/unscaffolded`, `macro_ratio`, `tail_total/unscaffolded`) |

---

## 7. Annotated `symbolic_fixture` Example (`rubric_points: 0`)

> **SYMBOLIC FIXTURE ONLY — `rubric_points: 0`.** Contains no learner-facing Japanese prose or real corpus content.

```json
{
  "schema_version": "kotogram-lp/v1",
  "edition_id": "unratified-sym-0",
  "edition_digest": null,
  "fixture_origin": "symbolic_fixture",
  "external_scaffolds": ["scaff:sym:frame_0"],
  "nodes": {
    "lp:sym:clause_wrapper_n1": {
      "id": "lp:sym:clause_wrapper_n1",
      "slug": "sym-discontinuous-wrapper",
      "edition": "unratified-sym-0",
      "domain": "grammar",
      "kind": "grammar",
      "band": "n1",
      "is_tail": true,
      "root": null,
      "allow_as_temp_scaffold": false,
      "fixture_origin": "symbolic_fixture",
      "morphology_refs": ["morph:copula:neg_plain"],
      "production_contrast": {
        "contrast_axis": "pragmatic",
        "target_choice_tag": "sym_emphatic_understatement_wrapper",
        "default_or_distractor_tags": ["sym_neutral_hedged_claim", "sym_deductive_certainty"],
        "falsifiable_criterion": "learner_omits_closing_negation_or_substitutes_hedged_claim_when_emphatic_slot_required"
      },
      "prereqs": [
        {
          "bundle_id": "plain_entry",
          "required": ["lp:sym:plain_clause", "lp:sym:neg_copula"],
          "rationale_tag": "structural_core"
        },
        {
          "bundle_id": "formal_entry",
          "required": ["lp:sym:formal_copula", "lp:sym:neg_copula"],
          "rationale_tag": "written_alt_entry"
        }
      ],
      "soft_sequence": [
        { "target": "lp:sym:concessive_temo", "weight": 0.6, "reason_tag": "compositional_transparency" }
      ],
      "co_practice": [
        { "partner": "lp:sym:neutral_hedged_claim", "mode": "interleave_contrast", "weight": 0.8 }
      ],
      "confusables": [
        {
          "target": "lp:sym:neutral_hedged_claim",
          "relation": "near_synonym",
          "direction": "symmetric",
          "interference_weight": 0.7,
          "disambiguation_axis": "assertion_strength"
        }
      ],
      "register_profile": {
        "addressee_politeness": "plain",
        "formality_medium": "formal",
        "referent_honorification": "none",
        "speaker_stance": "neutral",
        "domain_setting": "academic",
        "region": "standard",
        "register_gating": "required_exact",
        "nonstandard_colloquial": false,
        "sociolinguistic_tags": ["written_preference"]
      },
      "utility": {
        "point": 0.14,
        "lower": 0.08,
        "upper": 0.22,
        "confidence": 0.90,
        "blend_tag": "symbolic_prior",
        "provenance": [
          {
            "source_id": "symbolic",
            "data_card_ref": "none",
            "weight": 1.0,
            "normalized_value": 0.14,
            "dispersion": 0.45
          }
        ]
      },
      "evidence_rules": {
        "required_spans": [
          {
            "role": "wrapper_open",
            "span_kind": "wrapper_clause",
            "host_required": true,
            "attachment_constraint": "plain_clause"
          },
          {
            "role": "wrapper_close",
            "span_kind": "continuous",
            "host_required": true,
            "attachment_constraint": "negated_copula"
          }
        ],
        "discontinuous_groups": [
          {
            "group_id": "outer_frame",
            "member_roles": ["wrapper_open", "wrapper_close"],
            "ordered": true
          }
        ],
        "lone_fragment_guard": true,
        "register_branch_lock": true,
        "accepts_unseen_alt_abstain": true,
        "allowed_evidence_outcomes": [
          "unaided_correct",
          "unaided_error",
          "assisted_or_hint",
          "exposed_only",
          "unobserved",
          "abstain_unseen_alt"
        ]
      },
      "intro_spec": {
        "status": "approved",
        "intro_id": "intro:sym:clause_wrapper_n1",
        "content_ref": "fixture://symbolic/none",
        "author_model_family": "claude_opus",
        "author_id": "sym-author-1",
        "reviewer_id": "sym-reviewer-1",
        "distinct_intro_prompt_id": "prompt:sym:intro_1"
      },
      "lineage": {
        "origin": "created",
        "parents": [],
        "status": "active",
        "superseded_by": [],
        "retired_reason": null,
        "review_ticket": "sym-rev-0"
      },
      "source_provenance": null
    }
  },
  "prompts": {}
}
```
