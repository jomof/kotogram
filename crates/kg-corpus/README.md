# `kg-corpus`

Sentence selection, strict relaxation, privacy-safe generation ticketing,
immutable versioned corpus snapshots, mutable staging/promotion queues, the
evaluation holdout wall, and Row 2 (`G`) grammar / Row 3 (`V`) vocabulary
obligation validation for Kotogram. Start at `CorpusService` (or
`grammar_obligations::GrammarObligationsManifest` /
`obligations::VocabObligationsManifest` for obligation manifests).

This crate does not call LLMs, manage Git LFS, expose a CLI, or author
learner-facing Japanese prose. Keeping generation and authoring outside
`kg-corpus` keeps selection deterministic, pure-Rust, and free of hidden
wall-clock reads. Atomic JSON persistence for corpus state lives in the
explicit `persistence` module so callers opt into filesystem I/O only at
process boundaries.

## How it works

Live serving reads only from an immutable `CorpusSnapshot`. Pending drafts,
rejections, and pre-promotion approvals live in the separate mutable
`StagingQueue`; only `CorpusService::promote_staged` publishes an incremented
snapshot version with a fresh SHA-256 digest.

`CorpusService::select_or_request` enforces hard invariants first (anchor LP
coverage, `HoldoutWall`, `LinguisticValidity::VerifiedValid`, promotable data
rights, verified UTF-8 `SpanProof`, register/stance/length constraints, and
fail-closed prerequisite checks where `forbidden_untaught` overrides
`allowed_support` and `optional_weighted_due`). Among hard-valid candidates,
relaxation proceeds strictly in order:

1. Novel candidate matching at least one `optional_weighted_due` LP.
2. Novel candidate relaxing optional due coverage (`OptionalDueRelaxed`).
3. Seen candidate with lowest exposure count and oldest turn (`NoveltyRelaxed`
   or `OptionalDueAndNoveltyRelaxed`).

When zero hard-valid candidates exist, `select_or_request` enqueues or
deduplicates a `GenerationTicket` keyed solely on `CanonicalNeed` (no learner
IDs, `novelty_history`, or due weights) and immediately searches for a
non-blocking fallback lesson that still satisfies every hard invariant.

## Separation of concerns

- **Scheduling and SRS state** belong in the scheduler crate; `kg-corpus` consumes
  precomputed `WeightedDueLp` and `NoveltyHistory` values without mutating them.
- **Draft generation and human/Opus authoring** belong to asynchronous workers
  that poll `TicketQueue` and submit `DraftCandidate` records to `StagingQueue`.
- **External dataset licensing and clearance** live in
  [`docs/data-cards`](../../docs/data-cards/README.md).
- **Row 2 (`G`) and Row 3 (`V`) obligation manifests and JSON Schemas** live
  in [`data/obligations`](../../data/obligations/README.md);
  `grammar_obligations` and `obligations` validate the
  `kotogram-grammar-obligations/v1` and `kotogram-vocab-obligations/v1`
  contracts without bundling third-party corpus payloads or dictionary glosses.
- **Shared wire DTOs** live in `kg-contracts`; `contracts` bridges
  `CanonicalNeed`, `GenerationTicket`, `Formality`, `RelaxationApplied`, and
  `TicketStatus` without hiding schema differences.

## You should know

- `DeploymentMode::ProductionServe` treats an empty live snapshot as
  `SelectionOutcome::MisconfiguredZeroContent` instead of emitting runtime
  tickets or signaling a healthy no-idle state. Use
  `DeploymentMode::BootstrapGrowth` when populating a starter pack from zero.
- `SnapshotPolicy::ProductionOnly` blocks `ContentOrigin::SymbolicFixture` and
  `DataRightsTag::SymbolicFixtureOnly` so technical test fixtures cannot earn
  coverage or enter production snapshots.
- `DataRightsTag::RestrictedQuarantine` is rejected under every snapshot policy.
- `HoldoutWall` checks both `SentenceId` and whitespace-normalized `ContentHash`
  so renaming or re-spacing a holdout prompt cannot bypass segregation.
