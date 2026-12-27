# Row 3 Vocabulary Obligations

Repository-tracked `kotogram-vocab-obligations/v1` schema and staging manifest
for Kotogram Scorecard Row 3 (`V`, `12.00` pts). It defines the canonical
edition boundary, disjoint 5-subgate tier assignment contract, and external
source-rights references validated by `kg-corpus`.

This directory deliberately stores neither third-party corpus payloads (`JMdict`
XML/glosses, `CEJC`, `BCCWJ`, `JF Irodori`, `jawiki` text, or legacy YAML
examples) nor learner-facing Japanese prose. Keeping payloads outside Git lets
the repository remain MIT-licensed while referencing locally fetched sources by
SHA-256 and data card.

## Contracts

- **`vocab-v1.schema.json`:** JSON Schema Draft 2020-12 mirror of
  `VocabObligationsManifest` in `kg-corpus` (`obligations` module). Every object
  sets `additionalProperties: false`, and raw JSON loading rejects embedded
  payload keys and XML/YAML dump markers before deserialization.
- **`vocab-v1.json`:** Canonical `kotogram-vocab-obligations/v1` manifest. It
  stays `edition_status: "unratified"`, `edition_digest: null`, and
  `rubric_eligible: false` with empty `obligations` until LP ID reconciliation,
  frequency ingestion, and principal ratification finish. The non-scoring
  `staging_inventory_snapshot` block records SHA-256-pinned read-only inventory
  totals separately from `tier_counts` and `obligations` (`rubric_points: 0`).
- **Row 2 vs. Row 3 boundary:** Row 3 (`domain: "vocab"`) owns only `lp:lex.*`
  (`lexeme_sense`), `lp:colloc.*` (`collocation`), and `lp:orth.*`
  (`orthography`). `lp:disc.*` (`discourse`) and other grammar-domain prefixes
  (`lp:gram.*`, `lp:morph.*`, `lp:exc.*`, `lp:reg.*`) belong to Row 2 (`G`) and
  are rejected here.
- **Disjoint 5-subgate partition (`disjoint-v1`):** Every active entry in `V`
  maps to a single tier with `u_min = 0.01` (no silent cutoff) in strict
  precedence order:
  1. `unweighted_tail` (`row3_vocab_unweighted_tail`): bottom `ceil(20% * |V|)`
     by `(u_freq asc, lp_id asc)` plus every entry with `u_freq == u_min`.
  2. `idiom` (`row3_vocab_tier_idiom`): every remaining non-tail `collocation`.
  3. `core`, `mid`, `low` (`row3_vocab_tier_{core,mid,low}`): remaining non-tail
     non-collocation entries sorted by `(u_freq desc, lp_id asc)` and split by
     floored integer ratios `15 : 40 : 25` (sum `80`), matching the non-tail
     `[0, 15)`, `[15, 55)`, `[55, 80)` proportions of
     `docs/spec/frequency-ranking.md`.
- **MIT rights provenance:** Each entry in `frequency_provenance.source_data_cards`
  declares a repo-relative `docs/data-cards/<name>.md` reference, `license`,
  `distribution_mode` (`offline_reference_only` or `mit_distributable`),
  matching `mit_repo_redistributable`, and `clearance_status`. Only an explicit
  allowlist of MIT-compatible permissive SPDX identifiers may use
  `mit_distributable`; known restricted datasets (such as `edrdg-jmdict`,
  `ninjal-cejc`, and `ninjal-bccwj`) are blocked from `mit_distributable`.

## Separation of concerns

- **Validation logic and Rust types** live in
  [`crates/kg-corpus`](../../crates/kg-corpus/README.md) (`obligations` module).
- **Row 1 legacy grammar dispositions** live in
  [`data/dispositions`](../dispositions/README.md).
- **External dataset access, transform, and redistribution terms** live in
  [`docs/data-cards`](../../docs/data-cards/README.md).
- **Frequency utility math and sensitivity grids** belong in the corpus
  ingestion pipeline defined by `docs/spec/frequency-ranking.md`; raw derived
  frequency tables stay outside this MIT tree unless cleared.
- **Scorecard weights and hard-cap evaluation** live in `kg-contracts`; an
  unratified manifest emits `content_edition_unratified` (`<= 89`), incomplete
  tail coverage emits `unweighted_rare_tail_incomplete` (`<= 99`), and rights or
  payload breaches emit `unlicensed_content_in_repo` (`<= 59`).

## You should know

- **Step 3 ratios are over `80`, not `100`:** Removing `unweighted_tail` first
  leaves at most `80%` of `V` for `core`, `mid`, and `low` (fewer when non-tail
  `idiom` entries exist). Dividing by `15 + 40 + 25 = 80` reproduces the exact
  `15 / 40 / 25 / 20` split when `idiom == 0` and guarantees zero dropped items
  and zero overflow regardless of `idiom` share.
- **Rare collocations go to `unweighted_tail`, not `idiom`:** Step 1 runs before
  Step 2 so a low-frequency `lp:colloc.*` entry is never double-counted across
  two Row 3 subgates.
- **`unratified-*` edition IDs are unratified:** Both `"unratified"` and any
  `"unratified-<tag>"` require `edition_status: "unratified"`,
  `edition_digest: null`, and `rubric_eligible: false`.
