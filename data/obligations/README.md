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

## Row 2 Grammar Obligations

Repository-tracked `kotogram-grammar-obligations/v1` schema and staging manifest
for Kotogram Scorecard Row 2 (`G`, `12.00` pts). Validated by the
`grammar_obligations` module in `kg-corpus`, it mirrors the Row 3 MIT firewall
and fail-closed edition guards while pinning equal-band stratification,
morphology-skeleton coverage, and legacy grammar crosswalk accountability.

- **`grammar-v1.schema.json`:** JSON Schema Draft 2020-12 mirror of
  `GrammarObligationsManifest` (`additionalProperties: false` on every object).
  Raw JSON parsing reuses the Row 3 payload scanner and adds guards against
  legacy grammar fields (`learn_before`, `competing_grammar`,
  `matcher_enforce_examples`, `writeup`), Irodori dump keys, and binary
  gender-stereotype keys (`speaker_gender`, `male_only`, `female_only`).
- **`grammar-v1.json`:** Canonical `kotogram-grammar-obligations/v1` manifest.
  It stays `edition_status: "unratified"`, `edition_digest: null`, and
  `rubric_eligible: false` with empty `obligations` until ID reconciliation,
  morphology/crosswalk closure, and principal ratification finish. The
  non-scoring `staging_inventory_snapshot` block pins the SHA-256 digests and
  domain/kind/stratum totals of the committed `data/staged/*/lp-graph.json`
  packs separately from `stratum_counts` and `obligations` (`rubric_points: 0`).
- **Row 2 vs. Row 3 boundary:** Row 2 (`domain: "grammar"`) owns only 3-segment
  kebab-case `lp:gram.*` (`grammar`), `lp:morph.*` (`morphology_rule`),
  `lp:exc.*` (`lexical_exception`), `lp:reg.*` (`register_choice`), and
  `lp:disc.*` (`discourse`). Row 3 prefixes (`lp:lex.*`, `lp:colloc.*`,
  `lp:orth.*`), two-segment IDs missing a sense slug, `ext:` scaffolds, and
  prefix/kind mismatches are rejected.
- **Equal-band 6-subgate stratification (`equal-band-macro-v1`):** Every active
  entry maps to one of six pairwise-disjoint strata (`n5`, `n4`, `n3`, `n2`,
  `n1`, `cross_extra`), corresponding to `row2_grammar_{n5,n4,n3,n2,n1}` and
  `row2_grammar_cross_extra` in `kg-contracts` (`6 * 200 cp = 1200 cp`). Bands
  `cross` and `unbanded` map to `cross_extra`; `unestimated` is rejected in
  ratified editions. Pending blind-sample audits (`<= 1%` defect cap) emit
  `pending_blind_sample_audit` (`<= 99`).
- **Morphology skeleton & legacy crosswalk accountability:** The `262`-ID
  morphology skeleton splits into `256` Row 2 (`grammar`) IDs (`346` unique
  `morph:*` cells) and `6` Row 3 (`vocab`, `lp:orth.*`) IDs (`6` cells); the
  `6` orthography IDs stay excluded from Row 2 to prevent double-counting.
  Entries link back to `docs/spec/morphology-grid.md` cells via
  `morphology_refs` and to source skeleton IDs via `morph_skeleton_lp_id`
  (which accepts 2- and 4-segment source IDs as provenance while canonical
  `lp_id` enforces 3 segments). `legacy_crosswalk` pins the fixed `1,374`
  legacy YAML denominator (`825` grammar, `434` hybrid, `115` vocab) and
  committed `data/dispositions` batch references.
