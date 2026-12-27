# Legacy Dispositions

Repository-tracked `kotogram-legacy-dispositions/v1` manifests that record per-file Row 1
accounting against the fixed `1,374` legacy YAML grammar denominator, pinned to independent review
verdicts and SHA-256 digests.

This directory deliberately stores neither legacy YAML prose (examples, writeups, or executable
matchers) nor self-certified rubric scores. Scorecard credit comes only from `kg audit --evidence`
evaluating independently signed `kotogram-evidence-bundle/v1` inputs constructed from these
manifests.

## Contracts

- **`kotogram-legacy-dispositions/v1` (`data/dispositions/<batch>.json`):** Each file entry pins
  exact `file`, `rel_path`, lowercase 64-hex `sha256`, `jlpt`, `disposition` (`imported`,
  `split_imported`, `merged_into`, or approved exclusion), `status` (`accepted` or `quarantined`),
  `descendant_lp_ids`, `author_ids`, `reviewer_id`, `review_verdicts_sha256`,
  `source_rights_notes`, and `merge_locks`.
- **Fixed denominator (`1,374`):** Matches `LEGACY_YAML_DENOMINATOR` in `kg-contracts`. Both
  `summary.denominator` and `summary.required_import_total` remain anchored to this denominator
  unless an independently approved exclusion reduces `required_import_total`.
- **`Row1DispositionEvidence` mapping (`kg-contracts`):** `summary` exposes the exact counters
  consumed by `evaluate_evidence_bundles` (`audited_dispositions`, `quarantined`,
  `excluded_approved`, `required_import_total`, `strict_imported_complete`, `split_sources_total`,
  `split_sources_complete`). `reviewer_id` must stay disjoint from `author_ids`.
- **Companion staged content (`data/staged/<batch>/`):** Holds the strictly accepted subset in two
  paired files:
  - `lp-graph.json` (`kotogram-lp/v1`, deserialized by `LpGraph` in `kg-graph`): structural LP
    nodes and prompt stubs only, with `edition_id: "unratified"`, `edition_digest: null`,
    `intro_spec.status: "draft"`, and prompt `status: "draft"`.
  - `content.json` (`kotogram-staged-content/v1`): review-filtered Opus-authored introductions,
    sentences, slots, alternatives, near misses, and metadata (`edition: "unratified"`,
    `rubric_eligible: false`) with zero prose edits (`prose_characters_edited: 0`), pinned by
    canonical SHA-256. Batches with a post-staging mechanical LP-ID migration set
    `provenance.verbatim_filter_only: false` and record it under
    `provenance.renyou_stem_migration`.

## Separation of concerns

- **Legacy source files** stay outside the repository under `kotogram.hold/`; only metadata and
  SHA-256 digests appear here.
- **External corpus and dictionary rights** belong in
  [`docs/data-cards`](../../docs/data-cards/README.md).
- **Autonomous legacy-triage rules, waiver precedents, and escalation criteria** belong in
  [`docs/spec/legacy-triage-governance.md`](../../docs/spec/legacy-triage-governance.md).
- **Staged structural graphs and learner prose** belong in `data/staged/<batch>/`, never inside a
  disposition manifest.
- **Runtime learner state (`.redb`) and signed evidence bundles** never belong in this directory.

## You should know

- **`strict_imported_complete` stays `0` while unratified:** Accepted dispositions count toward
  `audited_dispositions` (the `3.5`-point Row 1 term), while `strict_imported_complete` and
  `split_sources_complete` remain `0` until staged LPs clear human native-Japanese review, edition
  ratification, and zero-gloss reachability.
- **Quarantined files hold `0` disposition credit:** A file whose disposition rationale passes
  review still stays `quarantined` (excluded from `audited_dispositions` and from
  `data/staged/<batch>/`) while any descendant LP carries an open hold (such as
  `human_native_check`) or any unauthored `owed_descendant_lp_ids` entry remains.
- **`kotogram-lp/v1` omits learner prose by design:** `LpGraph`, `IntroSpec`, and `PromptRecord`
  carry no learner-facing prose, sentence-level register tags (`kenjougo_i`, `kenjougo_ii`,
  `sonkeigo`), or `rubric_eligible` field (`rubric_eligible` is computed on `GraphAuditReport` and
  `LpRef`). Consumers that need prose or sentence-level register resolve `intro_spec.content_ref`
  into the sibling `content.json`.
- **Legacy splits use `lineage.origin: "derived_legacy"`:** `kg-graph` rejects
  `LineageOrigin::SplitFrom` unless every entry in `lineage.parents` is an `LpId` present in
  `graph.nodes`. Because legacy YAML files are not `LpNode`s, descendants of `split_imported`
  sources emit `origin: "derived_legacy"` with empty `parents` and record
  `disposition: "split_imported"` alongside `legacy_sha256` in `source_provenance`.
- **Match filenames by exact UTF-8 bytes plus SHA-256:** Do not Unicode-normalize legacy filenames;
  the legacy set includes distinct wave dashes (`U+FF5E` vs `U+301C`) and malformed names lacking a
  closing parenthesis.
- **Enforce `merge_locks` across batches:** Entries with a `merge_locks` record bind a duplicate
  legacy file in a later batch by exact batch number and SHA-256. Deviating from the locked
  disposition requires sending both files back to review.
- **`lp:morph.renyou.conjunctive` is clause-linking only in staged packs:** Across staged batches,
  verb stems before attached endings (`ます`, `たい`, `そう`, `方`, `よう`, `にくい`, etc.) carry
  `lp:morph.renyou.stem.godan` or `lp:morph.renyou.stem.ichidan` (irregular `し`/`き` drop the tag
  while keeping `lp:morph.irreg-{suru,kuru}.core`, and `ござい` carries `lp:exc.gozaru.defective`),
  leaving `lp:morph.renyou.conjunctive` solely on `、` clause-linking (`連用中止形`) slots. Original
  `rules` and string-typed `id_crosswalk` stay verbatim from the reviewed source pack; post-staging
  mechanical LP-ID migrations (`renyou_stem_migration`, `id_drift_reconciliation`) set
  `provenance.verbatim_filter_only: false` while maintaining `prose_characters_edited: 0`.
- **Multi-LP legacy coverage (`other_lps_covering_part`):** When one legacy file spans multiple
  distinct LPs already staged across packs (such as `に` or `でできる`), the disposition records the
  additional covering LP IDs in `other_lps_covering_part` and requires every listed target to exist
  in committed `data/staged/` graphs before accepting the file.

## Staged batches

Run `kg audit --dispositions-dir data/dispositions` to inspect live combined counts and SHA-256
digests across all committed `batch*.json` manifests. Combined across `batch0.json`–`batch9.json`:
`250` legacy files dispositioned (`212/1,374` audited, `38` quarantined, `1` approved exclusion ->
`required_import_total: 1,373`, `strict_imported_complete: 0`, `47` split sources; `0.54/5.00` Row 1
preview when independently verified).

- **`batch0.json`–`batch4.json`** (`data/staged/batch0/`–`batch4/`): `125` legacy files (`112`
  accepted, `13` quarantined, `1` approved exclusion on `い-Adjective[stem]` in `batch1.json`), with
  Batch 1 `Verb[えば]` resolved against `data/staged/morph-bridge/` and Batch 2 `です` resolved
  against `data/staged/starter/` and `data/staged/batch8/` (`lp:morph.na-adj.predicative`).
- **`batch5.json`–`batch9.json`** (`data/staged/batch5/`–`batch9/`): `125` legacy files staged under
  strict Option A and Principal Ruling D13 (`100` accepted: `24` in `batch5`, `18` in `batch6`, `18`
  in `batch7`, `20` in `batch8`, `20` in `batch9`; `25` honestly quarantined for open defects,
  holds, or unauthored `owed_descendant_lp_ids`). In `batch6.json`, `だって (because・since).yaml`
  clears `lp:gram.datte.even` against `data/staged/batch7/lp-graph.json` while `lp:disc.datte.excuse`
  awaits follow-on mechanical staging into `data/staged/batch6/`; in `batch7.json`,
  `だって (but, however).yaml` is reclassified `merged_into:lp:disc.datte.excuse` (`merged_into_graph_ref:
  null` until that staging pass) with `lp:gram.datte.echo-disbelief` kept standalone pending `D-7`;
  in `batch8.json`, `何でも (anything・everything).yaml` records `in_legacy_table: true` and the D13
  `'everything'` waiver while remaining quarantined until Batch 6 v2 closes `D-7` on
  `lp:gram.demo.any-at-all`. Review-accepted descendants of quarantined files stay preserved under
  `quarantined_file_lps` in `content.json` and excluded from `lp-graph.json`.
