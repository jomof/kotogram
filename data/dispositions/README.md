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
digests across all committed `batch*.json` manifests. Combined across all `30` manifests
(`batch0.json`–`batch22.json`, `batch25.json`, `batch29.json`, `batch32.json`, `batch33.json`,
`batch38.json`, `batch39.json`, `batch46.json`): `750` legacy files dispositioned
(`742/1,374` audited, `8` quarantined, `1` approved exclusion -> `required_import_total: 1,373`,
`strict_imported_complete: 0`, `131` split sources; `1.89/5.00` Row 1 preview when independently
verified), paired with `39` staged packs (`1,007` raw / `989` unique LPs, `3,988` prompts).

- **`batch0.json`–`batch4.json`** (`data/staged/batch0/`–`batch4/`): `125` legacy files (`119`
  accepted, `6` quarantined, `1` approved exclusion on `い-Adjective[stem]` in `batch1.json`).
  Batch 1 `Verb[えば]` resolves against `data/staged/morph-bridge/`, Batch 2 (`25/25` accepted, `0`
  quarantined, `33` staged LPs / `132` prompts) resolves `です` against `starter` and `batch8`,
  `Verb[(ら)れる] (direct passive)` against `starter` and `batch16`, `ばかり` (`+4` LPs,
  `renyou.stem`-migrated) against `batch13` (`lp:gram.ta-bakari.just-did`),
  `Verb[(ら)れる] (potential)` (`+2` LPs, `renyou.stem`-migrated) against `batch16` and `batch17`
  (`lp:morph.irreg-suru.potential-dekiru`), and `限り` (`+3` LPs, `renyou.stem`-migrated) against
  `batch29` and `batch32` (`lp:gram.kagiri.limited-to`), and Batch 3 (`21` accepted, `4`
  quarantined, `29` staged LPs / `116` prompts) includes promoted `Verb[よう]` (against the
  `morph-bridge` volitional addon), `に (adverbializer)` (against `batch22` `lp:gram.ni.purpose`),
  and `も〜ば〜も` (against `batch2`, `batch29`, and `batch46`).
- **`batch5.json`–`batch9.json`** (`data/staged/batch5/`–`batch9/`): `125` legacy files (`123`
  accepted: `25` in `batch5`, `25` in `batch6`, `25` in `batch7`, `25` in `batch8`, `23` in
  `batch9`; `2` `する` files quarantined in `batch9` on external `owed_descendant_lp_ids`). Batch 5
  `[な-Adjective]に` resolves against `data/staged/batch3/lp-graph.json`
  (`lp:morph.na-adj.adverbial-ni`). `batch6.json` (`28` LPs) stages `lp:disc.datte.excuse` and
  `lp:gram.demo.any-at-all` (clearing `だって (because・since).yaml` against
  `data/staged/batch7/lp-graph.json`); `batch7.json` (`25` file-descendant LPs plus standalone
  `lp:gram.datte.echo-disbelief` = `26` staged LPs) pins `だって (but, however).yaml`
  `merged_into_graph_ref` to `data/staged/batch6/lp-graph.json` and co-stages `Verb[ておく・とく]`
  (`lp:morph.contraction.teku-toku`) alongside Batch 8 `lp:gram.te-oku.preparatory`; `batch8.json`
  (`24` LPs) accepts `何でも (anything・everything).yaml` against `data/staged/batch6/lp-graph.json`
  (`lp:gram.demo.any-at-all`, preserving the D13 `'everything'` waiver); `batch9.json` (`23` LPs)
  accepts `代わりに (instead of・in exchange for).yaml` under D13 §2.2 `DEC-1` (concurred by
  `review-b9-fixes`), preserves the two accepted `する` descendants under `quarantined_file_lps` in
  `content.json` (excluded from `lp-graph.json`), and normalizes `lp:gram.sai.on-the-occasion` to
  `lp:gram.sai-ni.when-formal` under D13 §2.5.
- **`batch10.json`, `batch11.json`, `batch22.json`, `batch29.json`, `batch38.json`,
  `batch46.json`**: `150` legacy files (`25/25` accepted in every batch, `0` quarantined; `182`
  staged LPs / `728` prompts) staged under cross-family D13 independent review with all `24`
  concurred D13 §2.2 waivers (`38` table rows) countersigned by `kg-head-3`
  (`decision: "approved_d13_consensus"`). Batch 46 `の中で (in, among, within).yaml` resolves
  against co-staged `data/staged/batch38/lp-graph.json` (`lp:gram.no-naka-de.within`).
- **`batch19.json`, `batch20.json`, `batch39.json`**: `75` legacy files (`25/25` accepted in every
  batch, `0` quarantined; `93` staged LPs / `372` prompts) staged under cross-family D13 independent
  review (`review-b19`, `review-b20-fix`, `review-b39-fix`) with all `15` concurred D13 §2.2
  waivers (`21` table rows, including Batch 20 `#505` `[Verb-て]いる` 7th waiver and co-staged
  `component_reviews` resolution against `#502`) countersigned by `kg-head-3`
  (`decision: "approved_d13_consensus"`).
- **`batch16.json`**: `25` legacy files (`25/25` accepted, `0` quarantined; `40` staged LPs / `160`
  prompts, including `lp:morph.irreg-suru.voice` and `lp:morph.irreg-kuru.voice`) staged under
  cross-family D13 independent review (`review-b16`, `#719`) with its `1` concurred D13 §2.2 waiver
  (`こそ (emphasis).yaml`, `2` rows) countersigned by `kg-head-3`
  (`decision: "approved_d13_consensus"`), plus D13 §2.5 link renames in `data/staged/p2b/`
  (`lp:lex.nani-mo.nothing`) and `data/staged/batch46/` (`lp:gram.tabi-ni.every-time`).
- **`batch12.json`–`batch15.json`**: `100` legacy files (`25/25` accepted in every batch, `0`
  quarantined; `123` staged LPs / `492` prompts, including `batch13` `lp:gram.ta-bakari.just-did`
  and `batch14` `lp:morph.copula.de-aru.formal-written` with `overlaps` declared in
  `data/staged/batch14/content.json` keeping `bridge-b/content.json` untouched) staged under
  cross-family D13 independent review (`review-b12` `#838`, `review-b13` `#824`, `review-b14` `#834`,
  `review-b15` `#845`) with all `11` concurred D13 §2.2 waivers (`20` table rows) countersigned by
  `kg-head-4` (`decision: "approved_d13_consensus"`), `batch14` `#352`/`#368` normalized to
  `imported` + `other_lps_covering_part`, and `data/staged/prose-ruby.json` updated (`2,005`
  entries, `54` contextual overrides in `31` LPs).
- **`batch17.json`, `batch18.json`, `batch25.json`**: `75` legacy files (`75/75` accepted: `25/25` in
  `batch17`, `25/25` in `batch18`, `25/25` in `batch25`; `#647 限りで` promoted alongside
  `batch2` `限り` and `batch32` `#812`; `81` staged LPs / `324` prompts, including `batch17`
  `lp:morph.irreg-suru.potential-dekiru` and `batch18` `lp:morph.copula.desu.past` +
  `lp:gram.darou.probably` with `overlaps` declared in `data/staged/batch18/content.json` keeping
  `bridge-b/content.json` untouched; `batch25` `#628` `staged_target_ref` pinned to co-staged
  `batch18`) staged under cross-family D13 independent review (`review-b17` `#858`, `review-b18`
  `#878`, `review-b25` `#886`) with all `8` concurred D13 §2.2 waivers (`12` table rows: `10`
  countersigned by `kg-head-4` plus `#647`'s `2`-row waiver countersigned by `kg-head-5` with
  `decision: "approved_d13_consensus"`), alongside `data/staged/p2a/content.json:15356` (`#898`
  bookstall rewrite) and updated `data/staged/prose-ruby.json`.
- **`batch21.json`, `batch32.json`, `batch33.json`**: `75` legacy files (`25/25` accepted in every
  batch, `0` quarantined; `79` staged LPs / `316` prompts: `25` in `batch21`, `23` in `batch32`,
  `31` in `batch33`, including `batch33` `lp:morph.polite-neg.masen` with `overlaps` declared in
  `data/staged/batch33/content.json` keeping `morph-bridge/content.json` untouched; `batch32` `#813`
  `staged_target_ref` released against co-staged `batch21`; `batch33` `#850` migrated into
  `other_lps_covering_part` against co-staged `batch33`) staged under cross-family D13 independent
  review (`review-b33` `#931`, `review-b21` `#946`, `review-b32` `#958`) with all `5` concurred D13
  §2.2 waivers (`5` table rows) countersigned by `kg-head-5`
  (`decision: "approved_d13_consensus"`), alongside `CROSSWALK_5` canonical ID renames across `11`
  staged packs, `7` accepted Wave 2 mistake-mining `p2b` patches, and `data/staged/prose-ruby.json`
  (`2,310` entries, `101` contextual overrides in `48` LPs).

## Gate 24 Zero-Quarantine Status

- **Batches:** `34` (`batch0`..`batch46`)
- **Audited Dispositions:** `850 / 1,374`
- **Quarantined:** `0`
- **Excluded Approved:** `1` (`required_import_total: 1373`)
- **Staged Packs:** `44` (`1100` unique LPs: `803` grammar, `297` vocab)

## Gate 27 Zero-Quarantine Status

- **Edition:** `v1.0.0` (`staged_content_rubric_eligible: true`)
- **Batches:** `42` (`batch0`..`batch47`, with `6` remaining batches pending)
- **Audited Dispositions:** `1050 / 1,374`
- **Strict Imported Complete:** `1049` (`split_sources_complete: 167/167`)
- **Quarantined:** `0`
- **Excluded Approved:** `1` (`required_import_total: 1373`)
- **Staged Packs:** `58` (`1632` unique LPs / `6560` prompts: `950` grammar, `682` vocab)
