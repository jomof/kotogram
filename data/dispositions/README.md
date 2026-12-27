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
- **`lp:morph.renyou.conjunctive` is clause-linking only in staged packs:** Across `batch0`
  through `batch4`, verb stems before attached endings (`ます`, `たい`, `そう`, `方`, `よう`,
  `にくい`, etc.) carry `lp:morph.renyou.stem.godan` or `lp:morph.renyou.stem.ichidan` (irregular
  `し`/`き` drop the tag while keeping `lp:morph.irreg-{suru,kuru}.core`, and `ござい` carries
  `lp:exc.gozaru.defective`), leaving `lp:morph.renyou.conjunctive` solely on `、` clause-linking
  (`連用中止形`) slots. Original `rules` and string-typed `id_crosswalk` stay verbatim from the
  reviewed source pack. `batch0`–`batch2` record their post-staging rewrite under
  `provenance.renyou_stem_migration` (`0` prose edits), while `batch3` and `batch4` arrived
  pre-migrated before review and keep `provenance.verbatim_filter_only: true`.

## Staged batches

Combined across `batch0.json`–`batch4.json`: `125` legacy files dispositioned (`111/1,374` audited,
`14` quarantined, `1` approved exclusion -> `required_import_total: 1,373`,
`strict_imported_complete: 0`, `31` split sources; `0.28/5.00` Row 1 preview if independently
verified).

- **`batch0.json`** (`data/staged/batch0/`): `25` legacy files (`24` `accepted`, `1` `quarantined`
  on `lp:gram.no-wa-no-koto-da.time-cleft`), `0` exclusions (`required_import_total: 1374`), staging
  `34` accepted-file LPs and `136` draft prompts.
- **`batch1.json`** (`data/staged/batch1/`, with `merged_into` targets co-staged under
  `data/staged/p1/` and irregular `Verb[えば]` targets under `data/staged/morph-bridge/`): `25`
  legacy files (`24` `accepted`: `15` `imported`, `6` `split_imported`, `2` `merged_into`, `1`
  `excluded_redundant`; `1` `quarantined`: `はあれ (despite existing).yaml` for
  `human_native_check`). `Verb[えば] (conditional).yaml` is `accepted` (`owed_descendant_lp_ids: []`)
  with `staged_target_refs` pinning `lp:morph.irreg-suru.core` and `lp:morph.irreg-kuru.core` in
  `data/staged/morph-bridge/lp-graph.json`, keeping its `batch14` `merge_lock` on
  `ば (conditional, if A then B).yaml` intact. Fixed `denominator` remains `1374`; the single
  `excluded_redundant` entry carries an `ExclusionApproval` (`classification: "redundant"`) and
  lowers `required_import_total` to `1373` because `validate_row1` in `kg-contracts` enforces
  `required_import_total + excluded_approved <= 1374`. Following the strict accepted-file staging
  rule, `data/staged/batch1/` holds `28` LPs and `112` draft prompts
  (`excluded_quarantined_file_lp_ids: []`, `quarantined_file_lps: []`), including
  `lp:morph.conditional-ba.godan` and `lp:morph.conditional-ba.ichidan` with the same `renyou.stem.*`
  LP-ID migration applied. Source string `merge_lock.batch` tags (such as `"batch37"`)
  normalize to integer batch numbers matching `batch0.json`. `data/staged/p1/` co-stages the `13`
  accepted P1 support-pack LPs (`52` draft prompts, `lineage.origin: "created"`, including the `2`
  Batch 1 `merged_into` targets `lp:gram.da.plain-copula` and `lp:gram.de-wa-nai.copula-negative`)
  and records the `2` held P1 LPs (`lp:lex.kaeru.go-home`, `lp:lex.tomodachi.friend`) in
  `quarantined_lps`.
- **`batch2.json`** (`data/staged/batch2/`): `25` legacy files (`20` `accepted`: `15` `imported`,
  `4` `split_imported`, `1` `merged_into` targeting `lp:gram.te-mo-nakute-mo.whether-or-not` in
  `data/staged/batch0/lp-graph.json`; `5` `quarantined` with `0` defects for unauthored
  `owed_descendant_lp_ids`: `3` `split_imported` — `Verb[(ら)れる] (potential).yaml`,
  `ばかり (only・just, often with nuance of excess).yaml`, and `限り (limit・extent).yaml` — plus `2`
  `merged_into` — `です (polite copula).yaml` and `Verb[(ら)れる] (direct passive).yaml` — which
  keep `merged_into_graph_ref: null` because `data/staged/starter/` landed in a later commit).
  Fixed `denominator` and standalone
  `required_import_total` remain `1374` (`0` exclusions; `7` `split_sources_total`). Following the
  strict accepted-file staging rule, `data/staged/batch2/` holds `24` LPs and `96` draft prompts
  (`excluded_held_lp_ids: []`), listing the `9` review-accepted descendants of the `3` quarantined
  split files under `excluded_quarantined_file_lp_ids` and `quarantined_file_lps`. Source string
  `merge_lock.batch` tags normalize to integer batch numbers matching `batch0.json` and
  `batch1.json`, and `author_ids` lists both `curator-b3` and `curator-b2-fix` (while staged LP
  objects retain their source `intro_spec.author_id`).
- **`batch3.json`** (`data/staged/batch3/`): `25` legacy files (`18` `accepted`: `13` `imported`,
  `5` `split_imported`, `0` `merged_into`; `7` `quarantined` with `0` defects for unauthored
  `owed_descendant_lp_ids` under uniform Option A: `2` `imported` — `知る (to know or find out).yaml`
  and `もっとも (most, extremely).yaml`, `3` `split_imported` — `にする (to decide or make).yaml`,
  `Verb[よう] (volitional).yaml`, and `に (adverbializer).yaml`, plus `2` `merged_into` —
  `と (with).yaml` targeting `lp:gram.to.with` in `data/staged/p2a/lp-graph.json` and
  `も〜ば〜も (sometimes this・sometimes that).yaml` targeting `lp:gram.mo-ba-mo.some-and-others` in
  `data/staged/batch2/lp-graph.json`). Fixed `denominator` and standalone `required_import_total`
  remain `1374` (`0` exclusions; `8` `split_sources_total`). Following the strict accepted-file
  staging rule, `data/staged/batch3/` holds `24` LPs and `96` draft prompts
  (`excluded_held_lp_ids: []`), listing the `9` review-accepted descendants of the `5` quarantined
  non-merge files under `excluded_quarantined_file_lp_ids` and `quarantined_file_lps`. Source string
  `merge_lock` batch tags (including the `2` `merge.not_practised` locks on `も〜ば〜も`) normalize
  to integer batch numbers, and `author_ids` lists both `curator-b4` and `curator-b3-fix` (while
  staged LP objects retain their verbatim source `intro_spec.author_id`).
- **`batch4.json`** (`data/staged/batch4/`): `25` legacy files (`25` `accepted`: `20` `imported`,
  `3` `split_imported`, `2` `merged_into`; `0` `quarantined`, `0` defects, `0` holds, and `0`
  `owed_descendant_lp_ids`). Both accepted `merged_into` entries resolve in committed staged
  graphs: `[Noun]をください (please give me).yaml` targets `lp:gram.kudasai.request` in
  `data/staged/p2a/lp-graph.json`, and `なり~なり (either... or...).yaml` honors `batch3.json`'s
  `merge_lock` by targeting `lp:gram.nari-nari.either-suggestion` in
  `data/staged/batch3/lp-graph.json` (under the recorded `PW-B4-1` and `なり~なり` review rulings).
  Fixed `denominator` and standalone `required_import_total` remain `1374` (`0` exclusions; `3`
  `split_sources_total`). Following the strict accepted-file staging rule, `data/staged/batch4/`
  holds all `26` LPs and `104` draft prompts (`excluded_held_lp_ids: []`,
  `excluded_quarantined_file_lp_ids: []`, `quarantined_file_lps: []`), with `is_tail: true` on the
  `4` N1 LPs and `63` pre-migrated `renyou.stem.*` slots (`29` godan, `34` ichidan; `0`
  `lp:morph.renyou.conjunctive`). Source string `merge_lock.batch` tags (`"batch10"`, `"batch27"`,
  `"batch51"`) normalize to integer batch numbers (`10`, `27`, `51`), and `author_ids` lists both
  `curator-b5` and `curator-b4-fix` (while staged LP objects retain their verbatim source
  `intro_spec.author_id`).
