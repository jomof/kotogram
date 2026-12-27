# Corpus and Lexical Data Cards

Rights boundaries for external Japanese language resources referenced by
Kotogram's curriculum, frequency-weighting, morphological alignment, and
functional audit designs. Each card separates **access**, **transform/index**,
and **redistribute** rights before any download or ingest pipeline runs.

None of these datasets is downloaded into this repository, and zero restricted
third-party text or rejected corpus prose enters this MIT-licensed tree.

## Rights matrix

| Dataset | Card | Access | Transform / Index (Local) | Redistribute in MIT Repo |
| :--- | :--- | :--- | :--- | :--- |
| NINJAL CEJC | [`cejc.md`](cejc.md) | Free research/education (`Chunagon`, `cejc-wc` word lists); commercial contract required for product use | Local research/education analysis permitted; commercial derivatives require written NINJAL contract | **PROHIBITED** (raw corpus, "Analogs"/extracts, and research-only word lists cannot ship under MIT) |
| NINJAL BCCWJ | [`bccwj.md`](bccwj.md) | Free research/education (`Shonagon`/`Chunagon`, public SUW/LUW frequency lists); offline corpus requires contract | Local research/education indexing permitted; commercial derivatives require case-by-case NINJAL approval | **PROHIBITED** (raw corpus, "Analogs"/extracts, and research-only word lists cannot ship under MIT) |
| EDRDG JMdict | [`jmdict-edrdg.md`](jmdict-edrdg.md) | Public download under EDRDG Licence (`CC-BY-SA-4.0`) | Permitted, including commercial transforms (XML to JSON/index), with attribution; restrict to `JMdict_e` | **RESTRICTED** (cannot relicense under MIT; bare `ent_seq` references or build-time user fetch in MIT tree, or segregated `CC-BY-SA-4.0` artifact) |
| JF Standard / Irodori | [`jf-standard-irodori.md`](jf-standard-irodori.md) | Free personal/educational download (`irodori.jpf.go.jp`, `jfstandard.jpf.go.jp`); copyright Japan Foundation | External Can-Do audit reference permitted; illustrations cannot be altered or reused outside Irodori | **PROHIBITED** (non-commercial / free-only terms conflict with MIT; no PDFs, audio, illustrations, or verbatim text in repo) |
| Japanese Wikipedia (`jawiki`) | [`jawiki-ja.md`](jawiki-ja.md) | Public XML dump download (`dumps.wikimedia.org/jawiki/`) under `CC-BY-SA-4.0` and `GFDL-1.2-or-later` | Local offline written-fallback counting permitted (main namespace only, discard wikitext after counting) | **PROHIBITED (raw) / RESTRICTED** (ShareAlike blocks MIT relicensing of raw dumps or text; derived aggregates gated by Decision Gate R3-2) |
| Aozora Bunko | [`aozora-bunko.md`](aozora-bunko.md) | Public download (`aozora.gr.jp`); mixed catalog of Japanese PD (`著作権フラグ: なし`) and personal-reading copyrighted works (`著作権フラグ: あり`) | Offline literary supplement permitted only on verified PD works (`著作権フラグ: なし`, authors/translators deceased `<= 1967`, target-jurisdiction check); copyrighted tier excluded | **PROHIBITED (raw)** (no raw literary texts in MIT repo; kept `offline_reference_only` in manifests) |
| Works Applications SudachiDict | [`sudachidict.md`](sudachidict.md) | Public download (`WorksApplications/SudachiDict`) under `Apache-2.0` (`small` / `core` / `full`) | Permitted, including commercial tokenization and `(lemma, pos1)` alignment (`core`/`small` preferred; not a frequency list) | **KEYS ONLY / OFFLINE BINARIES** (`Apache-2.0` is MIT-compatible with `LICENSE-2.0.txt` + `LEGAL` notice; bare `sudachi_key` refs in Git, `.dic`/CSV binaries user-fetched) |
| NINJAL UniDic | [`unidic.md`](unidic.md) | Public download (`clrd.ninjal.ac.jp/unidic/`); tri-licensed `GPL-2.0 / LGPL-2.1 / BSD-3-Clause` | Permitted under elected `BSD-3-Clause` option (verify pinned archive `COPYING`) for canonical SUW/LUW alignment; not a frequency list | **OFFLINE REFERENCE ONLY** (bare `unidic_key` refs in Git after `COPYING` check; compiled dictionary binaries stay user-fetched, never elect GPL/LGPL) |
| Tatoeba / Tanaka Corpus | [`tatoeba-tanaka-rejected.md`](tatoeba-tanaka-rejected.md) | **REJECTED — DO NOT FETCH** (`CC-BY-2.0-FR` default mixed with `CC0-1.0` and legacy PD Tanaka edits) | **PROHIBITED** for both frequency ranking and example authoring (mixed provenance and non-native translationese) | **REJECTED / PROHIBITED** (hard-blocked by `RESTRICTED_SOURCE_CARD_IDS` and `DataRightsTag::RestrictedQuarantine`) |

## Separation of concerns

- **Live gameplay sentences** are authored originally for Kotogram and gated by
  `DataRightsTag` in [`crates/kg-corpus`](../../crates/kg-corpus/README.md).
  `DataRightsTag::RestrictedQuarantine` blocks restricted third-party text from
  promotion into any live snapshot.
- **Obligation manifests and source-rights validation** (`source_data_cards`,
  `MIT_COMPATIBLE_LICENSES`, `RESTRICTED_SOURCE_CARD_IDS`) live in
  [`data/obligations`](../../data/obligations/README.md) and `kg-corpus`.
- **Frequency formulas, SUW/LUW alignment, and sensitivity grids** live in
  [`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md); these cards
  govern only what artifacts may be fetched, indexed locally, or redistributed.

## You should know

- **MIT conflicts with ShareAlike and Non-Commercial terms:** The repository
  root `LICENSE` grants unrestricted commercial and redistribution rights.
  Bundling `CC-BY-SA-4.0` data (`JMdict`, `jawiki`) under MIT violates
  ShareAlike; bundling research-only or free-only resources (`CEJC`, `BCCWJ`,
  `Irodori`) under MIT exceeds their non-commercial scope.
- **Public frequency lists and PD catalogs still carry hygiene traps:** NINJAL
  `cejc-wc` and `BCCWJ_frequencylist_*` cover research and educational use, not
  blanket MIT redistribution. Aozora Bunko mixes Japanese public-domain works
  (`著作権フラグ: なし`, authors deceased `<= 1967`) with copyright-subsisting
  personal-reading works (`著作権フラグ: あり`), and Japanese PD expiry does not
  automatically establish US or EU public-domain status.
- **Morphological dictionaries are not frequency corpora:** `SudachiDict`
  (`Apache-2.0`, carrying a `LEGAL` attribution notice for UniDic and NEologd)
  and `UniDic` (tri-licensed `GPL-2.0 / LGPL-2.1 / BSD-3-Clause`; elect
  `BSD-3-Clause` only after inspecting the pinned archive's `COPYING`) supply
  lemma/POS alignment keys, not Zipf frequencies or dispersion. Keep compiled
  dictionary payloads user-fetched outside Git.
- **No "Analogs" and zero Tatoeba/Tanaka mining:** NINJAL corpus terms bar
  distributing even small partial sentence extracts, translations, or summaries
  derived from `CEJC` or `BCCWJ`. Tatoeba and Tanaka Corpus are permanently
  rejected for both frequency ranking and example authoring due to
  `CC-BY-2.0-FR` mixed provenance and non-native translationese.
- **Legal review caveat:** These cards capture metadata verified from official
  publisher pages (`ninjal.ac.jp`, `edrdg.org`, `jpf.go.jp`,
  `dumps.wikimedia.org`, `aozora.gr.jp`,
  `github.com/WorksApplications/SudachiDict`, `tatoeba.org`) without
  downloading corpus payloads. Obtain formal legal/custodian confirmation before
  launching any commercial distribution built on restricted sources.
