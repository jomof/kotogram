# Corpus and Lexical Data Cards

Rights boundaries for the four external Japanese language resources referenced
by Kotogram's curriculum, frequency-weighting, and functional audit designs.
Each card separates **access**, **transform/index**, and **redistribute**
rights before any download or ingest pipeline runs.

None of the four datasets is downloaded into this repository, and zero
restricted third-party text enters this MIT-licensed tree.

## Rights matrix

| Dataset | Card | Access | Transform / Index (Local) | Redistribute in MIT Repo |
| :--- | :--- | :--- | :--- | :--- |
| NINJAL CEJC | [`cejc.md`](cejc.md) | Free research/education (`Chunagon`, `cejc-wc` word lists); commercial contract required for product use | Local research/education analysis permitted; commercial derivatives require written NINJAL contract | **PROHIBITED** (raw corpus, "Analogs"/extracts, and research-only word lists cannot ship under MIT) |
| NINJAL BCCWJ | [`bccwj.md`](bccwj.md) | Free research/education (`Shonagon`/`Chunagon`, public SUW/LUW frequency lists); offline corpus requires contract | Local research/education indexing permitted; commercial derivatives require case-by-case NINJAL approval | **PROHIBITED** (raw corpus, "Analogs"/extracts, and research-only word lists cannot ship under MIT) |
| EDRDG JMdict | [`jmdict-edrdg.md`](jmdict-edrdg.md) | Public download under EDRDG Licence (CC BY-SA 4.0) | Permitted, including commercial transforms (XML to JSON/index), with attribution | **RESTRICTED** (cannot relicense under MIT; bare `ent_seq` references or build-time user fetch in MIT tree, or segregated CC BY-SA 4.0 artifact) |
| JF Standard / Irodori | [`jf-standard-irodori.md`](jf-standard-irodori.md) | Free personal/educational download (`irodori.jpf.go.jp`, `jfstandard.jpf.go.jp`); copyright Japan Foundation | External Can-Do audit reference permitted; illustrations cannot be altered or reused outside Irodori | **PROHIBITED** (non-commercial / free-only terms conflict with MIT; no PDFs, audio, illustrations, or verbatim text in repo) |

## Separation of concerns

- **Live gameplay sentences** are authored originally for Kotogram and gated by
  `DataRightsTag` in [`crates/kg-corpus`](../../crates/kg-corpus/README.md).
  `DataRightsTag::RestrictedQuarantine` blocks restricted third-party text from
  promotion into any live snapshot.
- **Frequency formulas and sensitivity grids** belong in the learning/ranking
  specification; these cards govern only what artifacts may be fetched,
  indexed locally, or redistributed.

## You should know

- **MIT conflicts with ShareAlike and Non-Commercial terms:** The repository
  root `LICENSE` grants unrestricted commercial and redistribution rights.
  Bundling CC BY-SA 4.0 data (JMdict) under MIT violates ShareAlike; bundling
  research-only or free-only resources (CEJC, BCCWJ, Irodori) under MIT exceeds
  their non-commercial scope.
- **Public frequency lists are not automatically permissively licensed:** Both
  NINJAL `cejc-wc` and `BCCWJ_frequencylist_*` state free availability for
  research and educational purposes, not blanket MIT redistribution. Keep
  frequency inputs user-fetched locally or obtain written NINJAL CLRD clearance
  before distributing derived weights.
- **No "Analogs" of NINJAL corpora:** NINJAL corpus terms bar distributing even
  small partial sentence extracts, translations, or summaries derived from CEJC
  or BCCWJ. Never mine Kotogram example sentences from NINJAL corpora.
- **Legal review caveat:** These cards capture metadata verified from official
  publisher pages (`ninjal.ac.jp`, `edrdg.org`, `jpf.go.jp`) without
  downloading corpus payloads. Obtain formal legal/custodian confirmation before
  launching any commercial distribution built on restricted sources.
