# Corpus and Lexical Data Cards

Rights boundaries for external Japanese language resources referenced by
Kotogram's curriculum, frequency-weighting, morphological alignment, and
functional audit designs. Under Principal Ruling D12, Kotogram operates under a
Personal-Use Only notice (see [`LICENSE`](../../LICENSE)) with full third-party
cataloging in [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md).
Each card separates **access**, **transform/index**, and **redistribute**
rights before any download or ingest pipeline runs.

Cataloged personal-use datasets may be fetched into local, gitignored cache
storage outside Git (`$HOME/.cache/kotogram-datasets/`) with pinned SHA-256
verification (`PersonalUseCataloged`). Uncataloged third-party sources, raw
corpus or dictionary dumps committed to Git, rejected Tatoeba/Tanaka prose, and
tracked private `.redb` learner state remain strictly prohibited (`cap <= 59`).

## Rights matrix

| Dataset | Card | Access & Local Personal-Use Ingest (`PersonalUseCataloged`) | Git Commit & Future Public Redistribution |
| :--- | :--- | :--- | :--- |
| EDRDG JMdict (`JMdict_e`) | [`jmdict-edrdg.md`](jmdict-edrdg.md) | Public download (`CC-BY-SA-4.0`); local personal-use indexing permitted for **`JMdict_e` only** in gitignored cache with SHA-256 | **NO RAW DUMPS IN GIT; RESTRICTED PUBLICLY** (bare `ent_seq`/`sense_index` refs only in Git; segregated `CC-BY-SA-4.0` + EDRDG/Breen attribution or user-fetched local-only before any public release) |
| NINJAL CEJC (`cejc-wc`) | [`cejc.md`](cejc.md) | Free research/education/personal non-commercial (`Chunagon`, public `cejc-wc` word-frequency tables); local personal-use indexing permitted in gitignored cache with SHA-256; zero "Analogs" | **PROHIBITED** (zero raw zips/TSVs, transcripts, or "Analogs" in Git; remove derived tables or obtain written NINJAL CLRD contract before any public/commercial release) |
| NINJAL BCCWJ | [`bccwj.md`](bccwj.md) | Free research/education/personal non-commercial (public SUW/LUW frequency lists); local personal-use indexing permitted in gitignored cache with SHA-256; zero "Analogs" | **PROHIBITED** (zero raw zips/TSVs, corpus text, or "Analogs" in Git; remove derived tables or obtain written NINJAL CLRD clearance before any public/commercial release) |
| JF Standard / Irodori | [`jf-standard-irodori.md`](jf-standard-irodori.md) | Free personal/educational download (`irodori.jpf.go.jp`, `jfstandard.jpf.go.jp`, Copyright © The Japan Foundation); external read-only Can-Do gap audit checklist only | **PROHIBITED** (non-commercial / free-only terms; illustrations unalterable and Irodori-only; zero PDFs, audio, illustrations, word lists, or verbatim text in Git) |
| NINJAL UniDic | [`unidic.md`](unidic.md) | Public download (`clrd.ninjal.ac.jp/unidic/`); tri-licensed `GPL-2.0 / LGPL-2.1 / BSD-3-Clause`; elect **`BSD-3-Clause` exclusively** after checking pinned `COPYING` for SUW/LUW alignment | **OFFLINE BINARIES** (bare `unidic_key` refs in Git; binaries stay in gitignored local cache; bundle verbatim `BSD-3-Clause` notice if ever redistributed; never elect GPL/LGPL) |
| Works Applications SudachiDict | [`sudachidict.md`](sudachidict.md) | Public download (`WorksApplications/SudachiDict`, `Apache-2.0` + `LEGAL` notice); local tokenization and `(lemma, pos1)` alignment (`core`/`small` preferred; not a frequency list) | **KEYS ONLY / OFFLINE BINARIES** (bare `sudachi_key` refs in Git; `.dic`/CSV binaries stay in gitignored local cache; bundle `LICENSE-2.0.txt` + `LEGAL` if ever redistributed) |
| Japanese Wikipedia (`jawiki`) | [`jawiki-ja.md`](jawiki-ja.md) | Public XML dumps (`dumps.wikimedia.org/jawiki/`, `CC-BY-SA-4.0` and `GFDL-1.2-or-later`); local main-namespace (`ns=0`) written-fallback counting only; discard wikitext immediately | **PROHIBITED (raw) / RESTRICTED** (zero raw dumps or wikitext in Git; ShareAlike/attribution sign-off or segregated `CC-BY-SA-4.0` package required before any public release) |
| Aozora Bunko | [`aozora-bunko.md`](aozora-bunko.md) | Public download (`aozora.gr.jp`); local personal-use literary supplement strictly on fail-closed verified Japanese PD subset (`著作権フラグ: なし`, deceased `<= 1967`); `著作権フラグ: あり` excluded | **PROHIBITED (raw)** (zero raw literary texts in Git; work-by-work target-jurisdiction PD check and Japanese Art. 60 moral-rights review required before any public release) |
| Tatoeba / Tanaka Corpus | [`tatoeba-tanaka-rejected.md`](tatoeba-tanaka-rejected.md) | **PERMANENTLY REJECTED — DO NOT FETCH** (`CC-BY-2.0-FR` default mixed with `CC0-1.0` and legacy PD Tanaka edits; non-native L2 errors and translationese) | **REJECTED / PROHIBITED (`cap <= 59`)** (hard-blocked in `kg-corpus` and `kg-contracts::audit_evidence` even under Personal-Use Only) |

## Separation of concerns

- **Personal-use notice and pre-release swap checklist** live in root
  [`LICENSE`](../../LICENSE),
  [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md), and
  [`THIRD_PARTY_LICENSES.md`](../../THIRD_PARTY_LICENSES.md).
- **Live gameplay sentences** remain original Kotogram-authored prose gated by
  `DataRightsTag` in [`crates/kg-corpus`](../../crates/kg-corpus/README.md).
  `DataRightsTag::PersonalUseCataloged` requires a cataloged `card_id`,
  `LICENSING_CONSIDERATIONS.md`, matching `docs/data-cards/<name>.md`, and a
  valid SHA-256; `DataRightsTag::RestrictedQuarantine` and rejected sources are
  blocked under every snapshot policy.
- **Obligation manifests, frequency provenance, and audit-evidence caps** live
  in [`data/obligations`](../../data/obligations/README.md), `kg-corpus`, and
  `kg-contracts::audit_evidence`. Any uncataloged third-party source, rejected
  source, raw dump payload, or tracked `*.redb` learner database triggers a
  critical hard cap (`cap <= 59`).
- **Frequency formulas, SUW/LUW alignment, and sensitivity grids** live in
  [`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md); these cards
  govern only what artifacts may be fetched, indexed locally, or redistributed.

## You should know

- **Personal-Use Only does not relax Git hygiene:** Moving root `LICENSE` from
  MIT to Personal-Use Only enables local, cataloged personal ingestion of
  public dictionaries and frequency tables into gitignored cache directories,
  never committing raw third-party dumps, corpus sentences, or private `.redb`
  learner databases to Git.
- **NINJAL frequency tables remain non-redistributable:** Public `cejc-wc` and
  `BCCWJ_frequencylist_*` downloads cover non-commercial research, education,
  and personal study without redistribution or derivative dictionary/table
  redistribution, and NINJAL contracts strictly ban "Analogs" (even small
  partial sentence extracts). Remove or replace NINJAL-derived frequency tables
  before any public release unless written NINJAL CLRD clearance is obtained.
- **Tatoeba and Tanaka Corpus stay permanently banned:** The Personal-Use Only
  posture does not unban Tatoeba or Tanaka Corpus; both fail Kotogram's
  native-calibrated prose standard and carry mixed `CC-BY-2.0-FR` attribution
  contamination.
- **Morphological dictionaries are not frequency corpora:** `SudachiDict`
  (`Apache-2.0` + `LEGAL` notice) and `UniDic` (tri-licensed; elect
  `BSD-3-Clause` only after inspecting pinned `COPYING`) supply lemma/POS
  alignment keys, not Zipf frequencies or dispersion.
- **Aozora Bunko requires fail-closed PD filtering:** The catalog mixes
  Japanese public-domain works (`著作権フラグ: なし`, authors and translators
  deceased `<= 1967`) with copyright-subsisting personal-reading works
  (`著作権フラグ: あり`), and Japanese PD expiry does not establish US or EU
  public-domain status.
- **Legal review caveat:** These cards record metadata verified from official
  publisher pages without committing corpus payloads. Complete every clearance
  in [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md) before
  any future public or commercial release.
