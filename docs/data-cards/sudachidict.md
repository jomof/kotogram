---
schema_version: kotogram-data-card/v1
card_id: worksapp-sudachidict
dataset_name: "SudachiDict (Works Applications Japanese Morphological Dictionary — small / core / full)"
custodian: "Works Applications Co., Ltd."
canonical_urls:
  - https://github.com/WorksApplications/SudachiDict
  - https://github.com/WorksApplications/SudachiDict/blob/develop/LICENSE-2.0.txt
  - https://github.com/WorksApplications/SudachiDict/blob/develop/LEGAL
epistemic_status: metadata_verified_not_downloaded
downloaded_in_repo: false
personal_use_ingestion_status: PERMITTED_PERSONAL_USE_CATALOGED_APACHE_2_0
mit_repo_redistribution_status: PERMITTED_APACHE_2_0_KEYS_ONLY_OFFLINE_BINARIES
commercial_use_status: PERMITTED_UNDER_APACHE_2_0_WITH_NOTICE
licensing_catalog_ref: LICENSING_CONSIDERATIONS.md
license_summary: "Apache License, Version 2.0 (Copyright © Works Applications Co., Ltd.); ships LEGAL notice acknowledging UniDic and a part of NEologd; MIT-compatible SPDX (`Apache-2.0`) when license text and LEGAL/copyright notices are preserved"
last_verified_date: "2026-12-27"
---

# Data Card: SudachiDict (Works Applications)

## 1. Dataset Overview & Intended Kotogram Role

- **What it is:** Open-source Japanese morphological analysis dictionary maintained by Works Applications Co., Ltd. for Sudachi / SudachiPy / `sudachi.rs`, offering multi-granularity split modes (`A` ~ SUW, `B`, `C` ~ LUW) and three lexicon tiers: `small` (UniDic core), `core` (default — UniDic plus curated basic everyday vocabulary), and `full` (adds extensive proper nouns and web/NEologd-derived terminology).
- **Intended role in Kotogram:** **Open-licensed morphological tokenizer and lemma/POS alignment dictionary** anchoring bare `external_refs.sudachi_key` (`(lemma, pos1)`) pointers in `data/obligations/vocab-v1.json` and tokenizing locally fetched open-fallback corpora (`jawiki`, verified PD `Aozora Bunko`).
- **Explicit non-role:** **NOT a corpus frequency list** (SudachiDict's Viterbi lexical and connection costs optimize segmentation, not Zipf rate or cross-speaker/genre `DP_norm` dispersion); **NOT** a sense inventory (`JMdict_e` anchors `ent_seq × sense`); and **never** a source of learner example sentences.

---

## 2. Three-Axis Rights Separation

### Axis A: Access Rights

- **Public download:** Freely downloadable by anyone (individual, academic, or commercial) from GitHub (`WorksApplications/SudachiDict`), official dictionary release archives, and package mirrors (`sudachidict-small`, `sudachidict-core`, `sudachidict-full`) under `Apache-2.0`.

### Axis B: Transform & Index Rights

- **Permitted (including commercial use):** Under `Apache-2.0`, users may compile binary `.dic` files, tokenize local Japanese corpora, normalize lemmas and POS tags, extract bare `(lemma, pos1)` key crosswalks, and modify lexicon entries (carrying prominent modification notices on changed files per Apache-2.0 §4(b)).
- **Edition selection rule:** Prefer **`core`** (or **`small`** for close UniDic parity) when aligning Row 3 vocabulary obligations; avoid **`full`** as a default baseline because its broad proper-noun and web-slang entries overlap with categories explicitly excluded by `vocab-v1.json`'s `expansion_register` (`proper_names`, `transient_neologisms`).

### Axis C: Redistribute Rights

- **Permitted (including commercial use) under `Apache-2.0` + Mandatory Notices:**
  1. Include a copy of `LICENSE-2.0.txt` (Apache License, Version 2.0),
  2. Retain Works Applications copyright notices and the upstream `LEGAL` attribution file (`This project includes UniDic and a part of NEologd.`),
  3. Mark any modified dictionary files with prominent change notices,
  4. Do not imply Works Applications endorsement or grant trademark rights.
- **MIT repository boundary:** `Apache-2.0` is on `kg-corpus`'s `MIT_COMPATIBLE_LICENSES` allowlist (`worksapp-sudachidict` is permitted as `DistributionMode::MitDistributable` for clean-room key metadata once pinned and verified). Even so, Kotogram does **not** commit large compiled `.dic` binaries or full lexicon CSVs into Git — users fetch pinned dictionary releases locally, while `data/obligations/vocab-v1.json` stores only bare `(lemma, pos1)` key pointers (`sudachi_key`).

---

## 3. D12 Personal-Use Cataloged & Repository Firewall Rules

Under Principal Ruling **D12** (2026-12-27, Personal-Use Only root [`LICENSE`](../../LICENSE) and [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md)), local personal-use ingestion of SudachiDict (`core` or `small`) into gitignored `$HOME/.cache/kotogram-datasets/` with SHA-256 verification is **PERMITTED** (`PersonalUseCataloged`, `OfflineReferenceOnly`, or `MitDistributable` for bare key metadata). Compiled `.dic`/CSV binaries remain excluded from Git.

| Artifact Category | Status Under D12 Personal-Use Repo | Rationale |
| :--- | :--- | :--- |
| This data card, `LICENSING_CONSIDERATIONS.md` catalog entry, official SudachiDict URLs, and clean-room tokenizer/alignment code | **ALLOWED** | Independent software and factual metadata; zero dictionary payload. |
| Local personal-use fetch & alignment of SudachiDict (`core`/`small`) in gitignored `$HOME/.cache/kotogram-datasets/` with pinned SHA-256 (`PersonalUseCataloged` / `OfflineReferenceOnly`) | **PERMITTED (LOCAL PERSONAL USE)** | Authorized by D12 and `Apache-2.0`; retains `LICENSE-2.0.txt` and `LEGAL` verification in local cache. |
| Bare `(lemma, pos1)` pointers (`external_refs.sudachi_key`) in `data/obligations/vocab-v1.json` | **ALLOWED (`Apache-2.0` permissive metadata)** | Non-expressive lexical alignment keys; `worksapp-sudachidict` + `Apache-2.0` cleared in `kg-corpus` schema. |
| Large compiled `.dic` binaries or full lexicon CSV dumps committed directly to Git | **EXCLUDED FROM GIT (GITIGNORED LOCAL CACHE)** | Avoids multi-hundred-MB binary bloat in Git; if ever shipped in public release packages, MUST bundle `LICENSE-2.0.txt` + `LEGAL` notice and update `THIRD_PARTY_LICENSES.md` (`LICENSING_CONSIDERATIONS.md` §6). |
| Treating SudachiDict Viterbi word/connection costs as corpus `u_freq` or `DP_norm` | **PROHIBITED BY SPEC** | Violates [`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md) §3–§4; segmentation costs are not corpus frequencies. |

---

## 4. Known Risks, Premise Challenges & Verification Gaps

1. **Challenged premise (morphological dictionary ≠ frequency corpus):** SudachiDict provides tokenization and normalized lemma/POS keys, **not** empirical spoken/written frequency or speaker/genre dispersion. Using internal dictionary costs as a proxy for `u_freq` would fabricate frequency evidence.
2. **Upstream `LEGAL` notice & `full`-edition provenance:** SudachiDict's `LEGAL` file explicitly notes `This project includes UniDic and a part of NEologd.` (`full` incorporates substantially more proper nouns and web-derived neologisms). Before pinning a release, inspect both `LICENSE-2.0.txt` and `LEGAL` inside the exact release archive and prefer `core` or `small`.
3. **Boundary parity with NINJAL UniDic SUW/LUW:** Sudachi split modes `A` and `C` closely track SUW and LUW, respectively, but are not byte-identical to a pinned NINJAL UniDic release across every compound or auxiliary chain ([`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md) §2.1). Record exact tokenizer + dictionary version in ingest provenance and never mix Sudachi and UniDic tokenizations within a single cross-corpus comparison.

---

## 5. Clearance Gate Before Ingest & Future Public Release

- [x] **D12 personal-use local ingest cleared (`PersonalUseCataloged`):** Fetch SudachiDict `core` (or `small`) into gitignored `$HOME/.cache/kotogram-datasets/`, pin release tag (`YYYYMMDD`), `source_sha256`, and `data_card_sha256`, verify verbatim `LICENSE-2.0.txt` and `LEGAL` inside the archive, and commit zero `.dic`/CSV payloads to Git.
- [ ] **Before any future public/commercial release (`LICENSING_CONSIDERATIONS.md` §6):** Keep `.dic`/CSV binaries user-fetched offline, OR bundle `LICENSE-2.0.txt` + `LEGAL` notice in `THIRD_PARTY_LICENSES.md` and release notices and mark any modified files per Apache-2.0 §4(b).

## 6. Primary Citations

- WorksApplications SudachiDict Repository: <https://github.com/WorksApplications/SudachiDict>
- SudachiDict Apache License 2.0 (`LICENSE-2.0.txt`): <https://github.com/WorksApplications/SudachiDict/blob/develop/LICENSE-2.0.txt>
- SudachiDict Upstream Attribution Notice (`LEGAL`): <https://github.com/WorksApplications/SudachiDict/blob/develop/LEGAL>
