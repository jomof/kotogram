---
schema_version: kotogram-data-card/v1
card_id: ninjal-unidic
dataset_name: "UniDic (NINJAL Japanese Electronic Morphological Dictionary — unidic-cwj / unidic-csj / unidic-lite)"
custodian: "National Institute for Japanese Language and Linguistics (NINJAL) / UniDic Consortium"
canonical_urls:
  - https://clrd.ninjal.ac.jp/unidic/
  - https://clrd.ninjal.ac.jp/unidic/en/
  - https://clrd.ninjal.ac.jp/unidic/download.html
epistemic_status: metadata_verified_not_downloaded
downloaded_in_repo: false
personal_use_ingestion_status: PERMITTED_PERSONAL_USE_CATALOGED_BSD_3_CLAUSE_ELECTED
mit_repo_redistribution_status: OFFLINE_REFERENCE_ONLY_BSD_3_CLAUSE_ELECTED
commercial_use_status: PERMITTED_UNDER_BSD_3_CLAUSE_OPTION_VERIFY_COPYING
licensing_catalog_ref: LICENSING_CONSIDERATIONS.md
license_summary: "Disjunctive tri-license by NINJAL / UniDic Consortium: GPL-2.0 (verify pinned release COPYING for -only vs -or-later) OR LGPL-2.1 (verify pinned release COPYING for -only vs -or-later) OR BSD-3-Clause (Revised 3-Clause BSD); Kotogram elects BSD-3-Clause exclusively and keeps dictionary payloads in gitignored local cache"
last_verified_date: "2026-12-27"
---

# Data Card: NINJAL UniDic

## 1. Dataset Overview & Intended Kotogram Role

- **What it is:** Canonical Japanese morphological analysis dictionary developed by NINJAL and the UniDic Consortium defining the Short Unit Word (`SUW`: `(lemma, lForm, pos1, pos2, goshu)`) and Long Unit Word (`LUW`: `(luw_lemma, luw_lForm, luw_pos1, luw_pos2)`) segmentation and tagset standards used across NINJAL corpora (CEJC, BCCWJ, CSJ), distributed in editions including `unidic-cwj` (contemporary written), `unidic-csj` (spoken), `unidic-bccwj`, and lightweight `unidic-lite`.
- **Intended role in Kotogram:** **Offline canonical SUW/LUW alignment reference** ([`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md) §2.1) anchoring bare `external_refs.unidic_key` (`(lemma, l_form, pos1)`) pointers in `data/obligations/vocab-v1.json` and ensuring strictly comparable SUW/LUW segmentation when aligning local CEJC/BCCWJ or open-fallback corpora.
- **Explicit non-role:** **NOT a corpus frequency dataset**; **NOT** a sense inventory (`JMdict_e` anchors `ent_seq × sense`); **NOT** governed by NINJAL's proprietary CEJC/BCCWJ corpus text terms (UniDic itself is open-source tri-licensed); and **never** bundled as raw binary/CSV dictionary payloads in the MIT git repository.

---

## 2. Three-Axis Rights Separation

### Axis A: Access Rights

- **Public download:** Freely downloadable from `clrd.ninjal.ac.jp/unidic/download.html` (and community distribution mirrors such as `unidic` / `unidic-lite`) with bundled `COPYING`, `GPL`, `LGPL`, and `BSD` license files.
- **Version pinning requirement:** Per [`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md) §2.1, every corpus alignment run must pin a **single** UniDic edition and version SHA-256 across all compared sources.

### Axis B: Transform & Index Rights

- **Permitted (including commercial use) under elected `BSD-3-Clause`:** UniDic's disjunctive tri-license allows users to elect any one of the three licenses (`GPL-2.0`, `LGPL-2.1`, or `BSD-3-Clause`). Kotogram **elects `BSD-3-Clause` exclusively** (never GPL or LGPL) for local tokenization, SUW/LUW lemma/POS extraction, and alignment against `JMdict_e` and local frequency tables.
- **Verification before election:** Before relying on `BSD-3-Clause` for a specific download archive (`unidic-cwj`, `unidic-csj`, `unidic-lite`, etc.), inspect that archive's verbatim `COPYING` and `BSD` files to confirm every included dictionary file is covered by the tri-license without separate third-party restrictions.

### Axis C: Redistribute Rights

- **Permitted (including commercial use) under `BSD-3-Clause` + Mandatory Notice:** Redistribution in source or binary form under the elected `BSD-3-Clause` license requires retaining the UniDic Consortium / NINJAL copyright notice, the three BSD conditions, and the disclaimer (no endorsement without prior written permission).
- **MIT repository boundary (`offline_reference_only` for raw payloads):** Full compiled UniDic archives (often hundreds of MB) are **not** committed into Kotogram's MIT repository; users fetch the pinned UniDic release locally. Only bare `(lemma, l_form, pos1)` alignment pointers (`unidic_key`) and clean-room parser code reside in Git. Although `BSD-3-Clause` is on `kg-corpus`'s `MIT_COMPATIBLE_LICENSES` allowlist, any future release bundling UniDic-derived binaries or tables MUST record the verbatim `BSD-3-Clause` license text from the pinned archive in `THIRD_PARTY_LICENSES.md` (following the `fsrs` precedent).

---

## 3. D12 Personal-Use Cataloged & Repository Firewall Rules

Under Principal Ruling **D12** (2026-12-27, Personal-Use Only root [`LICENSE`](../../LICENSE) and [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md)), local personal-use ingestion of pinned UniDic archives into gitignored `$HOME/.cache/kotogram-datasets/` with SHA-256 verification and `BSD-3-Clause` election is **PERMITTED** (`PersonalUseCataloged` or `OfflineReferenceOnly`). Raw binary/CSV dictionary dumps remain excluded from Git.

| Artifact Category | Status Under D12 Personal-Use Repo | Rationale |
| :--- | :--- | :--- |
| This data card, `LICENSING_CONSIDERATIONS.md` catalog entry, official NINJAL UniDic URLs, and clean-room SUW/LUW alignment code | **ALLOWED** | Independent software and factual governance metadata; zero dictionary payload. |
| Local personal-use fetch & alignment of pinned UniDic release in gitignored `$HOME/.cache/kotogram-datasets/` electing `BSD-3-Clause` with pinned SHA-256 (`PersonalUseCataloged` / `OfflineReferenceOnly`) | **PERMITTED (LOCAL PERSONAL USE)** | Authorized by D12 and UniDic `BSD-3-Clause` election after verifying pinned archive `COPYING` and `BSD`. |
| Bare `(lemma, l_form, pos1)` pointers (`external_refs.unidic_key`) in `data/obligations/vocab-v1.json` | **ALLOWED (AFTER `COPYING` CHECK FOR PINNED RELEASE)** | Non-expressive alignment keys; `BSD-3-Clause` option is permissive. |
| Raw UniDic binary matrices (`sys.dic`, `matrix.bin`) or full lexicon CSVs committed to Git | **EXCLUDED FROM GIT (GITIGNORED LOCAL CACHE)** | Multi-hundred-MB third-party dictionary payload; keep user-fetched locally and record verbatim `BSD-3-Clause` notice in `THIRD_PARTY_LICENSES.md` if ever shipped with public releases (`LICENSING_CONSIDERATIONS.md` §6). |
| Electing `GPL-2.0` or `LGPL-2.1` terms for bundled Kotogram artifacts | **PROHIBITED BY POLICY** | Copyleft terms complicate future release options; always elect `BSD-3-Clause` after verifying `COPYING`. |

---

## 4. Known Risks, Premise Challenges & Verification Gaps

1. **Challenged premise (`GPL-2.0-or-later / LGPL-2.1-or-later` vs. exact `COPYING` wording):** Secondary summaries differ on whether UniDic's GPL/LGPL branches are stated as exact versions (`GPL-2.0` / `LGPL-2.1`, as noted in the Row 3 blueprint) or `or-later` (`GPL-2.0-or-later` / `LGPL-2.1-or-later`), and [`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md) §2.1 pins a single UniDic version without asserting `-or-later`. Because Kotogram **elects `BSD-3-Clause` exclusively** and verifies the pinned archive's `COPYING` + `BSD` files before ingest, GPL/LGPL version ambiguity never blocks Kotogram — do not assert `-or-later` without quoting the exact pinned `COPYING` text.
2. **UniDic license ≠ CEJC/BCCWJ corpus license:** UniDic's open tri-license covers **only** the morphological dictionary itself, **never** the proprietary NINJAL CEJC/BCCWJ corpus texts or research/education-only frequency tables (`cejc.md`, `bccwj.md`).
3. **Edition/version drift & polysemy collapse:** Different UniDic editions (`unidic-cwj` 2.x vs 3.x, `unidic-csj`, `unidic-lite` based on 2.1.2) differ in lemma normalization and POS granularity, and a single UniDic `(lemma, lForm, pos1)` tuple frequently spans `K = 1..15+` distinct JMdict senses ([`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md) Premise P3). Pin one version per edition and propagate sense-ambiguity intervals explicitly.

---

## 5. Clearance Gate Before Ingest & Future Public Release

- [x] **D12 personal-use local ingest cleared (`PersonalUseCataloged`):** Fetch a single pinned UniDic edition/version (e.g., `unidic-cwj` or `unidic-lite`) into gitignored `$HOME/.cache/kotogram-datasets/`, record `snapshot_version`, `source_sha256`, and `data_card_sha256`, inspect verbatim `COPYING` and `BSD` files to confirm `BSD-3-Clause` election, and commit zero `.dic`/CSV payloads to Git.
- [ ] **Before any future public/commercial release (`LICENSING_CONSIDERATIONS.md` §6):** Keep compiled dictionary binaries user-fetched offline, OR bundle the verbatim UniDic Consortium / NINJAL `BSD-3-Clause` notice from the pinned archive in `THIRD_PARTY_LICENSES.md` and release notices.

## 6. Primary Citations

- NINJAL UniDic Portal (Japanese): <https://clrd.ninjal.ac.jp/unidic/>
- NINJAL UniDic Portal (English): <https://clrd.ninjal.ac.jp/unidic/en/>
- NINJAL UniDic Download & License Information: <https://clrd.ninjal.ac.jp/unidic/download.html>
