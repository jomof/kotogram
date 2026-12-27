---
schema_version: kotogram-data-card/v1
card_id: aozora-bunko
dataset_name: "Aozora Bunko (青空文庫)"
custodian: "Aozora Bunko Volunteer Digital Library Project (青空文庫)"
canonical_urls:
  - https://www.aozora.gr.jp/
  - https://www.aozora.gr.jp/guide/kijyunn.html
  - https://www.aozora.gr.jp/index_pages/person_all.html
epistemic_status: metadata_verified_not_downloaded
downloaded_in_repo: false
personal_use_ingestion_status: PERMITTED_PERSONAL_USE_CATALOGED_VERIFIED_JP_PD_SUBSET_ONLY
mit_repo_redistribution_status: PROHIBITED_RAW_IN_MIT_OFFLINE_REFERENCE_ONLY
commercial_use_status: PERMITTED_ONLY_FOR_VERIFIED_PD_WORKS_JURISDICTION_CHECK_REQUIRED
licensing_catalog_ref: LICENSING_CONSIDERATIONS.md
license_summary: "Mixed catalog requiring strict work-by-work copyright hygiene: Japanese public-domain works (著作権フラグ: なし, authors deceased <= 1967 under Japan's non-retroactive 2018 life+70 amendment) are freely reusable in Japan; copyright-subsisting permission works (著作権フラグ: あり) are restricted to personal reading without individual rightsholder clearance; cross-jurisdiction PD status and Japanese post-mortem moral rights (著作者人格権) must be verified per work"
last_verified_date: "2026-12-27"
---

# Data Card: Aozora Bunko (青空文庫)

## 1. Dataset Overview & Intended Kotogram Role

- **What it is:** Volunteer-run Japanese digital library hosting plain-text (`.txt`) and XHTML editions of Japanese literary works (and some translations) alongside structured catalog metadata (`list_person_all_extended_utf8.zip`) recording per-work copyright flags (`著作権フラグ`), author/translator death dates, base editions (`底本`), and transcriber/proofreader credits.
- **Intended role in Kotogram:** **Optional offline written literary supplement** (filtered strictly to verified public-domain works) for historical/literary register cross-checks and validating `expansion_register` boundaries (`archaic_historical` exclusions in `data/obligations/vocab-v1.json`).
- **Explicit non-role:** **Never** a core contemporary spoken or written frequency anchor; **never** a source of Kotogram learner example sentences or literary excerpts; and **never** bulk-downloaded or committed into the MIT repository without work-by-work copyright filtering.

---

## 2. Three-Axis Rights Separation

### Axis A: Access Rights

| Catalog Tier (`著作権フラグ`) | Permitted Access & Scope (`kijyunn.html`) | Gate |
| :--- | :--- | :--- |
| **Copyright-expired in Japan (`著作権フラグ: なし`)** | Works whose Japanese copyright expired before Dec 30, 2018 (authors and any translators/co-authors deceased in or before `1967`, preserved by non-retroactivity when Japan's TPP11 amendment extended copyright from life+50 to life+70). Freely downloadable from `aozora.gr.jp`. | Free download; still requires per-work metadata and target-jurisdiction verification. |
| **Copyright-subsisting permission works (`著作権フラグ: あり`)** | Works published with living author or estate permission for free reading on Aozora Bunko. **Restricted to personal/private reading** unless the individual book card (`図書カード`) or file header grants an explicit license. | **EXCLUDED** from automated Kotogram ingest; fail-closed filter required. |

### Axis B: Transform & Index Rights

- **Verified Japanese PD subset (`著作権フラグ: なし` only):** Under `青空文庫収録ファイルの取り扱い規準` (`kijyunn.html`), format conversion, ruby/markup stripping, orthography normalization, local morphological tokenization (`SudachiDict`/`UniDic`), and aggregate statistical indexing are permitted in Japan for both non-commercial and commercial workflows, subject to Japanese statutory post-mortem moral rights (`著作者人格権`, Copyright Act Article 60) and non-Japanese jurisdiction checks where applicable.
- **Copyright-subsisting subset (`著作権フラグ: あり`):** **PROHIBITED** from automated corpus indexing, transformation, or derivative dataset generation unless each specific work carries an independently audited permissive license.

### Axis C: Redistribute Rights

- **Raw Aozora Bunko texts in Kotogram's MIT repository:** **PROHIBITED.** Even verified Japanese public-domain texts are kept outside this MIT repository to prevent third-party prose from entering the codebase, avoid cross-jurisdiction copyright errors (works PD in Japan may remain under copyright in the US or EU), and enforce Kotogram's original-authoring boundary.
- **External redistribution of verified PD texts (outside Kotogram MIT Git):** Permitted (free or commercial) in Japan under `kijyunn.html`; Aozora Bunko requests preserving title, author, base-edition (`底本`), transcriber, and proofreader provenance headers/footers.
- **Manifest schema constraint:** Because bare `"PD"` is not in `MIT_COMPATIBLE_LICENSES` in `crates/kg-corpus/src/obligations.rs`, any `aozora-bunko` provenance entry in `data/obligations/vocab-v1.json` MUST remain `distribution_mode: "offline_reference_only"` (`mit_repo_redistributable: false`).

---

## 3. D12 Personal-Use Cataloged & Repository Firewall Rules

Under Principal Ruling **D12** (2026-12-27, Personal-Use Only root [`LICENSE`](../../LICENSE) and [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md)), local personal-use literary cross-checks on the fail-closed verified Japanese public-domain subset (`著作権フラグ: なし`, every author/translator deceased `<= 1967`) in gitignored `$HOME/.cache/kotogram-datasets/` with pinned SHA-256 verification are **PERMITTED** (`PersonalUseCataloged` / `OfflineReferenceOnly`). Copyright-subsisting works (`著作権フラグ: あり`) and raw literary texts in Git remain strictly prohibited (`cap <= 59`).

| Artifact Category | Status Under D12 Personal-Use Repo | Rationale |
| :--- | :--- | :--- |
| This data card, `LICENSING_CONSIDERATIONS.md` catalog entry, official Aozora Bunko URLs, and clean-room fail-closed catalog filter / statistical code | **ALLOWED** | Independent software and factual governance metadata; zero literary text. |
| Local personal-use statistical/literary cross-checks strictly on verified JP PD works (`著作権フラグ: なし`, deceased `<= 1967`, `distribution_mode: "personal_use_cataloged"`, `mit_repo_redistributable: false`) in gitignored local cache | **PERMITTED (LOCAL PERSONAL USE ONLY)** | Authorized by D12; keeps raw texts outside Git and excludes all `著作権フラグ: あり` works fail-closed. |
| Unfiltered Aozora Bunko mirrors or any `著作権フラグ: あり` (copyright-subsisting) files | **PROHIBITED** (Hard Cap `<= 59`) | Unauthorized copying/redistribution of copyrighted works offered for personal reading only. |
| Raw `.txt`/XHTML Aozora literary works or extracted sentences/passages committed to Git (even from `著作権フラグ: なし` works) | **PROHIBITED** | Violates Kotogram's zero-third-party-text repo firewall and creates cross-jurisdiction PD risk. |
| Marking `aozora-bunko` as `mit_distributable` / `mit_repo_redistributable: true` | **PROHIBITED** (Hard Cap `<= 59`) | Bare `"PD"` is not MIT-redistributable; cross-jurisdiction PD and Art. 60 moral-rights checks are required before any public release (`LICENSING_CONSIDERATIONS.md` §6). |

---

## 4. Known Risks, Premise Challenges & Verification Gaps

1. **Challenged premise (Aozora Bunko ≠ uniformly Public Domain):** Treating Aozora Bunko as a blanket `"PD"` corpus is false. The catalog mixes `著作権フラグ: なし` (Japanese PD) with `著作権フラグ: あり` (copyright-subsisting works restricted to personal reading), as well as translated works where the **translator's** copyright can outlive the original author's. Ingest tooling MUST fail closed unless every author and translator on the work is verified deceased `<= 1967` and `著作権フラグ == なし`.
2. **2018 Japanese life+70 freeze & cross-jurisdiction copyright mismatch:** Japan extended copyright protection from life+50 to life+70 on December 30, 2018 without retroactivity (locking Japanese PD additions from newly deceased authors until January 1, 2039). Crucially, Japanese PD status does **not** guarantee public-domain status in the United States (where works published from 1931 onward can remain protected under 95-year/URAA terms) or the EU (life+70). Any cross-border commercial distribution must verify target-jurisdiction copyright expiry work by work.
3. **Severe Meiji–early Showa literary skew:** Because Japanese PD coverage stops at authors deceased `<= 1967`, the PD subset is heavily weighted toward Meiji, Taisho, and early Showa literary vocabulary, historical orthography (`旧字・旧かな`), and formal prose. It is unsuitable as a core contemporary `V` frequency anchor (see [`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md) §7).

---

## 5. Clearance Gate Before Ingest & Future Public Release

- [x] **D12 personal-use local ingest rules (`PersonalUseCataloged`):** Enforce fail-closed catalog filter checking `著作権フラグ == なし` and every listed author/translator death date `<= 1967`, pin `list_person_all_extended_utf8.zip` SHA-256 (`source_sha256`) and `data_card_sha256` in local non-Git storage, keep `mit_repo_redistributable: false`, and commit zero raw literary texts to Git.
- [ ] **Before any future public/commercial release (`LICENSING_CONSIDERATIONS.md` §6):** Audit per-work target-jurisdiction copyright expiry (US 95-year/URAA, EU life+70, JP Art. 60 moral rights) and retain `底本`/transcriber/proofreader credits for any work influencing distributed artifacts.

## 6. Primary Citations

- Aozora Bunko Portal: <https://www.aozora.gr.jp/>
- Aozora Bunko File Handling Standards (`青空文庫収録ファイルの取り扱い規準`): <https://www.aozora.gr.jp/guide/kijyunn.html>
- Aozora Bunko Author & Work Catalog: <https://www.aozora.gr.jp/index_pages/person_all.html>
