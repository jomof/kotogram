---
schema_version: kotogram-data-card/v1
card_id: ninjal-bccwj
dataset_name: "Balanced Corpus of Contemporary Written Japanese (BCCWJ / 現代日本語書き言葉均衡コーパス)"
custodian: "National Institute for Japanese Language and Linguistics (NINJAL) / Center for Language Resource and Development (CLRD)"
canonical_urls:
  - https://clrd.ninjal.ac.jp/bccwj/en/freq-list.html
  - https://clrd.ninjal.ac.jp/
  - https://chunagon.ninjal.ac.jp/
epistemic_status: metadata_verified_not_downloaded
downloaded_in_repo: false
personal_use_ingestion_status: PERMITTED_PERSONAL_USE_CATALOGED_PUBLIC_FREQ_LISTS_ONLY
mit_repo_redistribution_status: PROHIBITED
commercial_use_status: REQUIRES_CASE_BY_CASE_NINJAL_APPROVAL
licensing_catalog_ref: LICENSING_CONSIDERATIONS.md
license_summary: "Proprietary / NINJAL Terms of Use (public SUW/LUW/POS/wtype frequency lists free for non-commercial research, education, and personal study; offline corpus requires usage contract; strict no-redistribution, no-derivative-dictionary-redistribution, and no-Analogs clauses; commercial use reviewed case-by-case)"
last_verified_date: "2026-12-27"
---

# Data Card: NINJAL BCCWJ (Balanced Corpus of Contemporary Written Japanese)

## 1. Dataset Overview & Intended Kotogram Role

- **What it is:** Large-scale balanced corpus of contemporary written Japanese across multiple genres (books, magazines, newspapers, white papers, blogs, Q&A, textbooks, legal documents, etc.) maintained by NINJAL CLRD, with companion downloadable word frequency lists (`BCCWJ_frequencylist_suw_ver1_0.zip`, `BCCWJ_frequencylist_luw_ver1_0.zip` / `v2`, `pos`, `wtype`) and manual (`BCCWJ_frequencylist_manual_ver1_0.pdf`).
- **Intended role in Kotogram:** Written-genre frequency and cross-genre dispersion baseline (provisional `30%` written weight in the `70:30` CEJC:BCCWJ blend), plus written/formal register contrast calibration and SUW/LUW alignment reference.
- **Explicit non-role:** **Never** a source of example sentences, excerpts, or third-party copyrighted book/news text inside Kotogram gameplay or test suites.

---

## 2. Three-Axis Rights Separation

### Axis A: Access Rights

| Channel / Edition | Permitted Users & Conditions | Cost / Gate |
| :--- | :--- | :--- |
| **Public BCCWJ Frequency Lists (`clrd.ninjal.ac.jp/bccwj/en/freq-list.html`)** | Publicly downloadable SUW, LUW, POS, and word-type frequency lists plus `BCCWJ_frequencylist_manual_ver1_0.pdf`, provided **free for research and educational purposes** (`研究、教育目的であれば無償で自由にお使いになれます`). | Free download; research/education scope only. |
| **Online Search Tools (Shonagon / Chunagon / NLB)** | Registered users for academic/personal search with mandatory citation in published work. | Free registration; no bulk download or snippet redistribution. |
| **Full Paid / Offline Edition** | Academic/non-commercial institutional contracts or separate commercial contracts. | Formal usage contract with NINJAL; commercial use requires individual case-by-case approval. |

### Axis B: Transform & Index Rights

- **Local non-commercial research / education indexing:** Permitted on locally downloaded frequency lists (SUW/LUW lemma alignment, log-normalization, genre dispersion analysis, sensitivity testing across `50:50` / `70:30` / `85:15` blends) within research/educational bounds.
- **Full-corpus text transformation & "Analogs" ban:** Standard NINJAL corpus contracts strictly prohibit creating distributable **"Analogs of BCCWJ"** — including extracted partial sentences, text translations, summaries, or databases that replicate or expose underlying copyrighted written works.
- **Commercial indexing / product embedding:** Using BCCWJ corpus data or frequency derivatives in a commercial product or unrestricted open-source commercial software bundle requires prior consultation and case-by-case approval from NINJAL CLRD.

### Axis C: Redistribute Rights

- **Full corpus / raw text / partial sentence extracts ("Analogs"):** **STRICTLY PROHIBITED.** BCCWJ samples third-party copyrighted books, newspapers, magazines, and web sources; redistributing raw text or partial excerpts infringes both NINJAL's contract and underlying authors' copyrights.
- **Public BCCWJ frequency lists & modified frequency datasets in public/MIT repos:** **STRICTLY PROHIBITED without written NINJAL CLRD permission.** Under Principal Ruling **D12** (2026-12-27), Kotogram's root [`LICENSE`](../../LICENSE) is **Personal-Use Only (no public redistribution)**, allowing local personal-use indexing of publicly downloaded `BCCWJ_frequencylist_*` tables in gitignored local cache (`$HOME/.cache/kotogram-datasets/`) under `PersonalUseCataloged` provenance. All BCCWJ-derived frequency tables MUST be removed or cleared by written NINJAL CLRD approval before any future public or commercial release (see [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md) §6).

---

## 3. D12 Personal-Use Cataloged & Repository Firewall Rules

| Artifact Category | Status Under D12 Personal-Use Repo | Rationale |
| :--- | :--- | :--- |
| This data card, `LICENSING_CONSIDERATIONS.md` catalog entry, official NINJAL URLs, and SUW/LUW alignment schema specs | **ALLOWED** | Factual metadata and clean-room architecture specs only. |
| Clean-room local ranking/parser code reading locally fetched `BCCWJ_frequencylist_*` files in gitignored `$HOME/.cache/kotogram-datasets/` with pinned SHA-256 (`distribution_mode: "personal_use_cataloged"`, `mit_repo_redistributable: false`) | **PERMITTED (LOCAL PERSONAL USE ONLY)** | Authorized by D12 under NINJAL's non-commercial research/education/personal scope; zero redistribution or derivative dictionary sharing. |
| Raw BCCWJ corpus text, Chunagon/Shonagon query dumps, or extracted sentences ("Analogs") | **PROHIBITED** (Hard Cap `<= 59`) | Violates NINJAL no-redistribution / no-Analogs rules and third-party text copyrights; blocked permanently even under Personal-Use Only. |
| Bundled `BCCWJ_frequencylist_*.zip`/TSV files committed to Git, uncataloged BCCWJ data, or marking `ninjal-bccwj` as `mit_distributable` / `mit_repo_redistributable: true` | **PROHIBITED** (Hard Cap `<= 59`) | Exceeds non-commercial personal/research scope; enforced fail-closed by `kg-corpus` and `kg-contracts::audit_evidence`. |

---

## 4. Known Risks, Premise Challenges & Verification Gaps

1. **Challenged premise (public download ≠ MIT redistributable):** A free public download link on `clrd.ninjal.ac.jp` does NOT grant MIT or CC0 redistribution rights. Shipping BCCWJ frequency counts inside an MIT repo would redistribute research-only data under a permissive commercial license.
2. **Underlying third-party copyrights:** Because BCCWJ aggregates contemporary published Japanese books, magazines, and news articles, sentence-level extraction carries compounded third-party copyright risk in addition to NINJAL contract restrictions.
3. **Verification gap before ingest:** Download and archive (in private compliance records outside the MIT repo) the exact text of `BCCWJ_frequencylist_manual_ver1_0.pdf` and request written clarification from NINJAL CLRD on whether:
   - derived statistical rankings/buckets may be distributed in an MIT open-source repository, or
   - BCCWJ frequency ingestion must remain a local user-fetched step (or rely on a separate commercial/redistribution license).

---

## 5. Clearance Gate Before Ingest & Future Public Release

- [x] **D12 personal-use local ingest cleared (`PersonalUseCataloged`):** Fetch public `BCCWJ_frequencylist_*` SUW/LUW tables directly from official NINJAL URLs (zero login/CAPTCHA/EULA bypass) into gitignored `$HOME/.cache/kotogram-datasets/`, pin `source_sha256` and `data_card_sha256`, keep `mit_repo_redistributable: false`, commit zero raw zips/TSVs or "Analogs" to Git.
- [ ] **Before any future public/commercial release (`LICENSING_CONSIDERATIONS.md` §6):** Remove all BCCWJ-derived counts/tables from distributed artifacts (keeping BCCWJ strictly local/user-fetched or swapping to cleared open written corpora), **OR** obtain written NINJAL CLRD commercial & redistribution clearance after reviewing `BCCWJ_frequencylist_manual_ver1_0.pdf`.
- [x] Enforce `DataRightsTag::RestrictedQuarantine` and `FORBIDDEN_PAYLOAD_KEYS` in `kg-corpus` so no BCCWJ text can ever pass staging promotion or manifest validation.

## 6. Primary Citations

- NINJAL BCCWJ Word List / Frequency List Portal: <https://clrd.ninjal.ac.jp/bccwj/en/freq-list.html>
- NINJAL Center for Language Resource and Development (CLRD): <https://clrd.ninjal.ac.jp/>
- NINJAL Chunagon Search Portal: <https://chunagon.ninjal.ac.jp/>
