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
mit_repo_redistribution_status: PROHIBITED
commercial_use_status: REQUIRES_CASE_BY_CASE_NINJAL_APPROVAL
license_summary: "Proprietary / NINJAL Terms of Use (public SUW/LUW/POS/wtype frequency lists free for research & education; offline corpus requires usage contract; strict no-redistribution and no-Analogs clauses; commercial use reviewed case-by-case)"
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
- **Public BCCWJ frequency lists & modified frequency datasets in an MIT repo:** **PROHIBITED under MIT without written NINJAL CLRD permission.** Although publicly downloadable for research and education, secondary redistribution and commercial bundling are not cleared under an MIT/CC0 grant and require explicit review of `BCCWJ_frequencylist_manual_ver1_0.pdf` and written NINJAL CLRD approval.

---

## 3. MIT Repository Firewall Rules

| Artifact Category | Status in Kotogram MIT Repo | Rationale |
| :--- | :--- | :--- |
| This data card, official NINJAL URLs, and SUW/LUW alignment schema specs | **ALLOWED** | Factual metadata and clean-room architecture specs only. |
| Clean-room local ranking/parser code expecting a user-provided local BCCWJ frequency-list directory | **ALLOWED** | Does not redistribute NINJAL files; user fetches directly from NINJAL under their own eligible terms. |
| Raw BCCWJ corpus text, Chunagon/Shonagon query dumps, or extracted sentences | **PROHIBITED** (Hard Cap `<= 59` if merged) | Violates NINJAL no-redistribution / no-Analogs rules and third-party text copyrights. |
| Bundled `BCCWJ_frequencylist_*.zip`/TSV files or committed BCCWJ-derived numeric tables under MIT | **PROHIBITED** unless written NINJAL CLRD commercial/redistribution clearance is obtained | Research/education-only terms conflict with MIT's unrestricted commercial & redistribution license. |

---

## 4. Known Risks, Premise Challenges & Verification Gaps

1. **Challenged premise (public download ≠ MIT redistributable):** A free public download link on `clrd.ninjal.ac.jp` does NOT grant MIT or CC0 redistribution rights. Shipping BCCWJ frequency counts inside an MIT repo would redistribute research-only data under a permissive commercial license.
2. **Underlying third-party copyrights:** Because BCCWJ aggregates contemporary published Japanese books, magazines, and news articles, sentence-level extraction carries compounded third-party copyright risk in addition to NINJAL contract restrictions.
3. **Verification gap before ingest:** Download and archive (in private compliance records outside the MIT repo) the exact text of `BCCWJ_frequencylist_manual_ver1_0.pdf` and request written clarification from NINJAL CLRD on whether:
   - derived statistical rankings/buckets may be distributed in an MIT open-source repository, or
   - BCCWJ frequency ingestion must remain a local user-fetched step (or rely on a separate commercial/redistribution license).

---

## 5. Clearance Gate Before Ingest

- [ ] Inspect exact redistribution & commercial clauses in `BCCWJ_frequencylist_manual_ver1_0.pdf`.
- [ ] Obtain written NINJAL CLRD clearance for any redistributed derived frequency artifacts, OR keep BCCWJ weighting strictly local/user-fetched with zero BCCWJ data committed to the MIT repo.
- [ ] Enforce `DataRightsTag::RestrictedQuarantine` in `kg-corpus` so no BCCWJ text can ever pass staging promotion.

## 6. Primary Citations

- NINJAL BCCWJ Word List / Frequency List Portal: <https://clrd.ninjal.ac.jp/bccwj/en/freq-list.html>
- NINJAL Center for Language Resource and Development (CLRD): <https://clrd.ninjal.ac.jp/>
- NINJAL Chunagon Search Portal: <https://chunagon.ninjal.ac.jp/>
