---
schema_version: kotogram-data-card/v1
card_id: ninjal-cejc
dataset_name: "Corpus of Everyday Japanese Conversation (CEJC / 日本語日常会話コーパス)"
custodian: "National Institute for Japanese Language and Linguistics (NINJAL) / National Institutes for the Humanities (NIHU)"
canonical_urls:
  - https://www2.ninjal.ac.jp/conversation/
  - https://www2.ninjal.ac.jp/conversation/cejc/cejc-wc.html
  - https://chunagon.ninjal.ac.jp/
  - https://clrd.ninjal.ac.jp/
epistemic_status: metadata_verified_not_downloaded
downloaded_in_repo: false
mit_repo_redistribution_status: PROHIBITED
commercial_use_status: REQUIRES_SEPARATE_NINJAL_COMMERCIAL_CONTRACT
license_summary: "Proprietary / NINJAL-NIHU Terms of Use (free non-commercial research & education tier; separate paid/commercial contract required for commercial use; strict no-redistribution and no-Analogs clauses)"
last_verified_date: "2026-12-27"
---

# Data Card: NINJAL CEJC (Corpus of Everyday Japanese Conversation)

## 1. Dataset Overview & Intended Kotogram Role

- **What it is:** ~200-hour multi-setting spoken corpus of naturally occurring everyday Japanese conversation collected and annotated by NINJAL (including SUW/LUW morphological annotations, speaker/setting metadata, and companion monitor/official word & frequency tables such as `cejc-wc`).
- **Intended role in Kotogram:** Spoken-first lexical frequency and speaker/setting dispersion anchor (provisional `70%` spoken weight in the `70:30` CEJC:BCCWJ blend) plus spoken construction opportunity profiling.
- **Explicit non-role:** **Never** a source of example sentences, transcripts, audio snippets, or partial sentence extracts for Kotogram gameplay or test fixtures.

---

## 2. Three-Axis Rights Separation

### Axis A: Access Rights

| Channel / Edition | Permitted Users & Conditions | Cost / Gate |
| :--- | :--- | :--- |
| **Chunagon online search (`chunagon.ninjal.ac.jp`)** | Registered users for academic research and educational purposes under NINJAL copyright & data-protection terms. | Free registration; no bulk corpus download. |
| **Public word & word-count tables (`cejc-wc.html`)** | Downloadable lemma/word-form, POS, and word-type frequency tables and manuals offered free of charge **for research and educational purposes** (`研究、教育目的であれば無償で自由にお使いになれます`). | Free download; research/education scope only. |
| **Full offline / Paid / Commercial Edition** | Institutional/corporate R&D, profit-making products, or offline full-corpus processing. | Formal application & separate **Commercial Use License Contract** with NIHU/NINJAL (case-by-case terms/fees). |

### Axis B: Transform & Index Rights

- **Local non-commercial research / education indexing:** Permitted within the scope of authorized academic/educational use (e.g., computing local SUW/LUW frequency alignment, speaker/setting dispersion statistics, and sensitivity analyses in private/scratch workflows not redistributed as a product).
- **Commercial transformation, derivative databases, and ML/AI models:** Under NINJAL's formal licensing framework, "Derivative Works" (databases, software, and machine learning / AI models trained on corpus data) are governed by specific contract provisions and **require a commercial license** for non-academic/commercial use.
- **Hard transformation boundary ("Analogs"):** NINJAL corpus contracts explicitly **exclude "Analogs" of CEJC** from permitted derivative works. An "Analog" includes:
  - data or databases identical or similar to the corpus or its constituent recordings/texts,
  - translations of the corpus or its texts,
  - **extracts containing partial sentences or texts pulled directly from the corpus (even very small extracts)**,
  - summaries of the corpus or its texts, or
  - processed text data that reconstructs or exposes underlying raw corpus utterances.

### Axis C: Redistribute Rights

- **Raw corpus (audio, video, transcripts, annotations):** **STRICTLY PROHIBITED.** Cannot be uploaded, mirrored, shared with third parties, or bundled into any repository or release. Each authorized user must obtain access directly from NINJAL.
- **Analogs (partial sentences, extracts, translations, reconstructible subsets):** **STRICTLY PROHIBITED.**
- **Public `cejc-wc` frequency tables & derived weight tables in an MIT repo:** **PROHIBITED under MIT without written NINJAL CLRD clearance.** Because Kotogram's repository is MIT-licensed (granting unrestricted commercial use and redistribution to downstream recipients), committing `cejc-wc` tables or direct numeric copies of them into the MIT repository would exceed the free research/educational grant.

---

## 3. MIT Repository Firewall Rules

| Artifact Category | Status in Kotogram MIT Repo | Rationale |
| :--- | :--- | :--- |
| This data card, official NINJAL URLs, and citation metadata | **ALLOWED** | Factual governance documentation only. |
| Clean-room local ETL / alignment code reading a user-supplied local `cejc-wc` path (without shipping the data) | **ALLOWED** | Software does not redistribute NINJAL data; user must comply with NINJAL terms locally. |
| Raw CEJC transcripts, audio, video, or extracted example sentences | **PROHIBITED** (Hard Cap `<= 59` if merged) | Violates NINJAL no-redistribution & no-Analogs rules. |
| Downloaded `cejc-wc` zips/TSVs or committed CEJC-derived frequency tables under MIT | **PROHIBITED** unless written NINJAL commercial/redistribution clearance is recorded | Exceeds research/education-only terms; incompatible with MIT downstream rights. |

---

## 4. Known Risks, Premise Challenges & Verification Gaps

1. **Challenged premise (frequency tables vs. MIT):** Treating `cejc-wc` public downloads as open-data/MIT-compatible is unsafe. Their stated terms cover free *research and educational* use, not unrestricted commercial redistribution.
2. **Privacy / human-subjects sensitivity:** CEJC contains recorded everyday conversations of real participants; NINJAL enforces strict data-protection rules via registration and anti-redistribution terms.
3. **Verification gap before ingest:** Before any automated local ingest or commercial product use, inspect the exact PDF manual bundled on `cejc-wc.html` for the target version (e.g., Ver 202209 or newer) and obtain written confirmation from NINJAL CLRD regarding:
   - whether coarse rank-bucketed or blended utility priors computed from `cejc-wc` may be shipped in an open-source MIT software distribution, or
   - whether Kotogram must keep CEJC weighting strictly opt-in / user-fetched locally (or negotiate a commercial NINJAL license).

---

## 5. Clearance Gate Before Ingest

- [ ] Confirm target `cejc-wc` version manual terms in writing (redistribution & commercial product clause).
- [ ] Decide deployment path: (a) local user-fetched weighting only (zero NINJAL data in repo), OR (b) signed NINJAL commercial/redistribution license + segregated provenance record.
- [ ] Enforce `DataRightsTag::RestrictedQuarantine` in `kg-corpus` so no CEJC-sourced sentence can ever enter a live snapshot.

## 6. Primary Citations

- NINJAL CEJC Project Portal: <https://www2.ninjal.ac.jp/conversation/>
- NINJAL CEJC Vocabulary & Word Count Tables (`cejc-wc`): <https://www2.ninjal.ac.jp/conversation/cejc/cejc-wc.html>
- NINJAL Chunagon Search Portal: <https://chunagon.ninjal.ac.jp/>
- NINJAL Center for Language Resource and Development (CLRD): <https://clrd.ninjal.ac.jp/>
