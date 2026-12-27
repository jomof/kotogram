---
schema_version: kotogram-data-card/v1
card_id: tatoeba-tanaka-rejected
dataset_name: "Tatoeba Sentence Corpus & Tanaka Corpus (REJECTED — Prohibited Source)"
custodian: "Tatoeba Association (tatoeba.org) / Prof. Yasuhito Tanaka & EDRDG Contributors"
canonical_urls:
  - https://tatoeba.org/en/terms_of_use
  - https://tatoeba.org/en/downloads
  - https://www.edrdg.org/wiki/index.php/Tanaka_Corpus
epistemic_status: metadata_verified_not_downloaded
downloaded_in_repo: false
personal_use_ingestion_status: REJECTED_AND_PROHIBITED_EVEN_UNDER_D12
mit_repo_redistribution_status: REJECTED_AND_PROHIBITED
commercial_use_status: REJECTED_BY_KOTOGRAM_POLICY
licensing_catalog_ref: LICENSING_CONSIDERATIONS.md
license_summary: "REJECTED / PROHIBITED (including under Principal Ruling D12 Personal-Use Only): Tatoeba default text is CC-BY-2.0-FR (requiring per-contributor attribution across thousands of users) mixed with contributor-elected CC0-1.0 originals, per-recording audio licenses, and legacy Public Domain Tanaka Corpus pairs whose subsequent Tatoeba edits and translations inherit CC-BY-2.0-FR; additionally disqualified for non-native L2 errors and literal translationese"
last_verified_date: "2026-12-27"
---

# Data Card: Tatoeba & Tanaka Corpus (**REJECTED**)

## 1. Dataset Overview & Explicit Rejection Decision

- **What it is:** Crowdsourced multilingual sentence-translation bank (`tatoeba.org`) whose Japanese–English base incorporates and extends the legacy **Tanaka Corpus** (compiled by Prof. Yasuhito Tanaka and university students, later curated through EDRDG/Breen/Blay and imported into Tatoeba).
- **Intended role in Kotogram:** **NONE — EXPLICITLY REJECTED.** This data card is a permanent negative governance record blocking Tatoeba and Tanaka Corpus data from entering any Kotogram pipeline.
- **Explicit prohibition (both lanes):** **STRICTLY PROHIBITED** from:
  1. **Frequency ranking & `u_freq` / `DP_norm` computation** (disqualified by small translated sample bias, L2 phrasing skew, and [`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md) §1 exclusions), AND
  2. **Example sentence authoring, translation glossing, or test fixtures** (violates Kotogram's original Opus/Fable learner-prose mandate and introduces mixed-license attribution contamination and unnatural translationese).

---

## 2. Three-Axis Rights Separation

### Axis A: Access Rights

- **Upstream availability:** Publicly downloadable from `tatoeba.org/en/downloads` (and legacy Tanaka Corpus archives via EDRDG).
- **Kotogram access policy:** **DO NOT DOWNLOAD OR STAGE.** No Kotogram build script, CI workflow, ETL pipeline, or authoring lane may fetch or ingest Tatoeba or Tanaka Corpus dumps.

### Axis B: Transform & Index Rights

- **Rejected by Kotogram policy:** Although upstream `CC-BY-2.0-FR` and public-domain terms allow technical parsing under attribution conditions, Tatoeba exports mix multiple incompatible provenance streams:
  - **Default sentences, edits, and translations:** Licensed under **`CC-BY-2.0-FR`**, requiring attribution to individual contributor accounts across thousands of authors.
  - **Contributor `CC0-1.0` subset:** Applies **only** to original sentences authored by the contributor; translations of a `CC0` sentence and community edits to legacy Tanaka pairs are derivative works that inherit **`CC-BY-2.0-FR`**.
  - **Audio recordings:** Governed by separate per-contributor licenses.
- **Linguistic disqualification:** Indexing Tatoeba/Tanaka for lexical or grammatical frequency produces severely skewed counts driven by short English-to-Japanese translation templates rather than natural Japanese usage.

### Axis C: Redistribute Rights

- **All Tatoeba and Tanaka Corpus content in Kotogram's MIT repository:** **STRICTLY PROHIBITED.**
  - `CC-BY-2.0-FR` per-contributor attribution burdens conflict with clean MIT redistribution and cannot be relicensed under MIT.
  - Even isolated legacy Tanaka Corpus public-domain pairs are **PROHIBITED** from Kotogram because community edits complicate provenance separation and the underlying student-authored pairs fail Kotogram's natural-Japanese quality bar.
  - Paraphrasing or "cleaning up" Tatoeba/Tanaka sentences to create Kotogram prompts is equally **PROHIBITED** (derivative-work contamination and violation of original-authoring rules).

---

## 3. D12 Personal-Use & Repository Firewall Rules (Permanent Rejection)

Transitioning Kotogram from MIT to Personal-Use Only under Principal Ruling **D12** (2026-12-27; [`LICENSE`](../../LICENSE), [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md)) does **NOT** unban Tatoeba or Tanaka Corpus. Both remain permanently rejected for learner prose quality and mixed-provenance licensing reasons, and are hard-blocked even under `PersonalUseCataloged` (`HardCapKind::UnlicensedContentInRepo`, `cap <= 59`).

| Artifact Category | Status Under D12 Personal-Use Repo | Rationale |
| :--- | :--- | :--- |
| This rejection data card, `LICENSING_CONSIDERATIONS.md` §3.2 rejection entry, and blocklist entries (`tatoeba-tanaka`, `tatoeba-tanaka-rejected` in `kg-corpus` & `kg-contracts`) | **ALLOWED** | Factual governance guardrail documenting the permanent rejection; zero corpus text. |
| Tatoeba TSV/CSV dumps, API exports, legacy Tanaka `examples.utf`, or any mined sentence pairs (even in local cache) | **PROHIBITED** (Hard Cap `<= 59`) | `CC-BY-2.0-FR` mixed-provenance contamination, L2 translationese, and policy ban; blocked by `REJECTED_SOURCE_CARD_IDS` and `DataRightsTag::RestrictedQuarantine`. |
| Frequency counts, dispersion statistics, or `u_freq` priors derived from Tatoeba/Tanaka | **PROHIBITED** (Hard Cap `<= 59`) | Excluded by Row 3 governance and [`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md) §1 (translated/L2 skew). |
| Marking `tatoeba-tanaka` or `tatoeba-tanaka-rejected` as `personal_use_cataloged`, `mit_distributable`, or `cleared` in manifests or audit evidence | **PROHIBITED** (Hard Cap `<= 59`) | Explicitly hard-blocked in `crates/kg-corpus/src/{types.rs,obligations.rs,freq.rs}` and `crates/kg-contracts/src/audit_evidence.rs`. |

---

## 4. Known Risks, Premise Challenges & Rejection Rationale

1. **Challenged premise ("Tanaka is PD / Tatoeba offers CC0, so mining a filtered subset is safe"):** **False.** Tatoeba's default license is **`CC-BY-2.0-FR`**. Whenever contributors translate a `CC0` sentence or edit a legacy Tanaka pair, the resulting text carries `CC-BY-2.0-FR` attribution obligations across thousands of usernames. Even unedited legacy Tanaka pairs remain disqualified on pedagogical quality.
2. **Non-native L2 errors and literal translationese:** Both legacy Tanaka student submissions and crowdsourced Tatoeba contributions contain substantial rates of non-native phrasing, awkward literal calques from English, unnatural register mixing, and unproofread grammatical errors. Shipping or adapting them degrades learner outcomes and violates Kotogram's native-calibrated original authoring standard.
3. **Invalid frequency signal:** Sentence-translation banks are tiny, topic-narrow, and dominated by repetitive textbook-style translated clauses rather than natural Japanese conversation (`CEJC`) or balanced written genres (`BCCWJ`).

---

## 5. Enforcement & Blocklist Controls

- [x] `tatoeba-tanaka` and `tatoeba-tanaka-rejected` are hardcoded in `RESTRICTED_SOURCE_CARD_IDS` and `REJECTED_SOURCE_CARD_IDS` in `crates/kg-corpus/src/{types.rs,obligations.rs,freq.rs}`, `crates/kg-corpus/src/grammar_obligations.rs`, and `crates/kg-contracts/src/audit_evidence.rs` (blocking `mit_distributable` AND `personal_use_cataloged`, firing Hard Cap `<= 59`).
- [x] `DataRightsTag::PersonalUseCataloged` and `DataRightsTag::RestrictedQuarantine` in `kg-corpus` reject `tatoeba-tanaka` / `tatoeba-tanaka-rejected` at staging promotion and snapshot verification.
- [ ] Reject any PR, ingest script, or authoring prompt that fetches `tatoeba.org`, `examples.utf`, or Tanaka Corpus text.

## 6. Primary Citations

- Tatoeba Terms of Use: <https://tatoeba.org/en/terms_of_use>
- Tatoeba Downloads & License Overview: <https://tatoeba.org/en/downloads>
- EDRDG Wiki — Tanaka Corpus Documentation: <https://www.edrdg.org/wiki/index.php/Tanaka_Corpus>
