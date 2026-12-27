---
schema_version: kotogram-data-card/v1
card_id: jawiki-ja
dataset_name: "Japanese Wikipedia Database Dumps (jawiki / ウィキペディア日本語版)"
custodian: "Wikimedia Foundation, Inc. & Wikipedia Contributors"
canonical_urls:
  - https://dumps.wikimedia.org/jawiki/
  - https://dumps.wikimedia.org/legal.html
  - https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use
  - https://creativecommons.org/licenses/by-sa/4.0/
epistemic_status: metadata_verified_not_downloaded
downloaded_in_repo: false
mit_repo_redistribution_status: PROHIBITED_RAW_IN_MIT_OFFLINE_FALLBACK_ONLY
commercial_use_status: PERMITTED_UNDER_CC_BY_SA_4_0_OR_GFDL
license_summary: "Dual-licensed Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA-4.0) and GNU Free Documentation License (GFDL-1.2-or-later) for most article text; embedded media files carry independent per-file licenses and are excluded from text dumps; ShareAlike conflicts with MIT relicensing of raw dumps or text derivatives"
last_verified_date: "2026-12-27"
---

# Data Card: Japanese Wikipedia Dumps (`jawiki`)

## 1. Dataset Overview & Intended Kotogram Role

- **What it is:** Official XML database dumps of the Japanese Wikipedia (`jawiki-YYYYMMDD-pages-articles*.xml.bz2`) published by the Wikimedia Foundation containing encyclopedic article wikitext across main-namespace pages and categories.
- **Intended role in Kotogram:** **Offline open-license written fallback** corpus (`open_written_fallback_provisional` mode in `data/obligations/vocab-v1.json`) for computing written-register Zipf rates and page/category `DP_norm` dispersion when NINJAL BCCWJ is not locally supplied or cleared for a run.
- **Explicit non-role:** **Never** a source of learner example sentences, definitions, or article excerpts in Kotogram; **never** a replacement for spoken conversational calibration (`CEJC` in the `70:30` spoken:written blend); and **never** committed raw under this repository's root MIT `LICENSE`.

---

## 2. Three-Axis Rights Separation

### Axis A: Access Rights

- **Public download:** Freely downloadable by anyone (individual, academic, or commercial) from `dumps.wikimedia.org/jawiki/` under the Wikimedia Foundation Terms of Use and `dumps.wikimedia.org/legal.html`.
- **Operational policy:** Use official dump archives rather than automated web scraping of live Wikipedia pages, and follow Wikimedia User-Agent identification and concurrent connection limits when fetching dumps locally.

### Axis B: Transform & Index Rights

- **Permitted locally (including commercial use):** Under `CC-BY-SA-4.0` (and `GFDL-1.2-or-later` where applicable), users may decompress XML dumps, strip MediaWiki markup/templates, filter strictly to main article namespace (`ns=0`, excluding redirects, talk/user pages, and disambiguation stubs), tokenize locally with a pinned morphological analyzer (`SudachiDict` or `UniDic`), and compute aggregate Zipf + `DP_norm` dispersion metrics in local non-Git scratch storage.
- **Media & quoted-content boundary:** Text dumps exclude binary media files, whose individual copyrights/licenses are governed per file on Wikimedia Commons or local project pages. Strip captions, file tags, and template boilerplate; discard all intermediate text immediately after counting so zero wikitext persists in build outputs.

### Axis C: Redistribute Rights

- **Raw XML dumps, extracted wikitext, or cleaned Wikipedia sentences in an MIT repo:** **STRICTLY PROHIBITED.** Redistributing Wikipedia text or text adaptations requires complying with **CC-BY-SA-4.0** (Attribution to Wikipedia contributors + link to license and source/revision history + indication of changes + **ShareAlike** under `CC-BY-SA-4.0` or compatible) or `GFDL`. ShareAlike is one-way incompatible with relicensing under Kotogram's root MIT `LICENSE`.
- **Derived aggregate statistics & tier labels (Decision Gate R3-2):** Even when zero raw text is shipped, committing derived `jawiki` frequency floats (`u_freq`) or coarse 5-tier labels (`core`/`mid`/`low`/`idiom`/`unweighted_tail`) into MIT-licensed `data/obligations/vocab-v1.json` requires explicit principal/legal sign-off on whether non-expressive statistical aggregates fall outside `CC-BY-SA-4.0` ShareAlike scope — OR keeping derived frequency outputs in an external digest-pinned artifact outside MIT Git while Git stores only structural obligation IDs and partition rules.

---

## 3. MIT Repository Firewall Rules

| Artifact Category | Status in Kotogram MIT Repo | Rationale |
| :--- | :--- | :--- |
| This data card, official Wikimedia URLs, and clean-room local streaming XML/frequency parser code | **ALLOWED (MIT)** | Independent software and factual metadata; contains zero Wikipedia text. |
| Raw `jawiki` `.xml`/`.bz2` dumps, `<mediawiki>` payloads, wikitext snippets, or extracted Wikipedia sentences | **PROHIBITED** (Hard Cap `<= 59` if merged) | Violates `CC-BY-SA-4.0` ShareAlike/Attribution under MIT; rejected by `kg-corpus` raw-JSON scanner (`wikitext`, `<mediawiki`) and `RESTRICTED_SOURCE_CARD_IDS`. |
| Marking `jawiki-ja` as `distribution_mode: "mit_distributable"` in `vocab-v1.json` | **PROHIBITED** (Hard Cap `<= 59`) | Enforced by `RESTRICTED_SOURCE_CARD_IDS` in `crates/kg-corpus`; `jawiki-ja` must stay `offline_reference_only`. |
| Derived `jawiki` numeric `u_freq` tables or tier labels committed under MIT | **PROHIBITED UNTIL DECISION GATE R3-2 CLEARED** | Requires principal/legal confirmation of statistical-aggregate boundary vs. external digest-pinned artifact. |
| Segregated `CC-BY-SA-4.0` derivative package outside MIT paths with full Wikipedia attribution and `LICENSE-CC-BY-SA-4.0` | **PERMITTED ONLY AFTER PRINCIPAL DUAL-LICENSE DECISION** | Complies with `CC-BY-SA-4.0` only when explicitly segregated from MIT relicensing and properly attributed. |

---

## 4. Known Risks, Premise Challenges & Verification Gaps

1. **Challenged premise (open Wikipedia dump ≠ MIT redistributable):** Although Japanese Wikipedia dumps are openly accessible and commercially usable, dual `CC-BY-SA-4.0` / `GFDL` ShareAlike obligations are incompatible with Kotogram's MIT license. Never commit raw dumps, cleaned sentences, or unsegregated text derivatives into the MIT tree.
2. **Severe encyclopedic written bias (cannot claim `70:30` spoken parity):** `jawiki` is heavily skewed toward encyclopedic proper nouns, dates, biographies, technical categories, and formal expository (`である`) prose while under-representing everyday spoken Japanese, casual contractions, and conversational discourse. Per Decision Gate R3-4, any open-fallback ranking built on `jawiki` MUST remain labeled `open_written_fallback_provisional` until a cleared spoken corpus (`CEJC` or equivalent) calibrates the `70:30` sensitivity grid in [`docs/spec/frequency-ranking.md`](../spec/frequency-ranking.md).
3. **Statistical-aggregate legal boundary (Decision Gate R3-2):** Legal/principal sign-off is required before committing even coarse `jawiki`-derived tier labels or `u_freq` floats into MIT-licensed `data/obligations/vocab-v1.json`.

---

## 5. Clearance Gate Before Ingest

- [ ] Obtain principal sign-off on Decision Gates R3-1 (external user-fetch architecture), R3-2 (statistical-aggregate boundary under `CC-BY-SA-4.0`), and R3-4 (`open_written_fallback_provisional` blend policy).
- [ ] Pin exact `jawiki-YYYYMMDD-pages-articles*.xml.bz2` snapshot version and SHA-256 digest in local ingest metadata (`source_sha256`).
- [ ] Enforce main-namespace (`ns=0`) filtering, immediate disposal of extracted text after counting, `distribution_mode: "offline_reference_only"`, and `DataRightsTag::RestrictedQuarantine` in `kg-corpus`.

## 6. Primary Citations

- Wikimedia Japanese Wikipedia Database Dumps: <https://dumps.wikimedia.org/jawiki/>
- Wikimedia Dump Legal & Licensing Information: <https://dumps.wikimedia.org/legal.html>
- Wikimedia Foundation Terms of Use: <https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use>
- Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0): <https://creativecommons.org/licenses/by-sa/4.0/>
