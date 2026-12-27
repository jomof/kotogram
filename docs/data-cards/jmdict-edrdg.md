---
schema_version: kotogram-data-card/v1
card_id: edrdg-jmdict
dataset_name: "JMdict (Japanese-Multilingual Dictionary) & Related EDRDG Dictionary Files"
custodian: "Electronic Dictionary Research and Development Group (EDRDG) / James William Breen"
canonical_urls:
  - https://www.edrdg.org/edrdg/licence.html
  - https://creativecommons.org/licenses/by-sa/4.0/
epistemic_status: metadata_verified_not_downloaded
downloaded_in_repo: false
personal_use_ingestion_status: PERMITTED_PERSONAL_USE_CATALOGED_JMDICT_E_ONLY
mit_repo_redistribution_status: RESTRICTED_DUAL_LICENSE_OR_EXTERNAL_ID_ONLY
commercial_use_status: PERMITTED_UNDER_CC_BY_SA_4_0
licensing_catalog_ref: LICENSING_CONSIDERATIONS.md
license_summary: "EDRDG General Dictionary Licence — Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0) for core Japanese/English database (JMdict_e); separate third-party volunteer copyrights apply to non-English glosses"
last_verified_date: "2026-12-27"
---

# Data Card: JMdict (EDRDG)

## 1. Dataset Overview & Intended Kotogram Role

- **What it is:** Sense-structured Japanese-English (and multilingual) electronic dictionary maintained by James William Breen and the Electronic Dictionary Research and Development Group (EDRDG), assigning stable entry sequence numbers (`ent_seq`), kanji/reading elements (`keb`/`reb`), part-of-speech/usage flags, and discrete glossed senses.
- **Intended role in Kotogram:** External sense-inventory crosswalk (`lexeme × sense × reading/use`) anchoring Kotogram's versioned Vocabulary Obligations (`V`), avoiding conflation of raw kanji spellings or productive inflections with distinct senses.
- **Explicit non-role:** Not a frequency ranking, not a pedagogical progression, and **never** raw XML/gloss dumps committed to Git (nor silently relicensed under MIT or proprietary terms in any future public release; see [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md)).

---

## 2. Three-Axis Rights Separation

### Axis A: Access Rights

- **Public access:** Freely downloadable by anyone (individual, academic, or commercial) from EDRDG distribution mirrors under the EDRDG General Dictionary Licence (CC BY-SA 4.0; earlier historical iterations used CC BY-SA 3.0).
- **Liability & indemnity:** Under the EDRDG licence statement, users assume all liability for use or misuse of the files and agree not to hold EDRDG or its members liable for actions or events resulting from their use.

### Axis B: Transform & Index Rights

- **Permitted (including commercial use):** Under CC BY-SA 4.0, you are free to adapt, remix, transform, and build upon JMdict data — including converting JMdict XML into JSON, SQLite/`redb` indexes, normalized lemma×sense crosswalks, or application databases — for both non-commercial and commercial purposes.
- **Scope caveat (multilingual glosses):** Core database structure, Japanese elements, and **English** glosses are copyrighted by James William Breen and EDRDG under CC BY-SA 4.0. **Non-English** translational equivalents (French, German, Dutch, Russian, etc.) carry separate copyrights held by their respective volunteer compilers. Kotogram should ingest **JMdict_e (Japanese + English only)** unless every additional language's attribution/license chain is separately cleared.

### Axis C: Redistribute Rights

- **Permitted ONLY under CC BY-SA 4.0 (ShareAlike) + Mandatory Attribution:**
  1. **Attribution (BY):** Must credit James William Breen and the Electronic Dictionary Research and Development Group (EDRDG), link to <https://www.edrdg.org/edrdg/licence.html> and CC BY-SA 4.0, indicate whether changes were made, and never imply EDRDG endorsement.
  2. **ShareAlike (SA):** Any redistributed adaptation, database, JSON export, or derived gloss file built directly upon JMdict **MUST** be distributed under **CC BY-SA 4.0** (or a CC-BY-SA-4.0-compatible license). You **cannot** relicense JMdict derivatives under MIT, Apache-2.0, or proprietary all-rights-reserved terms.
- **Critical MIT compatibility boundary:**
  - Code that parses or queries JMdict remains **MIT**.
  - A clean-room vocabulary inventory containing ONLY **original Opus/Fable-authored definitions** plus bare external `jmdict_ent_seq` integer cross-references (without copying JMdict's copyrighted glosses or database structure) avoids shipping a JMdict derivative inside MIT paths (subject to legal confirmation if bulk structural mappings are committed).
  - Any bundled JMdict XML, JSON, or derived gloss/sense file MUST live in a **clearly segregated dual-licensed `CC-BY-SA-4.0` package/directory** (with explicit `LICENSE-CC-BY-SA-4.0` and `NOTICE` files and explicit exclusion from MIT relicensing), OR be **fetched locally at build/setup time** by users rather than committed to the MIT repository.

---

## 3. D12 Personal-Use Cataloged & Repository Firewall Rules

Under Principal Ruling **D12** (2026-12-27, Personal-Use Only root [`LICENSE`](../../LICENSE) and [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md)), local personal-use ingestion of **`JMdict_e`** into gitignored cache storage (`$HOME/.cache/kotogram-datasets/`) with pinned SHA-256 verification is **PERMITTED** under `PersonalUseCataloged` provenance. Raw XML/gloss dumps and private `.redb` learner state remain strictly prohibited in Git (`cap <= 59`).

| Artifact Category | Status Under D12 Personal-Use Repo | Rationale |
| :--- | :--- | :--- |
| This data card, `LICENSING_CONSIDERATIONS.md` catalog entry, schema definitions, and clean-room JMdict XML parser code | **ALLOWED** | Independent software and factual governance metadata; contains zero JMdict data. |
| Local personal-use fetch & indexing of **`JMdict_e`** in gitignored `$HOME/.cache/kotogram-datasets/` with pinned SHA-256 (`distribution_mode: "personal_use_cataloged"`, `mit_repo_redistributable: false`) | **PERMITTED (LOCAL PERSONAL USE ONLY)** | Authorized by D12 and `CC-BY-SA-4.0` transform rights; cataloged in `LICENSING_CONSIDERATIONS.md` for pre-public-release clearance. |
| Bare external reference IDs (`jmdict_ent_seq`, `jmdict_sense_index`) linking original Kotogram-authored LP entries to external JMdict entries | **ALLOWED** | Factual pointer IDs only; zero copied JMdict glosses or raw XML. |
| Raw `JMdict.xml` / `JMdict_e.xml`, transformed JSON/SQLite extracts, or copied JMdict glosses committed to Git or marked `mit_distributable` | **PROHIBITED** (Hard Cap `<= 59`) | Violates repository firewall (`FORBIDDEN_PAYLOAD_KEYS` / `FORBIDDEN_PAYLOAD_MARKERS`) and `CC-BY-SA-4.0` ShareAlike/Attribution obligations if redistributed. |
| Segregated `JMdict_e` derivative package clearly marked `CC-BY-SA-4.0` with EDRDG/Breen attribution and non-English glosses stripped | **FUTURE PUBLIC RELEASE ONLY (SEE `LICENSING_CONSIDERATIONS.md` §6)** | Complies with `CC-BY-SA-4.0` only when explicitly segregated from first-party licensing and properly attributed. |

---

## 4. Known Risks, Premise Challenges & Verification Gaps

1. **Challenged premise (MIT repo + JMdict crosswalk):** Treating JMdict as "free to drop into an MIT repo" is false. While JMdict is open and commercially usable, **CC BY-SA 4.0 ShareAlike is one-way incompatible with MIT**. Any redistributed JMdict derivative must stay CC BY-SA 4.0.
2. **Non-English copyright tangle:** Ingesting full multilingual `JMdict` pulls in separate third-party volunteer copyrights. Restrict any future ingest strictly to English-only **`JMdict_e`**.
3. **Sense-drift across snapshots:** JMdict `ent_seq` numbers are stable, whereas individual sense ordering can shift across XML releases. Pin an exact JMdict release date + SHA-256 checksum in the edition manifest (`edition_digest`) when ratifying `V`.

---

## 5. Clearance Gate Before Ingest & Future Public Release

- [x] **D12 personal-use local ingest cleared (`PersonalUseCataloged`):** Fetch English-only **`JMdict_e`** directly into gitignored local cache (`$HOME/.cache/kotogram-datasets/`), record exact release date and SHA-256 (`source_sha256`), pin this data card's `data_card_sha256`, keep `mit_repo_redistributable: false`, and commit zero raw XML/glosses to Git.
- [ ] **Before any future public/commercial release (`LICENSING_CONSIDERATIONS.md` §6):** Decide between (a) local build-time user fetch of `JMdict_e` (zero JMdict data shipped), OR (b) explicit dual-licensed `CC-BY-SA-4.0` data directory with `LICENSE-CC-BY-SA-4.0` + EDRDG/Breen `NOTICE` in CLI (`kg --version` / credits), Web Component footer, and release notices.

## 6. Primary Citations

- EDRDG General Dictionary Licence Statement: <https://www.edrdg.org/edrdg/licence.html>
- Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0): <https://creativecommons.org/licenses/by-sa/4.0/>
