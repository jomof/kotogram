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
mit_repo_redistribution_status: RESTRICTED_DUAL_LICENSE_OR_EXTERNAL_ID_ONLY
commercial_use_status: PERMITTED_UNDER_CC_BY_SA_4_0
license_summary: "EDRDG General Dictionary Licence — Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0) for core Japanese/English database; separate third-party volunteer copyrights apply to non-English glosses"
last_verified_date: "2026-12-27"
---

# Data Card: JMdict (EDRDG)

## 1. Dataset Overview & Intended Kotogram Role

- **What it is:** Sense-structured Japanese-English (and multilingual) electronic dictionary maintained by James William Breen and the Electronic Dictionary Research and Development Group (EDRDG), assigning stable entry sequence numbers (`ent_seq`), kanji/reading elements (`keb`/`reb`), part-of-speech/usage flags, and discrete glossed senses.
- **Intended role in Kotogram:** External sense-inventory crosswalk (`lexeme × sense × reading/use`) anchoring Kotogram's versioned Vocabulary Obligations (`V`), avoiding conflation of raw kanji spellings or productive inflections with distinct senses.
- **Explicit non-role:** Not a frequency ranking, not a pedagogical progression, and **not** MIT-licensed material that can be silently relicensed under the repository's root MIT `LICENSE`.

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

## 3. MIT Repository Firewall Rules

| Artifact Category | Status in Kotogram MIT Repo | Rationale |
| :--- | :--- | :--- |
| This data card, schema definitions, and clean-room JMdict XML parser code | **ALLOWED (MIT)** | Independent software and factual metadata; contains zero JMdict data. |
| Bare external reference IDs (`jmdict_ent_seq`) linking original Kotogram-authored LP entries to external JMdict entries | **ALLOWED WITH LEGAL CHECK** | Factual pointer IDs only; zero copied JMdict glosses or raw XML. |
| Raw `JMdict.xml` / `JMdict_e.xml`, transformed JSON/SQLite extracts, or copied JMdict glosses committed under root MIT `LICENSE` | **PROHIBITED** (Hard Cap `<= 59` if mislicensed under MIT) | Violates CC BY-SA 4.0 ShareAlike and Attribution obligations. |
| Segregated JMdict_e derivative package clearly marked `CC-BY-SA-4.0` with EDRDG/Breen attribution and non-English glosses stripped | **PERMITTED ONLY AFTER PRINCIPAL DUAL-LICENSE DECISION** | Complies with CC BY-SA 4.0 when explicitly segregated from MIT code and properly attributed. |

---

## 4. Known Risks, Premise Challenges & Verification Gaps

1. **Challenged premise (MIT repo + JMdict crosswalk):** Treating JMdict as "free to drop into an MIT repo" is false. While JMdict is open and commercially usable, **CC BY-SA 4.0 ShareAlike is one-way incompatible with MIT**. Any redistributed JMdict derivative must stay CC BY-SA 4.0.
2. **Non-English copyright tangle:** Ingesting full multilingual `JMdict` pulls in separate third-party volunteer copyrights. Restrict any future ingest strictly to English-only **`JMdict_e`**.
3. **Sense-drift across snapshots:** JMdict `ent_seq` numbers are stable, whereas individual sense ordering can shift across XML releases. Pin an exact JMdict release date + SHA-256 checksum in the edition manifest (`edition_digest`) when ratifying `V`.

---

## 5. Clearance Gate Before Ingest

- [ ] Principal decision on distribution architecture: (a) local build-time user fetch of `JMdict_e` (zero JMdict data in Git), OR (b) explicit dual-licensed `CC-BY-SA-4.0` data directory with `LICENSE-CC-BY-SA-4.0` + EDRDG/Breen `NOTICE`.
- [ ] Pin exact `JMdict_e` release date and SHA-256 digest (excluding non-English glosses).
- [ ] Verify attribution text in CLI (`kg --version` / credits), Web Component footer, and release notices whenever JMdict-derived data is shipped.

## 6. Primary Citations

- EDRDG General Dictionary Licence Statement: <https://www.edrdg.org/edrdg/licence.html>
- Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0): <https://creativecommons.org/licenses/by-sa/4.0/>
