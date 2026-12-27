---
schema_version: kotogram-data-card/v1
card_id: jpf-jf-standard-irodori
dataset_name: "JF Standard for Japanese-Language Education & Irodori: Japanese for Life in Japan (いろどり 生活の日本語)"
custodian: "The Japan Foundation / Japan Foundation Japanese-Language Institute, Urawa (国際交流基金)"
canonical_urls:
  - https://www.irodori.jpf.go.jp/en/
  - https://jfstandard.jpf.go.jp/
epistemic_status: metadata_verified_not_downloaded
downloaded_in_repo: false
personal_use_ingestion_status: PERMITTED_PERSONAL_USE_CATALOGED_READ_ONLY_CHECKLIST_ONLY
mit_repo_redistribution_status: PROHIBITED
commercial_use_status: PROHIBITED_WITHOUT_JPF_PERMISSION
licensing_catalog_ref: LICENSING_CONSIDERATIONS.md
license_summary: "Copyright © The Japan Foundation (not open-source / not CC-BY / not MIT). Free for personal study, classroom use, and free-of-charge teacher-made derivative materials with attribution; commercial sale and unrelated commercial exploitation strictly prohibited; illustrations cannot be altered or reused outside teaching Irodori"
last_verified_date: "2026-12-27"
---

# Data Card: JF Standard & Irodori (The Japan Foundation)

## 1. Dataset Overview & Intended Kotogram Role

- **What it is:**
  - **JF Standard for Japanese-Language Education (`jfstandard.jpf.go.jp`):** CEFR-aligned framework and *Minna no Can-do* (Everyone's Can-do) functional proficiency database operated by the Japan Foundation Japanese-Language Institute, Urawa.
  - **Irodori: Japanese for Life in Japan (`irodori.jpf.go.jp`):** Free coursebook series (Starter A1, Elementary 1 A2, Elementary 2 A2) aligned to JF Standard Can-Do statements, including PDFs, MP3 audio, vocabulary lists, grammar worksheets, and illustrations.
- **Intended role in Kotogram:** Strictly an **external functional task gap-audit checklist** (checking whether Kotogram's independently authored all-level curriculum covers real-life functional Can-Do scenarios such as errands, workplace interaction, healthcare, and daily communication).
- **Explicit non-role:** **Never** a raw grammar syllabus, never a source of copied dialogues/sentences/worksheets/audio/illustrations, and never bundled into Git (even under Personal-Use Only D12; see [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md)).

---

## 2. Three-Axis Rights Separation

### Axis A: Access Rights

- **Irodori (`irodori.jpf.go.jp`):** Main textbooks (PDF), MP3 audio, vocabulary lists, grammar worksheets, and tips are downloadable **free of charge worldwide** for personal study and classroom/institutional teaching (including online classes).
- **JF Standard / Minna no Can-do (`jfstandard.jpf.go.jp`):** Free web access and optional free user account ("My Page"; parental/guardian/teacher consent required for users under 16) subject to Japan Foundation site, privacy, and copyright policies (governed by the laws of Japan).

### Axis B: Transform & Index Rights

- **External curriculum gap auditing (functional principles & task domains):** Referencing the JF Standard functional framework and checking Kotogram's original curriculum coverage against high-level real-life task categories is standard educational practice.
- **Modifying JF Can-do statements:** Under JF Standard Can-do copyright guidelines, if an individual or organization adapts Can-do statements or uses them in testing, responsibility for modifications/testing rests entirely with that user/organization, and reproduction outside personal/authorized educational contexts requires permission.
- **Teacher-made supplemental materials from Irodori:** Teachers may create worksheets, slides, or supplemental resources using parts of Irodori for educational instruction with attribution — **subject to strict non-commercial and illustration restrictions**:
  - **Illustrations:** May **NOT** be edited or altered, and may **ONLY** be used for teaching Irodori (trimmed images permitted only inside Irodori lessons; reuse in unrelated products or courses is prohibited).
- **Commercial / software product transformation:** Repurposing Irodori text, dialogues, audio, illustrations, or Can-Do database dumps to build or populate a commercial educational product (or an MIT-licensed software repository permitting downstream commercial resale) is **NOT permitted** without express permission from The Japan Foundation.

### Axis C: Redistribute Rights

- **Raw Irodori PDFs, audio, word lists, illustrations, and JF Standard database dumps:** **PROHIBITED in Kotogram's MIT repository.** Institutions may print/distribute copies to students free (or at actual photocopy/binding cost only), but standalone redistribution outside authorized channels, stripping Japan Foundation branding, or commercial resale is strictly prohibited.
- **Derivative teaching materials:** Online sharing of teacher-made derivatives is permitted **ONLY completely free of charge** (zero monetization/sale) with explicit attribution to *Irodori* / The Japan Foundation.
- **MIT license incompatibility:** Because MIT grants every downstream recipient an irrevocable right to copy, modify, sell, and commercially exploit the repository contents, **NO copyrighted Japan Foundation text, verbatim Can-Do lists, audio, or illustrations may be committed to Kotogram's MIT repository**.

---

## 3. D12 Personal-Use Cataloged & Repository Firewall Rules

Under Principal Ruling **D12** (2026-12-27, Personal-Use Only root [`LICENSE`](../../LICENSE) and [`LICENSING_CONSIDERATIONS.md`](../../LICENSING_CONSIDERATIONS.md)), external read-only personal-use functional Can-Do auditing may be cataloged under `PersonalUseCataloged` (`mit_repo_redistributable: false`) with pinned SHA-256 verification. Zero Japan Foundation PDFs, audio, illustrations, word lists, or verbatim prose may enter Git (`cap <= 59`).

| Artifact Category | Status Under D12 Personal-Use Repo | Rationale |
| :--- | :--- | :--- |
| This data card, `LICENSING_CONSIDERATIONS.md` catalog entry, official Japan Foundation URLs, and clean-room functional audit reports describing Kotogram's own original scenarios | **ALLOWED** | Independent analysis and citation only; zero copied Japan Foundation text or assets. |
| High-level audit cross-references to public JF Can-Do IDs / broad functional themes paired with 100% original Opus/Fable Kotogram tasks (`PersonalUseCataloged` or `OfflineReferenceOnly`, `mit_repo_redistributable: false`) | **PERMITTED (READ-ONLY CHECKLIST)** | External reference pointers without reproducing copyrighted text. |
| Verbatim Irodori dialogues, example sentences, grammar worksheets, word lists, PDFs, MP3 audio, or illustrations (unalterable & Irodori-only) | **PROHIBITED** (Hard Cap `<= 59`) | Copyright © The Japan Foundation; non-commercial & illustration restrictions forbid copying or reuse outside Irodori. |
| Bulk-scraped or verbatim *Minna no Can-do* text tables committed to Git or marked `mit_distributable` | **PROHIBITED** (Hard Cap `<= 59`) | Unauthorized reproduction of Japan Foundation database content; enforced fail-closed by `kg-corpus` and `kg-contracts::audit_evidence`. |

---

## 4. Known Risks, Premise Challenges & Verification Gaps

1. **Challenged premise ("free online" ≠ open-licensed):** Irodori's "free to download and share worksheets" wording is frequently mistaken for CC-BY or open-source. In reality it is **Copyright © The Japan Foundation** with a strict **non-commercial / free-of-charge** boundary and narrow **Irodori-only illustration** terms — both incompatible with MIT redistribution.
2. **Scope ceiling (A1–A2 only for Irodori):** Irodori covers Starter (A1) through Elementary 2 (A2) only; Kotogram spans all proficiency levels through N1/C1+. Use JF Standard's broader A1–C2 framework strictly as an external functional checklist, never as a ceiling or complete grammar graph.
3. **Jurisdiction & commercial permission:** Terms for `jfstandard.jpf.go.jp` are governed by the laws of Japan (exclusive jurisdiction of Saitama District/Summary Court). Any future desire to quote verbatim Can-Do statements or incorporate Irodori materials in a distributed/commercial edition requires direct written authorization from the Japan Foundation Japanese-Language Institute, Urawa.

---

## 5. Clearance Gate Before Functional Audit Use & Future Public Release

- [x] **D12 personal-use checklist rule:** Audit pipeline uses **read-only external inspection** only — zero downloaded Irodori PDFs, audio, illustrations, or scraped Can-Do prose committed to Git or LFS; `mit_repo_redistributable: false`.
- [ ] **Before any future public/commercial release (`LICENSING_CONSIDERATIONS.md` §6):** Confirm 100% original Kotogram functional task descriptions and Japanese examples (via authorized Opus/Fable lanes) with zero copied or paraphrased Japan Foundation content, or obtain written permission from The Japan Foundation.
- [x] Enforce `DataRightsTag::RestrictedQuarantine` and `FORBIDDEN_PAYLOAD_KEYS` (`irodori_text`) in `kg-corpus` for any flagged Japan Foundation text.

## 6. Primary Citations

- Irodori: Japanese for Life in Japan (The Japan Foundation): <https://www.irodori.jpf.go.jp/en/>
- JF Standard for Japanese-Language Education / Minna no Can-do (The Japan Foundation): <https://jfstandard.jpf.go.jp/>
