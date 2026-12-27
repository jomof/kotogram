# Kotogram Licensing Considerations and Third-Party Data Catalog

> **Governance Basis:** Principal Ruling **D12** (2026-12-27).
> **Current Posture:** **Personal-Use Only (All Rights Reserved)** — see root
> [`LICENSE`](LICENSE). No public redistribution, open-source grant, or
> commercial release license is granted at this time.
> **Disclaimer:** This document catalogs upstream license terms, technical
> boundaries, and pre-release clearance checklists verified from official
> publisher documentation and Cargo manifests. It is engineering compliance
> documentation, not formal legal advice.

---

## 1. Posture Summary (Principal Ruling D12)

Kotogram transitions from an MIT-only repository posture to **Personal-Use Only
with full third-party cataloging (`PersonalUseCataloged`)**:

1. **First-party repository notice:** Root [`LICENSE`](LICENSE) reserves all
   rights for private, non-commercial personal use by the project owner and
   explicitly withholds any public redistribution or open-source license grant
   until a future release decision completes every clearance in §5 below.
2. **Cataloged personal-use local ingestion (`PersonalUseCataloged`):**
   Restricted public Japanese dictionaries and word-frequency resources
   (`JMdict_e`, NINJAL `CEJC`/`BCCWJ` public frequency tables, `UniDic`,
   `SudachiDict`, `jawiki`, verified public-domain `Aozora Bunko`, and read-only
   `JF Standard`/`Irodori` functional checklists) may be fetched into **local,
   gitignored storage** (e.g., `$HOME/.cache/kotogram-datasets/`) with pinned
   SHA-256 digests and referenced under `PersonalUseCataloged` provenance backed
   by this file and the matching [`docs/data-cards/`](docs/data-cards/README.md)
   card.
3. **Permanent non-negotiable firewalls (Hard Cap `<= 59`, Fail-Closed):**
   - **Zero uncataloged third-party data:** Any external source lacking a
     catalog entry here, a matching `docs/data-cards/<name>.md` card, or pinned
     SHA-256 verification fires `HardCapKind::UnlicensedContentInRepo`
     (`cap <= 59`).
   - **Zero raw third-party dumps or corpus prose in Git:** Raw dictionary XML,
     frequency TSV/ZIP dumps, corpus transcripts, "Analogs" (even small partial
     sentence extracts from NINJAL `CEJC`/`BCCWJ`), Wikipedia wikitext, Aozora
     literary texts, Irodori PDFs/audio/illustrations, and legacy YAML prose
     from `kotogram.hold/` remain strictly prohibited from Git and from
     serialized JSON manifests (`FORBIDDEN_PAYLOAD_KEYS`,
     `FORBIDDEN_PAYLOAD_MARKERS`, `cap <= 59`).
   - **Tatoeba / Tanaka Corpus remain permanently rejected:** Moving to
     Personal-Use Only does **not** unban Tatoeba or Tanaka Corpus
     (`tatoeba-tanaka`, `tatoeba-tanaka-rejected`). Both stay hard-blocked
     (`cap <= 59`) for learner-prose quality, translationese, and mixed
     `CC-BY-2.0-FR` provenance reasons.
   - **Zero tracked private learner state (`.redb`) in Git:** Tracking any
     `*.redb` file in Git or Git LFS continues to trigger
     `HardCapKind::PrivateLearnerStateInGit` /
     `private_learner_state_tracked_in_git` (`cap <= 59`).
   - **100% original learner-facing prose:** All learner sentences, prompts,
     and explanations remain clean-room original Kotogram content (authorized
     Opus/Fable authoring lanes only).

---

## 2. Cargo Manifest Legacy `license = "MIT"` Audit (13 Manifests)

Per D12 scoping, `Cargo.lock` (`84` locked packages, `11` workspace members,
`1` excluded dev-only path crate, `72` external `crates.io` crates, `0` `*-sys`
crates) and all `Cargo.toml` manifests remain untouched in this change. The
root [`LICENSE`](LICENSE) notice supersedes legacy `license = "MIT"` package
metadata fields for the repository as a whole. Before any public release or
crate publication, reconcile every manifest listed below:

| Manifest | Current `license` field | Notes |
| :--- | :--- | :--- |
| `Cargo.toml` (workspace root) | `[workspace.package] license = "MIT"` | Inherited by 3 workspace members below |
| `crates/kg-cli/Cargo.toml` | `license.workspace = true` | Inherits workspace root |
| `crates/kg-contracts/Cargo.toml` | `license.workspace = true` | Inherits workspace root |
| `crates/kg-core/Cargo.toml` | `license.workspace = true` | Inherits workspace root |
| `crates/kg-corpus/Cargo.toml` | `license = "MIT"` | Hardcoded directly (does not inherit workspace) |
| `crates/kg-grade/Cargo.toml` | `license = "MIT"` | Hardcoded directly |
| `crates/kg-graph/Cargo.toml` | `license = "MIT"` | Hardcoded directly |
| `crates/kg-input/Cargo.toml` | `license = "MIT"` | Hardcoded directly |
| `crates/kg-rpc/Cargo.toml` | `license = "MIT"` | Hardcoded directly |
| `crates/kg-schedule/Cargo.toml` | `license = "MIT"` | Hardcoded directly |
| `crates/kg-sim/Cargo.toml` | `license = "MIT"` | Hardcoded directly |
| `crates/kg-store/Cargo.toml` | `license = "MIT"` | Hardcoded directly |
| `tools/kg-tempdir/Cargo.toml` | `license = "MIT"` (`publish = false`) | Excluded pure-`std` dev-only helper |

---

## 3. Third-Party Dictionaries, Corpora, and External Resources Catalog

Every external dataset permitted for `PersonalUseCataloged` local ingestion
MUST match a canonical `(card_id, data_card_ref)` entry below and carry a
pinned SHA-256 digest of both the data card and the locally fetched source
archive/table.

### 3.1 Cataloged Personal-Use Sources (8 Canonical Entries)

| Canonical `card_id` | Data Card (`data_card_ref`) | Resource & Custodian | Upstream License / Terms | Permitted Local Personal-Use Scope (D12) | Required Action Before Public / Commercial Release |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `edrdg-jmdict` | `docs/data-cards/jmdict-edrdg.md` | **JMdict / `JMdict_e`** (EDRDG / James William Breen) | **`CC-BY-SA-4.0`** for Japanese elements & English glosses (`JMdict_e`); separate volunteer copyrights on non-English glosses | Fetch **`JMdict_e` only** (Japanese + English) into gitignored local cache (`$HOME/.cache/kotogram-datasets/`); index senses locally; store only bare `jmdict_ent_seq` / `jmdict_sense_index` pointers in Git manifests. | Keep user-fetched with bare `ent_seq` refs only, **OR** segregate any redistributed JMdict derivative into a dedicated `CC-BY-SA-4.0` package with mandatory EDRDG / James William Breen attribution, licence link, change notice, and non-English glosses stripped. Cannot relicense derivatives under MIT or proprietary terms. |
| `ninjal-cejc` | `docs/data-cards/cejc.md` | **NINJAL CEJC & `cejc-wc` public word-frequency tables** (NINJAL / NIHU) | **NINJAL/NIHU Terms of Use** — free for non-commercial research, education, and personal study; **no redistribution**; **no derivative dictionary/frequency-table redistribution**; **strict no-"Analogs" ban** (zero partial sentence extracts, transcripts, or audio) | Fetch public `cejc-wc` word-frequency tables into gitignored local cache (`$HOME/.cache/kotogram-datasets/`); compute local empirical spoken frequency/dispersion rankings for personal use. Never commit raw zips/TSVs, transcripts, or partial sentences ("Analogs") to Git. | **MUST REMOVE** all `cejc-wc`/CEJC-derived frequency counts, tables, and weights before any public open-source or commercial release, **OR** execute a written NINJAL CLRD / NIHU commercial & redistribution license contract; otherwise swap to a cleared open spoken corpus or user-fetched local-only build step. |
| `ninjal-bccwj` | `docs/data-cards/bccwj.md` | **NINJAL BCCWJ & public SUW/LUW word-frequency lists** (NINJAL CLRD) | **NINJAL CLRD Terms of Use** — free for non-commercial research, education, and personal study; **no redistribution**; **no derivative dictionary/frequency-table redistribution**; **strict no-"Analogs" / third-party copyrighted text ban**; commercial use case-by-case | Fetch public `BCCWJ_frequencylist_*` SUW/LUW tables into gitignored local cache (`$HOME/.cache/kotogram-datasets/`); compute local empirical written frequency/dispersion rankings for personal use. Never commit raw zips/TSVs or corpus excerpts to Git. | **MUST REMOVE** all BCCWJ-derived frequency counts, tables, and weights before any public open-source or commercial release, **OR** obtain written NINJAL CLRD commercial & redistribution approval; open fallback swap is locally fetched `jawiki` (cleared under `CC-BY-SA-4.0` segregation) + verified multi-jurisdiction PD `Aozora Bunko`, or user-fetched local-only build step. |
| `jpf-jf-standard-irodori` | `docs/data-cards/jf-standard-irodori.md` | **JF Standard & Irodori** (The Japan Foundation) | **Copyright © The Japan Foundation** — free personal/classroom use; **commercial sale strictly prohibited**; **illustrations unalterable and Irodori-only**; not open-source / not CC-BY | Read-only external functional Can-Do gap-audit checklist only. Never commit Irodori PDFs, MP3 audio, illustrations, word lists, worksheets, or verbatim Can-Do/dialogue prose to Git. | Confirm zero copied Japan Foundation text, dialogues, word lists, audio, or illustrations exist anywhere in the release; retain only 100% original Kotogram-authored functional scenarios (or obtain written Japan Foundation authorization). |
| `ninjal-unidic` | `docs/data-cards/unidic.md` | **NINJAL UniDic** (`unidic-cwj` / `unidic-csj` / `unidic-lite`, NINJAL / UniDic Consortium) | Disjunctive tri-license: **`GPL-2.0` / `LGPL-2.1` / `BSD-3-Clause`** (verify pinned release `COPYING` and `BSD` files) | Fetch pinned archive into gitignored local cache; **elect `BSD-3-Clause` exclusively** (never GPL/LGPL) for SUW/LUW morphological alignment; store only bare `unidic_key` `(lemma, l_form, pos1)` refs in Git. Not a frequency list. | Keep dictionary binaries user-fetched offline, **OR** if bundling UniDic artifacts/tables, verify pinned archive `COPYING` + `BSD`, elect `BSD-3-Clause`, and bundle the verbatim UniDic Consortium / NINJAL `BSD-3-Clause` notice in `THIRD_PARTY_LICENSES.md` and binary release notices. |
| `worksapp-sudachidict` | `docs/data-cards/sudachidict.md` | **SudachiDict** (`small` / `core` / `full`, Works Applications Co., Ltd.) | **`Apache-2.0`** plus upstream **`LEGAL`** attribution notice (`This project includes UniDic and a part of NEologd.`) | Fetch pinned `core` or `small` archive into gitignored local cache for tokenization and `(lemma, pos1)` alignment; store only bare `sudachi_key` refs in Git. Prefer `core`/`small` over `full` (proper-name/NEologd noise). Not a frequency list. | Keep `.dic`/CSV binaries user-fetched offline, **OR** if bundling SudachiDict artifacts, include verbatim `LICENSE-2.0.txt` and `LEGAL` attribution notice in `THIRD_PARTY_LICENSES.md` and release notices, mark modified files per Apache-2.0 §4(b), and audit NEologd provenance if `full` is ever considered. |
| `jawiki-ja` | `docs/data-cards/jawiki-ja.md` | **Japanese Wikipedia Dumps (`jawiki`)** (Wikimedia Foundation & Wikipedia Contributors) | Dual-licensed **`CC-BY-SA-4.0`** and **`GFDL-1.2-or-later`** (text only; media files carry independent per-file licenses and are excluded) | Fetch official XML dumps into gitignored local cache for offline written-fallback counting (main namespace `ns=0` only); strip markup and discard extracted wikitext immediately after counting. Never commit raw dumps or extracted sentences to Git. | Confirm zero raw dumps or wikitext remain. For derived statistical tables/tier labels, obtain legal sign-off on `CC-BY-SA-4.0` aggregate scope **OR** segregate under `CC-BY-SA-4.0` with Wikipedia contributor attribution, dump date, and licence link, **OR** keep user-fetched local-only. |
| `aozora-bunko` | `docs/data-cards/aozora-bunko.md` | **Aozora Bunko** (青空文庫 Volunteer Digital Library) | **Mixed catalog:** Japanese Public Domain (`著作権フラグ: なし`, authors & translators deceased `<= 1967`) vs. copyright-subsisting personal-reading works (`著作権フラグ: あり`, excluded); Japanese post-mortem moral rights (`著作者人格権`, Art. 60) | Optional offline literary supplement strictly on fail-closed verified Japanese PD subset (`著作権フラグ: なし`, all authors/translators deceased `<= 1967`); `著作権フラグ: あり` strictly excluded; zero raw texts in Git. | Confirm zero raw literary texts remain in Git. Before any public or cross-border (US/EU) release relying on Aozora derivatives, perform work-by-work target-jurisdiction copyright expiry audit (US 95-year/URAA, EU life+70, JP Art. 60 moral rights) and preserve `底本`/transcriber/proofreader credits. |

### 3.2 Permanently Rejected & Excluded Sources (Never Permitted Under `PersonalUseCataloged`)

| Canonical `card_id` / Path | Reference | Status Under D12 | Rationale & Enforcement |
| :--- | :--- | :--- | :--- |
| `tatoeba-tanaka`, `tatoeba-tanaka-rejected` | `docs/data-cards/tatoeba-tanaka-rejected.md` | **PERMANENTLY REJECTED / PROHIBITED** | Disqualified for both learner prose and frequency ranking: mixed `CC-BY-2.0-FR` (requiring per-contributor attribution across thousands of accounts) + `CC0-1.0` + legacy Tanaka edits, high rate of non-native L2 errors and literal translationese, and severely skewed translated-clause counts. Hard-blocked in `kg-corpus` and `kg-contracts::audit_evidence` (`cap <= 59` `UnlicensedContentInRepo`). |
| Legacy `prior/data/grammar/` (`kotogram.hold/`, external to repo) | External local archive (`1,374` YAML files: `1,003` `bunpro.jp` URLs, `5` local `dojg` paths, `366` unsourced) | **PROHIBITED FOR PROSE / READ-ONLY METADATA TRIAGE ONLY** | Mixed third-party-sourced leads. Zero legacy YAML files, example sentences, explanations, or matchers may enter this repository. Only structural disposition metadata and SHA-256 audit hashes are recorded in `data/dispositions/`; all learner-facing prose is authored 100% clean-room by authorized Opus/Fable lanes. |

---

## 4. Rust Workspace & Third-Party Crate License Inventory

Full package-by-package verification and verbatim required license notices live
in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md). Verified via
`cargo metadata --offline --locked --format-version 1`:

- **Locked package total (`Cargo.lock`):** **`84` packages** — `11` first-party
  workspace member crates (`kg-cli`, `kg-contracts`, `kg-core`, `kg-corpus`,
  `kg-grade`, `kg-graph`, `kg-input`, `kg-rpc`, `kg-schedule`, `kg-sim`,
  `kg-store`), `1` first-party excluded pure-`std` dev-only helper
  (`kg-tempdir 0.1.0` at `tools/kg-tempdir`, `publish = false`), and `72`
  external `crates.io` crates (`69` resolved on `x86_64-unknown-linux-gnu` +
  `3` target-gated non-Linux crates).
- **Native `*-sys` crates:** **`0`** (pure-Rust workspace; `#![forbid(unsafe_code)]`
  across first-party crates).
- **Node sidecar (`sidecar/sidecars/kotogram/package.json`):** **`0`** npm
  `dependencies` or `devDependencies` (uses only Node built-in `node:*` modules
  and host-injected `sidecar_sdk`).
- **Key third-party crate license obligations:**
  - **`fsrs = 7.0.0` (`BSD-3-Clause`):** Pinned `=7.0.0` solely in
    `crates/kg-schedule/Cargo.toml` (`Cargo.lock` checksum
    `5cfbc88edd1cc96cec10317192b57cc5a5c50bd48f3144d3920b9bf5da87fa69`).
    Requires retaining Copyright (c) 2023 Open Spaced Repetition + verbatim
    `BSD-3-Clause` notice in source and binary distributions (reproduced
    verbatim in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) and
    `crates/kg-schedule/src/lib.rs`). All 9 direct runtime dependencies of
    `fsrs` are permissive (`MIT OR Apache-2.0` or `Zlib OR Apache-2.0 OR MIT`).
  - **`unicode-ident 1.0.27` (`(MIT OR Apache-2.0) AND Unicode-3.0`):**
    Conjunctive license; build-time proc-macro dependency only (via
    `proc-macro2`/`syn`, not linked into compiled target binaries). Include
    `LICENSE-UNICODE` if redistributing vendored sources or compiled proc-macro
    artifacts.
  - **`r-efi 7.2.0` (`MIT OR Apache-2.0 OR LGPL-2.1-or-later`):** Non-Linux
    UEFI-only target gate (`getrandom 0.4.4`); elect `MIT` or `Apache-2.0`
    rather than `LGPL-2.1-or-later` if ever targeting UEFI.
  - **All other `69` external crates:** Permissive (`MIT OR Apache-2.0`,
    `Apache-2.0 OR MIT`, `MIT`, `MIT/Apache-2.0`, `Zlib OR Apache-2.0 OR MIT`,
    `MIT OR Apache-2.0 OR Zlib`, `Unlicense OR MIT`). Zero `NOTICE` files exist
    in any of the `72` cached external crate archives.

---

## 5. Automated Code Enforcement Contract (`PersonalUseCataloged` vs. `cap <= 59`)

Kotogram enforces D12 fail-closed across `kg-corpus` and
`kg-contracts::audit_evidence`:

1. **Allowed under `PersonalUseCataloged`:**
   - `kg_corpus::types::DataRightsTag::PersonalUseCataloged`
   - `kg_corpus::obligations::DistributionMode::PersonalUseCataloged`
   - `kg_corpus::freq::FrequencySourceProvenance` / `rank_and_partition_vocab_with_provenance`
   - `kg_contracts::audit_evidence::DataRightsMode::PersonalUseCataloged` /
     `evaluate_data_source_claims` / `evaluate_evidence_bundles_with_data_rights`
   - Requirements (all enforced fail-closed):
     1. `card_id` / `source_dataset` MUST be one of the 8 canonical cataloged
        IDs in §3.1 (never `tatoeba-tanaka*`, never an unknown third-party ID).
     2. `catalog_ref` MUST be `"LICENSING_CONSIDERATIONS.md"` and, during
        on-disk verification, `LICENSING_CONSIDERATIONS.md` MUST exist and
        catalog both `card_id` and `data_card_ref`.
     3. `data_card_ref` MUST match the exact canonical `docs/data-cards/<name>.md`
        path, exist on disk, and match `data_card_sha256` (64-hex SHA-256).
     4. `source_sha256` MUST be pinned (valid 64-hex SHA-256 of the fetched
        local dataset archive/table) and match any per-observation digest in
        frequency runs.
     5. `mit_repo_redistributable` MUST be `false` (never mislabeled as MIT-redistributable).
     6. `clearance_status` MUST NOT be `Prohibited`.
     7. Zero raw dictionary XML, corpus text, or forbidden payload keys/markers
        may appear in JSON manifests or utility artifacts.
2. **Hard Cap `<= 59` (Grade `F`, Fail-Closed) triggers:**
   - `HardCapKind::UnlicensedContentInRepo` (`cap <= 59`): fires automatically
     on any uncataloged third-party source, missing `LICENSING_CONSIDERATIONS.md`
     or `docs/data-cards/` entry, SHA-256 mismatch, rejected source
     (`tatoeba-tanaka`, `tatoeba-tanaka-rejected`), restricted/personal-use
     source mislabeled `mit_distributable` or `mit_repo_redistributable: true`,
     non-MIT license under `mit_distributable`, or embedded raw corpus/XML
     payload keys/markers.
   - `HardCapKind::PrivateLearnerStateInGit` (`cap <= 59`) /
     `private_learner_state_tracked_in_git` (`cap <= 59`): fires automatically
     whenever any `*.redb` learner database file is tracked in Git or signaled
     in an audit evidence bundle.

---

## 6. Pre-Release Clearance Checklist (Before Any Future Public or Commercial Release)

Complete **every** item below before changing root [`LICENSE`](LICENSE) to an
open-source or commercial distribution license, publishing binaries, or sharing
derived datasets publicly:

- [ ] **1. First-party license & Cargo manifests:** Select target release
      license (e.g., MIT, Apache-2.0, or commercial EULA), update root
      [`LICENSE`](LICENSE), and reconcile all `13` Cargo manifests listed in §2
      (`Cargo.toml`, `crates/*/Cargo.toml`, `tools/kg-tempdir/Cargo.toml`) so
      SPDX metadata matches `LICENSE`.
- [ ] **2. NINJAL `CEJC` (`cejc-wc`) & `BCCWJ` swap or contract (BLOCKING):**
      Either **(a)** remove every NINJAL-derived frequency count, rank table,
      and blended `u_freq` weight from all distributed artifacts and switch to
      a user-fetched local-only frequency pipeline or cleared open-license
      corpora, **OR** **(b)** obtain written NINJAL CLRD / NIHU commercial and
      redistribution clearance covering the exact shipped derivatives (and keep
      zero "Analogs" / partial sentences).
- [ ] **3. `JMdict_e` (`CC-BY-SA-4.0`) segregation or clean-room swap:** Either
      **(a)** keep `JMdict_e` strictly user-fetched locally with bare
      `jmdict_ent_seq` integer refs only (verify with counsel if bulk
      crosswalks are shipped), **OR** **(b)** place any shipped JMdict_e
      derivative in an explicitly segregated `CC-BY-SA-4.0` package with
      `LICENSE-CC-BY-SA-4.0`, mandatory EDRDG / James William Breen attribution
      in CLI/Web/release notices, change notice, and non-English glosses
      stripped.
- [ ] **4. `JF Standard` / `Irodori` clean-room audit:** Verify zero PDFs,
      MP3 audio, illustrations, word lists, worksheets, or verbatim Can-Do or
      dialogue prose exist in the repository or release artifacts (or obtain
      written permission from The Japan Foundation).
- [ ] **5. `UniDic` (`BSD-3-Clause` election):** Keep compiled binaries
      user-fetched offline; if distributing any UniDic artifact or derived
      lexicon table, inspect the pinned archive's verbatim `COPYING` and `BSD`
      files, elect `BSD-3-Clause` exclusively (never GPL/LGPL), and include
      the UniDic Consortium / NINJAL copyright notice and disclaimer in
      `THIRD_PARTY_LICENSES.md` and release notices.
- [ ] **6. `SudachiDict` (`Apache-2.0` + `LEGAL`):** Keep `.dic`/CSV binaries
      user-fetched offline; if distributing any SudachiDict artifact, bundle
      `LICENSE-2.0.txt` and `LEGAL` (`This project includes UniDic and a part
      of NEologd.`), mark any modifications per Apache-2.0 §4(b), and keep
      `core`/`small` unless NEologd provenance in `full` is cleared.
- [ ] **7. `jawiki` (`CC-BY-SA-4.0`):** Confirm zero raw dumps or wikitext
      exist; if shipping derived frequency aggregates, obtain legal sign-off on
      the `CC-BY-SA-4.0` statistical-aggregate boundary or segregate under
      `CC-BY-SA-4.0` with Wikipedia contributor attribution and dump date.
- [ ] **8. `Aozora Bunko` (cross-jurisdiction PD audit):** Confirm zero raw
      literary texts exist; if relying on Aozora-derived artifacts for a public
      or international release, audit per-work copyright expiry in every target
      jurisdiction (US 95-year/URAA, EU life+70, JP `<= 1967` + Art. 60 moral
      rights) and retain `底本`/transcriber/proofreader credits.
- [ ] **9. `Tatoeba` / `Tanaka` & legacy `prior/data/grammar/` zero-leak check:**
      Verify zero Tatoeba/Tanaka sentences or frequency counts and zero legacy
      YAML prose/examples/matchers entered the repository; confirm 100%
      original Opus/Fable learner prose provenance.
- [ ] **10. Rust crate binary & source notices:** Bundle
      [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) (including verbatim
      `fsrs 7.0.0` `BSD-3-Clause` notice) plus extracted per-crate MIT /
      Apache-2.0 / Zlib copyright notices with every release binary; re-run
      `cargo metadata --locked --filter-platform <triple>` for each target
      platform (electing `MIT`/`Apache-2.0` for `r-efi` if targeting UEFI);
      include `unicode-ident` `LICENSE-UNICODE` if shipping vendored sources or
      proc-macros.
- [ ] **11. Private learner state & Git LFS hygiene:** Run `kg audit` and
      `r10_lfs_03` clean-clone verification confirming `0` tracked `*.redb`
      files and `0` restricted corpus dumps in Git history or Git LFS.
