# Third-Party Licenses and Data-Rights Boundary

Per Principal Ruling D12 (2026-12-27), Kotogram's first-party source code and
documentation are governed as **Personal-Use Only (All Rights Reserved)** with
no public redistribution or open-source license grant currently made (see root
[`LICENSE`](LICENSE) and [`LICENSING_CONSIDERATIONS.md`](LICENSING_CONSIDERATIONS.md)).
Note that existing `Cargo.toml` manifests retain legacy `license = "MIT"`
metadata fields untouched per D12 scoping and are scheduled for reconciliation
in [`LICENSING_CONSIDERATIONS.md`](LICENSING_CONSIDERATIONS.md) §2 and §6
before any future release or publication.

This file records the verified Rust workspace dependency license inventory (all
86 locked packages and the `x86_64-unknown-linux-gnu` breakdown), the verbatim
`BSD-3-Clause` license notice required for `fsrs`, and the boundary between
this personal-use-only repository and external, non-bundled Japanese language
resources cataloged for local personal-use ingestion (`PersonalUseCataloged`).

No third-party crate source is vendored into this repository; Cargo resolves
all external dependencies from `crates.io` using `Cargo.lock` (the single path
dependency outside `[workspace].members`, `tools/kg-tempdir`, is a first-party
dev-only helper). No licensed external corpus, dictionary, coursebook, or
legacy grammar prose payload is committed to this repository; cataloged
personal-use datasets are fetched strictly into local gitignored cache storage
outside Git.

This document records license metadata verified from upstream manifests and
official publisher pages; it is not formal legal advice.

## Scope and verification

The Rust dependency inventory below is derived from:

```bash
cargo metadata --offline --locked --format-version 1
cargo metadata --offline --locked --filter-platform x86_64-unknown-linux-gnu --format-version 1
```

- **Full `Cargo.lock` / unfiltered metadata total:** 86 packages (86
  `[[package]]` entries; exits 0 offline with zero unverified crates) — 11
  first-party workspace member crates (legacy `license = "MIT"` metadata
  superseded by root Personal-Use Only [`LICENSE`](LICENSE); see
  [`LICENSING_CONSIDERATIONS.md`](LICENSING_CONSIDERATIONS.md) §2), 1
  first-party excluded path crate (`kg-tempdir 0.1.0` at `tools/kg-tempdir`,
  legacy `license = "MIT"`, `publish = false`, pure `std`, dev-only), and 74
  external `crates.io` crates (71 resolved on `x86_64-unknown-linux-gnu` plus 3
  target-gated non-Linux crates listed below). Contains **0** `*-sys` crates.
  Running with `--all-features` yields the identical 86-package set.
- **Resolved Linux total (`x86_64-unknown-linux-gnu`):** 83 packages — 11
  first-party workspace crates, 1 first-party `kg-tempdir` dev-only path crate,
  and 71 external crates (59 runtime, 12 build or proc-macro only, 0 external
  dev-only). Running with `--all-features` yields the identical 83-package set.
  Re-run `cargo metadata --locked --filter-platform <triple>` on each target
  platform before distributing non-Linux binaries.
- **Apache-2.0 `NOTICE` files:** None of the 74 locked external crates (71
  Linux-resolved and 3 non-Linux) contain a `NOTICE` file in their cached
  published crate archives.
- **Node sidecar (`sidecar/sidecars/kotogram/package.json`):** Declares zero
  `dependencies` or `devDependencies`. `main.mjs` and `rpc_bridge.mjs` import
  only Node built-in `node:*` modules and the host-injected `sidecar_sdk`,
  which is not bundled in this repository.
- **Binary distributions:** The `MIT` and `BSD-3-Clause` licenses require
  retaining copyright and permission notices in copies and binary/documentation
  distributions. When shipping compiled release binaries, bundle this file
  together with the full per-crate copyright notices extracted from the locked
  Cargo sources.

## Required notice: `fsrs` 7.0.0 (`BSD-3-Clause`)

- **Crate:** `fsrs` `7.0.0` (pinned `=7.0.0` in `crates/kg-schedule/Cargo.toml`)
- **SPDX expression:** `BSD-3-Clause`
- **Repository:** <https://github.com/open-spaced-repetition/fsrs-rs>
- **Upstream git commit:** `c114a02fcd3108024e62c2bf8529be4329d7cbb6`
- **`Cargo.lock` checksum:** `5cfbc88edd1cc96cec10317192b57cc5a5c50bd48f3144d3920b9bf5da87fa69`
- **Workspace boundary:** `kg-schedule` is the sole workspace crate depending
  on `fsrs` (consumed by `kg-cli` and `kg-sim`). `kg-schedule` rejects `wasm32`
  targets at compile time; `kg-core`, `kg-input`, and `kg-grade` do not depend
  on `fsrs`.
- **Direct runtime dependencies (9, unconditional):** `bytemuck 1.25.2`,
  `itertools 0.15.0`, `ndarray 0.17.2`, `rand 0.10.5`, `rand_distr 0.6.0`,
  `rayon 1.12.0`, `serde 1.0.230`, `snafu 0.9.2`, and `wide 1.8.0` (all
  `MIT OR Apache-2.0` or `Zlib OR Apache-2.0 OR MIT`).
- **Source verification:** Reproduced verbatim from `fsrs-7.0.0/LICENSE`
  (SHA-256 `2604c7d519c6a579a7e24f09b218460b12d0d27da2eb0aa3fee09d5891511fa1`,
  1,509 bytes); also embedded in `crates/kg-schedule/src/lib.rs`.

```text
BSD 3-Clause License

Copyright (c) 2023, Open Spaced Repetition

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Conjunctive license note: `unicode-ident` 1.0.27

`unicode-ident 1.0.27` declares the conjunctive expression
`(MIT OR Apache-2.0) AND Unicode-3.0`. Unlike disjunctive (`OR`) crates,
`Unicode-3.0` (`Copyright © 1991-2023 Unicode, Inc.`, shipped as
`LICENSE-UNICODE` inside the `unicode-ident` crate archive) applies alongside
the chosen `MIT` or `Apache-2.0` option.

In this workspace `unicode-ident` is reached solely through `proc-macro2` and
`syn` for compile-time proc-macros (`clap_derive`, `serde_derive`,
`snafu-derive`, and `thiserror-impl`) and is not linked into compiled target
binaries. Include `unicode-ident`'s `LICENSE-UNICODE` if redistributing the
vendored dependency tree or compiled proc-macro artifacts.

## Rust workspace dependency license breakdown

Summary of all 71 external `crates.io` crates resolved for
`x86_64-unknown-linux-gnu`, grouped by the exact `package.license` expression
declared in each crate's `Cargo.toml` (excluding the first-party dev-only path
crate `kg-tempdir 0.1.0` at `tools/kg-tempdir`, declared `MIT`). Every external
crate except `fsrs 7.0.0` offers `MIT` as an `OR` option (with `unicode-ident
1.0.27` adding `Unicode-3.0` via `AND` as noted above). Two crates appear at
two resolved versions (`cpufeatures` `0.2.17` and `0.3.2`; `syn` `2.0.119` and
`3.0.10`); both versions are counted separately.

| Declared SPDX expression | Total | Runtime | Build / proc-macro | Dev-only | Crates |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `MIT OR Apache-2.0` | 54 | 45 | 9 | 0 | See [complete inventory](#complete-linux-dependency-inventory-71) below |
| `Apache-2.0 OR MIT` | 3 | 2 | 1 | 0 | `ascii 1.1.0`, `autocfg 1.5.2`, `uuid 1.30.0` |
| `MIT` | 3 | 3 | 0 | 0 | `generic-array 0.14.7`, `libm 0.2.16`, `zmij 1.0.23` |
| `MIT/Apache-2.0` | 3 | 2 | 1 | 0 | `matrixmultiply 0.3.11`, `rawpointer 0.2.1`, `version_check 0.9.5` |
| `Zlib OR Apache-2.0 OR MIT` | 3 | 3 | 0 | 0 | `bytemuck 1.25.2`, `tinyvec 1.11.0`, `wide 1.8.0` |
| `(MIT OR Apache-2.0) AND Unicode-3.0` | 1 | 0 | 1 | 0 | `unicode-ident 1.0.27` |
| `Apache-2.0/MIT` | 1 | 1 | 0 | 0 | `signal-hook 0.3.18` |
| `BSD-3-Clause` | 1 | 1 | 0 | 0 | `fsrs 7.0.0` |
| `MIT OR Apache-2.0 OR Zlib` | 1 | 1 | 0 | 0 | `tinyvec_macros 0.1.1` |
| `Unlicense OR MIT` | 1 | 1 | 0 | 0 | `memchr 2.8.3` |

### Direct external dependencies (14)

`kg-cli`, `kg-corpus`, `kg-rpc`, `kg-sim`, and `kg-store` also depend in
`[dev-dependencies]` on the first-party helper `kg-tempdir 0.1.0`
(`tools/kg-tempdir`, `MIT`, `publish = false`, pure `std`, excluded from
`[workspace].members`), aliased as `tempfile` in place of the removed external
`tempfile` crate.

| Crate | Version | Declared SPDX expression | Workspace dependents |
| :--- | :--- | :--- | :--- |
| `anyhow` | `1.0.104` | `MIT OR Apache-2.0` | `kg-cli`, `kg-sim` |
| `clap` | `4.6.9` | `MIT OR Apache-2.0` | `kg-cli` |
| `fsrs` | `7.0.0` | `BSD-3-Clause` | `kg-schedule` |
| `hex` | `0.4.3` | `MIT OR Apache-2.0` | `kg-corpus`, `kg-store` |
| `redb` | `5.0.1` | `MIT OR Apache-2.0` | `kg-store` |
| `serde` | `1.0.230` | `MIT OR Apache-2.0` | `kg-cli`, `kg-contracts`, `kg-core`, `kg-corpus`, `kg-grade`, `kg-graph`, `kg-input`, `kg-rpc`, `kg-schedule`, `kg-sim`, `kg-store` |
| `serde_json` | `1.0.157` | `MIT OR Apache-2.0` | `kg-cli`, `kg-contracts`, `kg-core (dev)`, `kg-corpus`, `kg-grade (dev)`, `kg-graph`, `kg-input (dev)`, `kg-rpc`, `kg-schedule`, `kg-sim`, `kg-store` |
| `sha2` | `0.10.9` | `MIT OR Apache-2.0` | `kg-cli`, `kg-contracts`, `kg-corpus`, `kg-store` |
| `signal-hook` | `0.3.18` | `Apache-2.0/MIT` | `kg-cli` |
| `thiserror` | `2.0.21` | `MIT OR Apache-2.0` | `kg-contracts`, `kg-core`, `kg-corpus`, `kg-rpc`, `kg-schedule`, `kg-store` |
| `tiny_http` | `0.12.0` | `MIT OR Apache-2.0` | `kg-cli`, `kg-rpc` |
| `unicode-normalization` | `0.1.25` | `MIT OR Apache-2.0` | `kg-grade`, `kg-input` |
| `unicode-segmentation` | `1.13.3` | `MIT OR Apache-2.0` | `kg-input` |
| `uuid` | `1.30.0` | `Apache-2.0 OR MIT` | `kg-cli`, `kg-rpc`, `kg-sim`, `kg-store` |

### Complete Linux dependency inventory (71)

External `crates.io` crates resolved for `x86_64-unknown-linux-gnu` (excludes
the 11 first-party workspace members and the first-party `kg-tempdir 0.1.0`
path helper).

| Crate | Version | Role | Declared SPDX expression |
| :--- | :--- | :--- | :--- |
| `anstyle` | `1.0.14` | runtime | `MIT OR Apache-2.0` |
| `anyhow` | `1.0.104` | runtime | `MIT OR Apache-2.0` |
| `ascii` | `1.1.0` | runtime | `Apache-2.0 OR MIT` |
| `autocfg` | `1.5.2` | build | `Apache-2.0 OR MIT` |
| `block-buffer` | `0.10.4` | runtime | `MIT OR Apache-2.0` |
| `bytemuck` | `1.25.2` | runtime | `Zlib OR Apache-2.0 OR MIT` |
| `cfg-if` | `1.0.5` | runtime | `MIT OR Apache-2.0` |
| `chacha20` | `0.10.2` | runtime | `MIT OR Apache-2.0` |
| `chunked_transfer` | `1.5.0` | runtime | `MIT OR Apache-2.0` |
| `clap` | `4.6.9` | runtime | `MIT OR Apache-2.0` |
| `clap_builder` | `4.6.7` | runtime | `MIT OR Apache-2.0` |
| `clap_derive` | `4.6.9` | proc-macro | `MIT OR Apache-2.0` |
| `clap_lex` | `1.1.2` | runtime | `MIT OR Apache-2.0` |
| `cpufeatures` | `0.2.17` | runtime | `MIT OR Apache-2.0` |
| `cpufeatures` | `0.3.2` | runtime | `MIT OR Apache-2.0` |
| `crossbeam-deque` | `0.8.8` | runtime | `MIT OR Apache-2.0` |
| `crossbeam-epoch` | `0.9.21` | runtime | `MIT OR Apache-2.0` |
| `crossbeam-utils` | `0.8.23` | runtime | `MIT OR Apache-2.0` |
| `crypto-common` | `0.1.7` | runtime | `MIT OR Apache-2.0` |
| `digest` | `0.10.7` | runtime | `MIT OR Apache-2.0` |
| `either` | `1.19.0` | runtime | `MIT OR Apache-2.0` |
| `fsrs` | `7.0.0` | runtime | `BSD-3-Clause` |
| `generic-array` | `0.14.7` | runtime | `MIT` |
| `getrandom` | `0.4.4` | runtime | `MIT OR Apache-2.0` |
| `heck` | `0.5.0` | proc-macro | `MIT OR Apache-2.0` |
| `hex` | `0.4.3` | runtime | `MIT OR Apache-2.0` |
| `httpdate` | `1.0.4` | runtime | `MIT OR Apache-2.0` |
| `itertools` | `0.15.0` | runtime | `MIT OR Apache-2.0` |
| `itoa` | `1.0.19` | runtime | `MIT OR Apache-2.0` |
| `libc` | `0.2.192` | runtime | `MIT OR Apache-2.0` |
| `libm` | `0.2.16` | runtime | `MIT` |
| `log` | `0.4.35` | runtime | `MIT OR Apache-2.0` |
| `matrixmultiply` | `0.3.11` | runtime | `MIT/Apache-2.0` |
| `memchr` | `2.8.3` | runtime | `Unlicense OR MIT` |
| `ndarray` | `0.17.2` | runtime | `MIT OR Apache-2.0` |
| `num-complex` | `0.4.6` | runtime | `MIT OR Apache-2.0` |
| `num-integer` | `0.1.47` | runtime | `MIT OR Apache-2.0` |
| `num-traits` | `0.2.19` | runtime | `MIT OR Apache-2.0` |
| `proc-macro2` | `1.0.112` | proc-macro | `MIT OR Apache-2.0` |
| `quote` | `1.0.47` | proc-macro | `MIT OR Apache-2.0` |
| `rand` | `0.10.5` | runtime | `MIT OR Apache-2.0` |
| `rand_core` | `0.10.1` | runtime | `MIT OR Apache-2.0` |
| `rand_distr` | `0.6.0` | runtime | `MIT OR Apache-2.0` |
| `rawpointer` | `0.2.1` | runtime | `MIT/Apache-2.0` |
| `rayon` | `1.12.0` | runtime | `MIT OR Apache-2.0` |
| `rayon-core` | `1.13.0` | runtime | `MIT OR Apache-2.0` |
| `redb` | `5.0.1` | runtime | `MIT OR Apache-2.0` |
| `serde` | `1.0.230` | runtime | `MIT OR Apache-2.0` |
| `serde_core` | `1.0.230` | runtime | `MIT OR Apache-2.0` |
| `serde_derive` | `1.0.230` | proc-macro | `MIT OR Apache-2.0` |
| `serde_json` | `1.0.157` | runtime | `MIT OR Apache-2.0` |
| `sha2` | `0.10.9` | runtime | `MIT OR Apache-2.0` |
| `signal-hook` | `0.3.18` | runtime | `Apache-2.0/MIT` |
| `signal-hook-registry` | `1.4.7` | runtime | `MIT OR Apache-2.0` |
| `snafu` | `0.9.2` | runtime | `MIT OR Apache-2.0` |
| `snafu-derive` | `0.9.2` | proc-macro | `MIT OR Apache-2.0` |
| `syn` | `2.0.119` | proc-macro | `MIT OR Apache-2.0` |
| `syn` | `3.0.10` | proc-macro | `MIT OR Apache-2.0` |
| `thiserror` | `2.0.21` | runtime | `MIT OR Apache-2.0` |
| `thiserror-impl` | `2.0.21` | proc-macro | `MIT OR Apache-2.0` |
| `tiny_http` | `0.12.0` | runtime | `MIT OR Apache-2.0` |
| `tinyvec` | `1.11.0` | runtime | `Zlib OR Apache-2.0 OR MIT` |
| `tinyvec_macros` | `0.1.1` | runtime | `MIT OR Apache-2.0 OR Zlib` |
| `typenum` | `1.20.1` | runtime | `MIT OR Apache-2.0` |
| `unicode-ident` | `1.0.27` | proc-macro | `(MIT OR Apache-2.0) AND Unicode-3.0` |
| `unicode-normalization` | `0.1.25` | runtime | `MIT OR Apache-2.0` |
| `unicode-segmentation` | `1.13.3` | runtime | `MIT OR Apache-2.0` |
| `uuid` | `1.30.0` | runtime | `Apache-2.0 OR MIT` |
| `version_check` | `0.9.5` | build | `MIT/Apache-2.0` |
| `wide` | `1.8.0` | runtime | `Zlib OR Apache-2.0 OR MIT` |
| `zmij` | `1.0.23` | runtime | `MIT` |

### Non-Linux entries in `Cargo.lock` (3)

These 3 external crates appear in `Cargo.lock` for non-Linux targets and are
excluded by `--filter-platform x86_64-unknown-linux-gnu`. All 3 are cached in
the local offline Cargo registry and have verified SPDX expressions (zero
unverified crates remain). For `r-efi 7.2.0` (UEFI only), `MIT` or `Apache-2.0`
can be elected instead of `LGPL-2.1-or-later`.

| Crate | Version | Target gate | Declared SPDX expression | Verification status | Referenced by (`Cargo.lock`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `portable-atomic` | `1.15.0` | targets without native pointer-width atomics | `Apache-2.0 OR MIT` | cached locally (verified) | `ndarray 0.17.2`, `portable-atomic-util 0.2.8` |
| `portable-atomic-util` | `0.2.8` | targets without native pointer-width atomics | `Apache-2.0 OR MIT` | cached locally (verified) | `ndarray 0.17.2` |
| `r-efi` | `7.2.0` | UEFI | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | cached locally (verified) | `getrandom 0.4.4` |

## External data and rights boundary

External Japanese language corpora, dictionaries, and coursebooks referenced by
Kotogram's design documents are **not** bundled into this repository and are
**not** covered by root [`LICENSE`](LICENSE). Under Principal Ruling D12,
cataloged third-party dictionaries and frequency tables may be ingested locally
into gitignored storage (`$HOME/.cache/kotogram-datasets/`) with pinned SHA-256
verification (`PersonalUseCataloged`), while uncataloged sources, rejected
sources (`tatoeba-tanaka*`), raw corpus dumps in Git, and tracked `*.redb`
files remain hard-blocked (`cap <= 59`). See
[`LICENSING_CONSIDERATIONS.md`](LICENSING_CONSIDERATIONS.md) for the complete
pre-public-release swap/clearance checklist and
[`docs/data-cards/README.md`](docs/data-cards/README.md) for the full
access / transform / redistribute matrix.

| Resource | License / custodian | Permitted local personal use (D12) | Git commit & future public redistribution | Reference |
| :--- | :--- | :--- | :--- | :--- |
| EDRDG JMdict (`JMdict_e` only) | `CC-BY-SA-4.0` (EDRDG / James William Breen; separate volunteer copyrights on non-English glosses) | **PERMITTED (`PersonalUseCataloged`)** — fetch `JMdict_e` into local gitignored cache with SHA-256; bare `ent_seq` / `sense_index` refs in manifests | **NO RAW DUMPS IN GIT; RESTRICTED PUBLICLY** — ShareAlike requires segregated `CC-BY-SA-4.0` + EDRDG/Breen attribution or user-fetched local-only before any public release. | [`docs/data-cards/jmdict-edrdg.md`](docs/data-cards/jmdict-edrdg.md) |
| NINJAL CEJC and `cejc-wc` | NINJAL/NIHU terms (free research/education/personal non-commercial; commercial requires contract; no redistribution; no "Analogs") | **PERMITTED (`PersonalUseCataloged`)** — local personal-use indexing of public `cejc-wc` frequency tables in gitignored cache with SHA-256; zero "Analogs" (sentence extracts) | **PROHIBITED** — no raw zips/TSVs or "Analogs" in Git; remove derived counts/tables or obtain written NINJAL CLRD contract before any public/commercial release. | [`docs/data-cards/cejc.md`](docs/data-cards/cejc.md) |
| NINJAL BCCWJ and public frequency lists | NINJAL CLRD terms (public SUW/LUW frequency lists free for research/education/personal non-commercial; no redistribution; no "Analogs") | **PERMITTED (`PersonalUseCataloged`)** — local personal-use indexing of public SUW/LUW frequency lists in gitignored cache with SHA-256; zero "Analogs" or third-party text | **PROHIBITED** — no raw zips/TSVs or "Analogs" in Git; remove derived counts/tables or obtain written NINJAL CLRD clearance before any public/commercial release. | [`docs/data-cards/bccwj.md`](docs/data-cards/bccwj.md) |
| JF Standard and Irodori | Copyright © The Japan Foundation (free personal/classroom use; commercial sale prohibited; illustrations unalterable & Irodori-only) | **PERMITTED (`PersonalUseCataloged` checklist only)** — external read-only functional Can-Do gap audit only | **PROHIBITED** — zero PDFs, audio, illustrations, word lists, or verbatim dialogues/Can-Do prose in Git or public releases. | [`docs/data-cards/jf-standard-irodori.md`](docs/data-cards/jf-standard-irodori.md) |
| NINJAL UniDic | Tri-licensed `GPL-2.0` / `LGPL-2.1` / `BSD-3-Clause` (elect `BSD-3-Clause` after checking `COPYING`) | **PERMITTED (`PersonalUseCataloged` / `OfflineReferenceOnly`)** — local SUW/LUW alignment in gitignored cache; bare `unidic_key` refs in manifests; never elect GPL/LGPL | **OFFLINE BINARIES** — no `.dic`/CSV dumps in Git; bundle verbatim `BSD-3-Clause` notice if ever redistributed. | [`docs/data-cards/unidic.md`](docs/data-cards/unidic.md) |
| Works Applications SudachiDict | `Apache-2.0` + `LEGAL` notice (UniDic & part of NEologd) | **PERMITTED (`PersonalUseCataloged` / `OfflineReferenceOnly` / `MitDistributable` keys)** — local `core`/`small` alignment in gitignored cache; bare `sudachi_key` refs | **KEYS ONLY / OFFLINE BINARIES** — no `.dic`/CSV dumps in Git; bundle `LICENSE-2.0.txt` + `LEGAL` if ever redistributed. | [`docs/data-cards/sudachidict.md`](docs/data-cards/sudachidict.md) |
| Japanese Wikipedia (`jawiki`) | `CC-BY-SA-4.0` and `GFDL-1.2-or-later` (text only) | **PERMITTED (`PersonalUseCataloged` / `OfflineReferenceOnly`)** — local main-namespace (`ns=0`) written-fallback counting; discard wikitext immediately | **PROHIBITED (raw) / RESTRICTED** — no raw dumps/wikitext in Git; ShareAlike/attribution clearance required before shipping derivatives publicly. | [`docs/data-cards/jawiki-ja.md`](docs/data-cards/jawiki-ja.md) |
| Aozora Bunko | Mixed Japanese PD (`著作権フラグ: なし`, deceased `<= 1967`) vs. copyrighted (`著作権フラグ: あり`, excluded) | **PERMITTED (`PersonalUseCataloged` / `OfflineReferenceOnly`, verified PD subset only)** — fail-closed PD filter; zero raw texts in Git | **PROHIBITED (raw)** — cross-jurisdiction PD audit (US/EU/JP Art. 60 moral rights) required before any public release. | [`docs/data-cards/aozora-bunko.md`](docs/data-cards/aozora-bunko.md) |
| Tatoeba / Tanaka Corpus | Mixed `CC-BY-2.0-FR` / `CC0-1.0` / legacy PD Tanaka edits | **PERMANENTLY REJECTED — DO NOT FETCH** — disqualified for non-native translationese, L2 errors, invalid frequency signal, and license contamination | **REJECTED / PROHIBITED (`cap <= 59`)** — hard-blocked in `kg-corpus` and `kg-contracts::audit_evidence` even under Personal-Use Only. | [`docs/data-cards/tatoeba-tanaka-rejected.md`](docs/data-cards/tatoeba-tanaka-rejected.md) |
| Legacy `prior/data/grammar/` (`kotogram.hold`, outside this repo) | Mixed / third-party-sourced leads (1,374 YAML files: 1,003 `bunpro.jp`, 5 local `dojg`, 366 unsourced) | Read-only local inspection for structural metadata, SHA-256 tracking, and clean-room triage leads only | **PROHIBITED** for prose, examples, writeups, or matchers — zero legacy YAML files or prose are committed here. Author all learner-facing content 100% clean-room. | External to repository |
