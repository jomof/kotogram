# Third-Party Licenses and Data-Rights Boundary

Kotogram's first-party source code and documentation are licensed under the MIT
License (see [`LICENSE`](LICENSE)). This file records the verified Rust
workspace dependency license inventory for `x86_64-unknown-linux-gnu`, the
verbatim `BSD-3-Clause` license notice required for `fsrs`, and the boundary
between this MIT repository and external, non-bundled Japanese language
resources.

No third-party crate source is vendored into this repository; Cargo resolves
dependencies from `crates.io` using `Cargo.lock`. No licensed external corpus,
dictionary, coursebook, or legacy grammar prose payload is committed to this
repository.

This document records license metadata verified from upstream manifests and
official publisher pages; it is not formal legal advice.

## Scope and verification

The Rust dependency inventory below is derived from:

```bash
cargo metadata --offline --locked --filter-platform x86_64-unknown-linux-gnu --format-version 1
```

- **Resolved workspace total (`x86_64-unknown-linux-gnu`):** 94 packages — 11
  first-party workspace crates (all declared `license = "MIT"`) and 83 external
  crates (64 runtime, 12 build or proc-macro only, 7 dev-only). Running the same
  command with `--all-features` yields the identical 94-package set.
- **Full `Cargo.lock` total:** 108 `[[package]]` entries. The other 14 entries
  are target-gated outside `x86_64-unknown-linux-gnu` (listed below). Re-run
  `cargo metadata --locked --filter-platform <triple>` on each target platform
  before distributing non-Linux binaries.
- **Apache-2.0 `NOTICE` files:** None of the 83 Linux-resolved external crates
  contain a `NOTICE` file in their published crate archives.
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

Summary of all 83 external crates resolved for `x86_64-unknown-linux-gnu`,
grouped by the exact `package.license` expression declared in each crate's
`Cargo.toml`. Every external crate except `fsrs 7.0.0` offers `MIT` as an `OR`
option (with `unicode-ident 1.0.27` adding `Unicode-3.0` via `AND` as noted
above). Two crates appear at two resolved versions (`cpufeatures` `0.2.17` and
`0.3.2`; `syn` `2.0.119` and `3.0.10`); both versions are counted separately.

| Declared SPDX expression | Total | Runtime | Build / proc-macro | Dev-only | Crates |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `MIT OR Apache-2.0` | 62 | 49 | 9 | 4 | See [complete inventory](#complete-linux-dependency-inventory-83) below |
| `Apache-2.0 OR MIT` | 5 | 3 | 1 | 1 | `ascii 1.1.0`, `autocfg 1.5.2`, `fastrand 2.5.0`, `utf8parse 0.2.2`, `uuid 1.30.0` |
| `MIT` | 4 | 4 | 0 | 0 | `generic-array 0.14.7`, `libm 0.2.16`, `strsim 0.11.1`, `zmij 1.0.23` |
| `MIT/Apache-2.0` | 3 | 2 | 1 | 0 | `matrixmultiply 0.3.11`, `rawpointer 0.2.1`, `version_check 0.9.5` |
| `Zlib OR Apache-2.0 OR MIT` | 3 | 3 | 0 | 0 | `bytemuck 1.25.2`, `tinyvec 1.11.0`, `wide 1.8.0` |
| `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | 2 | 0 | 0 | 2 | `linux-raw-sys 0.12.1`, `rustix 1.1.7` |
| `(MIT OR Apache-2.0) AND Unicode-3.0` | 1 | 0 | 1 | 0 | `unicode-ident 1.0.27` |
| `BSD-3-Clause` | 1 | 1 | 0 | 0 | `fsrs 7.0.0` |
| `MIT OR Apache-2.0 OR Zlib` | 1 | 1 | 0 | 0 | `tinyvec_macros 0.1.1` |
| `Unlicense OR MIT` | 1 | 1 | 0 | 0 | `memchr 2.8.3` |

### Direct external dependencies (14)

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
| `tempfile` | `3.27.0` | `MIT OR Apache-2.0` | `kg-cli (dev)`, `kg-corpus (dev)`, `kg-rpc (dev)`, `kg-sim (dev)`, `kg-store (dev)` |
| `thiserror` | `2.0.21` | `MIT OR Apache-2.0` | `kg-contracts`, `kg-core`, `kg-corpus`, `kg-rpc`, `kg-schedule`, `kg-store` |
| `tiny_http` | `0.12.0` | `MIT OR Apache-2.0` | `kg-rpc` |
| `unicode-normalization` | `0.1.25` | `MIT OR Apache-2.0` | `kg-grade`, `kg-input` |
| `unicode-segmentation` | `1.13.3` | `MIT OR Apache-2.0` | `kg-input` |
| `uuid` | `1.30.0` | `Apache-2.0 OR MIT` | `kg-cli`, `kg-rpc`, `kg-sim`, `kg-store` |

### Complete Linux dependency inventory (83)

| Crate | Version | Role | Declared SPDX expression |
| :--- | :--- | :--- | :--- |
| `anstream` | `1.0.0` | runtime | `MIT OR Apache-2.0` |
| `anstyle` | `1.0.14` | runtime | `MIT OR Apache-2.0` |
| `anstyle-parse` | `1.0.0` | runtime | `MIT OR Apache-2.0` |
| `anstyle-query` | `1.1.5` | runtime | `MIT OR Apache-2.0` |
| `anyhow` | `1.0.104` | runtime | `MIT OR Apache-2.0` |
| `ascii` | `1.1.0` | runtime | `Apache-2.0 OR MIT` |
| `autocfg` | `1.5.2` | build | `Apache-2.0 OR MIT` |
| `bitflags` | `2.13.2` | dev | `MIT OR Apache-2.0` |
| `block-buffer` | `0.10.4` | runtime | `MIT OR Apache-2.0` |
| `bytemuck` | `1.25.2` | runtime | `Zlib OR Apache-2.0 OR MIT` |
| `cfg-if` | `1.0.5` | runtime | `MIT OR Apache-2.0` |
| `chacha20` | `0.10.2` | runtime | `MIT OR Apache-2.0` |
| `chunked_transfer` | `1.5.0` | runtime | `MIT OR Apache-2.0` |
| `clap` | `4.6.9` | runtime | `MIT OR Apache-2.0` |
| `clap_builder` | `4.6.7` | runtime | `MIT OR Apache-2.0` |
| `clap_derive` | `4.6.9` | proc-macro | `MIT OR Apache-2.0` |
| `clap_lex` | `1.1.2` | runtime | `MIT OR Apache-2.0` |
| `colorchoice` | `1.0.5` | runtime | `MIT OR Apache-2.0` |
| `cpufeatures` | `0.2.17` | runtime | `MIT OR Apache-2.0` |
| `cpufeatures` | `0.3.2` | runtime | `MIT OR Apache-2.0` |
| `crossbeam-deque` | `0.8.8` | runtime | `MIT OR Apache-2.0` |
| `crossbeam-epoch` | `0.9.21` | runtime | `MIT OR Apache-2.0` |
| `crossbeam-utils` | `0.8.23` | runtime | `MIT OR Apache-2.0` |
| `crypto-common` | `0.1.7` | runtime | `MIT OR Apache-2.0` |
| `digest` | `0.10.7` | runtime | `MIT OR Apache-2.0` |
| `either` | `1.19.0` | runtime | `MIT OR Apache-2.0` |
| `errno` | `0.3.15` | dev | `MIT OR Apache-2.0` |
| `fastrand` | `2.5.0` | dev | `Apache-2.0 OR MIT` |
| `fsrs` | `7.0.0` | runtime | `BSD-3-Clause` |
| `generic-array` | `0.14.7` | runtime | `MIT` |
| `getrandom` | `0.4.4` | runtime | `MIT OR Apache-2.0` |
| `heck` | `0.5.0` | proc-macro | `MIT OR Apache-2.0` |
| `hex` | `0.4.3` | runtime | `MIT OR Apache-2.0` |
| `httpdate` | `1.0.4` | runtime | `MIT OR Apache-2.0` |
| `is_terminal_polyfill` | `1.70.2` | runtime | `MIT OR Apache-2.0` |
| `itertools` | `0.15.0` | runtime | `MIT OR Apache-2.0` |
| `itoa` | `1.0.19` | runtime | `MIT OR Apache-2.0` |
| `libc` | `0.2.192` | runtime | `MIT OR Apache-2.0` |
| `libm` | `0.2.16` | runtime | `MIT` |
| `linux-raw-sys` | `0.12.1` | dev | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` |
| `log` | `0.4.35` | runtime | `MIT OR Apache-2.0` |
| `matrixmultiply` | `0.3.11` | runtime | `MIT/Apache-2.0` |
| `memchr` | `2.8.3` | runtime | `Unlicense OR MIT` |
| `ndarray` | `0.17.2` | runtime | `MIT OR Apache-2.0` |
| `num-complex` | `0.4.6` | runtime | `MIT OR Apache-2.0` |
| `num-integer` | `0.1.47` | runtime | `MIT OR Apache-2.0` |
| `num-traits` | `0.2.19` | runtime | `MIT OR Apache-2.0` |
| `once_cell` | `1.21.4` | dev | `MIT OR Apache-2.0` |
| `proc-macro2` | `1.0.112` | proc-macro | `MIT OR Apache-2.0` |
| `quote` | `1.0.47` | proc-macro | `MIT OR Apache-2.0` |
| `rand` | `0.10.5` | runtime | `MIT OR Apache-2.0` |
| `rand_core` | `0.10.1` | runtime | `MIT OR Apache-2.0` |
| `rand_distr` | `0.6.0` | runtime | `MIT OR Apache-2.0` |
| `rawpointer` | `0.2.1` | runtime | `MIT/Apache-2.0` |
| `rayon` | `1.12.0` | runtime | `MIT OR Apache-2.0` |
| `rayon-core` | `1.13.0` | runtime | `MIT OR Apache-2.0` |
| `redb` | `5.0.1` | runtime | `MIT OR Apache-2.0` |
| `rustix` | `1.1.7` | dev | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` |
| `serde` | `1.0.230` | runtime | `MIT OR Apache-2.0` |
| `serde_core` | `1.0.230` | runtime | `MIT OR Apache-2.0` |
| `serde_derive` | `1.0.230` | proc-macro | `MIT OR Apache-2.0` |
| `serde_json` | `1.0.157` | runtime | `MIT OR Apache-2.0` |
| `sha2` | `0.10.9` | runtime | `MIT OR Apache-2.0` |
| `snafu` | `0.9.2` | runtime | `MIT OR Apache-2.0` |
| `snafu-derive` | `0.9.2` | proc-macro | `MIT OR Apache-2.0` |
| `strsim` | `0.11.1` | runtime | `MIT` |
| `syn` | `2.0.119` | proc-macro | `MIT OR Apache-2.0` |
| `syn` | `3.0.10` | proc-macro | `MIT OR Apache-2.0` |
| `tempfile` | `3.27.0` | dev | `MIT OR Apache-2.0` |
| `thiserror` | `2.0.21` | runtime | `MIT OR Apache-2.0` |
| `thiserror-impl` | `2.0.21` | proc-macro | `MIT OR Apache-2.0` |
| `tiny_http` | `0.12.0` | runtime | `MIT OR Apache-2.0` |
| `tinyvec` | `1.11.0` | runtime | `Zlib OR Apache-2.0 OR MIT` |
| `tinyvec_macros` | `0.1.1` | runtime | `MIT OR Apache-2.0 OR Zlib` |
| `typenum` | `1.20.1` | runtime | `MIT OR Apache-2.0` |
| `unicode-ident` | `1.0.27` | proc-macro | `(MIT OR Apache-2.0) AND Unicode-3.0` |
| `unicode-normalization` | `0.1.25` | runtime | `MIT OR Apache-2.0` |
| `unicode-segmentation` | `1.13.3` | runtime | `MIT OR Apache-2.0` |
| `utf8parse` | `0.2.2` | runtime | `Apache-2.0 OR MIT` |
| `uuid` | `1.30.0` | runtime | `Apache-2.0 OR MIT` |
| `version_check` | `0.9.5` | build | `MIT/Apache-2.0` |
| `wide` | `1.8.0` | runtime | `Zlib OR Apache-2.0 OR MIT` |
| `zmij` | `1.0.23` | runtime | `MIT` |

### Non-Linux entries in `Cargo.lock` (14)

These 14 crates appear in `Cargo.lock` for non-Linux targets and are excluded
by `--filter-platform x86_64-unknown-linux-gnu`. Only crates present in the
local offline Cargo registry cache have verified SPDX expressions; the other 11
are left unverified rather than guessed. For `r-efi 7.2.0` (UEFI only), `MIT`
or `Apache-2.0` can be elected instead of `LGPL-2.1-or-later`.

| Crate | Version | Target gate | Declared SPDX expression | Verification status | Referenced by (`Cargo.lock`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `anstyle-wincon` | `3.0.12` | Windows | unverified offline | not in local Cargo cache | `anstream 1.0.0` |
| `bumpalo` | `3.20.4` | WASM | unverified offline | not in local Cargo cache | `wasm-bindgen-macro-support 0.2.118` |
| `js-sys` | `0.3.95` | WASM | unverified offline | not in local Cargo cache | `uuid 1.30.0` |
| `once_cell_polyfill` | `1.70.2` | Windows | unverified offline | not in local Cargo cache | `anstyle-wincon 3.0.12` |
| `portable-atomic` | `1.15.0` | targets without native pointer-width atomics | `Apache-2.0 OR MIT` | cached locally (verified) | `ndarray 0.17.2`, `portable-atomic-util 0.2.8` |
| `portable-atomic-util` | `0.2.8` | targets without native pointer-width atomics | `Apache-2.0 OR MIT` | cached locally (verified) | `ndarray 0.17.2` |
| `r-efi` | `7.2.0` | UEFI | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | cached locally (verified) | `getrandom 0.4.4` |
| `rustversion` | `1.0.23` | WASM | unverified offline | not in local Cargo cache | `wasm-bindgen 0.2.118` |
| `wasm-bindgen` | `0.2.118` | WASM | unverified offline | not in local Cargo cache | `js-sys 0.3.95`, `uuid 1.30.0` |
| `wasm-bindgen-macro` | `0.2.118` | WASM | unverified offline | not in local Cargo cache | `wasm-bindgen 0.2.118` |
| `wasm-bindgen-macro-support` | `0.2.118` | WASM | unverified offline | not in local Cargo cache | `wasm-bindgen-macro 0.2.118` |
| `wasm-bindgen-shared` | `0.2.118` | WASM | unverified offline | not in local Cargo cache | `wasm-bindgen 0.2.118`, `wasm-bindgen-macro-support 0.2.118` |
| `windows-link` | `0.2.1` | Windows | unverified offline | not in local Cargo cache | `windows-sys 0.61.2` |
| `windows-sys` | `0.61.2` | Windows | unverified offline | not in local Cargo cache | `anstyle-query 1.1.5`, `anstyle-wincon 3.0.12`, `errno 0.3.15`, `rustix 1.1.7`, `tempfile 3.27.0` |

## External data and rights boundary

External Japanese language corpora, dictionaries, and coursebooks referenced by
Kotogram's design documents are **not** bundled into this repository and are
**not** covered by the root MIT `LICENSE`. See
[`docs/data-cards/README.md`](docs/data-cards/README.md) for the full
access / transform / redistribute matrix and `DataRightsTag::RestrictedQuarantine`
enforcement in `kg-corpus`.

| Resource | License / custodian | Permitted local use | Redistribution in MIT repo | Reference |
| :--- | :--- | :--- | :--- | :--- |
| EDRDG JMdict (`JMdict_e` recommended) | `CC BY-SA 4.0` (EDRDG / James William Breen; separate volunteer copyrights on non-English glosses) | Download and transform (including commercial) with attribution; restrict to `JMdict_e` | **RESTRICTED** — ShareAlike conflicts with MIT relicensing. Use local build-time user fetch with bare external `ent_seq` refs, or a segregated `CC BY-SA 4.0` package with EDRDG/Breen attribution and notice. | [`docs/data-cards/jmdict-edrdg.md`](docs/data-cards/jmdict-edrdg.md) |
| NINJAL CEJC and `cejc-wc` | NINJAL/NIHU proprietary terms (free for research/education; commercial use requires separate contract) | Research/education indexing only; commercial derivatives require contract; no "Analogs" (sentence extracts) | **PROHIBITED** — no raw corpus, "Analogs"/extracts, or `cejc-wc` frequency tables without written NINJAL CLRD clearance. | [`docs/data-cards/cejc.md`](docs/data-cards/cejc.md) |
| NINJAL BCCWJ and frequency lists | NINJAL CLRD terms (public SUW/LUW frequency lists free for research/education; commercial case-by-case; offline corpus via contract) | Research/education SUW/LUW alignment only; no "Analogs" or third-party text extraction | **PROHIBITED** — no raw corpus, "Analogs"/extracts, or BCCWJ frequency tables without written NINJAL CLRD clearance. | [`docs/data-cards/bccwj.md`](docs/data-cards/bccwj.md) |
| JF Standard and Irodori | Copyright © The Japan Foundation (free personal/classroom use; commercial sale prohibited; illustrations unalterable and Irodori-only) | External read-only functional Can-Do gap audit checklist only | **PROHIBITED** — no PDFs, audio, illustrations, word lists, or verbatim dialogues/Can-Do prose. | [`docs/data-cards/jf-standard-irodori.md`](docs/data-cards/jf-standard-irodori.md) |
| Legacy `prior/data/grammar/` (`kotogram.hold`, outside this repo) | Mixed / third-party-sourced leads (1,374 YAML files: 1,003 with `bunpro.jp` URLs, 5 local `dojg` paths, 366 unsourced) | Read-only local inspection for structural metadata, SHA-256 tracking, and clean-room triage leads only | **PROHIBITED** for prose, examples, writeups, or matchers — zero legacy YAML files or prose are committed here. Author all learner-facing content clean-room. | External to repository |
