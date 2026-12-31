# SRS Scheduler & Adaptive Policy Specification

> **Status:** Draft v0.1 (technical specification — no learner-facing prose).
>
> **Scope:** Published `fsrs` crate verification, 3-arm benchmark design, per-LP evidence classification, debt-forecast damping, marginal utility-per-active-second ranking, tail fairness, and no-idle invariant.
>
> **Epistemic rule:** All numeric policy defaults marked `[prov]` are **starter hypotheses** to be validated via offline replay, blind self-play, and the preregistered human study (`docs/spec/human-study-prereg.md`). **Do not claim SOTA for FSRS-7 or FSRS-6 on multi-LP Japanese production** until validated on Kotogram's own logs. All worked traces/candidates use clearly tagged `symbolic_fixture` data.
> **Scorecard linkage:** Feeds Row 7 (End-to-End Play Coverage & Fairness), Row 8 (Learning Efficiency & Efficacy, `15 pts`), and Row 10 (Pure-Rust Reliability).

---

## 0. Premise Challenges & Verified Hazards

Before building on `Kotogram-plan.md` §5–§6 or `fsrs`'s own documentation, the following premises were checked directly against `fsrs = "7.0.0"` source (git SHA `c114a02fcd3108024e62c2bf8529be4329d7cbb6`, fetched via `cargo info fsrs@7.0.0`, probed on `rustc/cargo 1.99.1`, `x86_64-unknown-linux-gnu`):

| # | Premise / Assumption | Verified Reality | Required Mitigation |
| :--- | :--- | :--- | :--- |
| **P1** | `fsrs` shares Kotogram's MIT license (or `rs-fsrs` is a drop-in MIT alternative). | `fsrs 7.0.0` is **`BSD-3-Clause`** (compatible with MIT, but requires preserving copyright/disclaimer notice and non-endorsement clause in binary distributions). `rs-fsrs 1.2.1` is MIT (in `LICENSE` via `license-file`; `cargo info` reports `unknown`), `edition = "2021"`, and lacks FSRS-6/7 and optimization. | Pin `fsrs = "=7.0.0"` (or `7.0.0` after CI check); bundle BSD-3-Clause notice in `THIRD_PARTY_LICENSES.md` / binary release. |
| **P2** | `fsrs` has lightweight default features and optional training deps (or still uses `burn`). | `burn` is **completely removed**. However, `fsrs 7.0.0` defines **zero `[features]`** — all 9 direct deps (including `rayon 1.12.0`, `ndarray 0.17.2`, `rand`, `rand_distr`, `wide`) are **unconditional**. It *is* 100% pure Rust at runtime (`rusqlite` is `[dev-dependencies]` only; `rayon-core`'s `links = "rayon-core"` is a singleton guard, not a native library). | Keep `fsrs` strictly in native/server crates (`kg-schedule`; excluded from `kg-core`); **never** depend on `fsrs` from `wasm32-unknown-unknown` crates (`kg-input`, `kg-grade`). |
| **P3** | `fsrs 7.0.0`'s bundled `docs/` and `README.md` accurately describe its API. | **False.** `docs/COMPATIBILITY.MD` falsely claims `FSRS::default()` / `FSRS::new(&[])` select FSRS-6 and `rand` stays at `0.9` — actual `src/model.rs` selects **`ModelVersion::Fsrs7`**, and `Cargo.toml` uses `rand = "0.10.2"` / `rand_distr = "0.6.0"`. `docs/S90_RETRIEVAL.MD` falsely says "35 parameters" with a 256-point LUT + Brent solver — actual `src/model_v7.rs` has `PARAM_LEN = 34`, an empty stub `Fsrs7S90Lut`, and 7-iter log-time Newton (`1e-3` R tol) + 50-iter bisection. | Rely on verified `src/` signatures and §1.5 reference vectors, never unverified prose in upstream `docs/`. |
| **P4** | Calling `FSRS::next_states` and `.interval.round().max(1.0)` (as in `README.md`) works for FSRS-7. | **Catastrophically breaks FSRS-7.** `next_states` takes `days_elapsed: u32`, silently truncating all same-day intervals (`< 24 h`) to `0` (where FSRS-7 evaluates `R = 0.99999` and gives near-zero stability growth). Rounding output intervals destroys sub-day intervals (e.g., `Again` = `3.31 s`, post-lapse `Good` at 10 min = `71.4 min`). | **Always** call `next_states_with_elapsed_days(..., f32)` with `elapsed_seconds / 86_400.0`, preserve fractional days, and apply Kotogram's explicit minimum cooldown (`t_min_same_day`). |
| **P5** | `MemoryState` is `serde::Deserialize` and `state.stability` equals days-to-90%. | **False.** `MemoryState` derives `Serialize` **only** (no `Deserialize`). In FSRS-7, `state.stability != s90` (e.g., initial `Good` has `stability = 3.9221` vs `s90 = 4.7777 d`; `Easy` has `11.7841` vs `53.8694 d`). Calling `fsrs.next_interval(Some(s), dr, r)` fabricates `D = 5.0, Sf = s`, causing a **43.8% underestimate** on initial `Good` (`2.6828 d` vs `4.7777 d`). | Wrap `MemoryState` in an owned serializable/deserializable DTO in `kg-contracts`. Always call `fsrs.s90(state)` and `fsrs.next_interval_for_state(state, dr)`. |
| **P6** | `cargo info fsrs` without a version resolves `7.0.0`, and MSRV is declared. | `cargo info fsrs` returned `2.0.4 (latest 7.0.0)` on Cargo 1.99.1; `7.0.0` omits `rust-version`, uses `edition = "2024"`, and invokes `cfg_select!` (stabilized in Rust 1.95). | Pin explicit `fsrs = "=7.0.0"` in `Cargo.toml` and require `rustc >= 1.95` (verified on `1.99.1`). |
| **P7** | `FSRS-7` and `FSRS-6` handle same-day deltas smoothly, and default `DR = 0.90` behaves similarly. | FSRS-6 calls `delta_t.max(0.0).round()`, producing a **3.17× discontinuous cliff at `dt = 0.50 d` (12 h 00 m)** (`2.3065 d` → `7.3153 d` after initial `Good`). FSRS-7 is continuous but has a **129× swing** in initial `Good` interval across `DR ∈ [0.80, 0.95]` (`37.63 d` → `0.29 d`, vs `8.2×` in FSRS-6). | Never shift `DR` casually in FSRS-7 without calibrated Kotogram replay; log exact `delta_t` in seconds in the event log. |
| **P8** | FSRS defaults (4-button single-card recognition) transfer out-of-the-box to multi-LP Japanese production. | **Unproven hypothesis.** Kotogram grades multiple LPs per sentence using a 6-kind `EvidenceKind` enum (no user-clicked `Hard`/`Easy` buttons by default), with cross-LP interference and shared morphology. Default parameters were fit on 4-button Anki logs. | Map binary `unaided_correct -> 3 (Good)` / `unaided_error -> 1 (Again)` by default; benchmark against a **non-strawman** fixed expanding-interval control; validate before claiming superiority. |
| **P9** | Training is strictly side-effect-free. | `dataset.rs:460` and `training.rs:511` read `std::env::var("FSRS_NO_OUTLIER")`. `cost_adr.rs` imports `std::time::Instant`. Core inference (`model*.rs`, `inference.rs`) has **no** env-var or wall-clock reads. | Pin/unset `FSRS_NO_OUTLIER` explicitly in offline training jobs; keep training & Cost ADR outside the deterministic reducer. |

---

## 1. Published `fsrs` Crate Verification (`fsrs = "=7.0.0"`)

### 1.1 Crate Identity & Alternative Comparison

| Attribute | `fsrs` (selected) | `rs-fsrs` (rejected) |
| :--- | :--- | :--- |
| Latest crates.io version (checked 2026-12-27) | `7.0.0` (git `c114a02fcd3108024e62c2bf8529be4329d7cbb6`) | `1.2.1` |
| Repository | `open-spaced-repetition/fsrs-rs` | `open-spaced-repetition/rs-fsrs` |
| License | `BSD-3-Clause` (SPDX declared + `LICENSE` file) | MIT (`LICENSE` file via `license-file`; `cargo info` reports `unknown`) |
| Rust edition / MSRV | `2024` / omitted (uses `cfg_select!`; verified on `1.99.1`) | `2021` / omitted |
| Feature flags | **None** (`[features]` absent) | `serde` (`dep:serde`, `dep:serde_json`) |
| Direct runtime dependencies | 9 (`bytemuck`, `itertools`, `ndarray`, `rand`, `rand_distr`, `rayon`, `serde`, `snafu`, `wide`) | 1 required (`chrono 0.4.23`) + 2 optional |
| Algorithms & optimizer | FSRS-6 (17/19/21 params) + FSRS-7 (34 params) + analytic optimizer + `CardPrefixes` + `CostAdrPolicy` + simulator | Legacy scheduler only (no FSRS-6/7, no optimizer) |
| `MemoryState` serde | `Serialize` only (no `Deserialize`) | `serde` behind feature |

### 1.2 Pure-Rust Transitive Dependency Tree & License Audit

Resolved with `cargo tree` and `cargo metadata --format-version 1` against a minimal `fsrs = "=7.0.0"` manifest (`rustc/cargo 1.99.1`, `x86_64-unknown-linux-gnu`; full logs saved in `scratch/learning/fsrs-7.0.0-tree.txt` and `fsrs-7.0.0-metadata.json`):

- **Counts:** **37** unique packages compiled on `x86_64-unknown-linux-gnu` (including `fsrs 7.0.0`; 36 dependencies). **40** unique packages across all targets in `Cargo.lock` (the 3 non-Linux-only packages are `portable-atomic 1.15.0`, `portable-atomic-util 0.2.8`, and `r-efi 7.2.0`). *(Upstream `docs/BURN_REMOVAL.md` cites 110 entries because the `fsrs` workspace itself includes `[dev-dependencies]` such as `criterion`, `rusqlite`, `chrono`, `chrono-tz`, `csv` — none of which enter downstream builds.)*
- **Native / C toolchain check:** **0** `*-sys` crates, **0** `cc`/`bindgen`/`cmake`/`pkg-config` crates, **0** `burn` crates. `rayon-core 1.13.0` declares `links = "rayon-core"` solely as a Cargo singleton guard (verified in `rayon-core-1.13.0/build.rs`: it links no external library). All 16 custom `build.rs` scripts are pure-Rust `cfg`/feature probes.
- **`unsafe` audit:** Inside `fsrs 7.0.0`, `unsafe` appears only in `src/neon_math.rs` and `src/analytic_v7/neon_loss.rs` (guarded by `cfg(all(target_arch = "aarch64", target_feature = "neon"))`) and unchecked `ndarray::uget` indexing in `src/simulation.rs`. Note `syn` appears twice (`v2.0.119` via `snafu-derive`, `v3.0.10` via `serde_derive` — compile-time proc-macros only).
- **License inventory (all 40 resolved packages):**
  - `BSD-3-Clause`: `fsrs 7.0.0` (must preserve copyright notice, disclaimer, and non-endorsement clause).
  - `(MIT OR Apache-2.0) AND Unicode-3.0`: `unicode-ident 1.0.27` (proc-macro build-time only).
  - `Zlib OR Apache-2.0 OR MIT`: `bytemuck 1.25.2`, `wide 1.8.0` (elect MIT).
  - `MIT OR Apache-2.0 OR LGPL-2.1-or-later`: `r-efi 7.2.0` (UEFI-only target; elect MIT or Apache-2.0).
  - `MIT` / `MIT OR Apache-2.0` / `Apache-2.0 OR MIT` / `MIT/Apache-2.0`: remaining 35 crates.
  - **No copyleft obligation** under MIT/Apache-2.0 election.
- **WASM boundary:** `evaluate_with_time_series_splits` guards `rayon::spawn` only under `all(target_os = "wasi", target_env = "p1")`, not `wasm32-unknown-unknown`, and `getrandom 0.4.4` is unconditional. `wasm32-unknown-unknown` is not installed on this host, so WASM compilation of `fsrs` is **UNVERIFIED**; architectural rule is to keep `fsrs` strictly outside WASM client targets (the browser/sidecar talks to `kg rpc` / `kg serve`).

### 1.3 FSRS-6 (21-param) vs FSRS-7 (34-param) Contracts

| Aspect | FSRS-6 (`ModelVersion::Fsrs6`) | FSRS-7 (`ModelVersion::Fsrs7`) |
| :--- | :--- | :--- |
| Parameter counts accepted | `17`, `19` (auto-expanded to 21), `21` | `0` (`&[]` / `FSRS::default()`), `34` |
| Any other length or non-finite value | `Err(FSRSError::InvalidParameters)` | `Err(FSRSError::InvalidParameters)` |
| Default constant | `FSRS6_DEFAULT_PARAMETERS: [f32; 21]` | `DEFAULT_PARAMETERS: [f32; 34]` |
| State bounds (`src/simulation.rs`) | `S ∈ [0.0001, 36500.0]`, `D ∈ [1.0, 10.0]`, `INIT_S_MAX = 100.0` | Same; `stability_fast ∈ [0.0001, 36500.0]` |
| State fields (`MemoryState`) | `stability`, `difficulty` (`stability_fast == stability`) | `stability` (slow), `difficulty`, `stability_fast` (init `0.8 * stability`) |
| Parameter blocks | `w[0..4]` init `S`; `w[4..6]` init `D`; `w[6..8]` `D` step & mean rev; `w[8..11]` success `S`; `w[11..15]` fail `S`; `w[15..17]` hard/easy; `w[17..20]` same-day `S`; `w[20]` decay (`0.1542`) | `w[0..4]` init `S`; `w[4..6]` init `D`; `w[6]` `D` slope (fixed 0.01 mean rev); `w[7..15]` slow `S` update; `w[15..23]` fast `S` update; `w[23..34]` 11-param dual-component forgetting curve |
| Forgetting curve `R(t)` | Single power law `(1 + factor * round(t) / S)^(-w[20])`, `factor = 0.9^(-1/w[20]) - 1` | Weighted 2-component power mixture `(w1*R1 + w2*R2)/(w1 + w2)` with `D`-dependent timescale, mapped via `r * (1 - 2e-5) + 1e-5` (so `R(0) = 0.99999`) |
| Elapsed-time handling | `delta_t.max(0.0).round()` (same-day `== 0` uses separate `stability_short_term_scalar`) | `delta_t.max(0.0)` (continuous fractional days; **no** separate short-term branch) |
| Post-lapse `stability_fast` | N/A | Clamped to `min(new_s_fast, new_s_slow * 0.8)` |
| Interval inversion `next_interval_for_state` | Closed-form inverse of power law, clamped `[0, S_MAX]` | 7 log-time Newton iterations (`MIN_T = 1/86400 d`), accepted if `|R - DR| <= 1e-3`, else 50-iter bisection |
| `s90(state)` | Equals `state.stability` | Numerically solved interval where `R = 0.9` (differs from `state.stability`) |
| Optimizer defaults (`TrainingConfig`) | `5` epochs, `lr = 0.04`, uses `filter_outlier` (unless `FSRS_NO_OUTLIER`), pre-trains `w[0..4]` | `9` epochs, `lr = 0.0118`, no outlier filter, no pre-training; **returns `DEFAULT_PARAMETERS` unchanged if `< 64` items** |
| Memory-efficient training/eval | `CardPrefixes` (`compute_parameters_from_card_prefixes`, `evaluate_from_card_prefixes`) — `O(N)` vs `O(N²)` for `FSRSItem` | Same (bit-for-bit identical) |
| Cost-aware retention (`CostAdrPolicy`) | 15-param policy (`COST_ADR_POLICY_VERSION = 1`), `Serialize + Deserialize`, `next_states` takes fractional `days_elapsed: f32` | Same |

**Exact verified default parameter arrays (`fsrs 7.0.0`, `FSRS::new` preserves both unchanged through `clip_parameters`):**

```rust
// FSRS6_DEFAULT_PARAMETERS (len = 21)
[
    0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722, 0.1666,
    0.796, 1.4835, 0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425, 0.0912, 0.0658,
    0.1542,
]

// DEFAULT_PARAMETERS — FSRS-7 (len = 34)
[
    0.1104, 2.2395, 3.9221, 11.7841, 6.1686, 0.6457, 3.6807, 1.9795, 0.0, 1.3826,
    0.7024, 0.5999, 0.8146, 0.6398, 1.0, 1.3207, 0.6707, 3.8668, 0.4416, 0.0934,
    1.8631, 0.6162, 1.0869, 0.1567, 0.0801, 0.2421, 0.9464, 0.1433, 0.7145, 0.0,
    0.5667, 0.3734, 0.5333, 0.3048,
]
```

### 1.4 Same-Day Units & Mandatory Integration Rules

1. **Canonical time storage:** Store event timestamps as UTC epoch seconds (`i64`) in the append-only event log. Compute `delta_t = ((now_sec - last_review_sec).max(0) as f64 / 86_400.0) as f32` (never calendar-day integers, never client clocks).
2. **First review:** Pass `None` to `next_states_with_elapsed_days` (and `delta_t = 0.0` in `FSRSReview`).
3. **Subsequent reviews:** **Always** call `fsrs.next_states_with_elapsed_days(Some(state), dr, delta_t)`. **Never** call `fsrs.next_states(..., u32)`.
4. **Retrievability:** **Always** call the method `fsrs.current_retrievability(state, delta_t)`. **Never** call the free function `fsrs::current_retrievability` (it skips FSRS-6's `.round()` and ignores FSRS-7).
5. **Interval calculation:** **Always** call `fsrs.next_interval_for_state(state, dr)` and `fsrs.s90(state)`. **Never** call `fsrs.next_interval(Some(s), dr, r)` (fabricates `D = 5.0, Sf = s`).
6. **Minimum inter-probe cooldown:** Store exact returned `interval_days: f32` as `due_sec = now_sec + (interval_days as f64 * 86_400.0).round() as i64`, then enforce a scheduling-layer floor `t_min_same_day = 120 s` (`2 min`, `[prov]`) for re-probing the same LP (so FSRS-7's `3.31 s` initial `Again` or `0.086 s` double-`Again` does not trigger a back-to-back cram loop) and at least `2` intervening turns when other LPs are available.
7. **Same-day FSRS-6 boundary:** Documented and accepted for faithful comparison — FSRS-6 rounds `delta_t` at `0.50 d` (`12 h 00 m`). Do **not** patch FSRS-6's rounding when running Arm B, so the benchmark measures upstream `fsrs 7.0.0` faithfully.
8. **DTO serialization:** Persist `PersistedMemoryState { version: u8, stability: f32, difficulty: f32, stability_fast: f32 }` with `#[derive(Serialize, Deserialize)]`. Reject non-finite values on load (FSRS-7 returns `Err(InvalidInput)` on non-finite `stability_fast`).

### 1.5 Executed Reference Test Vectors (`fsrs 7.0.0`)

Executed via `scratch/learning/fsrs-probe` on `rustc 1.99.1` (`x86_64-unknown-linux-gnu`; raw log in `scratch/learning/fsrs-7.0.0-vectors.txt`). Cross-platform unit tests MUST assert within `1e-5` relative tolerance for `f32` `libm` calls (and `1e-4` for FSRS-7 Newton-solved `interval` / `s90`), and exact equality against `FSRS::memory_state` on the same machine.

#### Table V1 — Initial States (`previous = None`, `DR = 0.90`, `delta_t = 0.0`)

| Model | Rating | `stability` | `difficulty` | `stability_fast` | `interval` (days) | `interval` (s) | `s90` (days) | `R_method(interval)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FSRS-6 | `1` (Again) | `0.2120000` | `6.4133000` | `0.2120000` | `0.21200000` | `18316.80` | `0.21200000` | `1.0000000`* |
| FSRS-6 | `2` (Hard) | `1.2931000` | `5.1121707` | `1.2931000` | `1.29310000` | `111723.84` | `1.29310000` | `0.9166697`* |
| FSRS-6 | `3` (Good) | `2.3065000` | `2.1181040` | `2.3065000` | `2.30649996` | `199281.59` | `2.30649996` | `0.9094932`* |
| FSRS-6 | `4` (Easy) | `8.2955999` | `1.0000000` | `8.2955999` | `8.29559994` | `716739.81` | `8.29559994` | `0.9024733`* |
| FSRS-7 | `1` (Again) | `0.1104000` | `6.1686001` | `0.0883200` | `0.00003828` | `3.31` | `0.00003828` | `0.9000000` |
| FSRS-7 | `2` (Hard) | `2.2395000` | `5.2612782` | `1.7916001` | `0.59745979` | `51620.53` | `0.59745979` | `0.9000000` |
| FSRS-7 | `3` (Good) | `3.9221001` | `3.5307243` | `3.1376801` | `4.77772474` | `412795.41` | `4.77772474` | `0.9000000` |
| FSRS-7 | `4` (Easy) | `11.7840996` | `1.0000000` | `9.4272795` | `53.86939240` | `4654315.50` | `53.86939240` | `0.9000000` |

*\*FSRS-6 `R_method` rounds the query `interval` to integer days (`0, 1, 2, 8`), so `R_method(0.212) = 1.0`.*

#### Table V2 — Same-Day `Good(3)` After Initial `Good(3)` (`DR = 0.90`)

| `delta_t` | FSRS-6 `R` | FSRS-6 next `S` (`= ivl`) | FSRS-7 `R` | FSRS-7 next `S` | FSRS-7 next `Sf` | FSRS-7 `ivl` (d) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0 s` (`0.0`) | `1.0000000` | `2.3065000` | `0.9999900` | `3.9227545` | `3.1376801` | `4.84079742` |
| `10 min` (`10/1440`) | `1.0000000` | `2.3065000` | `0.9734485` | `5.6914878` | `32.2381744` | `10.07141495` |
| `1 h` (`1/24`) | `1.0000000` | `2.3065000` | `0.9622008` | `6.4608445` | `62.6171799` | `12.52735615` |
| `6 h` (`0.25`) | `1.0000000` | `2.3065000` | `0.9511589` | `7.2278428` | `101.8681488` | `14.99550629` |
| `0.49 d` | `1.0000000` | `2.3065000` | `0.9455931` | `7.6189294` | `118.0870590` | `16.20695114` |
| `0.50 d` (`12 h`) | `0.9468475` | **`7.3153000`** *(cliff)* | `0.9453981` | `7.6326818` | `118.5821228` | `16.24898720` |
| `1.00 d` | `0.9468475` | `7.3153000` | `0.9371998` | `8.2143927` | `135.7699432` | `18.00463676` |

#### Table V3 — Same-Day After Initial `Again(1)` (`DR = 0.90`)

| `delta_t` | Model | `R` | `-> Good` `S` / `Sf` | `-> Good` `ivl` (d) | `-> Again` `S` / `Sf` | `-> Again` `ivl` (d) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `10 min` | FSRS-6 | `1.0000000` | `0.2466892` / same | `0.246689` | `0.0833567` / same | `0.083357` |
| `10 min` | FSRS-7 | `0.7094977` | `0.5362577` / `19.9374771` | `0.049599` (`71.4 m`) | `0.0577006` / `0.0115713` | `0.000002` (`0.17 s`) |
| `1 d` | FSRS-6 | `0.7661957` | `1.8867881` / same | `1.886788` | `0.1008859` / same | `0.100886` |
| `1 d` | FSRS-7 | `0.5247893` | `0.9108314` / `43.9056129` | `0.199619` (`4.79 h`) | `0.0670696` / `0.0165676` | `0.000004` (`0.35 s`) |

#### Table V4 — 5-Step Sequence `[(3, 0), (3, 10/1440), (3, 4.0), (1, 14.0), (3, 1.0)]` (`DR = 0.90`)

*(Both models verified bit-for-bit identical between incremental `next_states_with_elapsed_days` and `FSRS::memory_state`.)*

| Step | `(r, dt)` | FSRS-6 `S` | FSRS-6 `D` | FSRS-6 `ivl` (d) | FSRS-7 `S` | FSRS-7 `D` | FSRS-7 `Sf` | FSRS-7 `ivl` (d) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `(3, 0.0)` | `2.3065000` | `2.1181040` | `2.3065000` | `3.9221001` | `3.5307243` | `3.1376801` | `4.7777247` |
| 1 | `(3, 10/1440)` | `2.3065000` | `2.1112142` | `2.3065000` | `5.6914878` | `3.4977171` | `32.2381744` | `10.0714149` |
| 2 | `(3, 4.0)` | `16.1880360` | `2.1043313` | `16.1880360` | `12.5126772` | `3.4650400` | `267.5386963` | `31.7436390` |
| 3 | `(1, 14.0)` | `1.8294067` | `7.3899755` | `1.8294067` | `2.7935991` | `8.9024477` | `0.9455793` | `0.0562817` |
| 4 | `(3, 1.0)` | `3.8598566` | `7.3778138` | `3.8598566` | `5.1302729` | `8.8157234` | `31.7445488` | `1.2491118` |

#### Table V5 — Desired-Retention Sensitivity & API Trap Vectors (Initial `Good(3)`)

- `DR` sensitivity (days): `DR = 0.80` → FSRS-6 `7.6482568`, FSRS-7 `37.6252213`; `DR = 0.85` → `4.3971691` vs `15.0174341`; `DR = 0.90` → `2.3065000` vs `4.7777247`; `DR = 0.95` → `0.9285016` vs `0.2922712`.
- FSRS-7 `u32` trap (at `dt = 0.5 d` after initial `Good`): `next_states(u32 = 0)` → `ivl = 4.8407974 d` vs `next_states_with_elapsed_days(0.5)` → `ivl = 16.2489872 d`.
- FSRS-7 scalar overload trap (initial `Good`, `DR = 0.90`): `next_interval(Some(3.9221), 0.9, 3)` → `2.6827672 d` vs `next_interval_for_state` → `4.7777247 d`.

---

## 2. Three-Arm Benchmark Specification

### 2.1 Arms (Ceteris Paribus)

To isolate the **memory model and interval scheduler**, all three arms share the **exact same** novelty cap, debt-forecast damping (§4), marginal-utility ranking (§5), tail-fairness reservation (§6), evidence classifier (§3), no-idle fallback (§7), and sentence service.

| Arm | Name | Interval / State Policy | Probability Forecast `R_hat(t)` for Offline Scoring |
| :--- | :--- | :--- | :--- |
| **A** | **Fixed-Interval Control** *(primary control)* | Non-adaptive expanding Leitner-style ladder `L = [1, 3, 7, 16, 35, 75, 160, 365]` days `[prov]` (cumulative `[1, 4, 11, 27, 62, 137, 297, 662] d`). First `unaided_correct` → box 0 (`1 d`); subsequent `unaided_correct` when `dt >= 0.5 * L[b]` → `min(b + 1, 7)`; `unaided_error` → `max(b - 2, 0)` (re-probe after `10 min` cooldown, then `L[b']`). | Box-level exponential/power decay fit solely on the chronological training fold (or pooled box-by-time empirical recall rate) so log loss / Brier are strictly comparable. |
| **B** | **FSRS-6 (Reference)** | `fsrs 7.0.0` explicitly constructed with `FSRS6_DEFAULT_PARAMETERS` (21 params); asserts `version() == ModelVersion::Fsrs6`; `DR = 0.90 [prov]`. | `fsrs.current_retrievability(state, dt)`. |
| **C** | **FSRS-7 (Candidate)** | `fsrs 7.0.0` constructed with `DEFAULT_PARAMETERS` (34 params); asserts `version() == ModelVersion::Fsrs7`; `DR = 0.90 [prov]`. | `fsrs.current_retrievability(state, dt)`. |

- **Why expanding, not equal-interval, as primary Arm A:** A naive flat equal-interval baseline (e.g., every 4 days forever) is a strawman over 30–365 days. We include an expanding fixed ladder as the primary Arm A (matching typical interval scale without adaptive difficulty/stability), and retain an equal-interval arm (`A0`, e.g., constant `5 d`) **only** as an optional secondary sanity check in offline simulation.
- **Cost ADR ablation:** `CostAdrPolicy` (15-param adaptive desired retention) is evaluated as an explicit secondary ablation (`B+ADR`, `C+ADR`) — **never** bundled into Arm C's primary comparison without controlling for `DR`, to avoid confounding the memory-state equation with adaptive retention.
- **Multi-LP independence caveat:** FSRS treats each LP independently. Cross-LP interference (confusables), shared morphological transfer, and sentence-level credit-assignment ambiguity are **not** inside FSRS; they are modeled at the policy layer (§5) and monitored via stratified residual calibration (high-confusable vs isolated LPs).

### 2.2 Decoupled Evaluation: Prediction vs. Causal Policy Value

1. **Predictive accuracy (offline, chronological holdout — never random split):**
   - Use expanding-window `TimeSeriesSplit` (5 folds via `CardPrefixes`, ordered by `(timestamp_sec, event_seq)`).
   - Report **both** unweighted and `fsrs`'s cubic recency-weighted (`0.25 + 0.75 * (i / (n - 1))^3`) metrics:
     - **Log loss** (binary cross-entropy, predictions clipped to `[1e-4, 1 - 1e-4]`).
     - **Brier score** (`mean((p - y)^2)`).
     - **RMSE(bins)** (using `fsrs`'s deterministic `BTreeMap` `r_matrix_bin` over `(delta_t, long_term_cnt, lapses)`).
     - **ECE** (10 quantile bins) and `FSRS::universal_metrics` pairwise cross-calibration.
   - Stratify every metric by: learner, `LP.kind` (`grammar` vs `lexeme_sense` vs `morphology_rule` vs `register_choice`), JLPT/utility tier (including `rare_tail`), `delta_t` regime (`same_day < 1 d` vs `interday >= 1 d`), and first-review vs post-lapse.
2. **Causal policy value (separate track):**
   - Offline **blind imperfect self-play** (`kg-sim`, `≥ 5 [prov]` fixed seeds, frozen-offline and live corpus-growth modes) — screens for deadlocks, debt blowup, and tail starvation.
   - **Preregistered consented human RCT** (`docs/spec/human-study-prereg.md`) — the **only** source of causal efficacy claims. Better offline log loss never implies better delayed transfer per hour.

### 2.3 Hierarchical Personalization & Cold-Start Ladder

| Learner Interday Probes `N` | Parameter Source | Shrinkage / Guard |
| :--- | :--- | :--- |
| `0 <= N < 64` | Pooled Kotogram prior `w_pool` (initialized from upstream default `w_0` until Kotogram cohort `>= 5,000` probes exists) | `fsrs 7.0.0` FSRS-7 silently returns defaults below `64` items anyway. |
| `64 <= N < 400 [prov]` | Empirical Bayes linear shrinkage `w_eff = (1 - alpha) * w_pool + alpha * w_hat`, `alpha = (N - 64) / (N + 250) [prov]`, clipped via `FSRS::new` | Re-fit offline at most once per 7 days or `N` doubling; pin `FSRS_NO_OUTLIER` unset. |
| `N >= 400 [prov]` | Empirical Bayes with higher `alpha` (asymptoting to `w_hat`) | **Holdout safety gate:** adopt `w_eff` **only** if it improves unweighted log loss over `w_pool` by `>= 0.002 [prov]` on the most recent chronological holdout fold (else retain `w_pool`). |

---

## 3. Evidence Classification & Rating-Mapping Rules

### 3.1 Canonical `EvidenceKind` Taxonomy

Every LP linked to a delivered prompt instance receives **at most one** canonical `EvidenceKind` per `(prompt_instance_id, lp_id)` in the SRS projection (enforcing idempotency on duplicate `request_id` / repeat `Enter`):

| `EvidenceKind` | Exact Condition | Updates SRS? | Default FSRS Rating | Notes / Invariants |
| :--- | :--- | :--- | :--- | :--- |
| `unaided_correct` | First-attempt independent production satisfies LP's required span & register constraints (incl. discontinuous spans), before any hint/reveal/error on that LP. | **Yes** | `3` (`Good`) | Out-of-order slot fill accepted. Bare-particle lone fragment rejected. Allows one earlier off-target answer in the same question. |
| `unaided_error` | First-attempt failure on a required LP: wrong form, wrong required register (when prompt requires it), or invalid omission on `submit`; or (per Principal Ruling `D35` and `D36` §7) `Show answer` (`give_up`) or `Show next part` on the last open target slot on a pack-backed non-Teach (`!in_teach_card && (origin_mode != Teach || reteach)`), non-`move_on` (for `give_up`), non-abstained, SRS-eligible turn for `target_lp` when `target_lp` has not yet reached `unaided_correct` or `unaided_error` on that turn (including upgrades from `assisted_or_hint`). | **Yes** | `1` (`Again`) | **Immutable once recorded as `unaided_correct` / `unaided_error`:** never erased, upgraded, or overwritten by a subsequent retry, repair, hint, or `give_up` in the same prompt instance. In standalone `kg-grade` / non-pack sessions, untouched target slots on `give_up` emit `unobserved`. |
| `assisted_or_hint` | Completed only after requesting a hint, partial reveal of a non-target part (or non-final target slot), or explicit non-scored scaffold on that LP (with no prior `unaided_error`). | **No** *(telemetry only)* | `None` | Prevents hint-fishing from inflating `S` or `s90`. On pack-backed non-Teach turns for `target_lp`, starts a `24 h` struggle-visibility window (`D35` §3.2) and can upgrade to `unaided_error` on same-turn `Show next part` (target) or `give_up`. Meaning and first-kana steps on the target stay `assisted_or_hint`. |
| `exposed_only` | LP appeared in an intro example, inside an accepted alternate realization where it was not the probed choice (or plain/polite accepted when register was optional and not targeted), or on an untouched/unprobed target slot during `give_up` when the answer is revealed (with no prior recorded evidence). | **No** *(telemetry only)* | `None` | Logged as `last_exposed_sec` (used for novelty/interference spacing only, not `S`/`D` update). |
| `unobserved` | LP is optional/omitted, lies on an unchosen lattice branch, remains an untouched supporting LP on a pack-backed `give_up` (or untouched target LP in standalone `kg-grade` / fresh `Teach` / `move_on` / non-SRS-eligible turns), or the session terminated before the LP was reached. | **No** | `None` | Zero SRS update; does not advance lapse rate. |
| `abstain_unseen_alt` | Learner triggered *Challenge / Mark valid?* on an unparsed plausible Japanese alternative pending curator adjudication. | **No** *(neutral)* | `None` | Zero penalty; queues adjudication ticket. If curator later approves the alternative, deterministic event replay reclassifies `abstain_unseen_alt -> unaided_correct` (or `exposed_only` if target LP was bypassed) and rebuilds downstream `MemoryState`. |

### 3.2 Anti-Laundering, Retries & Rating-Scale Discipline

- **Retry separation:** After `unaided_error`, the learner is guided to repair the sentence for pedagogical completion. That repair emits `RepairEvent` (telemetry only) — it **never** appends an `FSRSReview` and **never** alters the recorded `unaided_error`.
- **Introduction turn:** Showing the intro explanation/example records `exposed_only`. The *immediate independent probe* in the same session emits `unaided_correct` or `unaided_error` (the LP's first FSRS observation at `delta_t = 0.0`).
- **Why `Hard(2)` and `Easy(4)` are off by default (with `D35` struggle-visibility, `D43` `Policy D-guarded` implicit credit, and `D44` whole-card partial-fill grading):** FSRS defaults were fit on self-reported Anki ratings. Kotogram has objective first-attempt grading and does not ask learners to click subjective difficulty buttons; mapping latency/typos to `Easy(4)` remains deferred to a gated offline ablation.
  - **`D35` struggle-visibility projection:** When a pack-backed non-Teach (`!in_teach_card && (origin_mode != Teach || reteach)`) `unaided_correct` on `target_lp` follows an unconsumed non-Teach `assisted_or_hint` on `target_lp` within `24 h` (`86,400 s`, `struggle_tick > last_unaided_correct_tick`, cleared by any intervening `unaided_error` lapse), `ProfileProjection` still records `unaided_correct` while the Track P FSRS step grades the memory update as `Rating::Hard(2)` (`ingest_with_policy`) and consumes the struggle watermark.
  - **`D44` whole-card partial-fill SRS (`CoreSessionEngine`):** Multi-turn sentence completions no longer split credit asymmetrically between Turn 1 (`Good(3)`) and Turn 2+ (`AssistedOrHint` no-op). Clean `UnaidedCorrect` and `ExposedOnly` slots are settled at card close using the whole-card completion tier (`CreditTier`):
    - **`FullOneShot`** (`0` errors, `0` hints, `0` reveals, single turn) -> `Rating::Good(3)` (unless `D35` 24h struggle applies -> `Hard(2)`).
    - **Clean `IterativePartial`** (`0` errors, `0` hints, `0` reveals across `>= 2` turns) -> **`Rating::Hard(2)`** symmetrically for every cleanly filled LP (both Turn 1 and Turn 2+, left-to-right and target-first produce identical FSRS & mastery state), advancing `Learning` stability without granting one-shot `Durable` credit.
    - **`AssistedPartial` / `GivenUp`** (error, hint, or `Show answer` / `Show next part` reveal) -> `UnaidedError` remains `Rating::Again(1)` and `AssistedOrHint` remains a no-op (preserving `D35` Levers 1–3, `D36` §7 target-reveal `Again(1)`, and `D43` implicit credit on clean supporting slots); any remaining isolated clean `UnaidedCorrect` slot is graded `Rating::Hard(2)` (never `Good(3)` or one-shot `Durable`).
  - **`D43` Implicit SRS Credit for Overdue Supporting LPs (`Policy D-guarded`):** Raw `AttemptApplied` / `AttemptSubmitted` event logs preserve `exposed_only` for supporting LPs, while `CoreSessionEngine` deterministically grants an implicit Track P memory update during replay/projection (`ingest_production_implicit_credit`, surfaced as `implicit_hard` / `implicit_good` in `admin.srs_inspector` `last_question`) **iff ALL 4 eligibility gates hold**:
    1. Non-Teach, non-Placement practice/review turn (`srs_update_eligible == true`, `!in_teach_card`, `!lesson_shown`, `!moved_on`, `!abstained`, not `PromptGivenUp`/`FeedbackSubmitted`).
    2. Clean supporting slot (`0` hints, `0` prior slot errors, `0` feedback taint, `0` shown cues incl. `CueKind::Gloss`, `0` on-screen `support` glosses).
    3. Existing Track P `LpRecord` that satisfies the `120 s` same-day cooldown floor (`elapsed_secs >= t_min_same_day_secs`) and is **strictly overdue** (`now >= raw_due_at`, never pre-due/near-due).
    4. Not already receiving a primary/target review on the turn (`!all_target_lps().contains(lp)` and not `target_lp`).
    - **Split rating:** non-vocab (`!lp.starts_with("lp:lex.")`) → `Rating::Hard(2)`; vocab (`lp.starts_with("lp:lex.")`) → `Rating::Good(3)`.
    - **Safety guards:** (a) **`MasteryState` solo-promotion lock** (`record_with_implicit_flag` tracks `dedicated_unaided_correct_count >= 1` and forbids graduating `Learning -> Durable` or restoring `Rusty -> Durable` on an implicit-credit turn); (b) **`prod_lapse_ewma` shielding** (implicit credits do not feed `y = 0.0` into `prod_lapse_ewma`, preserving `new_cap` struggle throttling, and do not increment `prod_interday_probe_count`); (c) **Asymmetric failures** (untouched supporting LPs remain `unobserved` on miss/`give_up`).
- **Edition lineage (splits/merges/retirements):**
  - *Split* `A -> {A1, A2}`: copy `A`'s prior `MemoryState` **only** to the descendant whose span proof matches the historical attempt's recorded surface/lattice span; otherwise initialize conservatively as `unseen` (or capped `S <= min(S_A, 1.0 d)`, never inflating unproved sub-skills).
  - *Merge* `{A, B} -> C`: replay the chronologically merged `(timestamp, rating)` stream (deduplicating same-prompt instances).
  - *Retire* `A`: retain historical events for audit; exclude `A` from future scheduling queues and numerator/denominator of the new edition.

### 3.3 Durable Mastery vs. Instantaneous Retrievability

Because a learner cannot simultaneously sustain `R >= 0.90` across thousands of LPs without infinite review, **durable mastery** (used for Level 1–100 progress, separate from developer rubric) requires **all** of (`[prov]`):

1. `>= 3` `unaided_correct` observations, including **`>= 2` clean one-shot passes** (`MasteryConfig::min_clean_one_shot_for_durable = 2`) with **`>= 1` delayed clean one-shot pass** (`min_delayed_clean_one_shot_for_durable = 1` at `delta_t >= 1 d`), and the promoting `Learning -> Durable` pass itself must be a clean one-shot pass (`D44`). Clean `iterative_partial` passes (`Hard(2)`) advance `Learning` stability and sub-level progress, but partials alone can never promote to `Durable`.
2. `>= 2` distinct non-intro approved sentences/contexts (at least `1` delayed).
3. Time span `>= 14 d` from first `unaided_correct` to latest `unaided_correct`, with at least one `unaided_correct` occurring at `delta_t >= 7 d`.
4. Current `fsrs.s90(state) >= 14.0 d` (or box `>= 3` in Arm A).
5. **Demotion (soft, non-punitive):** `2` consecutive delayed (`delta_t >= 1 d`) `unaided_error`s mark the LP `rusty` (prioritized for stabilization) without deleting earned lifetime-discovery badges; a single delayed **clean one-shot** `unaided_correct` at `delta_t >= 7 d` restores `durable`.

---

## 4. Debt-Forecast Damping Formula

### 4.1 Definitions

At turn start (server clock `t_now`), define:

1. **Projected 7-day review debt `D_7` (active minutes):**
   $$D_7 = \sum_{i \in \mathcal{Q}_{\le 7}} \frac{\hat{t}_i}{60} \cdot \Big(1 + \big(1 - R_i(\max(t_{\text{now}}, \text{due}_i) - t_{\text{last},i})\big) \cdot c_{\text{lapse}}\Big)$$
   where $\mathcal{Q}_{\le 7}$ is the set of all active (already-introduced) LPs with $\text{due}_i \le t_{\text{now}} + 7\text{ d}$ (including overdue LPs), $\hat{t}_i$ is the calibrated expected active seconds per probe (`24.0 s [prov]` for contextual production turns per D16 calibration across 15–20 min/day learners, replacing the uncalibrated `12.0 s` placeholder that underestimated `D_7` and $\rho$ by ~2×; `5.0 s [prov]` for standalone vocab turns), and $c_{\text{lapse}} = 1.0\ [\text{prov}]$ accounts for the expected same-day/next-day re-probe after a lapse.
2. **Effective 7-day active budget `B_7` (active minutes):**
   Let $B_{\text{daily}}$ be the 14-day exponential moving average ($\alpha_{\text{ema}} = 0.25$) of the learner's active study minutes per study day (initialized to the learner's stated daily goal, default `15 min [prov]`). Floor at $B_{\min,7} = 35.0\text{ min}$ (`5 min/day × 7`):
   $$B_7 = \max(7 \cdot B_{\text{daily}},\ B_{\min,7}), \qquad \rho = \frac{D_7}{B_7}$$
3. **Recent lapse rate $\lambda$:**
   EWMA ($\alpha_\lambda = 0.08$, roughly matching a 25–30 probe window) over `unaided_error = 1`, `unaided_correct = 0` on Track P probes, initialized to $\lambda_0 = 0.10\ [\text{prov}]$ (with a `10`-probe pseudo-count prior so a single early miss doesn't panic). In `CoreSessionEngine` (`D35`), Track P computes $\lambda$ chronologically via this EWMA rather than lifetime averaging so active struggle bursts pause new introductions without permanently locking out recovery after clean passes.
4. **Piecewise-linear damping gates** (`[prov]` thresholds: $\rho_{\text{warn}} = 0.55$, $\rho_{\text{stop}} = 0.80$, $\lambda_{\text{warn}} = 0.18$, $\lambda_{\text{stop}} = 0.30$):
   $$f_{\text{debt}}(\rho) = \operatorname{clip}\!\left(\frac{\rho_{\text{stop}} - \rho}{\rho_{\text{stop}} - \rho_{\text{warn}}},\ 0,\ 1\right), \qquad f_{\text{lapse}}(\lambda) = \operatorname{clip}\!\left(\frac{\lambda_{\text{stop}} - \lambda}{\lambda_{\text{stop}} - \lambda_{\text{warn}}},\ 0,\ 1\right)$$
   $$m_{\text{damp}} = f_{\text{debt}}(\rho) \cdot f_{\text{lapse}}(\lambda), \qquad n_{\text{new,cap}} = \lfloor m_{\text{damp}} \cdot n_{\text{new,base}} \rfloor$$
   where $n_{\text{new,base}} = \operatorname{clip}(\lfloor B_{\text{daily}} / 3.5 \rfloor + 1,\ 2,\ 10)\ [\text{prov}]$ (or explicit learner-chosen ceiling).
5. **Per-sentence novelty invariant & Option C steady-state hybrid overflow (`C_soft70_cap15`, D16):** At most **1 new LP** on an introduction turn; **0 new LPs** on review turns. By default, when Tier 1 (`DueReview`) has no eligible LP, `new_introduced_today >= n_new_cap`, and eligible new LPs remain (so Tier 3 `EarlyConsolidation` would otherwise fire), the selector applies **Option C steady-state hybrid overflow** (`[prov]`):
   - **Auto-admit condition:** IF `n_new_cap > 0`, new introductions are not disabled by mode ($n_{\text{new,base}} > 0$, preserving `0` new intros in `Review` / `Consolidation` mode), not halted by a severe lapse spike ($f_{\text{lapse}}(\lambda) > 0$, i.e. $\lambda < \lambda_{\text{stop}}$, preserving Profile E safety), $\rho < 0.70$, and `new_introduced_today < 15`, advance the effective daily cap $n_{\text{new,eff}}$ in batches of `3` clamped at `15` (e.g., `5 -> 8 -> 11 -> 14 -> 15` for $n_{\text{new,cap}} = 5$).
   - **Stop cue & manual override:** Once $\rho \ge 0.70$ or `new_introduced_today >= 15` (or no eligible new LPs remain), new introductions pause for the remainder of the rolling 24 h window and Tier 3 `EarlyConsolidation` emits `stop_cue = true`. An explicit manual learner boost (`profile.boost_daily_new`) raises the ceiling upward beyond `15` (e.g., `15 + 5 = 20`, subject to $m_{\text{damp}}$), taking precedence over the `15`-item auto-cap.
6. **Backlog / vacation mode ($\rho > 1.0$):** Set $n_{\text{new,cap}} = 0$, emit a transparent `debt_state = BacklogRecovery` tag (UI offers a calm message + stop cue, never guilt), and cap each session's due burst to the learner's stated session budget while ranking **highest marginal utility per second** (which naturally prioritizes *recoverable* near-`R` items before deeply forgotten `R ≈ 0.05` pileups, preventing demoralizing streak failures).

### 4.2 Worked Numerical Examples (`symbolic_fixture`)

*(Computed via `scratch/learning/compute_numbers.py` with $\rho_{\text{warn}} = 0.55, \rho_{\text{stop}} = 0.80, \lambda_{\text{warn}} = 0.18, \lambda_{\text{stop}} = 0.30$.)*

| Learner Profile | $D_7$ (m) | $B_{\text{daily}}$ (m) | $B_7$ (m) | $\rho$ | $\lambda$ | $f_{\text{debt}}$ | $f_{\text{lapse}}$ | $m_{\text{damp}}$ | $n_{\text{new,base}}$ | $n_{\text{new,cap}}$ | Policy Behavior |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **A** (healthy, 30 m/d) | `63.0` | `30.0` | `210.0` | `0.300` | `0.08` | `1.000` | `1.000` | `1.000` | `8` | **`8`** | Full new intros interleaved with due reviews |
| **C** (moderate debt) | `94.5` | `20.0` | `140.0` | `0.675` | `0.14` | `0.500` | `1.000` | `0.500` | `6` | **`3`** | Half new-LP throttle |
| **D** (debt + mild lapses) | `94.5` | `20.0` | `140.0` | `0.675` | `0.24` | `0.500` | `0.500` | `0.250` | `6` | **`1`** | Gentle stabilization, at most 1 new LP |
| **B** (heavy debt + lapses) | `62.0` | `10.0` | `70.0` | `0.886` | `0.34` | `0.000` | `0.000` | `0.000` | `4` | **`0`** | Pause new intros; stabilizing reviews + contrast drills + stop cue |
| **E** (low debt, lapse spike) | `50.0` | `30.0` | `210.0` | `0.238` | `0.32` | `1.000` | `0.000` | `0.000` | `8` | **`0`** | Pause new intros even with low debt; isolate failing LPs |
| **F** (post-vacation return) | `180.0` | `15.0` | `105.0` | `1.714` | `0.20` | `0.000` | `0.833` | `0.000` | `5` | **`0`** | `BacklogRecovery`; quick-win triage + explicit stop option |

---

## 5. Marginal Utility-per-Active-Second Ranking

### 5.1 Objective Function

Given a candidate pool of approved, constraint-valid sentences $\mathcal{S}$ returned by `select_or_request` (respecting the strict relaxation order: **never** relax untaught prerequisites, register requirements, or linguistic validity; may relax only optional due LPs or novelty distance), rank each sentence $s \in \mathcal{S}$ by:

$$\text{Score}(s) = \frac{\Delta U(s) + \gamma_u \cdot \text{Unlock}(s) - \gamma_i \cdot \text{Interf}(s) - \gamma_c \cdot \Delta \text{Cost}(s)}{\max\!\big(\mathbb{E}[t_{\text{sec}}(s)],\ t_{\text{floor}}\big)}$$

with starter weights $\gamma_u = 0.25$, $\gamma_i = 0.30$, $\gamma_c = 0.15\ \text{util/min}$, horizon $H = 30\text{ d}$, and floor $t_{\text{floor}} = 3.0\text{ s}$ (`[prov]`):

1. **Expected delayed utility gain $\Delta U(s)$:**
   $$\Delta U(s) = \sum_{i \in \text{probed}(s)} u_i \cdot \max\!\Big(0,\ \mathbb{E}\big[R_i(t_{\text{now}} + H) \mid \text{probe now}\big] - R_i(t_{\text{now}} + H \mid \text{skip})\Big)$$
   where $u_i$ is the LP's frozen frequency/dispersion utility `u_freq` from `docs/spec/frequency-ranking.md` (**excluding** unlock value so unlock is not double-counted), and
   $$\mathbb{E}[R_i(H) \mid \text{probe now}] = p_i \cdot R(H;\ \text{state}_{i,\text{good}}) + (1 - p_i) \cdot R(H;\ \text{state}_{i,\text{again}})$$
   with $p_i = R_i(t_{\text{now}})$ (for an existing LP) or $p_i = p_{\text{init}} = 0.70\ [\text{prov}]$ (for a brand-new LP's immediate probe). Integrating over both `Good` and `Again` prevents over-valuing hopeless cramming.
2. **Graph unlock bonus $\text{Unlock}(s)$:**
   Non-zero only when $s$ introduces or stabilizes an LP $i$ that is a missing/rusty member of at least one unsatisfied AND-bundle of a downstream LP $j$:
   $$\text{Unlock}(i) = \sum_{j \in \text{dependents}(i)} \frac{u_j}{|\text{remaining\_in\_bundle}(i, j)|^2}$$
   capped at `2.0 [prov]` so a single foundational particle cannot monopolize forever after initial mastery.
3. **Confusable interference penalty $\text{Interf}(s)$:**
   $$\text{Interf}(s) = \sum_{\substack{i \in \text{probed}(s) \\ k \in \text{confusables}(i)}} w_{ik} \cdot \mathbb{I}\big(k \in \text{probed}(s) \lor (t_{\text{now}} - t_{\text{last},k} < 48\text{ h} \land \text{state}_k \in \{\text{new}, \text{lapsed}\})\big)$$
   with $w_{ik} \in [0, 1]$ (default `0.35 [prov]`). **Exception:** set $\gamma_i = 0$ inside an explicit *contrast drill* (§7 Tier 4) once at least one member of the pair has `>= 2` delayed `unaided_correct`s, so the learner eventually discriminates siblings (e.g., `に` passive agent vs `に` source, `godan-ku` vs `行く`, `は` vs `が`).
4. **Marginal future review cost $\Delta \text{Cost}(s)$ (active minutes over horizon $H$):**
   Expected extra review minutes incurred over the next $H = 30\text{ d}$ by adding/touching the probed LPs (approximated via `1 - R_after` lapse risk + expected next-review schedule count over `[0, H]`, e.g. `~0.30–0.40 min` amortized per newly introduced LP `[prov]`, clamped `>= 0`).
5. **Expected active seconds $\mathbb{E}[t_{\text{sec}}(s)]$:**
   Estimated from sentence mora/character length, count of open slots, learner's personal typing-speed multiplier (EWMA of observed vs baseline seconds, clamped `[0.5, 3.0]`), and LP novelty (`+12 s [prov]` for an intro turn covering the explanation).
6. **Deterministic tie-breaking:** `(Score desc, max_wait_age_sec desc, anchor_lp_id asc, sentence_id asc)` — zero nondeterministic hash-map ordering.

### 5.2 Worked Ranking Example (`symbolic_fixture`)

*(Computed via `scratch/learning/compute_numbers.py` with $\gamma_u = 0.25, \gamma_i = 0.30, \gamma_c = 0.15$.)*

| Candidate (`symbolic_fixture`) | $\Delta U$ | `Unlock` | `Interf` | $\Delta\text{Cost}$ (m) | Numerator | $\mathbb{E}[t_{\text{sec}}]$ | `Score` (util/s) | Equivalent (util/hr) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S_review_anchor_plus_2due` | `0.42` | `0.00` | `0.02` | `0.04` | `+0.4080` | `14.0` | **`+0.029143`** | `+104.91` |
| `S_review_anchor_only` | `0.24` | `0.00` | `0.00` | `0.02` | `+0.2370` | `9.0` | `+0.026333` | `+94.80` |
| `S_intro_high_unlock` | `0.55` | `0.80` | `0.00` | `0.35` | `+0.6975` | `28.0` | `+0.024911` | `+89.68` |
| `S_review_anchor_confusable` | `0.44` | `0.00` | `0.35` | `0.05` | `+0.3275` | `16.0` | `+0.020469` | `+73.69` |
| `S_intro_tail_reserved` *(see §6)* | `0.12` | `0.05` | `0.00` | `0.30` | `+0.0875` | `26.0` | `+0.003365` | `+12.12` |

Note that `S_intro_tail_reserved` loses on pure greedy score (`+0.003365` vs `+0.024911`) — which is precisely why §6 enforces a hard deficit-round-robin reservation rather than relying solely on greedy ranking.

---

## 6. Tail Fairness Guarantee (Zero-Starvation)

### 6.1 New-LP Tail Reservation (Deficit Round-Robin)

- **Tail stratum $\mathcal{T}$:** Bottom `20%` `[prov]` of utility `u_freq` within ratified `G ∪ V`, tracked **separately** for `G` (`grammar | morphology_rule | lexical_exception | register_choice | discourse`) and `V` (`lexeme_sense | collocation | orthography`) so rare vocabulary cannot crowd out rare `N1` grammar (and vice versa).
- **Parameters:** Tail quota $q_{\text{tail}} = 0.10\ [\text{prov}]$ (10% of all admitted new-LP slots), persisted as a deterministic scalar `tail_deficit: f64` (initialized `0.0`) and `tail_last_kind: G | V` toggle in the learner projection.
- **Algorithm (executed whenever `new_introduced_today < n_new_cap` and a new-LP slot is opened):**
  1. Increment `tail_deficit += q_tail`.
  2. If `tail_deficit >= 1.0` **and** the set of unlocked, sentence-supplied, unintroduced tail LPs $\mathcal{T}_{\text{ready}}$ is non-empty:
     - Select the tail LP maximizing wait age (FIFO by `unlocked_at_sec asc`, tie-break `uncertainty_width desc, lp_id asc`), alternating between `G` and `V` when both have ready tail LPs.
     - Decrement `tail_deficit -= 1.0`.
  3. Otherwise, select the highest-scoring unlocked, supplied new LP via §5.1, with a bounded smooth aging multiplier on its numerator:
     $$a(i) = 1 + \alpha_{\text{age}} \cdot \min\!\left(\frac{\text{wait\_days}_i}{30},\ 4.0\right), \qquad \alpha_{\text{age}} = 0.5\ [\text{prov}]$$
     (max `3.0×` after 120 waiting days). If that natural pick happens to lie in $\mathcal{T}$, decrement `tail_deficit = (tail_deficit - 1.0).max(0.0)`.
  4. If $\mathcal{T}_{\text{ready}}$ is empty when `tail_deficit >= 1.0`, clamp `tail_deficit = 1.0` (do not accumulate unbounded credit that would burst-flood tail items later) and open a regular slot (plus emit a background `select_or_request` ticket if a tail LP is unlocked but lacks an approved sentence).
- **Debt-damping precedence:** Tail reservation **never** bypasses `n_new_cap == 0`; fairness operates strictly over *safe* new-LP slots.

### 6.2 Bounded Wait-Time Theorem (Zero-Starvation Proof)

**Claim:** Let $i \in \mathcal{T}_{\text{ready}}$ occupy position $k \in \{1, \dots, |\mathcal{T}_{\text{ready}}|\}$ in the FIFO wait-age queue within its macro-kind (`G` or `V`). Assuming new-LP slots continue to open and $i$ remains supplied, $i$ is guaranteed admission within at most:
$$N_{\max}(k) = \left\lceil \frac{2k}{q_{\text{tail}}} \right\rceil \quad \text{(or } \left\lceil \frac{k}{q_{\text{tail}}} \right\rceil \text{ if only one macro-kind is non-empty)}$$
total new-LP introductions (i.e., with $q_{\text{tail}} = 0.10$, at most `20` total new-LP introductions per tail queue slot in the worst-case alternating schedule).
**Proof sketch:** Every non-tail new LP raises `tail_deficit` by $q_{\text{tail}} > 0$ until `tail_deficit >= 1.0`, after at most $\lceil 1 / q_{\text{tail}} \rceil$ slots, forcing a tail selection. FIFO ordering prevents newer arrivals from jumping ahead of $i$, and strict `G`/`V` alternation bounds turns between consecutive `G` (or `V`) tail selections to at most 2. ∎

### 6.3 Due-Review Tail Guard

An already-introduced low-utility LP that is overdue by `> 7 d` cannot be starved indefinitely behind high-utility due reviews: any overdue LP with `overdue_days > 7` multiplies its §5.1 numerator by `1 + 0.1 * (overdue_days - 7)` (capped at `5.0×` `[prov]`), and every 10th review turn in a heavy backlog (`rho > 1.0`) reserves 1 slot for the longest-overdue recoverable LP (`R >= 0.25 [prov]`).

---

## 7. No-Idle Invariant & Deployment-Misconfiguration Separation

### 7.1 Deterministic 6-Tier Fallback State Machine

When `session.next` is invoked and **at least 1 approved sentence exists** in the active corpus snapshot, the reducer MUST return a playable prompt (never a dead-end error or lockout), walking tiers in strict order:

| Tier | Mode | Trigger Condition | `stop_cue` | Updates SRS? |
| ---: | :--- | :--- | :--- | :--- |
| **1** | `DueReview` | `>= 1` active LP with `due_sec <= t_now` (and cooldown elapsed) | `false` (or `true` once session budget met) | Yes (on `unaided_*`) |
| **2** | `NewIntro` | `new_introduced_today < n_new_eff` (base `n_new_cap`, or Option C batch-3 overflow up to `15` while `rho < 0.70`, `n_new_cap > 0`, `n_new_base > 0`, `f_lapse > 0`, or manual boost) and `>= 1` unlocked, supplied new LP | `false` | Intro `exposed_only`; probe Yes |
| **3** | `EarlyConsolidation` | No Tier 1–2; `>= 1` active LP with `R(t_now) < 0.98 [prov]` and cooldown elapsed, preferring lowest `s90` & unseen sentence context | **`true`** *(soft "caught up — optional review")* | Yes (with exact fractional `delta_t`) |
| **4** | `ContrastDrill` | No Tier 1–3; `>= 1` confusable pair with `>= 1` member having `>= 2` delayed `unaided_correct`s and cooldown elapsed | **`true`** | Yes (if unassisted & cooldown met) |
| **5** | `NovelContextPractice` | No Tier 1–4; `>= 1` active LP has an unseen approved sentence (or register variant) | **`true`** | Yes (only if `dt >= t_min_same_day`) |
| **6** | `VoluntaryRefresh` | All approved sentences recently seen; serves oldest-seen approved sentence with explicit `"good stopping point"` banner | **`true`** *(prominent)* | Yes (only if `dt >= 6 h [prov]`, else `exposed_only` to prevent review farming) |

- **Non-blocking generation:** If Tier 2 misses the corpus for the top-ranked LP, enqueue a deduplicated privacy-safe `CorpusTicket` asynchronously and immediately try the next unlocked, supplied LP; if none are supplied, fall through cleanly to Tier 3–6 without blocking the user.
- **Edition closure:** Once all LPs in ratified `G ∪ V` are `durable`, Tiers 1 and 3–6 remain available for maintenance with a clear `"Edition vX.Y Complete"` indicator.

### 7.2 Hard Separation: Deployment Misconfiguration vs. No-Idle

If the active corpus snapshot contains **zero** approved sentences (and no bootstrap starter pack), `session.next` MUST return an explicit typed error/state:
`SessionError::DeploymentMisconfigured { reason: "zero_approved_content", queued_ticket_ids }`
— it MUST **never** mask a broken/unbootstrapped deployment as `VoluntaryRefresh` or `"good stopping point"`.

---

## 8. Example Diversity Hypothesis & Ablations

- **Starter hypothesis (`K = 4 [prov]`, aligned with Scorecard Row 4):** `1` distinct introductory example → `1` immediate independent probe → `>= 2` varied delayed retrieval contexts (plus segregated holdout transfer prompts never served in training).
- **Planned ablation:** `K = 2` vs `K = 4` vs `K = 6` distinct contexts (can run as a within-learner isolated LP-cluster micro-ablation because it does not perturb global debt-damping when total reviews are held fixed).

---

## 9. Acceptance Tests & Open Decisions

### 9.1 Required Automated Verification (Row 7 / Row 8 / Row 10)

1. `fsrs_version_dispatch`: `0`/`34` → `Fsrs7`, `17`/`19`/`21` → `Fsrs6`, invalid lengths & `NaN`/`Inf` → `Err(InvalidParameters)`.
2. `fsrs_reference_vectors`: Tables V1–V5 pass within tolerance on `fsrs = "=7.0.0"`; incremental stepping matches `FSRS::memory_state` bit-for-bit.
3. `memory_state_dto_roundtrip`: Owned DTO serializes/deserializes cleanly and rejects non-finite `stability_fast` for FSRS-7.
4. `evidence_retry_immutability`: `unaided_error` followed by correct retry in same prompt emits exactly 1 `FSRSReview(rating = 1)`; `assisted_or_hint` / `exposed_only` / `unobserved` / `abstain_unseen_alt` emit 0 `FSRSReview`s; duplicate `request_id` emits 0 extra reviews.
5. `debt_damping_table`: Table §4.2 exact outputs; `n_new_cap == 0` blocks Tier 2 and blocks tail reservation.
6. `ranking_determinism`: Reordering candidate input slice yields identical chosen sentence and score; `Interf` penalizes co-introduced confusables and relaxes in Tier 4.
7. `tail_fairness_bound`: Across 500 simulated new-LP introductions with `q_tail = 0.10`, a tail LP of utility `0.01` is never delayed beyond `ceil(2k / 0.10)` slots.
8. `no_idle_and_misconfig`: Empty corpus returns `DeploymentMisconfigured`; 1-sentence corpus returns playable Tier 1–6 turns indefinitely with `stop_cue = true` from Tier 3 onward and never farms SRS at `dt < 6 h` in Tier 6.

### 9.2 Open Decisions (Principal / Pre-Freeze)

- Cold-start Track P desired retention (`D35`): `PRODUCTION_COLD_START_DESIRED_RETENTION = 0.92` for `N_interday < 64` in `CoreSessionEngine` (cutting initial `Good` from `4.7777 d` to `2.4487 d` and `Hard` from `0.5975 d` to `0.1585 d`), tapering back to `DEFAULT_DESIRED_RETENTION = 0.90` (or Empirical Bayes `w_eff` per §2.3) once `N_interday >= 64` and validated by the holdout gate. Exact steady-state `DR` across arms (`0.90` default vs `0.85`/`0.92` sweep) remains open for post-cold-start replay.
- Confirm whether `kg-schedule` keeps `fsrs = "=7.0.0"` strictly pinned (pinned in `crates/kg-schedule/Cargo.toml` for deterministic replay across builds) vs `^7.0.0`.
- Freeze `[prov]` thresholds (`rho_warn/stop`, `l_warn/stop`, `q_tail`, `gamma_*`, `K`, durable-mastery window) prior to human-study preregistration lock.
