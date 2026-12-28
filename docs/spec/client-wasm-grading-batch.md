# Client-Side WASM Grading, Prefetch Batching & Async Outbox Specification (D19)

> **Status:** Draft v0.1 (technical specification — **zero learner-facing prose**).
>
> **Scope:** Principal Ruling D19 (`#893`) dual-mode architecture (`strict_server` vs. `wasm_batch`), pure-Rust WASM runtime packaging (`kg-input` + `kg-grade`) under strict CSP and opaque `blob:` origins, `3–5` card prefetch batching with provisional lookahead and deterministic invalidation, FIFO async idempotent outbox with eventual server reconciliation, and reload/tab-close safety.
>
> **Authorship & Epistemic Rules:**
> - UI chrome and sync status cues are referenced exclusively via symbolic UI slot tags (e.g., `[sync_status_saving]`, `[sync_status_synced]`, `[sync_status_offline]`) so authorized writers author copy independently.
> - Target measurements marked `[prov]` (e.g., `~36 KB` / `~63 KB` `cdylib` size budgets, `3–5` card batch window, backoff timings) are engineering targets/hypotheses to be verified against built `wasm32-unknown-unknown` artifacts and Chrome 159 telemetry before locking release gates.
> - **Scorecard linkage:** Preserves Row 9 (`CLI-01..24`, `WEB-01..20`, `SC-01..08`, including `WEB-04`, `WEB-19`, `SC-05`, and `GAP-09`), Row 10 (Pure-Rust Reliability), and `srs-scheduler.md` §0 **P2** (`fsrs` remains strictly native/server-only).

---

## 0. Challenged Premises & Verified Codebase Realities (`baa486a`)

Before building on Work Order `#336` or `#893`, six premises were verified directly against `crates/kg-input/`, `crates/kg-grade/`, `crates/kg-rpc/`, `crates/kg-cli/src/serve.rs`, `crates/kg-cli/tests/row9_contracts.rs`, `web/kg-play.js`, and `sidecar/sidecars/kotogram/`:

| # | Premise in Brief | Verified Reality (`baa486a`) | Required Architectural Mitigation |
| :--- | :--- | :--- | :--- |
| **CP-1** | Sidecar HTTP/asset serving lives in `sidecar/sidecars/kotogram/server.mjs`. | **False.** `server.mjs` does not exist. The `SidecarApp` entrypoint is `sidecar/sidecars/kotogram/main.mjs` (`sidecar/sidecars/kotogram/sidecar.json` sets `"args": ["main.mjs"]`). | Target `main.mjs`, `rpc_bridge.mjs`, `index.html`, and `sidecar.json` for all sidecar asset routes, allowlist updates, and host capability injection. |
| **CP-2** | `kg-input` (`~36 KB`) + `kg-grade` (`~63 KB`) already ship browser-ready `wasm32` bindings covering `give_up`, `diff.rs`, and `near_miss_hints`. | **Partially false / incomplete.** Both `crates/kg-input/Cargo.toml` and `crates/kg-grade/Cargo.toml` declare default `[lib]` (`rlib`) only (zero `cdylib`, zero `wasm-bindgen` in `Cargo.lock`, zero `.wasm` artifacts in `web/` or `sidecar/`). `tests/wasm_parity.rs` compiles `wasm32-wasip1` WASI *examples* (`36,809 B` and `51,247 B` JSON parity stdout, not `cdylib` binaries) and runs `cargo check --target wasm32-unknown-unknown --no-default-features --features wasm`. Moreover, `WasmGradeSession` (`crates/kg-grade/src/wasm.rs`) currently omits `give_up()`, `last_contrast_near_misses()`, `learner_view()`/`locked_register()`, and `diff.rs` exports; `serde` is off when `--no-default-features` is used; and standalone `grade_vocab_input` lives in `crates/kg-core/src/vocab.rs`, not `kg-grade`. | Phase 1 adds the missing `WasmGradeSession` + `diff.rs` + vocab matching surface, explicit `serde`/wire ABI, and `cdylib` target (`wasm32-unknown-unknown` with `opt-level = "z"`, `lto = true`). Treat `~36 KB` + `~63 KB` as `[prov]` size budgets until compiled and measured. |
| **CP-3** | `web/kg-play.js` can load WASM and persist unflushed outbox items in `IndexedDB` / `localStorage`. | **Blocked by `row9_contracts.rs` & `CSP_INDEX`.** `web_kg_play_js_zero_jetski_deps_and_blob_origin_safety_static` (`row9_contracts.rs:1864-1895`, `GAP-09` + `WEB-04`/`WEB-19`) hard-bans `indexedDB`, `localStorage`, `sessionStorage`, `document.cookie`, `caches.`, `fetch(`, `XMLHttpRequest`, `import `, `import(`, `new Worker`, `new URL(`, `window.location`, `window.sidecar`, `preload.js`, `.style.`, `eval(`, `new Function`, and `Math.random` inside `web/kg-play.js`. Meanwhile `serve.rs:28` sends `CSP_INDEX` without `'wasm-unsafe-eval'`, which blocks `WebAssembly.instantiate` in Chromium. | Keep `web/kg-play.js` 100% pure, storage-free, network-free, and `SC-05` byte-identical. Inject WASM execution (`kg.wasmBridge`) and optional origin-safe persistence (`kg.outboxStore`) from the **host shell** (`index.html` / `STANDALONE_INDEX_HTML` / SafeContentFrame parent), gracefully `null` on opaque `blob:` origins! Add `'wasm-unsafe-eval'` (never `'unsafe-eval'`) to `serve.rs` `CSP_INDEX`. |
| **CP-4** | Client needs new JS input glue for `kg-input` WASM, and `kg-play.js` uses `attempt.apply` + `attempt.submit`. | **Nuance verified.** `web/kg-play.js:634` already contains a pure-JS `KgInputEngine` mirroring `crates/kg-input/src/{lib,table}.rs`, and `kg-play.js` currently sends **only** `attempt.submit` (never `attempt.apply`), gating every action behind `#inFlight`. | Retain `KgInputEngine` in `web/kg-play.js` as zero-WASM fallback for `strict_server` / constrained hosts; delegate to `kg.wasmBridge` input methods when `wasm_batch` is active so Rust `kg-input` is canonical. |
| **CP-5** | Outbox can flush client-graded outcomes or timestamps, or replay `session.next` blindly on `session_rev` advance. | **Blocked by `trust.rs` & correctness.** `crates/kg-rpc/src/trust.rs:73-102` (`FORBIDDEN_CLIENT_FIELDS`) rejects any payload containing `grade`, `is_correct`, `score`, `level`, `timestamp`, `timestamp_ms`, `evidence`, `expected`, `stability`, etc. Additionally, if server state drifts across tabs, blind `session.next` could deal a different card and misgrade a queued `attempt.submit`. | Queue **raw learner inputs only** (`input`, `request_id`, `session_rev`, `session_id`) bound to server-issued `(batch_id, card_idx)` coordinates (never client grades/clocks). Server re-grades authoritatively and rejects stale batch coordinates with `-32001` (`ERR_SESSION_REV_CONFLICT`). |
| **CP-6** | Pre-dealing `3–5` cards can invoke the existing single-turn selector repeatedly. | **False.** Calling `CoreSessionEngine::select_next_prompt_for_session` against an unchanging `CachedReplaySnapshot` would repeat the same LP back-to-back and overshoot `daily_new_cap`. | Implement a pure **provisional lookahead simulator** over a cloned ephemeral snapshot when constructing a `3–5` card batch, stopping at `daily_new_cap` / `EarlyConsolidation` boundaries and invalidating the unplayed tail on any miss, hint, give-up, or settings mutation. |

---

## 1. Motivation & Threat Model (Principal Ruling D19)

### 1.1 Engineering Problem & Goals

During interactive solo play, synchronous round-trips (`attempt.submit` / `session.next` -> `main.mjs` -> stdio `kg rpc` -> `redb` transaction + `fsync`) introduce two UX failure modes:

1. **Per-turn `Enter` latency:** Every keystroke submission, partial slot fill, near-miss rejection, and card advance blocks behind `#inFlight` until disk commit completes.
2. **Transient `-32005` stalls:** Under disk contention or slow child startup (`rpc_bridge.mjs` `DEFAULT_TIMEOUT_MS = 10_000`), turns hit a 10 s timeout and drop into `session.resume` recovery (`#888`).

**D19 Targets:**
- **`0 ms` local grading latency** on `Enter` in `wasm_batch` mode (sub-millisecond in-memory `WasmGradeSession` execution; UI never blocks on network/disk I/O).
- **~5–10× reduction in server RPC round-trips** at web scale (amortizing `session.next` via `3–5` card prefetch and `attempt.submit`/`session.hint`/`session.give_up` via `session.flush_batch`).
- **Zero regression on strict audit & research integrity** (`strict_server` remains byte-for-byte faithful to all existing `WEB-*`, `CLI-*`, and `SC-*` invariants).

### 1.2 Explicit Trust Boundary

| Asset / Responsibility | `strict_server` (Default) | `wasm_batch` (Opt-In Interactive) |
| :--- | :--- | :--- |
| Active card `RealizationLattice`, `answer`, `answer_glosses`, `near_miss_hints`, `hints` | **Server-only** pre-close; revealed strictly post-close | Resident in browser memory for the active **`3–5` card prefetch window only** (never full pack dump) |
| Romaji/IME (`kg-input`) & Lattice Grading (`kg-grade`) | Server (`CoreSessionEngine`) | Client WASM (`kg-input` + `kg-grade`) for immediate UX **AND** re-executed authoritatively on server flush |
| FSRS-7 Scheduler (`kg-schedule` / `fsrs = "=7.0.0"`) | Server-only (`srs-scheduler.md` §0 **P2**) | **Server-only** (zero `fsrs` code in WASM or JS) |
| Authoritative Score, Level `1–100`, `high_water_level`, `new_introduced_today`, Event Log (`learner.redb`) | Server-only | **Server-only** (`trust.rs` `FORBIDDEN_CLIENT_FIELDS` enforced unchanged) |
| Wall-clock timestamps (`server_timestamp_ms`) & `profile_id` (`AuthContext`) | Server-only | **Server-only** |
| Blind Placement (`DealMode::Placement`) & Study/Holdout/Leaderboard sessions | Server-only | **Server-only** (automatic fallback/gate to `strict_server`) |

---

## 2. Hard Invariant — Dual-Mode Architecture

### 2.1 Mode Definition & Negotiation

Introduce a session-scoped mode enum in `kg-rpc`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientGradingMode {
    #[default]
    StrictServer,
    WasmBatch,
}
```

**Negotiation on `session.resume`:**
- `SessionResumeParams` accepts an optional field:
  ```json
  {
    "session_id": "local-main",
    "client_capabilities": {
      "client_grading": "wasm_batch",
      "wasm_abi": "v1",
      "max_batch_size": 5
    }
  }
  ```
- Existing callers omitting `client_capabilities` (including all frozen `row9_contracts.rs` and `sidecar_roundtrip.test.mjs` suites) default deterministically to **`StrictServer`**.
- The server responds on `session.resume` with:
  - `"client_grading": "strict_server" | "wasm_batch"` (the **server-authoritative** effective mode),
  - `"batch_capable": true | false`,
  - `"wasm_abi": "v1"` (when `wasm_batch`).

### 2.2 Mandatory Server-Side `strict_server` Lockout Rules

Even if a client requests `client_grading: "wasm_batch"`, the server **MUST force `strict_server`** (and reject `session.prefetch_batch` / `session.flush_batch` with `ERR_INVALID_PARAMS`) whenever **any** of the following hold:

1. Server policy disables client batching (e.g., `kg serve --strict-server`, blinded human-study arm, leaderboard/proctored profile, or holdout evaluation harness).
2. `Placement` is active on the session (`snap.placement.active_run_by_session.contains_key(session_id)`).
3. Client omits `wasm_abi: "v1"` or host did not inject a verified `wasmBridge` into `<kg-play>`.

### 2.3 Preserving `FORBIDDEN_PRE_CLOSE_KEYS` & `row9_contracts.rs`

`crates/kg-cli/tests/row9_contracts.rs:288-310` defines `FORBIDDEN_PRE_CLOSE_KEYS`:
`prompt_id`, `slot_count`, `display_mask`, `target_lp_ids`, `lp_id`, `lp_ids`, `matched_slot`, `slot_id`, `slot_ids`, `hint_target_slot`, `hint_target_lp`, `recorded_evidence`, `recorded_evidence_count`, `closure_evidence`, `answer_key`, `expected_token`, `expected_tokens`, `lattice_id`, `answer_glosses`, `tried_attempts`, `attempt_diffs`.

**Hard Isolation Guarantees:**
1. **`strict_server` code path untouched:** `build_pre_close_prompt_json` (`core_engine.rs:7782`), `build_pre_close_vocab_prompt_json`, `session.next`, `attempt.apply`, `attempt.submit`, and `session.hint` retain their exact existing response shapes when `ClientGradingMode::StrictServer` is active. Zero new keys are emitted.
2. **Protocol separation:** `wasm_batch` pre-dealt lattices never piggyback onto `session.next` or `session.resume` `active_prompt` responses. They travel **exclusively** via the dedicated `session.prefetch_batch` RPC, which is fail-closed in `strict_server`.
3. **Contract test enforcement:** Keep all `52` frozen `CLI-01..24`, `WEB-01..20`, and `SC-01..08` checks running under `strict_server` with `assert_no_forbidden_keys`, and add a negative contract check verifying that a strict/study server ignores `client_capabilities: { client_grading: "wasm_batch" }` and returns `ERR_INVALID_PARAMS` on `session.prefetch_batch`.

---

## 3. WASM Runtime Packaging & CSP / Opaque-Origin Safety

### 3.1 Existing Baseline vs. Required Phase-1 WASM Surface

On `baa486a`:
- `crates/kg-input/src/wasm.rs` exposes `WasmInputSession` (`new`, `with_mode`, `apply`, `snapshot`), parity-tested against `InputEngine` over `7` golden transcripts (`169` steps) + `53` word cases + `2` custom configs (`tests/wasm_parity.rs`, `R6-IME-16`).
- `crates/kg-grade/src/wasm.rs` exposes `WasmGradeSession` (`new`, `with_host_partials`, `submit`, `apply_hint`, `challenge_unseen_alt`, `partial_display`, `collapsed_partial`, `one_shot_complete`, `credit_tier`, `damped_srs_evidence`), parity-tested over `7` dual scenarios (`>= 50` turns, `tests/wasm_parity.rs`, `R6-LAT-21`).

To achieve **100% parity** with `CoreSessionEngine` during local `wasm_batch` play, Phase 1 MUST extend the WASM ABI (`#[cfg(any(feature = "wasm", target_arch = "wasm32"))]`) with:

1. **Missing `WasmGradeSession` methods** (`crates/kg-grade/src/wasm.rs`):
   - `give_up(&mut self) -> TurnResult` (delegating to `GradeSession::give_up()`).
   - `last_contrast_near_misses(&self) -> Vec<ContrastNearMissRef>` (`(SlotId, canonical_display)` so `kg-play.js` resolves `near_miss_hints[slot_id][canonical_display]` identically to `core_engine.rs:7925`).
   - `learner_view(&self) -> LearnerView` (`placed_fragments`, `collapsed_partial`, `completed_sentence`, `more_needed`, plus `ready_to_submit()` and `locked_register()`).
   - `effective_score(&self) -> u32` & `credit_bps(&self) -> u16` (exposing `FluencyMetrics` already computed in `GradeSession`).
2. **Hiragana diff bindings** (`crates/kg-grade/src/diff.rs`):
   - `diff_attempt_against_lattice(raw_input, lattice, host_partials, extra_readings, is_partial) -> AttemptDiff` and `to_hiragana(input) -> String` (for `tried_attempts` deduplication matching `push_tried_attempt_dedup` in `core_engine.rs:7942`, and post-close `attempt_diffs` rendering).
3. **Standalone vocab matcher** (for `VocabStandalone` cards inside mixed batches):
   - Move or mirror `grade_vocab_input` / `normalize_vocab_surface` (`crates/kg-core/src/vocab.rs:149`) into a zero-clock, `wasm32`-clean helper (e.g., `kg_grade::vocab` or `kg_wasm`), or mark `VocabStandalone` cards `server_only` until migrated. *(Recommended: expose `grade_vocab_input` in the WASM boundary so `StudyActivityMode::Mixed` works at `0 ms` latency too.)*
4. **Target & Binary Packaging (`cdylib`):**
   - Keep `crates/kg-input` and `crates/kg-grade` as pure `rlib` crates (`#![forbid(unsafe_code)]`, zero JS/OS deps) so existing `wasm_parity.rs` tests never break.
   - Add a thin `cdylib` boundary (either dual `cdylib` targets for `kg-input` `[prov ~36 KB]` + `kg-grade` `[prov ~63 KB]`, or a single shared `crates/kg-wasm` `cdylib` deduplicating `unicode-normalization` tables `[prov ~70–85 KB]`) exporting a minimal linear-memory JSON/UTF-8 ABI (`alloc`, `dealloc`, `kg_wasm_call(op_ptr, op_len) -> ptr_len_u64`), keeping `Cargo.lock` free of heavy runtime deps and `wasm-bindgen` boilerplate unless justified by size budget verification.

### 3.2 Host-Injected WASM Delivery (`WEB-04`, `WEB-19`, `SC-05`, `GAP-09`)

Because `row9_contracts.rs` enforces:
- `SC-05`: `web/kg-play.js` == `sidecar/sidecars/kotogram/kg-play.js` == `serve::KG_PLAY_JS` == `GET /kg-play.js`, and
- `GAP-09` (`WEB-04`/`WEB-19` static): `web/kg-play.js` MUST NOT contain `fetch(`, `import `, `import(`, `new URL(`, `new Worker`, `window.location`, `window.sidecar`, `preload.js`, `eval(`, `new Function`, `.style.`, `Math.random`, `localStorage`, `sessionStorage`, or `indexedDB`,

**WASM instantiation MUST happen outside `web/kg-play.js` in the host shell:**

```
+-----------------------------------------------------------------------+
| Host Shell                                                            |
|  - kg serve: STANDALONE_INDEX_HTML (GET /kg-input.wasm, /kg-grade.wasm)|
|  - Sidecar: sidecar/sidecars/kotogram/index.html + main.mjs           |
|  - Opaque blob: frame: parent/host compiles/passes adapter or null    |
|                                                                       |
|  1. Loads/instantiates WASM (with CSP 'wasm-unsafe-eval' if fetched)  |
|  2. Attaches kg.wasmBridge = { ... } (or null if unavailable/opaque)  |
|  3. Attaches kg.outboxStore = { load, save, clear } (or null on blob:)|
+-----------------------------------+-----------------------------------+
                                    | capability properties (plain JS API)
                                    v
+-----------------------------------------------------------------------+
| <kg-play> (web/kg-play.js — SC-05 byte-identical, zero net/storage)   |
|  - Uses kg.wasmBridge when negotiated client_grading === 'wasm_batch' |
|  - Falls back to KgInputEngine + strict_server RPC if null/gated      |
|  - Maintains in-memory FIFO outbox + window beforeunload guard        |
+-----------------------------------------------------------------------+
```

**Host-specific rules:**
1. **`kg serve` (`crates/kg-cli/src/serve.rs`):**
   - Serve compiled WASM bytes on `GET /kg-input.wasm` and `GET /kg-grade.wasm` (or `GET /kg-wasm.wasm`) with `Content-Type: application/wasm` and existing `add_security_headers` (`nosniff`, `no-store`, `no-referrer`, `SAMEORIGIN`).
   - Update `CSP_INDEX` to:
     `default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none';`
     *(Preserves every asserted directive in `row9_contracts.rs:1461-1479` and keeps `'unsafe-eval'` strictly absent!)*
2. **Jetski Sidecar (`sidecar/sidecars/kotogram/`):**
   - Package `.wasm` artifact(s) alongside `kg-play.js` in `sidecar/sidecars/kotogram/` (readable inside the default sandbox with **zero** changes to `sidecar.json`'s empty `sandbox` allowlists!).
   - `main.mjs` reads `.wasm` at startup (matching `INDEX_HTML` / `KG_PLAY_JS` pattern) and serves `GET /kg-input.wasm` + `GET /kg-grade.wasm` (`application/wasm`).
   - `index.html` instantiates the WASM bridge and assigns `kg.wasmBridge` before/alongside `kg.transport`.
3. **Opaque `blob:` SafeContentFrame Host:**
   - Inside a `blob:` URL where relative `fetch('/kg-grade.wasm')` is impossible and origin storage (`IndexedDB`/`localStorage`) is blocked:
     - Either the embedding host passes an already-built `kg.wasmBridge` (e.g., from inline base64 WASM bytes decoded inside the host script or parent-injected `WebAssembly.Module`), OR leaves `kg.wasmBridge = null` and operates seamlessly in `strict_server`.
     - `kg.outboxStore` is set to `null` (never touching `indexedDB`/`localStorage`).

### 3.3 Deterministic Grading Parity Contract

When grading a `SentenceProduction` card locally in `wasm_batch`, `kg-play.js` + `kg.wasmBridge` MUST reproduce `CoreSessionEngine::evaluate_with_events`:
- **Host partials:** Pass `allow_host_partials = true` (`card.slot_host_partials`) into `WasmGradeSession::with_host_partials(lattice, slot_host_partials)`.
- **Input normalization:** Convert romaji/kana via `WasmInputSession` (`kg-input`), flushing trailing `'n'` -> `'ん'`/`'ン'` on `Enter` (`kg-play.js:2931`), and pass converted text into `WasmGradeSession::submit`.
- **Evidence damping on `Teach`:** Mirrors `map_evidence_for_turn(DealMode::Teach, ...)` (`core_engine.rs:8045`): first-try completions while `in_teach_card` or `DealMode::Teach` map `UnaidedCorrect -> AssistedOrHint` (affecting SRS credit tier on server, while client still completes the turn locally).
- **Near-miss hints & diffs:** On `REJECT_CONTRAST_NEAR_MISS`, resolve `near_miss_hint` from `card.near_miss_hints[slot_id][canonical_display]` using `last_contrast_near_misses()`. On turn close, compute `attempt_diffs` from local `tried_attempts` (deduplicated via `to_hiragana`, capped at `MAX_TRIED_ATTEMPTS = 5`) via `diff_attempt_against_lattice`.

---

## 4. Prefetch Batch Protocol (`3–5` Cards) & Deterministic Invalidation

### 4.1 `session.prefetch_batch` RPC Contract

Add `METHOD_SESSION_PREFETCH_BATCH = "session.prefetch_batch"` to `SUPPORTED_METHODS` (`crates/kg-rpc/src/protocol.rs`) and `ALLOWED_RPC_METHODS` (`sidecar/sidecars/kotogram/rpc_bridge.mjs`).

**Request (`SessionPrefetchBatchParams`, `#[serde(deny_unknown_fields)]`):**
```json
{
  "request_id": "uuid",
  "session_rev": 42,
  "session_id": "local-main",
  "count": 4,
  "after_batch_id": "b_0007"
}
```
- `count`: clamped server-side to `1..=5` (default `4 [prov]`, target `3–5`).
- `after_batch_id`: optional; allows prefetching the next window while `<= 1` card remains in the current window.
- **No `session_rev` mutation if read-only?** No — `session.prefetch_batch` MUST record `PrefetchBatchIssued { session_id, batch_id, base_session_rev, card_bindings: Vec<(card_idx, prompt_id, deal_mode)> }` (or lightweight `PreviewCommand`) and bump `session_rev` OR bind to `base_session_rev` in `ReplayPrefixCache` so the server can cryptographically/deterministically verify `(batch_id, card_idx, prompt_id)` when `session.flush_batch` arrives! *(Recommended: record a single lightweight `PrefetchBatchIssued` event per batch so replay across process restarts / `SIGKILL` still knows every valid `batch_id -> cards` mapping!)*

**Response (`PrefetchBatchResult`):**
```json
{
  "session_id": "local-main",
  "session_rev": 43,
  "batch_id": "batch_0008",
  "base_session_rev": 43,
  "cards": [
    {
      "card_idx": 0,
      "prompt_id": "st:p1/001",
      "activity_channel": "sentence_production",
      "deal_mode": "teach",
      "reteach": false,
      "scaffolded": true,
      "srs_update_eligible": true,
      "stop_cue": false,
      "band": "N5",
      "fixture_kind": "production",
      "prompt": "Yesterday I drank water.",
      "required_register": "polite",
      "teaching": { "...": "same shape as build_teaching_card_json" },
      "support": ["きのう (yesterday)"],
      "hints": [{ "text": "...", "ruby": [...] }],
      "lattice": { "RealizationLattice": "..." },
      "slot_host_partials": [ { "HostStemPartial": "..." } ],
      "slot_ruby": { "きのう": [ { "text": "昨日", "reading": "きのう" } ] },
      "near_miss_hints": { "slot_obj": { "水は": "..." } },
      "accepted_answer": "きのう水を飲みました。",
      "answer_ruby": [ "..." ],
      "answer_glosses": [ "..." ],
      "vocab_spec": null
    }
  ],
  "pacing": { "...": "snapshot pacing at batch start" },
  "level": { "level": 4, "high_water_level": 4, "level_progress_bps": 6200, "...": "..." },
  "score": 1420
}
```
- **Size safety:** `3–5` cards serialize to ~`15–45 KB` JSON, well under `MAX_HTTP_BODY_BYTES` and `MAX_STDIO_LINE_BYTES` (`1,048,576 B`). Server enforces a byte cap (`<= 512 KiB [prov]`) by truncating `cards` cleanly at card boundaries if a future lattice is unusually large.

### 4.2 Provisional Lookahead Selection Algorithm (`CoreSessionEngine`)

When building `cards[0..k]` (`k ∈ 3..=5`):
1. Clone the current `CachedReplaySnapshot` into an ephemeral `ProvisionalSnapshot`.
2. Loop `i` from `0` to `count - 1`:
   - If the session entered `Placement` or `LiveCorpusOutcome::Miss` (waiting on corpus generation with no fallback), stop and return `cards[0..i]`.
   - Select the next item using the exact `select_vocab_for_session_next` / `select_next_prompt_for_session` logic against `ProvisionalSnapshot`.
   - If `deal_mode == DealMode::Teach` and `!reteach` (new LP introduction), increment `provisional_new_today += 1`; if `provisional_new_today` hits `daily_new_cap`, continue only with due `Review` / `Practice` cards or stop if `stop_cue` activates.
   - Advance `ProvisionalSnapshot` assuming **optimistic clean completion** (`UnaidedCorrect` if `Review`/`Practice`, `AssistedOrHint` if `Teach`, advancing `last_served_seq_by_lp`, `last_served_seq_by_prompt`, and `cooldown_ready_tick` by `+120 s` / synthetic turn spacing so the same LP never repeats consecutively inside the same batch!).
   - If fewer than `3` distinct eligible LPs exist (e.g., tiny starter fixture with 1–2 items), stop before repeating an LP still inside its `cooldown_secs` window (`batch_size = min(k, distinct_ready_count)`).

### 4.3 Server-Only Flows (Never Prefetched)

The following operations **NEVER** enter `session.prefetch_batch` and always run synchronously against the server (draining/flushing any pending outbox first):

- **`DealMode::Placement`** (`placement.start`, `placement.next`, `placement.exit`, `placement.dismiss_offer`) — adaptive staircase/bisection requires real-time server branching and zero answer exposure (`placement-fast-forward.md` §2.2).
- **`profile.boost_daily_new`** — immediately expands `daily_new_cap` and unlocks new `Teach` cards.
- **`admin.srs_inspector`** & **`POST /api/admin/reset`** (`ProfileReset`).
- **`feedback.submit` (`kind: "unseen_alt_challenge"`)** — triggers neutral `AbstainUnseenAlt` and logs an adjudication ticket.

### 4.4 Deterministic Invalidation & Refresh Matrix

The client **MUST immediately discard all unplayed cards `cards[current_idx + 1 ..]`** and enqueue a fresh `session.prefetch_batch` (ordered strictly *after* flushing closed-turn events) whenever any of these events occurs:

| Trigger Event | Pedagogical / State Reason | Required Client Action |
| :--- | :--- | :--- |
| **Any grading miss / error (`UnaidedError`)** | May flip `Again` stability to `~2 min`, increment `consecutive_failures`, or arm `pending_reteach` (`LEECH_RETEACH_THRESHOLD = 2`) & lee-backoff (`core_engine.rs:256`). | Complete current card locally (or continue retries on current card), **discard `cards[i+1..]`** upon close, flush outbox, re-prefetch. |
| **Learner clicks `Show answer` (`session.give_up`)** | Records `UnaidedError`, updates `lapse_state`, and may schedule immediate re-teach / repair card. | Reveal `accepted_answer` + `answer_glosses` + `attempt_diffs` locally, **discard `cards[i+1..]`**, flush outbox, re-prefetch. |
| **Learner requests a hint (`session.hint`)** | Taints turn (`AssistedOrHint` instead of `UnaidedCorrect`), shifting FSRS stability & damping (`RECOVER` vs `GOOD`). | Show local `card.hints[idx]`, mark current batch tail dirty, **discard `cards[i+1..]`** on turn close, flush, re-prefetch. |
| **Learner clicks `Boost daily new` (`profile.boost_daily_new`)** | Unlocks `+N` new `Teach` cards immediately (`core_engine.rs:4860`). | Flush outbox barrier, call `profile.boost_daily_new`, **discard entire cached batch**, re-prefetch. |
| **Learner starts/exits Placement (`placement.start`/`exit`)** | Switches to/from blind placement engine. | Flush outbox barrier, **discard entire cached batch**, run `strict_server` during placement, re-prefetch on exit. |
| **`feedback.submit` (`unseen_alt_challenge`)** | Abandons current turn neutrally (`AbstainUnseenAlt`). | **Discard `cards[i+1..]`**, flush challenge + close barrier, re-prefetch. |
| **Activity mode change (`session.set_mode`)** | Changes `SentenceProduction` / `VocabStandalone` / `Mixed` selection. | Flush outbox barrier, **discard cached batch**, re-prefetch. |
| **Batch low-watermark (`remaining <= 1` clean)** | Keep interactive play stall-free. | Prefetch next `3–5` cards (`after_batch_id`) opportunistically once current flush drains. |

---

## 5. Async FIFO Outbox Queue & Eventual Reconciliation

### 5.1 Outbox Architecture (`web/kg-play.js` + `session.flush_batch`)

`web/kg-play.js` maintains an ordered in-memory FIFO outbox `this.#outbox: OutboxItem[]` and a single-flight background flusher (`#flushLoop()`):

1. **Zero `Enter` blocking:** In `wasm_batch` mode, pressing `Enter` (or `Practice`, `Hint`, `Give up`, `Next`) mutates local `WasmGradeSession` + UI state in `< 1 ms`, pushes raw command entries to `#outbox`, calls `#persistOutbox()`, and wakes `#flushLoop()` asynchronously without awaiting network/disk.
2. **Zero-Client-Trust Wire Format (`session.flush_batch`):**
   - `METHOD_SESSION_FLUSH_BATCH = "session.flush_batch"` accepts:
     ```json
     {
       "request_id": "uuid-of-flush-call",
       "session_rev": 43,
       "session_id": "local-main",
       "actions": [
         {
           "action_request_id": "uuid-action-1",
           "batch_id": "batch_0008",
           "card_idx": 0,
           "prompt_id": "st:p1/001",
           "method": "attempt.submit",
           "input": "きのう水を飲みました"
         }
       ]
     }
     ```
   - **Strict `trust.rs` compliance:** No action contains `grade`, `is_correct`, `score`, `level`, `timestamp`, `evidence`, or `expected`. Every action carries its own `action_request_id: Uuid` AND the flush envelope carries `request_id: Uuid`.
   - **Single-fsync server execution:** `RpcDispatcher` wraps `actions` in **one** `redb` read-modify-write transaction (`commit_batch` or single `CommitInput` per flush):
     - Verifies `batch_id` + `card_idx` matches the `PrefetchBatchIssued` deal binding on `session_id` (if another tab invalidated the batch, fails fast with `-32001` `ERR_SESSION_REV_CONFLICT` so card A's input is **never** graded against card B!).
     - Deals card `(prompt_id, deal_mode)` via `CoreSessionEngine`, replays raw `input` / `hint` / `give_up` deterministically using `server_timestamp_ms`, computes authoritative FSRS-7 updates (`kg-schedule`), `score_delta`, and `level`, and deduplicates each `action_request_id` in the idempotency store (`ERR_IDEMPOTENCY_PAYLOAD_MISMATCH = -32002` if mutated).

### 5.2 Exponential Retry & Backoff Policy

On transient transport/store errors (`ERR_STORE = -32005`, network failure, `502` from `main.mjs`):
- **Deterministic schedule** (NO `Math.random()` in `web/kg-play.js`, preserving `row9_contracts.rs:1853`!):
  `[500, 1000, 2000, 4000, 8000, 15000] ms` (`attempt = 0..5`, capped at `15_000 ms`).
- **Interactive play continues:** If the learner still has valid cards in the active `3–5` card prefetch buffer, `Enter` keeps working at `0 ms` while the indicator subtly shows `[sync_status_offline]`. Only when the prefetch buffer runs empty (`0` cards left) does the UI pause cleanly until connectivity returns.
- **No timeout-induced `session.resume` reset storm:** Because every queued action has a stable `action_request_id`, a `502`/`-32005` after server commit is safely resolved by checking `session_rev` and re-sending the exact `flush_batch` (or resuming from server `session_rev` and filtering already-committed `action_request_id`s).

### 5.3 Server Reconciliation Rules

The server response to `session.flush_batch` returns authoritative `{ session_rev, score, level, high_water_level, level_progress_bps, durable_count, total_edition_lps, edition_ratified, leveled_up, action_results: [...] }`:

1. **Score & Level Reconciliation:**
   - Client renders optimistic score deltas (`metrics.effective_score` or `10`/`5` vocab) immediately, but marks level-up celebration (`[data-level-up]` / `.burst`) as **server-confirmed only** (`leveled_up === true` from `session.flush_batch` or `session.resume`) so a mispredicted `Teach` vs `Review` credit tier never triggers a false level-up that later disappears.
   - On ACK, client snaps `#score`, `#level`, and `.level-fill` cleanly to server values.
2. **`session_rev` Conflict (`-32001`):**
   - Usually caused by a second open tab/window advancing the same `session_id` or an ambiguous mid-flight timeout commit.
   - Client halts `#flushLoop`, calls `session.resume`, drops stale unplayed prefetch cards, filters out any local `#outbox` items already committed (by `last_acked_request_ids` or `session_rev` advance check), and either re-bases remaining un-applied local actions or discards stale prefetch cards while preserving any unsent text in `#n.input.value` (`#preservedDraft`, matching `kg-play.js:3792`).
3. **Rare Grading Divergence:**
   - If `action_results[j].completed !== local_expectation.completed` or `accepted !== local_expectation.accepted`:
     - Server state is canonical.
     - Log a non-PII `wasm_parity_divergence` diagnostic in server `stderr`/trace (zero learner text/answers).
     - Invalidate the remainder of the prefetch batch immediately and re-sync `active_prompt` / next batch from server.

---

## 6. Offline, Reload & Tab-Close Safety

### 6.1 Calm Editorial Sync Indicator

- Add a quiet, low-contrast status slot inside `.head` / `.meta` (symbolic slots only, zero prose):
  - `[sync_status_synced]`: hidden or unobtrusive steady dot/label when `#outbox.length === 0`.
  - `[sync_status_saving]`: shown when `#outbox.length > 0` and actively flushing (`aria-live="polite"`).
  - `[sync_status_offline]`: shown when backoff retries are active.
- **Contract compliance (`row9_contracts.rs`):** Zero Braille spinner characters (`U+2800..U+28FF`), zero `\r`/`0x1b`, zero `.style.` inline mutations (state driven purely via `data-sync="synced|saving|offline"` attribute and static CSS classes).

### 6.2 `beforeunload` Guard

- `web/kg-play.js` registers a `beforeunload` listener (safe on opaque `blob:` origins and permitted by `GAP-09` static checks):
  ```js
  if (this.#outbox.length > 0 || this.#flushInFlight) {
    event.preventDefault();
    event.returnValue = '';
  }
  ```
- As soon as `#outbox` drains to `0` (`Synced`), closing the tab proceeds immediately with zero prompt.

### 6.3 Host-Injected Durable Outbox Persistence (`kg.outboxStore`)

To survive browser reloads or crashes *without* violating `GAP-09` (`web/kg-play.js` banning `indexedDB`/`localStorage`):

- `<kg-play>` accepts an optional host-injected storage adapter:
  ```js
  // Provided by host shell (index.html / STANDALONE_INDEX_HTML) when origin != 'null':
  kg.outboxStore = {
    async load(scopeKey) { /* returns OutboxItem[] from IndexedDB (fallback localStorage) */ },
    async save(scopeKey, items) { /* writes raw queued actions only — zero lattices */ },
    async clear(scopeKey) { /* deletes persisted queue once empty */ },
  };
  ```
- **Scope key:** `kotogram:outbox:v1:${sessionId}` (storing ONLY `{ outbox: [...], lastKnownSessionRev }` — **never** lattices, answers, auth tokens, or `profile_id`).
- **Opaque `blob:` origin fallback:** When `window.origin === 'null'` or `IndexedDB`/`localStorage` throws `SecurityError` (e.g., SafeContentFrame `blob:` origin), the host leaves `kg.outboxStore = null`. `<kg-play>` never catches storage exceptions itself because it never touches browser storage APIs directly — in-memory outbox + `beforeunload` continue working cleanly.
- **Reload Recovery Sequence:**
  1. On `connect` / `#bootstrap`, before issuing `session.prefetch_batch`, `<kg-play>` awaits `kg.outboxStore?.load(scopeKey)`.
  2. If persisted items exist, `<kg-play>` first calls `session.resume` to learn the authoritative `session_rev`, then drains the hydrated outbox via `session.flush_batch` (relying on `action_request_id` idempotency so items already committed before the crash are deduplicated without double score or double SRS credit!).
  3. Once `outbox` is empty, `kg.outboxStore?.clear(scopeKey)` runs and `session.prefetch_batch` deals the next fresh `3–5` cards.

---

## 7. Phased Implementation Plan & Verification Checklist

### Phase 1 — Pure-Rust WASM `cdylib` & `WasmGradeSession` Completeness
- [ ] Extend `crates/kg-grade/src/wasm.rs` (`give_up`, `last_contrast_near_misses`, `learner_view`, `ready_to_submit`, `locked_register`, `effective_score`, `credit_bps`, `diff_attempt_against_lattice`, `to_hiragana`) and expose pure `grade_vocab_input` parity.
- [ ] Add `wasm32-unknown-unknown` `cdylib` build (`opt-level = "z"`, `lto = true`) with linear-memory UTF-8/JSON ABI; record exact measured `.wasm` sizes (`[prov]` target `~36 KB` `kg-input` + `~63 KB` `kg-grade`, or unified `~70–85 KB`) in release notes.
- [ ] Verify `cargo test -p kg-input -p kg-grade` (including `wasm_parity.rs` native == `wasmtime`) and Node/WASM in-process parity across all `7` grading scenarios + `with_host_partials` + `give_up` + `diff.rs`.

### Phase 2 — `kg-rpc` Dual-Mode Protocol, Prefetch & Batch Flush
- [ ] Add `ClientGradingMode` (`StrictServer` default vs. `WasmBatch`), `METHOD_SESSION_PREFETCH_BATCH`, and `METHOD_SESSION_FLUSH_BATCH` to `crates/kg-rpc/src/protocol.rs` and `dispatcher.rs`.
- [ ] Implement `ProvisionalSnapshot` lookahead (`3–5` cards) + `PrefetchBatchIssued` event binding + single-transaction `flush_batch` in `CoreSessionEngine` (`crates/kg-rpc/src/core_engine.rs`).
- [ ] Verify `trust.rs` `FORBIDDEN_CLIENT_FIELDS` rejects any forged grade/clock/evidence in `flush_batch`, `ReplayPrefixCache` incremental == full replay parity, and `strict_server` lockouts (`Placement`, study/holdout mode, `session.prefetch_batch` rejected when `StrictServer`).

### Phase 3 — Host Adapters (`serve.rs`, `sidecar/`) & `<kg-play>` Outbox (`SC-05`)
- [ ] Update `crates/kg-cli/src/serve.rs` (`CSP_INDEX` adds `'wasm-unsafe-eval'` only; serve `GET /*.wasm`; inject `kg.wasmBridge` + `kg.outboxStore` in `STANDALONE_INDEX_HTML`).
- [ ] Update `sidecar/sidecars/kotogram/{main.mjs,rpc_bridge.mjs,index.html}` (`ALLOWED_RPC_METHODS`, serve `.wasm`, inject `kg.wasmBridge` + `IndexedDB` `kg.outboxStore`), keeping `sidecar.json` `sandbox` empty (`[]`).
- [ ] Implement dual-mode `wasm_batch` grading, deterministic invalidation matrix (§4.4), FIFO `#outbox` with deterministic exponential backoff, `data-sync` status slot, and `beforeunload` guard in `web/kg-play.js` == `sidecar/sidecars/kotogram/kg-play.js` (`SC-05` byte-identical, `GAP-09` zero forbidden tokens).

### Phase 4 — End-to-End Verification Matrix
- [ ] **Rust Suite:** `row9_contracts` (all `52` frozen `CLI`/`WEB`/`SC` checks + `GAP-09` + `SC-05` + `strict_server` negative batch lockout) + `core_engine_integration` + `rpc_hardening` + `placement_rpc` (`100%` pass).
- [ ] **Node Suite:** `sidecar_roundtrip.test.mjs` covering `strict_server` zero-leak canary checks AND `wasm_batch` `prefetch_batch` -> `flush_batch` -> `SIGKILL` mid-flush -> restart idempotent replay (`0` double credit).
- [ ] **Chrome 159 Dual-Mode Matrix:**
  - `strict_server`: `0` pre-close leaks across all `WEB-01..20` checks, full `Playtest2` + `D17` + `UX` pass.
  - `wasm_batch`: `0 ms` local Enter latency across `5` cards in `<= 2` RPCs (`prefetch_batch` + `flush_batch`), immediate prefetch invalidation on miss / `Show answer` / `Hint` / `Boost daily new` / `Placement`, `beforeunload` + `IndexedDB` reload flush with `0` duplicate credit, and opaque `blob:` origin smoke test (`kg.outboxStore = null`) with `0` console errors.
