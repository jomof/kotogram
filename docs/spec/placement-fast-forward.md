# D17 Adaptive Fast-Forward & Placement Specification

> **Status:** Draft v0.1 (technical specification — **zero learner-facing UI prose**).
>
> **Scope:** Opt-in and streak-triggered adaptive placement, domain-separated staircase/bisection search over the prerequisite-ordered LP DAG, three-tier implicit prerequisite credit with anti-inflation invariants, staggered FSRS-7 (`fsrs = "=7.0.0"`) high-stability initialization, isolated event-sourced replay, and clean handoff into Option C (`C_soft70_cap15`) steady-state pacing.
>
> **Authorship & Epistemic Rules:**
> - UI chrome is referenced exclusively via symbolic UI slot tags (e.g., `[placement_offer_cue]`, `[placement_entry_opt_in]`) so authorized writers can author copy independently.
> - Numeric policy defaults marked `[prov]` are starter hypotheses grounded in `data/staged/` (`95c5e8a`) and offline 60-day `kg-schedule` simulation (`d17-placement-sim`), subject to human study validation.

---

## 0. Challenged Premises & Structural Realities (`95c5e8a`)

Before building on `D17` (`#724`) or `docs/spec/srs-scheduler.md`, six premises were verified directly against `data/staged/` (`29` packs / `697` unique LPs / `2,820` prompts), `crates/kg-cli/src/pack_compiler.rs`, `crates/kg-rpc/src/core_engine.rs`, `crates/kg-contracts/src/evidence.rs`, and `crates/kg-schedule/` (`fsrs = "=7.0.0"`):

| # | Premise | Verified Codebase / Data Reality | Spec Requirement / Mitigation |
| :--- | :--- | :--- | :--- |
| **CP-1** | `data/staged/` (`697` LPs / `2,820` prompts) forms a self-contained closed DAG via `prereq_any_of` and `support_lps`. | **False.** `content.json` references **`63` missing prereq LP IDs** (`113/697` LPs) and **`2,382` missing support LP IDs** (`2,403/2,820` sentences). `pack_compiler::topological_band_order` filters `prereqs` to `in_pack_ids` (`697/697` acyclic), whereas `CompiledPackItem.prereq_any_of` and `support_lps` retain unfiltered external IDs — which would block **`584/697` (`83.8%`)** LPs in `CoreSessionEngine::is_pack_prompt_eligible`. | Placement graph construction and unlock checks MUST filter `prereq_any_of` and `support_lps` to the compiled `in_pack` LP set (treating external-to-pack refs as non-gating scaffolds until later batches land). |
| **CP-2** | 1D binary search + recursive `prereq_any_of` / `support_lps` implicit credit fast-forwards an advanced learner to their frontier. | **False.** The in-pack `prereq_any_of` DAG is shallow and wide: **`57` undirected components** (1 component of `634` LPs, 6 of size `2–3`, `50` singletons), **`83` wave-0 roots**, `max_wave = 7`, and `N1` LPs sit at `prereq_wave = 0..7` (median `3`). Transitive closure of `10` high-band probes covers only **`34–63 / 557` (`6%–11%`)** of an `n3_advanced` learner's known LPs. Worse, **`624/11,643` (`5.4%`)** `support_lps` edges point to LPs **later** in `topological_band_order` (creating **`2` directed cycles** in `prereq + min_support`). | (1) Separate **Grammar (`G`, `494` LPs)** and **Vocab (`V`, `203` LPs)** staircases; (2) bound `DagCredit` to depth `<= 2` on `prereq_any_of` plus strictly earlier/same-band `support_lps`; (3) add confirmed **branch-aware `StratumCredit`** (`[0, floor(0.85 * lo)]`) with component spot-checks and lower staggered `s90`. |
| **CP-3** | The `167` compiled `vocab_items` are separate from the `697` LPs and can be probed identically via sentences. | **False.** Raw `content.json` has `0` `vocab_items`; `pack_compiler.rs` synthesizes `167` `VocabItemSpec`s (`MeaningToSurface`) as a subset of the `203` `vocab`-domain LPs (`199` `lexeme_sense` + `4` `collocation`), while `187` vocab prereq edges point to `grammar` LPs. | Track `V` placement probes prefer low-grammar sentences inside confirmed `G`, and fall back to blind `VocabStandalone` prompts (granting Track L credit only when grammar prereqs are outside confirmed `G`). |
| **CP-4** | Placement evidence can add new variants to `EvidenceKind`, and placement misses can flow into `EvidenceIngestor`. | **Hazard.** `kg_contracts::EvidenceKind::ALL` is frozen at `6` variants (`eval_suite.rs:578`). Additionally, `core_engine.rs:1763` computes `recent_lapse_rate` as lifetime `(1 + errors) / (10 + reviews)` over `dual.production().records()`; mixing `2–4` placement bracket misses into `production().records()` pushes `lambda` past `0.18` on Day 1 and throttles `n_new_cap`. | Keep `EvidenceKind::ALL` untouched. Introduce `EvidenceChannel::Placement` + `PlacementEvidenceKind` (mirroring `VocabStandalone`), exclude placement from `Durable` mastery, `new_introduced_today`, and `recent_lapse_rate`. |
| **CP-5** | Setting `s90 = 25 d` with `Sf = 0.8 * S` prevents Day-1 fragility, and `core_engine.rs` uses `24 s` `expected_active_secs`. | **False.** `core_engine.rs:68` on `95c5e8a` still uses `DEFAULT_EXPECTED_ACTIVE_SECS = 12.0 s` (`2×` underestimate vs D16 `24 s`). In `fsrs = "=7.0.0"`, `Sf = 0.8 * S` at `s90 = 25 d` drops to `R(1d) = 0.9693 < 0.98`, qualifying immediately for `EarlyConsolidation(LowRetrievability)`. | Initialize placed `MemoryStateDto` with mature `Sf / S ∈ [6.0, 10.0]` (`R(1h) >= 0.99`), solve exact `S` for staggered target `s90 ∈ [10, 42] d` via `fsrs.s90()`, and compute `D_7` with calibrated `24.0 s`. |
| **CP-6** | `lp-graph.json` `utility.point` distinguishes foundational vs rare LPs for placement ordering. | **False.** All `697` staged nodes currently carry placeholder `utility.point = 0.5000` (`108` marked `is_tail = true`). | Order placement curricula deterministically by `(band_rank, prereq_wave, topo_idx)` rather than `utility.point`. |

---

## 1. Entry Points & Inline Trigger

Placement (`SessionMode::Placement` or dedicated sub-flow on `EvidenceChannel::Placement`) supports two entry paths:

1. **Explicit Opt-In Entry:**
   - Profile creation / onboarding (`[placement_entry_opt_in]`) and Settings (`[placement_settings_trigger]`) allow launching placement directly at `t_now`.
   - Re-running placement from Settings is permitted only when `active_lps_count <= 50 [prov]` or explicit reset confirmation (`[placement_rerun_confirm]`) is issued; existing organic `UnaidedCorrect` / `Durable` records are **never overwritten** by placement (`max`-preserving or organic-wins rule).
2. **Automatic Inline Trigger (`[prov]`):**
   - Track a deterministic per-profile **Placement Readiness Streak (`PRS`)** inside `ReplayPrefixCache` across consecutive `SentenceProduction` completions (`AttemptCompleted { one_shot_complete: true }` on `DealMode::Teach | DealMode::Practice`):
     - Increment `PRS += 1` iff `one_shot_complete == true && hints_used == 0 && !had_error && active_turn_secs <= 0.75 * expected_active_secs` (`<= 18.0 s [prov]` at `expected_active_secs = 24.0 s`).
     - Reset `PRS = 0` on any `AttemptRejected`, `HintIssued`, `PromptGivenUp`, or `active_turn_secs > 18.0 s`.
   - Emit `[placement_offer_cue]` in the session view when **all** hold:
     1. `PRS >= 6 [prov]`,
     2. `placement_completed == false` and `placed_lps_count == 0`,
     3. `organic_active_lps_count <= 30 [prov]`,
     4. `placement_dismiss_count < 2 [prov]`, and
     5. `now_sec >= placement_offer_cooldown_until_sec` and `turns_since_dismiss >= 50 [prov]`.
   - **Dismissal & Cooldown:** Dismissing `[placement_offer_dismiss]` records `PlacementOfferDismissed { tick_ms }`, resets `PRS = 0`, increments `placement_dismiss_count += 1`, sets `placement_offer_cooldown_until_sec = now_sec + 7 * 86_400`, and suppresses future automatic offers permanently once `placement_dismiss_count >= 2` (while keeping `[placement_settings_trigger]` available).

---

## 2. Domain-Separated Adaptive Staircase & Binary Bisection

### 2.1 Ordered Domain Curricula (`G` and `V`)

1. Filter all `prereq_any_of` and `support_lps` edges to `in_pack` LP IDs (consistent with `pack_compiler::topological_band_order`, **CP-1**).
2. Compute deterministic `topo_idx` via `topological_band_order` (`(is_non_root, band_rank, b_idx, o_idx, lp_id)`) and `prereq_wave` (minimum DNF-branch wave depth from roots).
3. Partition into two independent ordered curricula:
   - **Grammar Track $\mathcal{G}$** (`494` LPs on `95c5e8a`: `grammar | morphology_rule | lexical_exception | register_choice | discourse`), sorted by `(band_rank, prereq_wave, topo_idx)`.
   - **Vocab Track $\mathcal{V}$** (`203` LPs on `95c5e8a`: `lexeme_sense | collocation | orthography`), sorted by `(band_rank, prereq_wave, topo_idx)`.

### 2.2 Blind Prompt Selection & Exact Grading

- **Zero Pre-Close Leakage / Zero Scaffolding:** Placement prompts use `DealMode::Placement` (no Teach `explanation`, no `example`, no `support` glosses, no `Hint` action enabled). Only approved, non-holdout prompts with `role ∈ {immediate_probe, delayed_review}` (staged `probe | delayed_1 | delayed_2`, never `intro`) are eligible.
- **Clean Sentence Preference (`G`):** Among eligible prompts for `target_lp`, select deterministically by minimizing `(later_topo_support_count, inpack_support_lps.len(), prompt_id)`, where `later_topo_support_count` counts support LPs with `topo_idx > target.topo_idx` (**CP-2**).
- **Decoupled Vocab Routing (`V`):** For a target Vocab LP $v \in \mathcal{V}$:
  1. Prefer a sentence prompt whose Grammar `inpack_support_lps` all lie inside `confirmed_grammar` (set settled by Track $\mathcal{G}$).
  2. If none exists and $v$ has a compiled `VocabItemSpec` (`VocabStandalone`), serve a blind `VocabQuizKind::MeaningToSurface` prompt (`PlacementVocabPass` / `PlacementVocabMiss`).
  3. Otherwise fall back to the cleanest sentence prompt.
- **Grading & Special Outcomes:**
  - Exact grading uses `kg_grade::GradeSession` (or `grade_vocab_input` for `VocabStandalone`).
  - Clean single-turn completion (`one_shot_complete && hints == 0 && !had_error`) → `PlacementDirectPass` (or `PlacementVocabPass`).
  - Any error or `SessionGiveUp` → `PlacementDirectMiss` (or `PlacementVocabMiss`).
  - `FeedbackCategory::UnseenValidAlt` → `PlacementAbstain`: neutral, **zero** miss increment, **zero** turn-budget consumption (up to `2 [prov]` redraws at the current bracket before stepping `-1` index).

### 2.3 Two-Phase Staircase + Bisection + Spot-Check Algorithm (`[prov]`)

Total shared turn cap `T_max = 20 [prov]` (`T_G,max = 12` for $\mathcal{G}$, `T_V,max = 8` for $\mathcal{V}$; unused $\mathcal{G}$ turns may roll into $\mathcal{V}$ unless $\mathcal{G}$ exited as `true_beginner`). Convergence epsilon `epsilon_X = max(8, |X| / 32)` (`15` for $\mathcal{G}$, `6` for $\mathcal{V}$).

For each track $\mathcal{X} \in \{\mathcal{G}, \mathcal{V}\}$ (running $\mathcal{G}$ first so `confirmed_grammar` is known):

1. **Initialization:** `lo = 0`, `hi = |X|`, `delta = max(8, |X| / 28)` (`17` in $\mathcal{G}$, `8` in $\mathcal{V}$), `pos = delta`, `phase = Exponential`, `consec_misses = 0`, `any_pass = false`.
2. **Phase A — Exponential Staircase:**
   - **Turn-1 2-Strike Beginner Guard:** If Turn 1 at `pos = delta` misses:
     - Probe once at root anchor `pos_root = clamp(|X| / 100, 2, pos - 1)` (`4` in $\mathcal{G}$, `2` in $\mathcal{V}$).
     - If `pos_root` **misses**: confirm `true_beginner` and **exit track immediately** (`lo = 0`). If this happened on $\mathcal{G}$, allocate at most `1` root check on $\mathcal{V}$ (exiting full placement in `3–4` turns with `0` false credits).
     - If `pos_root` **passes**: treat Turn-1 miss as a slip, set `lo = pos_root`, and advance `pos = min(delta + pos, |X| - 1)` without clamping `hi` yet (requiring a 2nd miss to lock `hi`).
   - On clean pass at `pos`: `any_pass = true`, `lo = pos`, `consec_misses = 0`, `delta *= 2`, `pos_next = min(pos + delta, |X| - 1)`. Stop Phase A if `pos == |X| - 1`.
   - On miss at `pos` (after Turn 1): `hi = pos`, `consec_misses += 1`, transition to Phase B.
3. **Phase B — Binary Bisection:**
   - While `hi - lo > epsilon_X`, `turns_track < T_X,max`, and `consec_misses < 2`:
     - Probe `mid = lo + (hi - lo) / 2` (skipping already-probed indices deterministically).
     - Clean pass → `lo = mid`, `consec_misses = 0`.
     - Miss → `hi = mid`, `consec_misses += 1`.
4. **Phase C — Branch / Component Spot-Check (Anti-Spiky Guard):**
   - If `any_pass && lo >= |X| / 5` and track turn budget remains, spend up to `2` verification probes near `0.55 * lo` and `0.80 * lo`, preferring unprobed LPs whose `prereq_component` (or `LpKind`) has **not** yet been passed in Phase A/B.
   - If a spot-check at `s_pos` **misses**, clamp `lo = min(lo, s_pos.saturating_sub(epsilon_X / 2))` and halt the track immediately.

---

## 3. Implicit Prerequisite Credit, Honesty & Anti-Inflation Invariants

### 3.1 Three-Tier Credit Assignment

On placement completion (`PlacementCompleted`), assign non-overlapping credit per LP (highest tier wins if an LP qualifies for multiple):

1. **Tier 1 — `PlacementDirectPass` (or `PlacementVocabPass`):**
   - Every target LP cleanly passed during placement.
   - Track P eligible unless `PlacementVocabPass` whose Grammar `prereq_any_of` falls outside `confirmed_grammar` (in which case it initializes **Track L** `VocabStandalone` memory only, preventing unlearned grammar prereqs from entering Track P prematurely).
2. **Tier 2 — `PlacementDagCredit`:**
   - For each passed **sentence** prompt (`PlacementDirectPass`), credit:
     - Its satisfied (earliest in `topo_idx`) `prereq_any_of` branch recursively up to bounded depth **`d <= 2 [prov]`**, AND
     - Its `inpack_support_lps` that satisfy `band_rank(sup) <= band_rank(target)` and `topo_idx(sup) < topo_idx(target)` (blocking later-band leakage and cycles, **CP-2**).
3. **Tier 3 — `PlacementStratumCredit`:**
   - Enabled for track $\mathcal{X}$ iff `direct_passes_X >= 2 [prov]`.
   - Set safe lower bound `lo_safe = floor(0.85 * lo_X) [prov]` (leaving the top `15%` below the bracketed ceiling uncredited for natural organic entry).
   - Credit all uncredited LPs in `X[0..=lo_safe]`. For `V` items in `V[0..=lo_safe]`, grant Track P credit iff in-pack Grammar `prereq_any_of` is satisfied by `confirmed_grammar`; otherwise grant Track L credit only if `has_standalone_vocab == true` (**CP-3**).

### 3.2 Anti-Laundering, Event Sourcing & Replay Invariants

- **Frozen `EvidenceKind::ALL` Preserved (**CP-4**):** Never mutate the 6-variant `kg_contracts::EvidenceKind`. Define `EvidenceChannel::Placement` and `PlacementEvidenceKind`:
  - `PlacementDirectPass` | `PlacementDirectMiss` | `PlacementDagCredit` | `PlacementStratumCredit` | `PlacementVocabPass` | `PlacementAbstain` | `PlacementDemoted`
- **`Durable` Mastery Isolation:** `MasteryState::record_for_channel` MUST ignore `EvidenceChannel::Placement` (identical to `EvidenceChannel::VocabStandalone`). Placement items start at `MasteryStatus::Learning`; reaching `Durable` still requires `>= 3` organic `SentenceProduction` `UnaidedCorrect` events across `>= 2` non-intro sentences spanning `>= 14 d` with a `>= 7 d` delayed recall (`srs-scheduler.md` §3.3).
- **`new_introduced_today` Exclusion:** Placement credits MUST NOT increment `new_introduced_today` (`combined_new_introduced_today` reads `prod_first_seen_ms` / `vocab_first_seen_ms` / `first_introduced_ms_by_lp`, which exclude `EvidenceChannel::Placement`). Day-1 organic play receives the full `n_new_cap`.
- **Event-Sourced Deterministic Replay & Backward Compatibility:**
  - Persist `PlacementStarted`, `PlacementTurnRecorded`, `PlacementCompleted { items: Vec<PlacementCreditEntry>, seed_salt: u64 }`, and `PlacementOfferDismissed` as append-only `LearnerEventPayload` variants (with `#[serde(default)]` on any projection fields in `CachedReplaySnapshot` and `SessionState`).
  - `ProfileReset` clears all placement state, `PRS`, and `placed_lps` identically to organic evidence (`events_since_last_reset`).
  - **Edition Lineage (splits/merges/retirements):** On `Split(P -> {C1, C2})`, only `PlacementDirectPass` matching span proof migrates to the matching child (`PlacementDagCredit`/`PlacementStratumCredit` reset to unseen rather than inflating split sub-skills). On `Merge({A, B} -> M)`, retain the minimum `s90` among placed parents if both were placed, else unseen. On `Retire(P)`, drop `P` from active queues.

### 3.3 Handling Later Misses & Incidental Verification

- **Single-LP Demotion (No Cascading Uncrediting):** If a learner misses (`UnaidedError`) an implicitly credited LP $i$ (`PlacementDagCredit` or `PlacementStratumCredit`) on a subsequent `DueReview`, FSRS-7 `Again` immediately drops $i$'s `s90` to `~0.03–0.06 d` (`45–90 min`) for standard repair. Do **NOT** cascade-uncredit other LPs.
- **Bounded Neighbor Re-Check (`<= 3 [prov]`):** On an `UnaidedError` for an unverified `PlacementDagCredit` or `PlacementStratumCredit` LP $i$, select up to **`3 [prov]`** unverified `PlacementStratumCredit` LPs in the same `(domain, band_rank)` whose `raw_due_at > now + 1 d` (deterministic `lp_id` order) and pull their `raw_due_at` forward to `now + max(86_400, (raw_due_at - now) / 2)`.
- **Incidental Support Verification:** Whenever an organic `SentenceProduction` `UnaidedCorrect` completes cleanly (`hints == 0 && !had_error`), any `PlacementDagCredit` or `PlacementStratumCredit` LP $s$ appearing in that prompt's `inpack_support_lps` with `now - last_review_at >= 2 d [prov]` is marked `placement_verified = true` (eliminating redundant neighbor re-checks without skipping its scheduled review).

---

## 4. FSRS-7 (`fsrs = "=7.0.0"`) High Initial Stability & Wave Staggering

### 4.1 Verified FSRS-7 State Initialization (`CP-5`)

Because `fsrs = "=7.0.0"` has `state.stability != s90` and dual stability `(stability, stability_fast)` (`srs-scheduler.md` §1.3 & §1.5), placement initializes `MemoryStateDto { version: 7, stability, difficulty, stability_fast }` by solving `stability` via `56`-step binary search against `fsrs.s90(state)` for each item's staggered `target_s90_days`:

| Credit Tier | `target_s90_days` Window | `difficulty` `D` | `Sf / S` Ratio | `R(1h)` | `R(1d)` | `+Good` `s90` | `+Again` `s90` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `PlacementDirectPass` / `VocabPass` | `[28.0, 42.0] d` (`u ∈ [0, 1)`) | `2.50` | `10.0` | `>= 0.992` | `>= 0.977` | `~117–134 d` | `~0.04–0.06 d` |
| `PlacementDagCredit` | `[18.0, 32.0] d` (`u ∈ [0, 1)`) | `3.5307243` | `10.0` | `>= 0.991` | `>= 0.972` | `~77–105 d` | `~0.03–0.07 d` |
| `PlacementStratumCredit` | `[10.0, 42.0] d` (smoothed) | `4.20` | `6.0` | `>= 0.985` | `>= 0.960` | `~65–130 d` | `~0.02–0.06 d` |

*Why `Sf / S ∈ [6.0, 10.0]` (`CP-5`):* Initializing `Sf = 0.8 * S` gives `R(1d) = 0.9693` (`< 0.98`) and triggers `EarlyConsolidation(LowRetrievability)` prematurely; `Sf / S >= 6.0` reflects consolidated retention while preserving `~0.04 d` (`~1 h`) collapse upon `Again`.

### 4.2 Capacity-Smoothed Deterministic Staggering

- **Hazard if unstaggered:** Assigning uniform `s90 = 25.0 d` to `225–286` placed LPs creates a **Day-25 review tsunami** (`100.8–127.4 min` mean, up to **`206.4 min` / `516` due turns in a single day**) and **`4.6–7.7` `BacklogRecovery` days**.
- **Capacity-smoothed assignment:**
  1. For `DirectPass` and `DagCredit`, compute deterministic unit hash `u = splitmix64(fnv1a(profile_salt, lp_id)) ∈ [0, 1)` and map linearly onto `[28, 42] d` / `[18, 32] d`.
  2. For `StratumCredit` ($M$ items), sort candidates deterministically by `(u_i, lp_id)` and assign rank `k ∈ 0..M` to:
     $$\text{target\_s90}_k = 10.0 + \frac{k + 0.5}{M} \cdot (W_{\max} - 10.0), \qquad W_{\max} = \begin{cases} 42.0\text{ d} & M > 120 \\ 28.0\text{ d} & M \le 120 \end{cases}$$
  3. Set `raw_due_at = t_placement + round(target_s90 * 86_400)` and `next_eligible_at = t_placement + 120`.

---

## 5. Clean Exit & Handoff to Option C (`C_soft70_cap15`)

1. **Stopping Rules:** Placement ends cleanly and transitions to `SessionMode::Practice` (`C_soft70_cap15`, `expected_active_secs = 24.0 s [prov]`) when **any** of the following triggers:
   - Both $\mathcal{G}$ and $\mathcal{V}$ settle (`hi - lo <= epsilon_X` or `2` consecutive misses or spot-check complete),
   - $\mathcal{G}$ triggers the Turn-1 2-strike `true_beginner` exit (plus `1` $\mathcal{V}$ root check),
   - Total placement turns reach `T_max = 20 [prov]`, or
   - Learner explicitly cancels placement (`[placement_exit_early]`, committing only already-confirmed passes/credits).
2. **Lapse & Debt Isolation Invariants:**
   - **Zero `lambda` pollution (`CP-4`):** `PlacementDirectMiss` / `PlacementVocabMiss` MUST NOT enter `dual.production().records()` or `recent_lapse_rate` (`lambda`). On `n5_returning`–`n3_advanced`, leaking `2–4` exploratory placement misses drops Day-1 `n_new_cap` from `5–6` down to `2.2–3.2` (`min 0`). Keeping placement isolated guarantees `day1_lambda = 0.10` (`f_lapse = 1.0`).
   - **Zero Day-1 `BacklogRecovery`:** Because minimum placed `target_s90` is `10.0 d > 7.0 d`, placed items contribute **`D_7 = 0.0 min`** (`rho = 0.0`) on Day 1. Across Days 10–60, capacity-smoothed staggering limits daily placement due load to `<= 15.6 items/day` (`~6.2 min/day`), keeping `peak_rho = 0.66–0.77 < 1.0` (`0.0` `BacklogRecovery` days across all `50` seeds of `placement_staggered_branch_aware`).

---

## 6. Empirical Validation (`d17-placement-sim`, 60-Day Horizon, 10 Seeds)

Simulation source & JSON results: `scratch/d17-placement-sim/` (`sim/`, `run_sim.sh`, `sim_results.json`, `report.md`), executing real `kg-schedule` (`Fsrs7`, `select_action`, `DebtDampingConfig`, `MasteryState`) over the `29`-pack / `697`-LP staged corpus (`expected_active_secs = 24.0 s`, `C_soft70_cap15`, `15 min/day` for `true_beginner` & `n5_returning`, `20 min/day` for `n4_intermediate`, `n3_advanced`, & `spiky_vocab_weak_grammar`):

| Profile | Policy | Place Turns | Placed `[min–max]` | FP Rate | Day-1 `cap` | Turns->50%Frontier (Saved) | D21–60 Peak Due `[min–max]` | Peak `rho` (`BR` d) | D60 Frontier LPs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `true_beginner` | `baseline_option_c` | `0.0` | `0.0 [0–0]` | `0.00%` | `5.0` | `126.4 (+0.0)` | `25.6m [22.0–29.2]` | `0.61 (0.0d)` | `332.7` |
| `true_beginner` | `placement_staggered_branch_aware` | `4.0` | `0.9 [0–1]` | **`0.00%`** | `5.0` | `128.8 (-2.4)` | `25.6m [20.8–31.6]` | `0.61 (0.0d)` | `333.1` |
| `n5_returning` | `baseline_option_c` | `0.0` | `0.0 [0–0]` | `0.00%` | `5.0` | `2047.8 (+0.0)` | `27.1m [23.2–30.0]` | `0.69 (0.0d)` | `227.5` |
| `n5_returning` | `placement_staggered_branch_aware` | `13.0` | `127.8 [83–145]` | **`0.00%`** | `5.0` | **`1881.8 (+166.0)`** | `28.5m [24.8–31.6]` | `0.68 (0.0d)` | **`286.7`** |
| `n4_intermediate` | `baseline_option_c` | `0.0` | `0.0 [0–0]` | `0.00%` | `6.0` | `2373.9 (+0.0)` | `32.2m [30.4–34.4]` | `0.64 (0.0d)` | `180.4` |
| `n4_intermediate` | `placement_unstaggered` | `6.3` | `225.0 [33–417]` | `4.49%` | `2.8` | `1444.1 (+929.8)` | **`100.8m [32.4–172.0]`** | **`1.04 (4.6d)`** | `218.1` |
| `n4_intermediate` | `placement_staggered_branch_aware` | `15.2` | `218.5 [82–308]` | **`0.00%`** | `6.0` | **`1558.0 (+815.9)`** | **`34.1m [30.8–36.4]`** | **`0.72 (0.0d)`** | **`286.3`** |
| `n3_advanced` | `baseline_option_c` | `0.0` | `0.0 [0–0]` | `0.00%` | `6.0` | `2170.6 (+0.0)` | `34.1m [31.6–38.4]` | `0.68 (0.0d)` | `86.8` |
| `n3_advanced` | `placement_unstaggered` | `5.6` | `285.8 [33–497]` | `1.51%` | `3.2` | `1169.4 (+1001.2)` | **`127.4m [33.2–206.4]`** | **`1.23 (7.7d)`** | `121.7` |
| `n3_advanced` | `placement_staggered_branch_aware` | `15.0` | `267.8 [82–355]` | **`0.12%`** | `6.0` | **`1673.4 (+497.2)`** | **`36.1m [32.8–38.4]`** | **`0.77 (0.0d)`** | **`135.6`** |
| `spiky_vocab_weak_grammar` | `baseline_option_c` | `0.0` | `0.0 [0–0]` | `0.00%` | `6.0` | `2211.8 (+0.0)` | `31.4m [27.6–34.0]` | `0.64 (0.0d)` | `260.4` |
| `spiky_vocab_weak_grammar` | `placement_staggered_branch_aware` | `14.0` | `158.8 [82–204]` | **`0.00%`** | `6.0` | **`1556.3 (+655.5)`** | **`33.2m [29.2–38.8]`** | **`0.66 (0.0d)`** | **`342.5`** |

---

## 7. Open Risks & Future Implementation Gate

1. **External LP Reference Resolution (`CP-1`):** `pack_compiler.rs` must filter `CompiledPackItem.prereq_any_of` and `support_lps` to `in_pack_ids` (or separate `external_scaffolds` from gating `support_lps`) before live deployment; otherwise `584/697` LPs remain unreachable in `CoreSessionEngine`.
2. **Corpus-Grounded `utility.point` (`CP-6`):** Once `docs/spec/frequency-ranking.md` populates non-uniform utilities on `lp-graph.json`, `StratumCredit` and spot-check selection should prioritize high-`utility` foundational LPs within each `(domain, band)`.
3. **Human Study Validation:** All `[prov]` thresholds (`PRS >= 6`, `0.85 * lo`, `s90` windows `[10, 42] d`, `T_max = 20`) require preregistered human playtest verification prior to claiming empirical efficacy.
