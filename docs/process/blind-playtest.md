# Blind LLM Playtesting Process (`D45` + `D46`)

Continuous blind LLM playtesting runs as an asynchronous, gate-tied verification loop across three fixed learner personas (`day1`, `placement`, and `scout`), instrumented with a hidden `admin.srs_inspector` audit trail (`D46`) and player-facing coarse `turn_reward` summaries.

---

## 1. Locked Rail Scope (`D45`)

Playtesting is strictly locked to the **3 existing learner rails**. Do not invent additional personas or modify the 100-point rubric:

| Rail | Profile / Session | Starting State | What It Tests |
| :--- | :--- | :--- | :--- |
| **`day1`** | `hydrogen-day1` / `day1-main` | Fresh empty DB (`Day 1`) | Day-1 onboarding, Teach screens, early reviews, daily caps, multi-day `time-skip`, `durable_mastery` progression |
| **`placement`** | `hydrogen-placement` / `placement-main` | Fresh empty DB (`Day 1`) | Adaptive placement (`placement-start`, `placement-skip`, `placement-exit`), post-placement transition, placed-item reviews |
| **`scout`** | `local` / `local-main` | Read-only clone of live `learner.redb` | Deep-horizon reviews, mature SRS intervals, multi-level sentence lattices, standalone vocab drills |

**Hard Safety Boundaries (`tools/blind-playtest/safety.py`):**
- **Zero-leak outbound barrier:** Every CLI response passes strict allowlists, `FORBIDDEN_KEYS` (including `items`, `prompt_id`, `lp_id`, `affected_lps`, `last_question`, raw FSRS fields), and `sanitize_outbound` regex guards (`lp:`, `st:`, `.redb`, `pack.json`, `/projects/kotogram`, `sidecar_data`, `plc_`).
- **Live-DB kill-switch:** Any attempt to open, write, symlink, or target `~/.gemini/jetski/sidecar_data/kotogram/kotogram/data/learner.redb` (or any path under `sidecar_data`) exits immediately with code `2`. `init_scout_clone.py` copies `learner.redb` read-only via `shutil.copy2`, verifies source mtime/size/SHA-256 unchanged, and probes only a temporary `/tmp/` copy.

---

## 2. Async, Gate-Tied Cadence (`0` Build Slots)

Blind playtesting runs **off the critical path** and uses **`0` `cargo` build slots**:

1. **Trigger:** After a Gate lands a new compiled `pack.json` and prebuilt `kg` binary (e.g., under `~/.gemini/config/plugins/kotogram/`), refresh the 3 rails onto the new Gate artifacts:
   ```bash
   python3 tools/blind-playtest/refresh_rails.py \
     --pack ~/.gemini/config/plugins/kotogram/data/pack.json \
     --kg-bin ~/.gemini/config/plugins/kotogram/bin/kg \
     --reclone-scout
   ```
   - Stops any active rail daemons cleanly before updating wrappers and `rail_manifest.json`.
   - Pass `--reset-fresh` on `day1` / `placement` only when starting a clean post-Gate run from Day 1; omit it to continue existing multi-day progression against the new Gate pack.
   - `scout` re-clones read-only from live `learner.redb` periodically (typically at Gate boundaries) and extracts `baseline_lps` into `scout_init.json` and `harness_audit_state.json`.
2. **Play:** Each rail player invokes only its isolated `<rail>/player/kg-play` wrapper (`kg_blind_play.py`) and never reads repo code, `pack.json`, `.redb` files, or hidden harness logs (`srs-deltas.jsonl`, `anomalies.jsonl`, `harness_audit_state.json`).
   - Learners can record observations during any card — including `teaching` screens via `note --challenge` (which logs a `teach_challenge` / `ux_note` without closing the Teach card).
   - Post-answer responses (`submit` completion, `reveal-answer`/`skip`/`dont-know`, `move-on`) include the coarse `turn_reward` summary (`D46`); open-card responses (`start`, `next`, `status`, `teach-next`, `hint`, partial/rejected `submit`) omit `turn_reward` completely; placement turns omit top-level `turn_reward` (`null`).

---

## 3. Mandatory Post-Gate Triage Pass (`D46`)

After each post-Gate playtest batch, run the multi-rail miner + audit aggregator before filing wave work:

```bash
python3 tools/blind-playtest/mine_all_rails.py \
  --pack ~/.gemini/config/plugins/kotogram/data/pack.json \
  --kg-bin ~/.gemini/config/plugins/kotogram/bin/kg
```

This runs `kg corpus export-mistakes` (`D25`) and `kg corpus mine-play` (`D34`) with isolated per-rail ledgers and aggregates `srs-deltas.jsonl` + `anomalies.jsonl` across `day1`, `placement`, and `scout` into `combined-mining-summary.json`.

**Hidden Mechanical Anomaly Detectors (`tools/blind-playtest/srs_audit.py`):**
1. **`clean_accept_unexpected_lapse`**: Clean current-turn accept (0 rejections, warnings, or hints on this turn) yet `unaided_error` / `again` / `down` recorded (catches prior-try leaks across reload or pack switch).
2. **`omitted_subject_or_alt_penalized_support`**: Full-credit completion (`clean_one_shot`, `credit_bps >= 10000`, or `ACCEPTED_OFF_TARGET`) penalizing a supporting LP (`unaided_error` or stability drop).
3. **`exposed_only_mutated_srs`**: Any `exposed_only` / `vocab_standalone_exposed` item mutating stability, difficulty, or `direction != "flat"`.
4. **`stability_direction_mismatch`**: Stability moving opposite to recorded evidence (`unaided_correct` / `vocab_standalone_recall` / `implicit_*` shrinking stability, or `unaided_error` / `vocab_standalone_error` growing stability).
5. **`review_before_lesson` (`#2004`)**: Any `review` sentence (target LP **or** supporting LP) or `vocab_standalone` quiz whose LP is absent from the rail's persisted `taught_or_placed_lps` (`teach` events, `placement` direct/DAG/stratum/vocab credits, starter LPs, or `scout` cloned baseline LPs).

**Triage Procedure:**
1. Deduplicate mined mistake clusters, play-mine friction hotspots, `play-notes.jsonl`, hidden `anomalies.jsonl` hits across all 3 rails, and the user's live `D25`/`D34` log.
2. Check `fallback_used` in `srs-deltas.jsonl` before escalating `turn_reward` wording discrepancies when testing against binaries without `D44` `srs_rating` / `lapse_source`.
3. Separate **engine/UI bugs** (routing to Rust/Web owners) from **content gaps** (routing verified missing alternates/register mismatches into the next Mistake Wave).

---

## 4. Model Bucket & Quota Policy (`D45`)

Playtesting runs must never starve coding or code-review capacity:

- **Default playtest model:** `gemini-flash-next` for routine `day1`, `placement`, and `scout` player shifts and log summarization.
- **Protected buckets:** Do **not** schedule playtest loops on `gemini-google-teamfood-wtu-v2` (reserved for coding/debugging) or Opus `3p-wtu-daily` (reserved for architecture, hard triage, and final review).
- **Pause floors:** Pause or defer new playtest shifts whenever shared quota approaches team pause floors or during active Gate stabilization, resuming asynchronously once coding/review headroom is healthy.
