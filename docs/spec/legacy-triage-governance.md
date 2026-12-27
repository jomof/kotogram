# Kotogram Autonomous Legacy-Triage Governance Specification

- **Policy authority:** Ratified by Principal Ruling **D13** (`2026-12-27`)
- **Status:** Active governance specification (`edition: unratified`, Row 1 denominator fixed at `1,374`)
- **Scope:** Legacy grammar YAML triage, disposition hygiene, merge/split/waiver adjudication, and quarantine promotion across `data/dispositions/batch*.json`
- **Authorship rule:** Technical governance specification only — **zero learner-facing Japanese prose**, example sentences, or explanations. Japanese headwords cited below (e.g., `なり~なり`, `と`, `だって`, `何でも`) are strictly metalinguistic identifiers of read-only legacy YAML files or LP IDs.

---

## 1. Governance Model: Cross-Family 2-Agent Consensus

To scale legacy YAML triage cleanly across all `1,374` files without bottlenecking routine cleanup decisions on the Principal, Principal Ruling **D13** (`2026-12-27`) establishes an autonomous **cross-family 2-agent consensus** loop with standing delivery-head logging and tie-breaking:

| Role | Model Family / Identity | Responsibilities | Hard Boundaries |
| :--- | :--- | :--- | :--- |
| **Author / Curator** | **Claude Opus / Fable** (`opus-5.6-high` / `fable-5.2-high`; `curator-*`) | Inspects read-only legacy metadata (filename, meaning gloss, formation-table row labels, `learn_before`, `false_friends`, `sources`, `planned-splits.md`); proposes dispositions (`imported`, `split_imported`, `merged_into`, `excluded_redundant`, `excluded_invalid`), authors original non-copied LPs/sentences, and runs fix passes. | Never self-approves any disposition, LP, merge, waiver, or exclusion. Never copies legacy example prose or executable matchers. |
| **Independent Reviewer** | **Independent non-Claude family** (e.g. `gemini-4-neon-2-high`; `review-*`, fresh non-fork) | Independently verifies legacy file SHA-256s, example-distribution counts, formation-table coverage, cross-batch merge locks, originality/rights walls, and structural/linguistic defects; issues explicit verdicts (`accept` / `hold` / `defect`) and routine waiver/reclassification recommendations. | Disjoint identity (`reviewer_id ∉ author_ids`, enforced case-insensitively by `kg audit --dispositions-dir`). Never authors replacement learner-facing prose. |
| **Standing Delivery Head** | `kg-head-*` (e.g., `kg-head-2`) | Logs consensus outcomes in mission logs and disposition provenance, acts as tie-breaker on routine administrative/waiver judgments within §2 scope, enforces cross-batch `merge_locks`, coordinates mechanical staging/promotions, and escalates all §3 triggers to the Principal. | Never overrides an unresolved curator-vs-reviewer linguistic deadlock after a fix round, never edits learner prose, and never self-certifies scorecard credit. |

### Epistemic & Scorecard Boundary
- Autonomous 2-agent consensus governs **Row 1 disposition accounting (`3.50/5.00` term)** and unratified staging hygiene only.
- It does **not** satisfy human native-Japanese review, blind reconstruction, `strict_imported_complete` (`1.50/5.00` Row 1 term), edition `v1.0.0` ratification, or external/public release clearance.
- Self-certified credit remains `0`: scorecard updates require independently verified `kotogram-evidence-bundle/v1` inputs evaluated via `kg audit --evidence`.

---

## 2. Autonomous Resolution Scope (Routine Legacy YAML Cleanups)

Cross-family 2-agent consensus (with standing delivery-head logging and tie-breaking) autonomously resolves all of the following routine triage categories:

| Category | Autonomous Decision Rule | Guardrails & Precedents |
| :--- | :--- | :--- |
| **1. Merge-target selection & reclassification** | Reclassify a duplicate or overlapping legacy file to `merged_into:<target_lp>` when the target LP passed independent review (`4/0/0` accept) and corpus-level metadata/example-distribution checks confirm the legacy file's attested usage matches the target LP. | **Precedent:** `だって (but, however).yaml` (`batch7.json`, `2b1dc44f...63014`) reclassified from `imported` to `merged_into:lp:disc.datte.excuse` after both `review-b7` and `review-b8` verified `10/10` sentence-initial opener examples and `0/10` echo-disbelief; `lp:gram.datte.echo-disbelief` retained standalone in Batch 7 pending Opus `D-7` fix. |
| **2. Formation-table row waivers** | Grant an explicit logged waiver when an independently accepted target LP covers the core productive contrast of a legacy file and an unpractised legacy table row is minor, peripheral, already covered by sibling LPs, or queued for a future pack revision without requiring a new owed LP. | **Precedents:** `なり~なり (either... or...).yaml` (`batch4.json`, `kg-head-1` waiver on secondary particle row); `と (quotation marker).yaml` (`batch9.json`, `kg-head-2` `DEC-3` waiver recommended by `review-b10`, queuing 1 non-`言う` sentence for P1 v3); `何でも (anything・everything).yaml` (`batch8.json`, D13 Decision 5c waiver on 2nd row `'何 (なん) + で + も'` `'everything'` after fixing `in_legacy_table: false -> true`, while keeping the file quarantined until `lp:gram.demo.any-at-all` closes `D-7`). Never falsify `in_legacy_table`, and never waive away a distinct productive skill that warrants its own LP. |
| **3. Split boundaries** | Confirm 2-way or 3-way splits (planned or unscripted) when legacy examples attest distinct productive choices and distinct error-transfer conditions per `docs/spec/lp-schema.md` §3.2, or consolidate over-split drafts when interchangeable. | Every split descendant must carry `lineage.origin: "derived_legacy"` and pass independent review before the parent file leaves quarantine under strict Option A. |
| **4. Quarantine promotion once owed LPs / merge targets land** | Mechanically promote a `quarantined` file to `accepted` (`prose_characters_edited: 0`) once every blocking defect, hold, merge target, or `owed_descendant_lp_ids` dependency has passed independent review and landed. | **Precedents:** `Verb[えば]` (`batch1.json`), `です` (`batch2.json`), `てある` & `Verb[てみる]` (`batch7.json`), `だって (because・since).yaml` (`batch6.json`, promoted once sole owed LP `lp:gram.datte.even` landed in `data/staged/batch7/lp-graph.json`). **Staging-parity invariant:** if an accepted LP has not yet been copied into `data/staged/<batch>/lp-graph.json`, `summary.staged_lp_count` must stay honest and distinct from `summary.accepted_lp_count`, and `merged_into_graph_ref` must remain `null` (never a dangling reference) until the target node exists in that staged graph. |
| **5. Mechanical ID, tag, and metadata hygiene** | Apply zero-prose structural fixes once reviewed: `lp:` prefix normalization, `in_legacy_table` factual corrections, `is_tail: true` on N1 LPs, `kind: "discourse"` on `lp:disc.*`, `form_lps` / `use: "form_only"` metadata parity, cross-batch `merge_locks` enforcement, and mechanical LP-ID migrations (`renyou_stem_migration`, `id_drift_reconciliation`). | Must verify `prose_characters_edited: 0`, preserve `rules` and `id_crosswalk` verbatim, and keep zero local filesystem or `kotogram.hold` paths in committed JSON. |

---

## 3. Mandatory Principal Escalation Criteria (Non-Delegable)

Autonomous resolution **MUST STOP** and escalate to the Principal (`fail --needs-decision` + dashboard decision entry with disk-verified evidence) whenever any of the following three criteria is triggered:

1. **Unresolved Curator vs. Independent Reviewer Deadlock After a Fix Round:**
   - After one structured fix round, the Opus/Fable curator and independent non-Claude reviewer still disagree on Japanese naturalness/grammaticality, split-vs-merge taxonomy, defect classification, or waiver eligibility.
   - Standing delivery heads MUST NOT unilaterally override an open reviewer defect or hold to force a file out of quarantine.
2. **Systemic Schema, Grading, or Rubric-Scoring Policy Changes:**
   - Any breaking or semantic change to `kotogram-lp/v1`, `kotogram-prompt/v1`, `kotogram-staged-content/v1`, or `kotogram-legacy-dispositions/v1` wire contracts;
   - Any change to lattice grading, register/persona grading policy (e.g. Principal Ruling D11), partial-fill display or one-shot vs. iterative credit semantics (Principal Ruling D9), `form_lps` credit rules, or acceptance-gate rules (e.g. Day-1 atomic-root §1 Variety exception under Principal Ruling D10);
   - Any change to scorecard rubric weights, formulas, frozen subgate denominators, or hard-cap triggers (`crates/kg-contracts/src/audit_evidence.rs`).
3. **High-Blast-Radius Edition, Scope, Rights, or Release Ambiguities:**
   - `G` or `V` edition boundary changes, freezing `edition_id: "v1.0.0"` / `edition_digest`, or any change to `LEGACY_YAML_DENOMINATOR` (`1,374`) or `required_import_total` outside independently audited `excluded_redundant` / `excluded_invalid` approvals;
   - Licensing, third-party dictionary/corpus ingestion rules, data cards, or public-redistribution clearances (`LICENSE`, `LICENSING_CONSIDERATIONS.md`, `docs/data-cards/`; Principal Ruling D12);
   - Human native-Japanese review sign-off gates, blind audit thresholds, IRB/preregistration locks, human study launch, or external/public release gates.

---

## 4. Auditability & Provenance Contract

Every autonomous ruling (consensus resolution, waiver, merge reclassification, or quarantine promotion) MUST leave a verifiable, machine-checkable audit trail in **both** `data/dispositions/batch<N>.json` and mission logs (`scratch/mission/` + swarm board report):

1. **Actors & Segregation of Duties:**
   - Record `author_ids`, `reviewer_id` (disjoint from `author_ids`, case-insensitively enforced by `kg audit --dispositions-dir`), tie-breaker/waiver signer (`kg-head-*` or `principal`), and executing worker `applied_by` + lease/fence/board sequence number under `provenance.<ruling_key>`.
2. **Rationale & Cited Evidence:**
   - State the exact decision rationale, cited review findings (example counts, formation-table row inspection, defect/hold IDs), waiver follow-up action (if any), and precedent reference.
3. **Cryptographic Pins (Exact UTF-8 + Lowercase 64-Hex SHA-256):**
   - Pin exact legacy filename (no Unicode normalization) and `rel_path`, legacy file `sha256`, `prior_batch<N>_dispositions_sha256`, source pack `sha256`, review verdicts & review report `sha256`, and target LP canonical `sha256`.
   - Whenever a promoted file relies on an already-staged LP in `data/staged/`, attach a `staged_target_refs` record pinning `lp_id`, `pack`, `graph_ref`, `graph_sha256`, `content_ref`, `content_sha256`, `lp_canonical_sha256`, `review_verdicts_sha256`, `review_report_sha256`, and all `prompt_ids`.
4. **Zero-Prose & Rights Hygiene Proof:**
   - Maintain `legacy_prose_copied: false`, `source_rights_notes.text_copied: "none"`, `prose_characters_edited: 0` (for mechanical cleanups), zero edits to `kotogram.hold/`, and zero local absolute paths or `kotogram.hold` path leaks in committed JSON.
5. **Mandatory Verification Gate:**
   - Before landing any disposition change, pass `kg audit --dispositions-dir data/dispositions` (zero duplicates, fixed denominator `1,374`, summary-vs-files parity, SoD enforcement) together with the affected `crates/kg-graph/tests/batch*_import.rs` and `crates/kg-cli/tests/dispositions_aggregate.rs` integration suites.

---

## 5. Triage Decision Flow & Reference Precedents

```mermaid
flowchart LR
  YAML["Read-Only Legacy YAML<br/>(kotogram.hold, SHA-256 pinned)"] --> CUR["Curator<br/>(Opus/Fable)"]
  CUR --> REV["Independent Reviewer<br/>(Non-Claude, SoD)"]
  REV --> CHECK{"2-Agent Consensus<br/>within D13 §2 Scope?"}
  CHECK -->|"Yes (or routine tie-break)"| HEAD["Standing Delivery Head<br/>logs ruling + SHA-256 pins"]
  HEAD --> DISP["Update data/dispositions/*.json<br/>+ verify kg audit & tests"]
  CHECK -->|"Defects / Holds"| FIX["Curator Fix Round<br/>+ Independent Re-Review"]
  FIX --> DEAD{"Still Deadlocked<br/>or §3 Escalation Trigger?"}
  DEAD -->|"No (Resolved)"| HEAD
  DEAD -->|"Yes (Mandatory Escalation)"| PRIN["Principal Ruling<br/>(Dashboard Decision + Log)"]
  PRIN --> HEAD
```

### Landmark Governance Precedents

| Legacy File (Batch) | Exact SHA-256 Prefix | Ruling / Outcome | Audit Anchor |
| :--- | :--- | :--- | :--- |
| `なり~なり (either... or...).yaml` (`batch4`) | `d0e43e79...573bb` | Table-row waiver on secondary particle row; accepted `merged_into:lp:gram.nari-nari.either-suggestion`; queued future sentence | `data/dispositions/batch4.json` (`kg-head-1`, `review-b4-fixes`) |
| `と (quotation marker).yaml` (`batch9`) | `8a3fc3e8...525a5` | `DEC-3` waiver on non-`言う` matrix verbs; accepted `merged_into:lp:gram.to.quotative`; queued 1 sentence for P1 v3 | `data/dispositions/batch9.json` (`kg-head-2`, `review-b10` `#362`) |
| `だって (because・since).yaml` (`batch6`) | `72c64264...1c052` | Cleared sole `owed_descendant_lp_ids` (`lp:gram.datte.even`, staged in `data/staged/batch7/`); promoted to `accepted` (`lp:disc.datte.excuse` `4/0/0` accept) | `data/dispositions/batch6.json` (D13 Decision 5b, `review-b7`/`review-b8`) |
| `だって (but, however).yaml` (`batch7`) | `2b1dc44f...63014` | Reclassified `imported -> merged_into:lp:disc.datte.excuse` (`10/10` opener, `0/10` echo); kept `lp:gram.datte.echo-disbelief` standalone pending Opus `D-7` fix | `data/dispositions/batch7.json` (D13 Decision 5b, `review-b7`/`review-b8`) |
| `何でも (anything・everything).yaml` (`batch8`) | `d2252686...479b` | Fixed `in_legacy_table: false -> true` + logged D13 waiver on `'everything'` row; **kept quarantined** until Batch 6 v2 closes `D-7` on `lp:gram.demo.any-at-all` | `data/dispositions/batch8.json` (D13 Decision 5c, `review-b9` `#337`) |
