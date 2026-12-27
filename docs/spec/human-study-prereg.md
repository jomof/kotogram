# Preregistered Human Validation Protocol (Draft — Pre-Lock)

> **Status:** **DRAFT — NOT YET REGISTERED OR LAUNCHED.** No human participants have been recruited or enrolled. Must be frozen on a timestamped public registry (e.g., OSF or AsPredicted) with immutable digests (§9) **before** enrolling Participant #1.  
> **Scope:** Causal validation of Kotogram's adaptive SRS scheduler against a non-adaptive fixed-interval control on consented adult learners. Zero learner-facing prose; technical protocol only.  
> **Accepted project axiom:** Typing Japanese transfers to speaking Japanese (`Kotogram-plan.md`). This study does **not** spend budget testing that axiom; it evaluates **delayed unseen independent written production per active study hour**.  
> **Scorecard linkage:** Feeds Row 8 (Learning Efficiency & Efficacy — human efficacy sub-score `8 / 15 pts`) and controls release of the **`≤ 89` (B)** hard cap (`absent_real_human_efficacy_evidence`).

---

## 0. Premise Challenges & Experimental Design Hazards

Before committing recruitment budget, five common pitfalls were checked against `Kotogram-plan.md` §10 and the SRS benchmark spec (`docs/spec/srs-scheduler.md`):

| # | Premise / Risk | Reality | Protocol Mitigation |
| :--- | :--- | :--- | :--- |
| **P1** | A "30-day study" finishes in 30 calendar days. | An acquisition phase ($T_{\text{acq}} = 28\text{ d}$) plus a 30-day washout before the delayed post-test requires **`~61` calendar days per participant** (plus rolling recruitment). | Budget 10–12 weeks end-to-end per cohort; run a 7-day leading post-test at Day 35 as a *non-overlapping* leading indicator (never as a substitute for Day 58). |
| **P2** | Using Kim & Webb (2022) `g = 0.81` as the target effect size `d`. | `g = 0.81` compares **spaced vs. massed** practice. Kotogram's Arm A is **already spaced** (a fixed expanding-interval ladder). Powering on `d = 0.80` (`n = 26–31/arm`) would massively underpower a realistic scheduler edge. | Power Stage 1 on a conservative **smallest effect size of interest (SESOI)** `d = 0.40` (or budget-constrained `d = 0.50`), reporting full sensitivity curves and MDE tables (§5). |
| **P3** | Powering a single small trial to separate `FSRS-7` vs `FSRS-6`. | On public SRS benchmarks, the `FSRS-7` vs `FSRS-6` gap is much smaller than adaptive vs fixed-interval. Detecting `d = 0.15` at 80% power (`α = 0.025`) requires **`847` completers/arm** (`635` with ANCOVA `R² = 0.25`) — over `2,700–3,600` enrolled across 3 arms at 30% dropout. | **Primary confirmatory family** tests `FSRS-7 vs Control` (H1) and `FSRS-6 vs Control` (H2). **`FSRS-7 vs FSRS-6` (H3) is explicitly a secondary estimation/CI objective** in Stage 1, escalating to Stage 2 only if offline replay + Stage 1 CI justify the cost. |
| **P4** | Within-learner LP-cluster randomization is interchangeable with between-learner randomization. | **False for global schedulers.** In Japanese, LPs share morphology, particles, fatigue, and a **global daily active-time budget / 7-day debt damper**. Within-learner randomization leaks across arms via debt-damping coupling and morphological transfer. | **Between-learner 3-arm parallel-group RCT (1:1:1)** is the required primary design. Within-learner cluster randomization is reserved strictly for isolated micro-ablations (e.g., `K = 2` vs `K = 4` distinct contexts). |
| **P5** | Naive completer-only analysis and unadjusted `α = 0.05` are valid. | Online self-directed L2 studies routinely lose **25–50%** of participants across a 2-month window. If a harder scheduler causes higher dropout, completer-only analysis suffers severe survivor bias. Testing 2 active arms vs control without multiplicity control inflates FWER. | Control primary family `{H1, H2}` at **FWER = `0.05` (two-sided) via Holm-Bonferroni** (size conservatively at `α = 0.025`). Make **Intention-to-Treat (ITT)** with multiple imputation (`MICE, m = 50`) primary, backed by MNAR tipping-point and Lee-bounds sensitivity analyses (§7). |

---

## 1. Hypotheses & Pre-Launch Gates

### 1.1 Study Hypotheses (Confirmatory vs. Secondary)

All arms are identical in UI, copy, novelty cap, debt-forecast damping, marginal-utility ranking, tail-fairness reservation, evidence classifier, and sentence service; **only** the memory model and interval scheduler vary (`docs/spec/srs-scheduler.md` §2.1):

- **Arm A (Control):** Non-adaptive fixed expanding-interval ladder (`[1, 3, 7, 16, 35, 75, 160, 365]` d).
- **Arm B (Reference):** `FSRS-6` (`fsrs = "=7.0.0"`, `FSRS6_DEFAULT_PARAMETERS` or frozen pooled Kotogram prior, `DR` frozen at lock).
- **Arm C (Candidate):** `FSRS-7` (`fsrs = "=7.0.0"`, `DEFAULT_PARAMETERS` or frozen pooled Kotogram prior, `DR` frozen at lock).

**Confirmatory primary family (Holm-Bonferroni FWER = `0.05`, two-sided):**
- **H1:** Mean 30-day delayed unseen independent production per active study hour ($Y_{30}$, utility-weighted, adjusted for baseline pre-test) is strictly higher in **Arm C (FSRS-7)** than in **Arm A (Control)**.
- **H2:** Mean $Y_{30}$ is strictly higher in **Arm B (FSRS-6)** than in **Arm A (Control)**.

*(Order-invariant Holm rule: sort $p_{(1)} \le p_{(2)}$; reject $H_{(1)}$ iff $p_{(1)} < 0.025$; if rejected, reject $H_{(2)}$ iff $p_{(2)} < 0.05$. Two-sided tests are required so an unexpected **harm** of an adaptive arm is detected symmetrically.)*

**Secondary / leading / exploratory hypotheses (reported with 95% CIs; no cherry-picking):**
- **H3 (secondary estimation):** Pairwise difference **Arm C vs. Arm B** on $Y_{30}$ (CI + TOST non-inferiority against margin $d_{\text{NI}} = -0.20\ [\text{prov}]$).
- **H4 (leading indicator):** 7-day delayed unseen transfer per active study hour ($Y_7$) on disjoint Form B.
- **H5 (unweighted parity):** Raw unweighted LP count produced per active hour at Day 30 and Day 7 (ensuring utility weights do not hide tail collapse).
- **H6 (efficiency & stratified transfer):** Review-only minutes per retained LP; stratified transfer across `G` (grammar) vs `V` (vocabulary), `rare_tail` LPs, and JLPT bands `N5..N1`.
- **H7 (wellbeing & UX guardrails):** Session return rate, early abandonment rate, stuck/hint-spiral rate, `abstain_unseen_alt` rate, and post-session UX ratings (challenge, fairness, frustration, return intent).

### 1.2 Mandatory Pre-Launch Gates

No participant may be enrolled until **all** of the following are signed off by the Independent Verifier:

1. **Frozen content edition:** Ratified `edition_digest` (or explicitly documented cross-level study subset spanning `N5..N1` + `cross`) with `100%` unscaffolded witness teachability (Row 5).
2. **Holdout wall verified:** Forms A, B, and C reside exclusively in the segregated holdout manifest (`holdout_manifest_digest`); zero overlap with training pool or generation prompt history (Row 4).
3. **Offline replay & blind self-play complete:** 3-arm calibration (`log loss`, `Brier`, `RMSE(bins)`) and `≥ 5`-seed blind imperfect self-play confirm zero deadlocks, zero answer leaks, and acceptable `DR` calibration per arm.
4. **Ethics & privacy approval:** IRB / equivalent ethics review completed; informed consent form and deletion/export workflow (`kg` privacy spec) verified.
5. **Immutable preregistration lock:** All digests in §9 and the locked analysis script are published before Participant #1 is randomized.

---

## 2. Design, Randomization, Blinding & Timeline

### 2.1 Randomization & Blinding

- **Design:** 3-arm parallel-group between-learner RCT (`1:1:1` allocation).
- **Stratified permuted-block randomization** (randomly mixed block sizes `3` and `6`, server-generated from a blinded hardware/CSPRNG seed kept by an independent randomization custodian):
  1. Baseline Japanese proficiency tercile from Form A pre-test (`novice`, `elementary`, `intermediate`).
  2. Stated weekly study availability (`< 2 h/wk`, `2–5 h/wk`, `> 5 h/wk`).
  3. Prior SRS usage (e.g., Anki/WaniKani `>= 30 d` in past 12 months: `yes` / `no`).
- **Blinding:**
  - *Participants:* Identical interface, copy, and feedback; arm names and scheduler labels are hidden.
  - *Adjudicators:* Human reviewers adjudicating `abstain_unseen_alt` challenges see only the prompt, utterance, and `edition_digest` — never arm assignment.
  - *Analyst:* Primary analysis script runs against coded labels (`ARM_X`, `ARM_Y`, `ARM_Z`); unblinding occurs only after the locked dataset and all data-quality flags are frozen.

### 2.2 Participant Timeline (`~61` Calendar Days + Rolling Enrollment)

| Window | Phase | Key Protocol Rules |
| :--- | :--- | :--- |
| **Day −3 to 0** | Onboarding & Pre-test | Informed consent, eligibility check, romaji/IME calibration check, timed **Form A** pre-test (`~20 min`, unseen prompts covering study LP pool strata), randomization immediately after Form A completes. |
| **Days 1–28** (`T_acq = 28 d [prov]`) | Active Acquisition | Participants study in their assigned arm. Server enforces a daily active-time ceiling of `45 min/day` and encourages `15–25 min/day` (target cumulative `7–12 active hours` `[prov]`). Minimum per-session dose `5 min`. Short post-session UX check triggered at most every 4th session. |
| **Days 29–34** | Short Washout | Study deck paused on Kotogram (no reviews of study LPs). Self-reported external Japanese study hours logged at Day 35. |
| **Day 35** (`± 2 d` window) | **7-Day Leading Post-Test** | Single-shot **Form B** (strictly unseen during study and **disjoint** from Form C so Form B does not create a testing-effect confound on the Day-58 primary!). No corrective feedback revealing Form C LPs. |
| **Days 36–57** | Long Washout | Study deck remains paused. Automated neutral reminder emails at Day 49, Day 56, Day 58, Day 60 (identical text and cadence across all arms). |
| **Day 58** (`± 3 d` window) | **30-Day Primary Post-Test** | Single-shot **Form C** (strictly unseen, disjoint from study and Form B), followed by final external-exposure questionnaire, blinding-check question (*"Which arm do you think you were in?"*), and post-study debrief. |

*Why Form B and Form C are disjoint:* Testing an LP at Day 35 strengthens its memory trace (the testing effect). Sharing items between Form B and Form C would confound the Day-58 measurement with a Day-35 retrieval event that could differ in benefit across arms.

*Internal blinded pilot:* After the first `n = 30` completers per arm (`90` total) finish Day 58, an unblinded custodian computes **pooled (arm-blinded)** outcome variance $\hat{\sigma}^2$, pre-test ANCOVA $\hat{R}^2$, and pooled attrition rate $\hat{\delta}$ to verify sample-size assumptions. Treatment differences are **never** inspected at this check (preserving type-I error without alpha spending).

---

## 3. Eligibility, Recruitment, Ethics & Incentives

- **Inclusion criteria:** Age `>= 18` years; informed consent signed; reliable desktop/laptop access (keyboard typing, desktop CLI/Web parity verified); self-reported willingness to study `>= 15 min/day` on `>= 4 days/week` for 4 weeks; baseline Japanese proficiency below ceiling (`< 70%` on Form A pre-test).
- **Exclusion criteria:** Kotogram contributors/authors or immediate team members; prior exposure to Kotogram's holdout items; simultaneous enrollment in another Kotogram study arm; inability to complete basic romaji-to-kana calibration check.
- **Compensation (anti-gaming):** Flat milestone payments decoupled from accuracy, arm, or LP count (e.g., 15% on Form A + Day-7 active check-in, 25% on Day-28 active completion, 20% on Form B, 40% on Form C — exact amount finalized in IRB package). **Never** pay per correct answer (incentivizes external lookup/cheating).
- **Privacy & data rights:** Pseudonymous study IDs; zero PII in analytics exports; full export/delete/withdrawal honored on request (with withdrawal timestamp logged for ITT accounting while purging learner text per privacy spec).

---

## 4. Holdout Forms & Exact Outcome Definitions

### 4.1 Holdout Form Construction (Forms A, B, C)

- All prompts are authored exclusively by Opus/Fable and audited independently (`shared-brief.md` Rule 2).
- **Disjointness:** `sentences(Form A) ∩ sentences(Form B) ∩ sentences(Form C) = ∅`, and `sentences(Form A ∪ B ∪ C) ∩ sentences(training_pool) = ∅`.
- **Stratified parallel balancing:** Forms B and C are sampled from the target LP pool stratified `50% G : 50% V` (macro-balanced), matched on: (a) mean and IQR of frozen utility `u_freq`, (b) JLPT band (`N5..N1`, `cross`), (c) an explicit `rare_tail` oversample (`>= 20%` of form LPs), and (d) register mix (`plain`, `polite`, `formal`).
- **Counterbalancing of Form B/C:** Half of participants (stratified by arm) receive sub-bank `S1` at Day 35 and `S2` at Day 58; the other half receive `S2` at Day 35 and `S1` at Day 58, eliminating form-difficulty drift.
- **Grading:** Identical deterministic `kg-grade` lattice; **only** `unaided_correct` (first-attempt, no hint, valid required register, no lone fragment) scores `1`; hints are disabled on Forms A/B/C; `abstain_unseen_alt` is enabled and adjudicated blind prior to unblinding.

### 4.2 Exact Active Study Time $H_{i,\text{active}}$

Measured strictly from server-clocked timestamps over Days 1–28 (excluding Form A/B/C testing time, **including** LP introduction reading time so an arm cannot hide time inside verbose intros):

$$H_{i,\text{active}} = \frac{1}{3600} \sum_{e \in \text{turns}_i} \min\!\big(\text{active\_sec}(e),\ t_{\text{turn,cap}}\big)$$

where $\text{active\_sec}(e)$ sums server-recorded `prompt_delivered -> terminal_event` intervals minus client-reported tab-blur/pause gaps (validated against server inter-keystroke/RPC gaps exceeding `15 s [prov]`), capped at $t_{\text{turn,cap}} = 60\text{ s}\ [\text{prov}]$ (`120 s` for intro turns). To avoid divide-by-zero blowup in the per-hour ratio, learners with $H_{i,\text{active}} < 0.25\text{ h}$ (`15 min`) are kept in ITT via §6–§7 sensitivity handling (never silently dropped).

### 4.3 Primary & Co-Reported Outcome Formulas

Let $\mathcal{L}_{i,\text{C}}$ be the LPs probed on participant $i$'s Day-58 Form C (restricted to LPs in the frozen study pool), and let $u_\ell$ be the frozen `u_freq` from `docs/spec/frequency-ranking.md` (`edition_digest`). Define:

$$U_{i,30} = \sum_{\ell \in \mathcal{L}_{i,\text{C}}} u_\ell \cdot \mathbb{I}\big(\text{Evidence}_{i,30}(\ell) = \text{unaided\_correct}\big)$$

$$Y_{i,30} = \frac{U_{i,30} - \hat{U}_{i,0,\text{eq}}}{H_{i,\text{active}}}$$

where $\hat{U}_{i,0,\text{eq}}$ is participant $i$'s Form A baseline utility score equated to Form C's LP-weight total: $\hat{U}_{i,0,\text{eq}} = U_{i,0} \cdot \frac{\sum_{\ell \in \mathcal{L}_{i,\text{C}}} u_\ell}{\sum_{\ell \in \mathcal{L}_{i,\text{A}}} u_\ell}$.

**Mandatory companion formulations (always reported alongside $Y_{i,30}$):**
1. **ANCOVA gain-adjusted primary model (§6.1):** Regresses $Y_{i,30}$ on arm **and** $U_{i,0,\text{eq}}$, plus a ratio-free sensitivity ANCOVA on raw $U_{i,30} \sim \text{Arm} + U_{i,0,\text{eq}} + \log(H_{i,\text{active}})$ (to guard against noisy ratio-of-differences / Lord's paradox).
2. **Unweighted count per active hour:** $Y^{\text{raw}}_{i,30} = (C_{i,30} - \hat{C}_{i,0,\text{eq}}) / H_{i,\text{active}}$ where every LP has weight `1.0`.
3. **7-day leading indicator:** $Y_{i,7}$ and $Y^{\text{raw}}_{i,7}$ identically defined on Form B.
4. **Efficiency & wellbeing guardrails:**
   - *Review-only minutes per retained LP:* total review-turn active minutes (Days 1–28) divided by estimated newly retained LPs at Day 58.
   - *Session return rate:* fraction of sessions followed by another session within `72 h`.
   - *Early abandonment rate:* fraction of randomized learners logging `0` turns after Day 14.
   - *Hint-spiral rate:* fraction of training turns with `>= 3` hints or `give_up`.
   - *UX survey (1–5 Likert):* challenge balance, perceived fairness, frustration (reverse-scored), and return intent.

---

## 5. Power & Sample-Size Formula and Tables

### 5.1 Formula

For each pairwise two-sided comparison against Arm A (equal allocation `1:1`), using the normal approximation with Guenther's (1981) `t`-distribution correction ($+ z_{1-\alpha/2}^2 / 4$) and ANCOVA baseline-covariate variance reduction $(1 - R^2)$ (Borm, Fransen & Lemmens, 2007):

$$n_{\text{comp}} = \left\lceil \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2}{d^2}\,(1 - R^2) + \frac{z_{1-\alpha/2}^2}{4} \right\rceil$$

$$n_{\text{enroll}} = \left\lceil \frac{n_{\text{comp}}}{1 - \delta_{\text{drop}}} \right\rceil, \qquad N_{\text{total,enroll}} = 3 \cdot n_{\text{enroll}}$$

where:
- $d = (\mu_{\text{treat}} - \mu_{\text{ctrl}}) / \sigma$ is standardized Cohen's $d$ on $Y_{30}$.
- $\alpha$ is the two-sided per-comparison significance level: `0.025` for conservative Holm-Bonferroni sizing (`z = 2.2414`); `0.05` shown for reference / hierarchical gatekeeping (`z = 1.9600`).
- $1 - \beta$ is target power: `0.80` (`z = 0.8416`) or `0.90` (`z = 1.2816`).
- $R^2$ is variance in $Y_{30}$ explained by pre-test $U_{i,0}$ + randomization strata (`0.00` conservative unadjusted; `0.25` typical for baseline-adjusted L2 learning).
- $\delta_{\text{drop}} \in [0, 1)$ is expected cumulative attrition from randomization through Day-58 Form C.

### 5.2 Verified Sample-Size Table (Computed via `scratch/learning/compute_numbers.py`)

| Target $d$ | $\alpha$ (2-sided) | Power | $R^2$ | $n_{\text{comp}}$ / arm | Enroll @20% drop | Enroll @30% drop | Enroll @40% drop | Enroll @50% drop | 3-arm total (comp) | 3-arm total (@30%) | 3-arm total (@40%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.15` *(FSRS-7 vs 6 scale)* | `0.050` | `0.80` | `0.00` | `699` | `874` | `999` | `1,165` | `1,398` | `2,097` | `2,997` | `3,495` |
| `0.15` | `0.025` | `0.80` | `0.00` | `847` | `1,059` | `1,210` | `1,412` | `1,694` | `2,541` | `3,630` | `4,236` |
| `0.15` | `0.025` | `0.80` | `0.25` | `635` | `794` | `908` | `1,059` | `1,270` | `1,905` | `2,724` | `3,177` |
| `0.25` | `0.025` | `0.80` | `0.00` | `306` | `383` | `438` | `510` | `612` | `918` | `1,314` | `1,530` |
| `0.25` | `0.025` | `0.80` | `0.25` | `230` | `288` | `329` | `384` | `460` | `690` | `987` | `1,152` |
| `0.35` | `0.025` | `0.80` | `0.00` | `157` | `197` | `225` | `262` | `314` | `471` | `675` | `786` |
| `0.35` | `0.025` | `0.80` | `0.25` | `118` | `148` | `169` | `197` | `236` | `354` | `507` | `591` |
| **`0.40`** *(primary SESOI)* | `0.025` | `0.80` | `0.00` | `121` | `152` | `173` | `202` | `242` | `363` | `519` | `606` |
| **`0.40`** *(recommended)* | **`0.025`** | **`0.80`** | **`0.25`** | **`91`** | **`114`** | **`130`** | **`152`** | **`182`** | **`273`** | **`390`** | **`456`** |
| `0.40` | `0.025` | `0.90` | `0.25` | `118` | `148` | `169` | `197` | `236` | `354` | `507` | `591` |
| `0.40` | `0.050` | `0.80` | `0.00` | `100` | `125` | `143` | `167` | `200` | `300` | `429` | `501` |
| `0.40` | `0.050` | `0.80` | `0.25` | `75` | `94` | `108` | `125` | `150` | `225` | `324` | `375` |
| **`0.50`** *(budget alt)* | `0.025` | `0.80` | `0.00` | `78` | `98` | `112` | `130` | `156` | `234` | `336` | `390` |
| **`0.50`** *(budget alt)* | `0.025` | `0.80` | `0.25` | `59` | `74` | `85` | `99` | `118` | `177` | `255` | `297` |
| `0.50` | `0.025` | `0.90` | `0.00` | `101` | `127` | `145` | `169` | `202` | `303` | `435` | `507` |
| `0.50` | `0.050` | `0.80` | `0.00` | `64` | `80` | `92` | `107` | `128` | `192` | `276` | `321` |
| `0.60` | `0.025` | `0.80` | `0.00` | `55` | `69` | `79` | `92` | `110` | `165` | `237` | `276` |
| `0.80` *(Kim & Webb ref)* | `0.025` | `0.80` | `0.00` | `31` | `39` | `45` | `52` | `62` | `93` | `135` | `156` |

### 5.3 Minimum Detectable Effect (MDE) at Fixed Power `0.80`

$$d_{\text{MDE}} = \sqrt{\frac{2\,(z_{1-\alpha/2} + z_{0.80})^2\,(1 - R^2)}{n_{\text{comp}} - z_{1-\alpha/2}^2 / 4}}$$

| $n_{\text{comp}}$ / arm | `α = 0.05, R² = 0` | `α = 0.05, R² = 0.25` | `α = 0.025, R² = 0` | `α = 0.025, R² = 0.25` |
| ---: | ---: | ---: | ---: | ---: |
| `40` | `0.634` | `0.549` | `0.700` | `0.607` |
| `60` | `0.516` | `0.447` | `0.569` | `0.493` |
| `80` | `0.446` | `0.386` | `0.491` | `0.426` |
| `100` | `0.398` | `0.345` | `0.439` | `0.380` |
| `120` | `0.363` | `0.314` | `0.400` | `0.347` |
| `150` | `0.325` | `0.281` | `0.357` | `0.310` |
| `200` | `0.281` | `0.243` | `0.309` | `0.268` |

**Recommended Stage-1 target `[prov]`:**
- **Primary plan:** `d = 0.40`, `α = 0.025`, power `0.80`, `R² = 0.25` → **`91` completers/arm** (`273` total); enroll **`152`/arm (`456` total)** assuming `40%` attrition (if actual attrition is `30%`, `130`/arm = `390` suffices; if `R²` turns out to be `0.00`, `91`/arm still achieves MDE `d = 0.46`, and blinded pilot at `n = 30/arm` may adjust `N` upward toward `121`/arm = `606` enrolled).
- **Budget-constrained alternative (must be chosen *before* lock):** `d = 0.50`, `α = 0.025`, power `0.80`, `R² = 0.25` → **`59` completers/arm** (`177` total), enrolling **`99`/arm (`297` total)** at `40%` dropout (or drop Arm B to run a **2-arm** `FSRS-* vs Control` trial of `2 × 152 = 304` enrolled after offline replay picks the better FSRS version!).

---

## 6. Statistical Analysis Plan (SAP)

### 6.1 Primary Confirmatory Model

Fit on the ITT dataset (§7) using OLS/ANCOVA with heteroskedasticity-consistent **HC3** standard errors:

$$Y_{i,30} = \beta_0 + \beta_B \mathbb{I}(\text{Arm}_i = B) + \beta_C \mathbb{I}(\text{Arm}_i = C) + \beta_1 \hat{U}_{i,0,\text{eq}} + \boldsymbol{\gamma}^\top \mathbf{S}_i + \beta_2 \text{FormOrder}_i + \varepsilon_i$$

where $\mathbf{S}_i$ encodes the randomization strata (proficiency tercile, weekly availability, prior SRS) and $\text{FormOrder}_i \in \{0, 1\}$ is the Form B/C counterbalancing indicator. Report:
- Adjusted treatment effects $\hat{\beta}_C, \hat{\beta}_B$ (in utility/hr), raw unweighted LPs/hr, and standardized Hedges' $g$.
- Both nominal **95% CIs** and Holm-adjusted **97.5% CIs**, plus exact two-sided $p$-values.
- Secondary covariate-adjusted model adding self-reported external study hours (Days 1–58, grand-mean centered) — kept secondary so post-randomization external study cannot introduce collider bias into the primary ITT estimate.

### 6.2 Robustness & Item-Level Sensitivity Models

1. **Skewness / heavy tails:** Pre-specified **BCa bootstrap** (`10,000` resamples, fixed seed) on $\hat{\beta}_C, \hat{\beta}_B$, plus rank-based **van Elteren** (stratified Wilcoxon) test and $\log(1 + \max(Y_{i,30}, 0))$ regression. **No post-hoc outlier dropping**; the only exclusions are pre-specified technical corruption rules (duplicate account, server logging failure) applied blind before unblinding.
2. **Ratio-free ANCOVA:** $U_{i,30} \sim \text{Arm} + \hat{U}_{i,0,\text{eq}} + \log(H_{i,\text{active}} + 0.25) + \mathbf{S}_i + \text{FormOrder}_i$.
3. **Item-level mixed-effects logistic model (GLMM):**
   $$\operatorname{logit}\Pr(\text{unaided\_correct}_{i,\ell} = 1) = \text{Arm}_i \times \text{LPKind}_\ell + \text{pretest}_{i,\ell\_\text{stratum}} + \log(\text{delay\_days}_i) + (1 \mid i) + (1 \mid \ell)$$
   to confirm per-LP transfer independent of ratio-denominator variance.
4. **Non-inferiority / equivalence (H3: C vs B):** Two one-sided tests (TOST) with equivalence bounds $[-0.20, +0.20]$ SD (`[prov]`) so null results distinguish *"statistically inconclusive"* from *"practically equivalent"*.

### 6.3 Exploratory Subgroup Analyses

Clearly labeled **exploratory** (no confirmatory claims): baseline tier, `G` vs `V`, `rare_tail` LPs, JLPT bands `N5..N1`, short-session learners (median session `< 10 min`) vs longer-session learners, and prior SRS experience.

---

## 7. Dropout Handling, Missing Data & Data Integrity

### 7.1 Analysis Sets

| Set | Definition | Role |
| :--- | :--- | :--- |
| **ITT** *(primary)* | All randomized participants (analyzed strictly in their assigned arm). | **Primary confirmatory analysis.** |
| **mITT** | Randomized participants with valid Form A and `>= 1` completed active study turn (`H_active > 0`). | Secondary sensitivity. |
| **Per-Protocol (PP)** | Completed `>= 70%` of target active hours (`>= 5.0 h [prov]`) across `>= 12` distinct study days, and completed Form C within `Day 58 ± 3 d`. | Secondary efficacy-under-adherence analysis. |

### 7.2 Missing-Data Strategy (No Naive Completer-Only Primary)

1. **Primary imputation (MAR):** Multiple Imputation by Chained Equations (**MICE**, `m = 50` imputations, fixed seed, pooled via Rubin's rules) stratified/interacted with arm, using auxiliary predictors: Form A score, randomization strata, cumulative $H_{i,\text{active}}$, distinct active days, in-study interday accuracy and lapse curve, last active day, debt-damping ratio $\rho$, UX survey scores, and Form B (7-day) score if observed.
   - *Why not primary zero-imputation?* Setting $Y_{i,30} = 0$ for dropouts treats partial learners as having zero retention and distorts variance; it is included below as a **worst-case sensitivity**, not primary.
2. **Pre-specified MNAR sensitivity analyses (all reported in the final table):**
   - **Delta-adjusted tipping-point:** Shift imputed Day-58 outcomes in the winning active arm downward by $\Delta \in [0, 1.0]\ \sigma$ (in `0.05 σ` steps) until the Holm-adjusted CI crosses `0`, reporting the exact tipping point $\Delta^*$ and assessing plausibility.
   - **Lee (2009) trimming bounds:** Non-parametric worst-case bounds under differential attrition.
   - **Conservative baseline-carried-forward:** $U_{i,30} = \hat{U}_{i,0,\text{eq}}$ ($Y_{i,30} = 0$) for missing Form C.
   - **Complete-case & PP:** Reported side-by-side with ITT.
3. **Differential attrition flag:** If cumulative attrition differs by **`> 10` percentage points** between any two arms, flag **high risk of attrition bias** and promote the MNAR tipping-point + Lee bounds to co-primary display (do not claim a clean win without clearing them).

### 7.3 Blind Data-Quality & Anti-Cheating Flags

Evaluated automatically prior to unblinding:
- Impossibly fast Form A/B/C submissions (`< 0.8 s` per multi-mora prompt).
- Clipboard paste events on production test prompts (blocked/logged in UI).
- Duplicate accounts (shared payment/email/device fingerprint).
- Out-of-window Form B/C completion (analyzed in ITT; excluded from PP; checked as covariate).
- Multiple post-test submissions (prevented server-side via `request_id` idempotency and single-shot test lock).

---

## 8. Kill, Pivot & Ship Decision Signals

### 8.1 Day-7 Leading Check (Safety & UX Only — No Early Stopping for Efficacy)

Inspected when the first cohort finishes Day 35 **strictly for harm/feasibility** (never to stop early and declare a win on `Y_7`):
- **Pause/investigate signal:** Any active arm shows `>= 15` percentage points higher abandonment than Control, hint-spiral rate `> 25%`, or mean frustration `>= 4.0 / 5.0` (with `>= 0.7` worse than Control), or `Y_7` point estimate is `< −0.35 σ` vs Control.
- Also audit **authoring/review cost per validated sentence** and `abstain_unseen_alt` rate (`> 10%` indicates lattice/curator coverage gap, not necessarily scheduler failure).

### 8.2 Day-30 Primary Decision Matrix

| Outcome Signal | Decision | Action & Scorecard Row 8 Effect |
| :--- | :--- | :--- |
| **Ship (Superiority):** Arm C (or B) beats Arm A at Holm-adjusted `FWER < 0.05` **with** lower 97.5% CI bound `> 0` and point estimate `>= +0.25 σ` (or `>= +10%` utility/hr), survives tipping-point plausibility, shows no collapse on unweighted/rare-tail/grammar, and passes all wellbeing guardrails (abandonment delta `<= +5 pp`, hint-spiral `<= 15%`). | **SHIP** winning arm | Default winning scheduler in `kg`. If both B and C beat A, pick the higher point estimate unless C has worse tail/UX; escalate C vs B only if warranted. Release `≤ 89` cap (`absent_real_human_efficacy_evidence`); score Row 8 human sub-score per §8.3. |
| **Iterate / Underpowered:** Positive trend (`+0.10` to `+0.39 σ`), CI spans `0`, offline log loss favors FSRS over Control, no guardrail harm. | **ITERATE** (no superiority claim) | Inspect stratified residuals (`DR` calibration, `same_day` cliff, binary-vs-4-rating, debt damping, `K=2` vs `4`). Do **not** claim superiority or remove cap until re-tested; publish null/inconclusive result transparently. |
| **Pivot — Scheduler / Model:** CI upper bound `< +0.15 σ` vs Control (or worse than Control), **or** `FSRS-7` clearly worse than `FSRS-6` (`< −0.15 σ` CI upper bound), **or** severe differential dropout (`> +10 pp`) / review-only minutes per retained LP worse by `> +20%`. | **PIVOT** | Fall back to FSRS-6 (if B beat A) or fixed-interval + debt-damping (if neither beat A). Re-examine multi-LP credit assignment, `DR` calibration, or hierarchical/KTM models before any new trial. |
| **Pivot — Content / Cost / Tail:** `abstain_unseen_alt > 10%`, critical misgrade rate `> 1%`, unweighted rare-tail transfer collapses (`< 50%` of expected share), or human authoring/review cost per validated sentence exceeds operational budget ceiling (set by principal before lock). | **PIVOT** | Halt scheduler expansion; fix lattice grader, tail reservation `q_tail`, or curator/review pipeline economics. |
| **Kill (Efficacy):** Neither adaptive arm beats Control, overall delayed transfer per active hour fails minimum practical utility threshold (`[prov]` benchmarked vs external reference/pilot), **and** post-study UX return intent `< 2.5 / 5.0` despite content fixes. | **KILL** | Archive study openly; do not ship an ineffective adaptive scheduler. |

### 8.3 Mapping to Scorecard Row 8 (`0..8 pts` Human Efficacy)

- `0 / 8`: Study not run, or fails pre-launch gates / unblinded tampering / holdout leak (also triggers `≤ 59` cap on leak).
- `2 / 8`: Preregistered study completed & published transparently with ITT + MNAR analyses, but active arm **fails** to beat Control (cap `≤ 89` **remains** active until superiority or ratified pivot is achieved).
- `5 / 8`: Completed, published, beats Control on non-inferiority (`CI_lo > −0.20 σ`) with positive trend (`> 0`) and passes guardrails, but does not clear full Holm superiority (cap `≤ 89` remains active pending confirmation).
- `8 / 8`: Clears **SHIP (Superiority)** criteria above on preregistered Day-30 primary with clean holdout wall, ITT + MNAR + unweighted/tail reporting, and independent analyst sign-off. Releases `≤ 89` (`absent_real_human_efficacy_evidence`) cap.

*(Publication integrity: all outcomes — including null or negative results — are recorded in the repo/dashboard and public preregistration supplement. Never suppress, re-run until significant, or silently switch the primary outcome from Day 30 to Day 7.)*

---

## 9. Preregistration Freeze Manifest (Complete Before Participant #1)

```json
{
  "schema": "kotogram-study-prereg-lock/v1",
  "status": "UNLOCKED_DRAFT",
  "registry_url": null,
  "registered_at_utc": null,
  "irb_protocol_id": null,
  "git_commit": null,
  "content_edition": "unratified",
  "edition_digest": null,
  "utility_table_digest": null,
  "holdout_manifest_digest": null,
  "scheduler_config_digest": null,
  "fsrs_crate_version": "7.0.0",
  "arm_configs": {
    "A_control": { "type": "fixed_expanding", "ladder_days": [1, 3, 7, 16, 35, 75, 160, 365] },
    "B_fsrs6": { "model": "Fsrs6", "param_count": 21, "desired_retention": null, "params_digest": null },
    "C_fsrs7": { "model": "Fsrs7", "param_count": 34, "desired_retention": null, "params_digest": null }
  },
  "target_n_completers_per_arm": 91,
  "target_n_enrolled_per_arm": 152,
  "primary_sesoi_d": 0.40,
  "primary_alpha_holm_min": 0.025,
  "primary_power": 0.80,
  "assumed_r2": 0.25,
  "assumed_dropout": 0.40,
  "cost_per_validated_sentence_ceiling_usd": null,
  "analysis_script_digest": null,
  "independent_analyst_id": null,
  "verifier_signoff": null
}
```
