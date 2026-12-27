# Frequency Ranking & LP Utility Specification

> **Status:** Draft v0.1 (technical specification — no learner-facing prose).
>
> **Epistemic status:** **No external corpus has been downloaded yet**, and no third-party redistribution license beyond MIT/EDRDG metadata checks has been finalized. No restricted corpus text enters this MIT repository. Every derived frequency table remains **unpopulated** until the Data Rights owner clears the corresponding data card in `docs/data-cards/`.
>
> **Conventions:** Starter constants marked `[prov]` are provisional hypotheses. All worked numerical examples use clearly marked `symbolic_fixture` data (earning `0` rubric points). Japanese forms cited below (e.g., `に`, `は`, `が`, `する`, `行く`) are strictly metalinguistic notation referencing structural LP classes, not learner-facing examples or explanations.
> **Scorecard linkage:** Feeds Row 3 (Approved Vocabulary Obligations `V` — tiering & unweighted rare tail), Row 2 (`G` utility), Row 7 (tail starvation), and Row 8 (utility-weighted transfer in `docs/spec/human-study-prereg.md`).

---

## 0. Premise Challenges

Before implementing the provisional `70:30` utility blend in `Kotogram-plan.md` §5, six structural pitfalls must be handled explicitly:

| # | Premise / Risk | Verified Reality | Spec Mitigation |
| :--- | :--- | :--- | :--- |
| **P1** | Naive pooling of `CEJC` and `BCCWJ` gives a "balanced" corpus. | `CEJC` is ~`200 h` / ~`2.4M` SUW (577 conversations, 1,675 speakers), whereas `BCCWJ` is ~`104.3M` SUW — a **~43× size disparity**. Naive pooling reduces spoken Japanese to ~`2.2%`. | Normalize **within each source separately** on a log/Zipf scale via Gamma-Poisson Empirical Bayes before blending (§3). |
| **P2** | `70:30` spoken:written is ground truth and safely handles written-only LPs. | `70:30` is a **prior hypothesis**, not an empirically validated optimum. Because `CEJC` is only `2.4M` SUW, legitimate `N2`/`N1` and written/formal LPs frequently show **structural zeros** (`c = 0`), causing extreme weights (`100:0`) to rank a `1`-hit noise item above a `6,200`-hit written item (demonstrated in §6.2). | Run a mandatory **7-point sensitivity grid** (`50:50`–`85:15` plus `0:100`/`100:0`), validate against held-out JF Standard / Irodori task transcripts, flag `spoken_structural_zero`, and preserve `u_written_only` alongside `u_blend` (§6). |
| **P3** | UniDic SUW/LUW lemma counts map 1-to-1 to JMdict `lexeme × sense` LPs. | **False.** Neither `CEJC` nor `BCCWJ` ships complete JMdict sense-level disambiguation. A single UniDic lemma may cover `K = 1..15+` distinct JMdict senses. Silently assigning the full lemma count to every sense inflates rare senses; silently dividing `1/K` hides huge uncertainty. | Explicit SUW/LUW alignment rules by `LP.kind` + **sense-ambiguity uncertainty propagation** widening `[ci_lo, ci_hi]` whenever `K > 1` lacks a sense-tagged audit sample (§2). |
| **P4** | Unshrunk `DP_norm` cleanly measures dispersion at all frequencies. | **False.** For a hapax legomenon (`f = 1`) or `f = 2` in one conversation, `DP_norm` is mathematically forced near `1.0` even for a broadly distributed rare word (the **hapax/low-count trap**). Also, Gries's (2008) original `DP / (1 - 1/n)` breaks on unequal corpus parts. | Use Lijffijt & Gries's (2012) unequal-part normalization `DP / (1 - min_k s_k)`, then **shrink evenness `E_norm = 1 - DP_norm` toward a stratum prior `E_0`** weighted by `f / (f + m_d)` (§4). |
| **P5** | Raw particle string counts (e.g., counting every `に` or `て`) measure grammar frequency. | **False.** Raw `に` mixes locative, dative, passive agent, source, purpose, adverbializer, and fixed expressions — wildly inflating any single grammar LP. Conversely, reporting *only* conditional rate `c / M` can over-rank a 90%-rate construction inside a vanishingly rare clause type. | Require **disambiguated construction counts per relevant opportunity** with **audited precision/recall**, reporting **both** conditional rate `p_g = c_g / M_g` (with Wilson CI) **and** absolute incidence `λ_g` per 1,000 clauses (§5). |
| **P6** | Frequency equals pedagogical utility, and unlock value should be baked directly into `u_freq`. | Frequency omits prerequisite unlock value and may be double-counted if both the utility table and `srs-scheduler.md` add unlock bonuses. Also, a hard frequency cutoff violates the no-silent-cutoff completeness rule. | Store **`u_freq`** (pure corpus frequency + dispersion + CI) **separately** from **`unlock_value`** (computed dynamically from the AND/OR graph in `srs-scheduler.md` §5.1). Enforce floor `u_min = 0.01 [prov]`; **never** drop an LP from `G ∪ V`. |

---

## 1. Reference Sources & Mandatory Rights Gate

| Source | Role | Reference Scale (Published Metadata) | Unit / Annotation | Rights Gate |
| :--- | :--- | :--- | :--- | :--- |
| **NINJAL CEJC** | Primary **spoken** everyday baseline | `~200 h`, `577` conversations, `~2.4M` SUW, `1,675` adult speakers | UniDic SUW/LUW; speaker, setting, conversation metadata | `docs/data-cards/cejc.md` (academic/NC default — **do not bundle raw text**) |
| **NINJAL BCCWJ** | Primary **written** balanced baseline | `~104.3M` SUW total; **Core** `~1M` SUW (`1,980` samples, `~57,256` sentences) | UniDic SUW/LUW; registers (books, magazines, newspapers, white papers, blogs, forums, textbooks, legal) | `docs/data-cards/bccwj.md` (**do not bundle raw text**) |
| **JMdict (EDRDG)** | Sense-level lexical inventory (`V` crosswalk) | Versioned XML snapshot | `ent_seq`, `keb`, `reb`, `sense`, `pos`, `misc`, `dial` | `docs/data-cards/jmdict-edrdg.md` (CC BY-SA 4.0 / EDRDG attribution; check derived-artifact terms) |
| **JF Standard / Irodori** | **External functional benchmark** (Can-Do task audit, *not* a blend input or raw grammar syllabus) | A1–A2 task & Can-Do inventories (plus JF Standard A1–C2 framework) | Functional tasks, spoken/written topic domains | `docs/data-cards/jf-standard-irodori.md` |

- **Gate rule:** Before running any ingest or committing derived numbers (even aggregate floats) into the MIT repo, verify `access`, `transform_index`, and `redistribute` in the matching `docs/data-cards/` record. Quarantine all raw/derived intermediate files under local non-repo scratch storage until `redistribute` is explicitly cleared (and respect any non-commercial restriction on CEJC/BCCWJ derived frequency lists!).
- **Explicit exclusions from the primary baseline:** Anime/movie/subtitle corpora (register/genre skew, dramatic exaggeration, translated idioms) and learner corpora (reflect L2 error/textbook frequency, not target-language utility) are **excluded** from primary `u_freq`. They may appear only as separate, clearly labeled diagnostic overlays.

---

## 2. Unit Alignment: SUW / LUW ↔ JMdict Lemma × Sense

### 2.1 UniDic Segmentation Keys

Normalize every corpus token using a **single pinned UniDic dictionary version** across both CEJC and BCCWJ (so SUW/LUW boundaries are strictly comparable). Record:
- **SUW** (*Short Unit Word*): fine-grained morpheme/dictionary unit — key tuple `(lemma, lForm, pos1, pos2, goshu)`.
- **LUW** (*Long Unit Word*): syntactic compound/multi-word unit — key tuple `(luw_lemma, luw_lForm, luw_pos1, luw_pos2)`.

### 2.2 Canonical Alignment Rules by `LP.kind`

| `LP.kind` | Primary Alignment Unit | Alignment Rule | Notes |
| :--- | :--- | :--- | :--- |
| `lexeme_sense` (simplex) | **SUW** | Match `(lemma, lForm, pos1)` to JMdict `(ent_seq, reb, pos)`. Fold orthographic variants (`keb` kanji/kana/okurigana) sharing the same `(ent_seq, lForm)` into **one** lemma count. | Distinguishes homographs via `lForm` + `pos1` (never raw surface string). |
| `lexeme_sense` (compound, `する`-verb, fixed MWE) | **LUW** *(SUW fallback)* | Match `(luw_lemma, luw_lForm, luw_pos1)` to JMdict `ent_seq`. Avoid double-counting: tokens consumed by a matched LUW-level LP do **not** inflate the constituent simplex LP if the compound is non-compositional. | Record `alignment_unit = "luw"`. |
| `collocation` | **Pattern (SUW/LUW span)** | Dependency/adjacency query over pinned parse (e.g., UD-Japanese). | Count per sentence/clause; do not guess from unigram product. |
| `morphology_rule` / `lexical_exception` | **SUW inflection feature** | Match `(cType, cForm)` on SUW (or auxiliary attachment span for stacked chains); exceptions (e.g., `行く` `て`-form) counted separately from their parent class (`godan-ku`). | Never counted as new `V` lexemes. |
| `grammar` / `register_choice` / `discourse` | **Disambiguated construction** | Matched via `(opportunity_predicate O_g, realization_predicate R_g)` (§5). | Never raw particle SUW counts. |
| `orthography` | **SUW surface `orth`** | Ratio of target orthography `orth` to total lemma occurrences `orthBase`. | Logged separately; does not alter lexical sense utility. |

### 2.3 Polysemy & Sense Allocation (`1` Lemma → `K` JMdict Senses)

Because CEJC and BCCWJ are **not** fully tagged with JMdict `sense` IDs, allocate a lemma's total count $c_L$ across its $K$ eligible contemporary senses $j \in \{1, \dots, K\}$ using this strict hierarchy:

1. **Tier 1 — Audited sense-tagged sample (preferred):** Draw a stratified random sample of $m$ occurrences ($m \ge 100\ [\text{prov}]$, or all occurrences if $c_L < 100$) annotated against JMdict senses (or aligned via BCCWJ-Core / WordNet-JA crosswalk with human audit). Fit a Dirichlet-Multinomial posterior:
   $$\boldsymbol{\theta} \mid \mathbf{m} \sim \operatorname{Dirichlet}(\alpha_s + m_1, \dots, \alpha_s + m_K), \qquad \alpha_s = 0.5\ [\text{prov}]$$
   yielding per-sense posterior mean share $\hat{\theta}_j = (\alpha_s + m_j) / (K\alpha_s + m)$ and posterior variance propagated into `[ci_lo, ci_hi]` via Monte Carlo (`2,000` draws, fixed seed) combining Gamma rate uncertainty and Dirichlet share uncertainty.
2. **Tier 2 — Untagged polysemous lemma (`K >= 2`, no sense sample yet):** Do **not** assume the top JMdict sense has share `1.0`, and do **not** report a tight CI around `c_L / K`. Use a weakly informative **symmetric** `Dirichlet(α_s = 0.5)` prior (or documented JMdict sense-order prior checked in ablation) giving:
   - Point estimate: conservative uniform mean $\hat{\theta}_j = 1 / K$ (or `sense_prior = "uniform_untagged"`),
   - **Mandatory ambiguity interval:** propagate the **full** `Dirichlet(0.5, ..., 0.5)` 95% share interval (and also record the worst-case deterministic envelope `[0, c_L]` in provenance).
   - **Audit trigger:** Any untagged lemma with `K >= 3` and Zipf `>= 4.5` (`[prov]`) is automatically queued for Tier-1 sampling (`audit_tier = "needs_sense_audit"`).
3. **Unmatched inventory handling:** Units appearing in CEJC/BCCWJ without a JMdict match (or vice versa) are written to `unmatched_register` with explicit bucket (`colloquial_contraction`, `neologism`, `proper_noun`, `jargon`, `archaic`, `dialect`, `segmentation_mismatch`) — never silently discarded.

---

## 3. Within-Source Log-Normalization & Gamma-Poisson Shrinkage

For each corpus source $s \in \{\text{CEJC}, \text{BCCWJ}\}$ with total exposed tokens $N_{s,M} = N_s / 10^6$ (in millions; `2.4` for CEJC, `104.3` for BCCWJ), model an LP's observed count $c_{i,s}$ with a **Gamma-Poisson Empirical Bayes** hierarchy:

$$c_{i,s} \mid r_{i,s} \sim \operatorname{Poisson}(N_{s,M} \cdot r_{i,s}), \qquad r_{i,s} \sim \operatorname{Gamma}(a_{0,g,s},\ b_{0,g,s})$$

where $r_{i,s}$ is the true rate in **occurrences per million (ppm)**, $r_0 = a_0 / b_0$ is the prior mean rate (ppm), and $M_0 = b_0$ is the prior pseudo-exposure (in million tokens). Stratify hyperparameters by `(LP.kind, register_group)` (fallback starter prior: $r_0 = 0.5\text{ ppm}$, $M_0 = 1.0\text{ M}$ → $a_0 = 0.5, b_0 = 1.0\ [\text{prov}]$; in production, estimate `(a_0, b_0)` per stratum via negative-binomial maximum marginal likelihood on the source's full frequency distribution).

**Conjugate posterior:**
$$r_{i,s} \mid c_{i,s} \sim \operatorname{Gamma}\!\big(a_{i,s},\ b_{i,s}\big), \qquad a_{i,s} = c_{i,s} + a_0, \qquad b_{i,s} = N_{s,M} + b_0$$

$$\hat{r}_{i,s} = \frac{a_{i,s}}{b_{i,s}}\ \text{(ppm)}$$

**Log-normalization (van Heuven et al., 2014 Zipf scale = `log10` per billion):**
$$z_{i,s} = \log_{10}(\hat{r}_{i,s}) + 3.0$$

**95% credible interval on the Zipf scale:**
- **Production requirement:** Compute **exact Gamma posterior quantiles** (via regularized incomplete gamma inverse, or high-accuracy Monte Carlo when paired with Dirichlet sense shares):
  $$z_{i,s}^{\text{lo}} = \log_{10}\!\big(F^{-1}_{\text{Gamma}}(0.025;\ a_{i,s},\ b_{i,s})\big) + 3.0, \qquad z_{i,s}^{\text{hi}} = \log_{10}\!\big(F^{-1}_{\text{Gamma}}(0.975;\ a_{i,s},\ b_{i,s})\big) + 3.0$$
  *(Note: exact quantiles are strongly asymmetric when $a_{i,s} < 10$; e.g., for $c = 0, a_0 = 0.5, b = 3.4$, $2br \sim \chi^2_1$ gives exact 95% Zipf CI `[-0.84, 2.75]`, whereas the symmetric delta method `z ± 1.96 / (sqrt(a) ln 10)` gives `[0.96, 3.37]` and overstates the lower bound. Use the delta method only as a sanity check when $a_{i,s} \ge 10$.)*

**Within-source scaling to `[0, 1]`:**
$$z^{\text{norm}}_{i,s} = \operatorname{clip}\!\left(\frac{z_{i,s} - z_{\min}}{z_{\max} - z_{\min}},\ 0,\ 1\right), \qquad z_{\min} = 1.0,\ z_{\max} = 7.0\ [\text{prov}]$$

*(Cross-check: compute within-source empirical CDF quantile scaling `q_{i,s} ∈ [0, 1]` in parallel during sensitivity audits to confirm fixed `[1.0, 7.0]` Zipf bounds do not distort relative scaling between CEJC and BCCWJ.)*

---

## 4. Speaker, Setting & Genre Dispersion

Raw frequency over-ranks topic-specific words (e.g., a medical term repeated 80 times in 1 conversation) and single-speaker catchphrases.

### 4.1 Corpus Partitions

- **CEJC (spoken):** Compute dispersion across **two** axes:
  1. `speaker` (`1,675` participants, catching single-speaker idiosyncrasies), and
  2. `setting_x_conversation` (`577` conversations grouped by situational setting, catching topic spikes).
  Combine via geometric mean: $\hat{E}_{\text{eff}} = \sqrt{\hat{E}_{\text{speaker}} \cdot \hat{E}_{\text{setting}}}$.
- **BCCWJ (written):** Compute dispersion across:
  1. `register` (subcorpora: books, magazines, newspapers, white papers, blogs, forums, textbooks, legal), and
  2. `sample` (individual text samples).
  Combine via $\hat{E}_{\text{eff}} = \sqrt{\hat{E}_{\text{register}} \cdot \hat{E}_{\text{sample}}}$.

### 4.2 Formula: Lijffijt–Gries `DP_norm` + Small-Count Shrinkage

Given $P$ corpus parts with token-size proportions $s_k = N_k / N$ ($\sum_{k=1}^P s_k = 1$, $s_k > 0$) and observed counts $v_k$ ($f = \sum_{k=1}^P v_k$):

$$\text{DP} = \frac{1}{2} \sum_{k=1}^P \left|\frac{v_k}{f} - s_k\right|, \qquad \text{DP}_{\text{norm}} = \frac{\text{DP}}{1 - \min_k s_k} \in [0, 1]$$

Convert from clumping (`0` = perfectly even, `1` = concentrated in smallest part) to **evenness** $E_{\text{norm}} = 1 - \text{DP}_{\text{norm}} \in [0, 1]$, then apply **small-count shrinkage** toward stratum prior $E_0 = 0.60$ with pseudo-count $m_d = 10.0\ [\text{prov}]$ (fixing the hapax trap):

$$\hat{E}_{i,s} = \begin{cases} E_0 & \text{if } f = 0 \\ \dfrac{f \cdot E_{\text{norm}} + m_d \cdot E_0}{f + m_d} & \text{if } f \ge 1 \end{cases}$$

**Dispersion-adjusted within-source score** (with starter weight $\beta_d = 0.50\ [\text{prov}]$ so zero dispersion halves — rather than annihilates — a genuinely high-frequency domain term):

$$x_{i,s} = z^{\text{norm}}_{i,s} \cdot \big(1 - \beta_d + \beta_d \cdot \hat{E}_{\text{eff},i,s}\big)$$

*(Secondary diagnostics logged in provenance, not replacing `DP_norm`: **contextual diversity** $\text{CD} = |\{k : v_k \ge 1\}| / P$ and **Gries `KL_div`** to verify robustness against frequency-dispersion correlation.)*

### 4.3 Worked Dispersion Examples (`symbolic_fixture`)

4 unequal corpus parts $s = [0.40, 0.30, 0.20, 0.10]$ ($\min_k s_k = 0.10$, denominator $1 - 0.10 = 0.90$), $E_0 = 0.60, m_d = 10.0$ (computed via `scratch/learning/compute_numbers.py`):

| Profile (`symbolic_fixture`) | Counts $v$ | $f$ | `DP_norm` | Shrunk $\hat{E}$ | Effect |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `even_core` | `[400, 300, 200, 100]` | `1,000` | `0.0000` | `0.9960` | Essentially unpenalized |
| `spiky_topic` | `[0, 0, 10, 990]` | `1,000` | `0.9889` | `0.0169` | Strong penalty (~`0.51×` multiplier at $\beta_d = 0.5$) |
| `moderate` | `[50, 30, 15, 5]` | `100` | `0.1111` | `0.8626` | Mild adjustment |
| `tiny_f2_smallest` | `[0, 0, 0, 2]` | `2` | `1.0000` | `0.5000` | Shrunk toward prior — avoids crushing a rare item |
| `tiny_f2_largest` | `[2, 0, 0, 0]` | `2` | `0.6667` | `0.5556` | Small asymmetry attenuated by shrinkage |
| `zero_obs` | `[0, 0, 0, 0]` | `0` | `None` | `0.6000` | Prior fallback (wide rate CI flags missingness) |

---

## 5. Disambiguated Grammar Construction Counts per Opportunity

**Hard rule:** Raw particle/morpheme string frequency (e.g., counting every occurrence of `に`, `で`, `を`, `は`, `が`, `て`, `と`) is **forbidden** as a grammar LP frequency.

### 5.1 Opportunity Envelope & Dual Grammar Metrics

Every grammar LP $g$ defines two deterministic predicates over a pinned dependency/morphological parse (e.g., UD-Japanese + UniDic):
- **Opportunity predicate $O_g$** (*envelope of variation*): clauses/contexts where the target grammatical choice is structurally eligible (count $M_g$). Examples: passive-marked clauses for `に (passive agent)`; receiving/transfer-verb clauses for `に (source)`; matrix finite clauses with overt/zero subject for `は` vs `が`; epistemic/obligation clauses for modal auxiliaries.
- **Realization predicate $R_g \subseteq O_g$**: contexts inside $O_g$ where the target construction actually realizes (count $c_g$, supporting discontinuous spans).

Compute and store **both** complementary metrics:
1. **Conditional rate per opportunity:** $p_g = c_g / M_g$ with **95% Wilson score interval** (used for contrast-pair weighting, e.g., how often passive clauses express an overt `に` agent vs zero-agent):
   $$\text{CI}_{\text{Wilson}} = \frac{p_g + \frac{z^2}{2M_g} \pm z\sqrt{\frac{p_g(1-p_g)}{M_g} + \frac{z^2}{4M_g^2}}}{1 + \frac{z^2}{M_g}}, \qquad z = 1.96$$
   *(Plus cluster-bootstrap CI over conversation/sample IDs whenever intra-document correlation is elevated.)*
2. **Absolute incidence per 1,000 clauses (and per million SUW):** $\lambda_g = 1000 \cdot c_g / N_{\text{clauses}}$ (and `r_g = c_g / N_{s,M}` fed through the §3 Gamma-Poisson Zipf pipeline) — used to place grammar LPs on the **same cross-kind utility scale** as lexical LPs so a 90%-rate construction inside a 1-in-50,000 clause type cannot outrank a 10%-rate construction inside every 2nd clause.

### 5.2 Audited Precision / Recall & Detector-Error Adjustment

Automated grammar detectors make systematic parsing errors (especially on spoken ellipsis in CEJC). Before using detector output $c_{\text{det}}$ for LP $g$:

1. **Stratified human audit** (against BCCWJ-Core / CEJC annotated slice, never the detector author): sample $n_+ \ge 100$ predicted positives (`R_g = 1`) and $n_- \ge 200$ predicted negatives *inside* $O_g$ (`O_g = 1, R_g = 0`) `[prov]` (or all available when fewer exist).
2. Compute audited precision $\hat{P}_g = \text{TP} / n_+$ and recall $\hat{R}_g$ (using stratified Horvitz-Thompson weighting over predicted positives and negatives inside $O_g$).
3. **Bias-adjusted count estimator:**
   $$\hat{c}_g = \operatorname{clip}\!\left(c_{\text{det}} \cdot \frac{\hat{P}_g}{\hat{R}_g},\ 0,\ M_g\right)$$
   with uncertainty from the audit sample propagated via bootstrap (`2,000` draws) into `ci_lo, ci_hi` (and `p_g` CI).
   *Example (`symbolic_fixture`):* $c_{\text{det}} = 180, \hat{P}_g = 0.78, \hat{R}_g = 0.85 \implies \hat{c}_g = 180 \times (0.78 / 0.85) = \mathbf{165.2}$ (factor `0.918`).
4. **Confidence gate (`[prov]`):** If $\hat{P}_g < 0.80$ or $\hat{R}_g < 0.70$, set `audit_tier = "low_confidence"`, widen the utility interval, and flag the detector for rule/UD refinement or manual annotation.

### 5.3 Worked Contrast: Raw Particle vs. Disambiguated Opportunity (`symbolic_fixture`)

*(Computed via `scratch/learning/compute_numbers.py` — illustrative numbers only, NOT real corpus counts.)*

| Candidate (`symbolic_fixture`) | Count / Opportunity | Rate | 95% Wilson CI | Status |
| :--- | ---: | ---: | :--- | :--- |
| Raw `に` string *(FORBIDDEN)* | `48,000 / 1,000,000` (all SUW) | `0.0480` | `[0.0476, 0.0484]` | **Invalid** — collapses unrelated functions |
| `ni_passive_agent` | `142 / 1,850` (passive clauses) | `0.0768` | `[0.0655, 0.0898]` | Valid conditional rate |
| `ni_source_transfer` | `38 / 920` (receiving/transfer verbs) | `0.0413` | `[0.0302, 0.0562]` | Valid conditional rate |
| `ni_rare_idiom_cxn` | `3 / 240` (audit-eligible clauses) | `0.0125` | `[0.0043, 0.0361]` | Valid — wide CI flags sparsity |

---

## 6. Spoken:Written Blend, `70:30` Sensitivity Grid & Final Utility

### 6.1 Blend Formula & Written-Register Preservation

$$x_{\text{blend}}(i;\ w_s) = w_s \cdot x_{i,\text{spoken}} + (1 - w_s) \cdot x_{i,\text{written}}$$

with provisional baseline **`w_s = 0.70`** (`70%` spoken CEJC : `30%` written BCCWJ).

- **Structural-zero protection for written/formal LPs:** If an LP's `register_profile` contains **only** `written | formal | kenjougo | sonkeigo` and $c_{i,\text{CEJC}} = 0$, tag `spoken_structural_zero = true`, store `u_written_only = x_{i,written}` alongside `u_blend`, and keep the full wide CEJC credible interval (so downstream policy and audits see that the LP is written-domain, not "useless").
- **Single-source degraded mode (pre-clearance):** If only one source is licensed/ingested, record `source_weights = { bccwj: 1.0, cejc: 0.0 }` (or vice versa) with `blend_status = "single_source_provisional"` — never fabricate the missing source's numbers.

### 6.2 Mandatory 7-Point Sensitivity Grid & Worked Example (`symbolic_fixture`)

Every edition build MUST compute and report all 7 blends: **`50:50`, `60:40`, `70:30` (default), `80:20`, `85:15`**, plus boundary checks **`0:100`** (written-only) and **`100:0`** (spoken-only).

*Worked example (`symbolic_fixture`, $N_s = 2.4\text{M}$, $N_w = 104.3\text{M}$, $r_0 = 0.5\text{ ppm}$, $M_0 = 1.0\text{M}$, $\beta_d = 0.5$; delta-method 95% CIs shown — see §3 note on exact Gamma asymmetry for $c = 0$):*

| LP (`symbolic_fixture`) | $c_s / c_w$ | $z_s$ (95% CI, delta) | $z_w$ (95% CI, delta) | $x_s$ | $x_w$ | `50:50` | `60:40` | **`70:30`** | `80:20` | `85:15` | `0:100` | `100:0` |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LP_CORE_BALANCED` | `900 / 42,000` | `5.42 [5.39, 5.45]` | `5.60 [5.60, 5.60]` | `0.708` | `0.744` | `0.726` | `0.722` | **`0.719`** | `0.715` | `0.713` | `0.744` | `0.708` |
| `LP_SPOKEN_EVERYDAY` | `1,800 / 2,500` | `5.72 [5.70, 5.74]` | `4.38 [4.36, 4.39]` | `0.748` | `0.484` | `0.616` | `0.642` | **`0.669`** | `0.695` | `0.708` | `0.484` | `0.748` |
| `LP_WRITTEN_N1` | `0 / 6,200` | `2.17 [0.96, 3.37]`* | `4.77 [4.76, 4.78]` | `0.156` | `0.565` | `0.361` | `0.320` | **`0.279`** | `0.238` | `0.217` | `0.565` | `0.156` |
| `LP_RARE_TAIL` (`K=3`) | `1 / 35` | `2.64 [1.95, 3.34]`* | `2.53 [2.38, 2.67]` | `0.214` | `0.206` | `0.210` | `0.211` | **`0.212`** | `0.212` | `0.213` | `0.206` | `0.214` |

*\*At $c_s \in \{0, 1\}$, production MUST use exact Gamma quantiles (e.g., `LP_WRITTEN_N1` exact $z_s$ CI is `[-0.84, 2.75]`). Note the **rank flip** at `100:0`: `LP_RARE_TAIL` (`0.214`) passes `LP_WRITTEN_N1` (`0.156`) despite `0` vs `6,200` written hits — and at `0:100`, `LP_WRITTEN_N1` (`0.565`) passes `LP_SPOKEN_EVERYDAY` (`0.484`). Across the interior `50:50..85:15` grid, rank order is stable.*

**Required sensitivity diagnostics on the full edition:**
- Pairwise **Kendall's $\tau$** and **Spearman's $\rho$** across all 21 grid pairs.
- **Top-$K$ Jaccard overlap** for $K \in \{100, 500, 2000, 5000\}$ vs `70:30`.
- Per-LP **rank volatility** (`max_rank - min_rank` across `50:50..85:15`).
- **External benchmark alignment:** Token/construction coverage of held-out JF Standard / Irodori Can-Do conversational task transcripts, held-out CEJC conversation slices, and held-out BCCWJ slices as a function of cumulative utility-ranked LP budget (`top 500`, `1,000`, `2,500`, `5,000`). Choose final frozen $w_s$ (before edition ratification) by jointly inspecting interior stability and held-out conversational coverage.

### 6.3 Final `u_freq`, Uncertainty Interval & No-Cutoff Floor

$$u_{\text{freq}}(i) = \max\!\big(u_{\min},\ x_{\text{blend}}(i;\ w_s^*)\big), \qquad u_{\min} = 0.01\ [\text{prov}]$$

- Propagate uncertainty (`ci_lo`, `ci_hi`) via `2,000`-draw fixed-seed Monte Carlo combining: (a) Gamma posterior rate per source, (b) Dirichlet sense share (§2.3) or audited precision/recall (§5.2), and (c) bootstrap dispersion variance.
- **No double-counting invariant:** `u_freq` does **not** include prerequisite fan-out; `srs-scheduler.md` §5.1 computes `Unlock(s)` dynamically from the AND/OR graph and adds `γ_u · Unlock(s)` once.
- **Tier assignment (Scorecard Row 3):** Partition `V` deterministically by `u_freq` quantiles into `core` (top `15%`), `mid` (`15–55%`), `low` (`55–80%`), and `rare_tail` (bottom `20%`), plus `idiom_collocation` tagged by `LP.kind` `[prov]`. **Zero LPs are dropped.**

### 6.4 Derived `lp_utility` Artifact Schema (`kotogram-lp-utility/v1`)

```json
{
  "schema": "kotogram-lp-utility/v1",
  "lp_id": "lp_symbolic_001",
  "lp_kind": "lexeme_sense",
  "edition": "unratified",
  "alignment_unit": "suw",
  "sense_k": 3,
  "sense_prior": "uniform_untagged",
  "audit_tier": "needs_sense_audit",
  "sources": {
    "cejc": { "digest": null, "weight": 0.70, "count": 1, "zipf": 2.64, "evenness": 0.56, "x": 0.214, "structural_zero": false },
    "bccwj": { "digest": null, "weight": 0.30, "count": 35, "zipf": 2.53, "evenness": 0.62, "x": 0.206, "structural_zero": false }
  },
  "u_freq": 0.212,
  "u_freq_ci_lo": 0.041,
  "u_freq_ci_hi": 0.268,
  "u_written_only": 0.206,
  "tier": "rare_tail",
  "rank_volatility_50_85": 0,
  "symbolic_fixture": true
}
```

---

## 7. Known Biases & Mitigations

- **Publication-era skew (BCCWJ):** BCCWJ samples predominantly 1971–2005 (books/magazines/newspapers/web up to ~2008), under-representing post-2010 vocabulary (smartphones, modern work/online terms). Mitigate via explicit Expansion Register tracking and JF Standard / Irodori audits.
- **Demographic skew (CEJC):** Balanced across adult speakers; under-represents children's speech and specialized workplace jargon.
- **Orthographic / IME drift:** Written web/chat Japanese uses kana more often than edited print; folding `keb`/`reb` by `(ent_seq, lForm)` prevents splitting counts across kanji vs kana spellings.
- **Learner-goal heterogeneity:** A learner prioritizing reading newspapers would prefer `30:70`, not `70:30`. Keep `70:30` as the single **ratified default ranking** for the edition and Row 8 evaluation; optional learner-facing weighting presets may reorder study later **without** changing the ratified edition denominator `G ∪ V`.

---

## 8. Reproducibility & Automated Verification Checklist

1. **Pinned digests:** Pipeline records exact SHA-256 digests of CEJC extract, BCCWJ extract, UniDic dictionary, JMdict XML, UD parse, audit label tables, and PRNG seed; zero raw corpus text is written into MIT-tracked files.
2. **Unit tests:**
   - `dp_norm_bounds`: `0 <= DP_norm <= 1` for arbitrary unequal `s_k` (including `min(s_k) = 0.001`); Table §4.3 matches within `1e-4`.
   - `eb_monotonicity`: For fixed `N`, higher count `c` strictly increases `r_hat` and `z`; larger `N` at equal `c/N` strictly narrows `[ci_lo, ci_hi]`.
   - `gamma_exact_quantiles`: For `c = 0`, `z_lo < z < z_hi` is strictly asymmetric (not negative-rate, no `NaN`/`-Inf`).
   - `grammar_opportunity_guard`: Rejects any grammar LP missing `opportunity_predicate` or with `raw_particle_count = true`.
   - `sensitivity_grid_complete`: All 7 blends emit valid scores, `u_freq >= u_min`, and `0` LPs dropped from `G ∪ V`.
   - `no_raw_text_in_artifact`: Schema check rejects any field containing raw corpus sentence strings.
