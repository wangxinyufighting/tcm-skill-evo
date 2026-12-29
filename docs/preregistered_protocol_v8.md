# Pre-Registered Research Protocol (v8.8 — Pre-Unseal Lock: Single Primary Estimator, Patient-Cluster Isolation & True Label-Driven Evolution Gain)

> **Status**: FROZEN (`v8.8`, 2026-12-29, strictly BEFORE unsealing any Blind Test split): locks (1) **`Fixed-Milestone e-BH`** (and zero-frequency-leak alphabetical `alpha` order on `TCM-SD`) as the **sole primary release estimator** for the 8-contrast joint Holm-Bonferroni + 10,000-resample cluster bootstrap family (while `Online e-LOND` exclusively tracks streaming learning curves); (2) **`True Label-Driven Evolution Gain = Score(Real) - Score(Permuted-Null)`** as a mandatory de-placebo diagnostic alongside `ACE(t=0)` and `ACE(Permuted-Null)`; (3) strict patient-level `cluster_id` isolation (`pat_{query_id}`) and full screening/contrast cluster union in `TREC CT`; (4) top-level `mandatory_expert_overrides` passthrough for `source="expert_override"` hot-edits across all domains; and (5) updated `LEDGAR` positioning (`M=100` cold-start crossover `N=50..500 > RAG` + anti-bloat control + 100% hot-edit governance). Built atop `v8.7` Grid-Mixture Betting e-Process (Waudby-Smith & Ramdas 2024, *JRSS-B*, $\Lambda = (0.15, 0.30, 0.50, 0.75, 1.05, 1.40)$), exact $\mathcal{F}_{t-1}$ `prior_smooth=0.0`, `w_max=500`, and `flat_futility_j=20, e<0.80`.  
> **Core Thesis (Single Root Moat)**:  
> *By grounding reflective memory in an external public domain specification $\mathcal{S}_\mathcal{D}$, we convert the unobservable credit-assignment problem of self-evolving LLM agents into an atomic, supervised, sequentially testable problem — yielding exact/structured fault localization, cross-task anytime-valid statistical gating (`Betting e-Process + e-LOND`), and zero-shot compositional transfer across unseen combinations, while keeping every Skill SOP human-expert readable, counterfactually faithful, and locally hot-editable.*

---

## 0. Sealed Blind Test Sets (ZERO Peeking Invariant)

The following held-out evaluation splits **MUST NEVER be opened, inspected, tuned on, or leaked into prompts, reflection, gating, or calibration** during development:
1. **`TCM-SD`**: `data/external/ZY-BERT/test.json` AND the disjoint `test_unseen` syndrome partition (`25` unseen syndromes strictly disjoint from `dev_unseen`'s `25` unseen syndromes).
2. **`MedCalc-Bench-v1.2`**: `data/external/MedCalc-Bench-v1.2/test_data_11_18_final.csv` (`N=1,100`, 55 calculators).
3. **`LEDGAR`**: `data/external/LexGLUE/ledgar/test.parquet` (`N=10,000`, 100 contract clause classes).
4. **`ACE` Home Turf (`FiNER` / `Formula`)**: official `test` split (from `ace-agent/ace` / public Finer-139 XBRL release).
5. **`TREC Clinical Trials` (Primary #2 per §5; MedCalc in Appendix)**: official 2022 evaluation topics (`2022_processed.parquet`).
6. **`Stanford ContractNLI` (Main Legal Compliance Benchmark #5)**: official `data/external/ContractNLI/test.json` (`123` strictly disjoint NDAs, `2,091` pairs).
7. **`PTM` (Appendix)**: locked blind `test` (`desc_dup=False`).

---

## 1. Research Question, Unified Claim & Scope Boundaries

### 1.1 Primary Research Question
In high-stakes professional domains (medicine, law, finance), how can a **frozen-weight LLM** continually accumulate **human-expert-readable, counterfactually faithful, locally hot-editable Skill SOPs** from an online data stream, outperforming retrieval memory (`Case-RAG`) and monolithic reflective memory (`ACE`, `AutoManual`, `GEPA`) under low-sample cold start, compositional transfer, and distribution shift?

### 1.2 Unified Cross-Domain Claim: Three-Tier Skill–RAG Relationship (Crossover + Governance + Orthogonality)
We do **not** claim pure Skill libraries outperform `Case-RAG` in every regime. Instead, we pre-register and empirically characterize a clean three-tier relationship across benchmarks and sample sizes $N$ (with identical $N$ available to every method):
1. **Regimes Where Pure Evolved Skill Clearly Outperforms RAG** (low-$N$ cold-start, compositional zero-shot transfer such as `TCM-SD` GZSL unseen syndromes & `MedCalc` cross-calculator variables, `Hard No-Label-Cue` contract boundaries, and cross-disease OOD shift): **Pure Evolved Modular Skill Library** (evaluated standalone without a RAG router crutch) outperforms `Case-RAG`, `Seed-only`, supervised shortcut learners (`SGD`/`DAP`), and monolithic/reflective baselines (`ACE`, `GEPA`, `HtT`).
2. **Regimes Where Pure Skill Matches / Trails Large-$N$ IID RAG While Retaining Irreplaceable Governance** (`PTM` full corpus, `TCM-SD` Seen IID, `LEDGAR` $N \ge 10\text{k}$): `Case-RAG` and supervised models catch up or surpass pure Skill accuracy; even there, the Skill SOP library retains three governance capabilities that retrieval/weights lack:
   - **Construction property (proven guarantee)**: 100% non-routed prompt byte-identity under content hot-edits via frozen routing keys;
   - **Measured empirical properties**: counterfactual rule faithfulness (flip/ablation impact) and human-expert verification/1-line hot-edit obedience;
   - **Encoded-scope guarantee**: 0% hard violations on deterministically encoded safety/compliance guards.
3. **Orthogonal Compatibility With RAG (`Skill + RAG + Control-over-RAG`)**: Skill SOPs are complementary to retrieval rather than mutually exclusive; optional hybrid upper-bound rows verify that combining modular Skill SOPs with retrieved precedents + conflict arbitration preserves both high IID accuracy and hot-edit governance.

### 1.3 Generality Contract
- **No dataset-specific evolution code**: Given an external public specification $\mathcal{S}_\mathcal{D}$, **the exact same evolution loop, operators, statistical gate, and frozen hyperparameters (§2.4)** run unchanged across all 4 main benchmarks.
- Any custom mapping not verbatim from a public standard is explicitly tagged `custom_adapter` in §3.1 and reported transparently.
- Combiners (set matching, Python formula execution, identity multi-class/multi-label) belong to the external specification $\mathcal{S}_\mathcal{D}$, **not** the learning algorithm; our evolution method operates strictly on the Skill SOP layer.

---

## 2. Online Sequential Statistical Gate: Prospective Betting e-Process + e-LOND

> **Why batch BH-FDR / LORD / SAFFRON are invalid here**: Streaming rule proposals induce optional stopping, data-dependent hypothesis generation, and **arbitrary dependence** across concurrently tested candidate rules that share incoming stream cases. Batch BH-FDR violates optional stopping; p-value LORD/SAFFRON require independence or PRDS.

### 2.1 Temporal Isolation & Sample Reuse (No Fixed Validation Buffer Exhaustion)
Let the prequential stream arrive as $(x_1, y_1), (x_2, y_2), \dots, (x_T, y_T)$ (with 3 random stream-order seeds for IID splits; chronological/OOD stream preserved for drift splits):
1. **Strict Past-Only Proposal ($t \le t_r$)**: Candidate rule $r$ proposed for Skill $s_k$ at stream step $t_r$ **may ONLY use past revealed cases with $t \le t_r$** (attributed failures, contrast positives, and cheap past-only pre-screening). Past-only pre-screening is exploratory and does NOT consume testing $\alpha$-wealth.
2. **Strict Prospective Future Testing ($t > t_r$)**: Rule $r$ is tested **exclusively on newly arriving cases $x_t$ with $t > t_r$** that fall within the trigger scope of Skill $s_k$ (and match $r$'s trigger condition).
3. **Unlimited Forward Reuse Without Leakage**: Any arriving case $(x_t, y_t)$ can simultaneously serve as: (a) a prospective test point for all active candidate rules proposed at $t_r < t$ whose scope it triggers, and (b) future proposal material for rules proposed at $t_{r'} \ge t$. Conditional validity holds by construction because proposal $r$ is $\mathcal{F}_{t_r}$-measurable and evaluated strictly on $\mathcal{F}_{t-1} \to (x_t, y_t)$ for $t > t_r$.
   - *Programmatic invariant*: `ProspectiveGate.observe()` raises `ValueError` if `case_step <= rule.proposed_at_step` or if `case_id` / `cluster_id` overlaps `rule.proposal_case_ids` / `rule.proposal_cluster_ids`.

### 2.2 Per-Rule Anytime-Valid Betting e-Process (Waudby-Smith & Ramdas, JRSS-B)
For each active candidate rule $r$ and each prospectively arriving triggered case $x_t$ ($t > t_r$), perform deterministic paired evaluation at temperature $T=0$:
$$D_{r,t} = \mathbb{I}[\text{Correct}(\mathcal{L}_{t-1} \cup \{r\}, x_t)] - \mathbb{I}[\text{Correct}(\mathcal{L}_{t-1}, x_t)] \in \{-1, 0, +1\}.$$
Note: For atomic-factor benchmarks (`TCM-SD`, `MedCalc`), $D_{r,t}$ is measured directly on the **atomic skill accuracy** for $s_k$ (pooled across all arriving tasks/syndromes/calculators sharing $s_k$ to amplify statistical power) AND requires non-negative end-to-end compatibility.

- **Conditional Null Hypothesis** (accommodates non-stationary evolving library $\mathcal{L}_{t-1}$):
  $$H_{0,r}:\quad \forall t > t_r,\quad \mathbb{E}[D_{r,t} \mid \mathcal{F}_{t-1}] \le \delta_0,$$
  where $\delta_0 \ge 0$ is the pre-registered minimum meaningful effect size.
- **Rescaled Bounded Variable**: Map $D_{r,t} \in [-1, 1]$ to $X_{r,t} = \frac{D_{r,t} + 1}{2} \in [0, 1]$, with null boundary $m_0 = \frac{\delta_0 + 1}{2} \in [0.5, 1)$. Under $H_{0,r}$, $\mathbb{E}[X_{r,t} - m_0 \mid \mathcal{F}_{t-1}] \le 0$.
- **Prevalence-Balanced Paired Gain for Imbalanced Binary Skills (`balanced_binary_gain`)**:
  For binary skills with class imbalance ($p_1 \ne 0.5$), raw 0/1 accuracy breaks permutation invariance ($\mathbb{E}[D_t \mid Y \perp X] = (1 - 2p_1)P(\text{flip } 1\to 0) > 0$, allowing trivial majority-class suppression rules to pass permuted-null streams). We weight flips on $y=1$ by $w_+ = 1/(2\hat{p}_{1,t-1})$ and flips on $y=0$ by $w_- = 1/(2(1-\hat{p}_{1,t-1}))$ (normalized by $\max(w_+, w_-)$ so $D_t^{\text{bal}} \in [-1, 1]$), using strictly $\mathcal{F}_{t-1}$-measurable Jeffreys-smoothed prevalence $\hat{p}_{1,t-1} = (0.5 + \sum_{s<t} y_s)/(1 + t - 1)$, guaranteeing $\mathbb{E}[D_t^{\text{bal}} \mid Y \perp X] \equiv 0$.
- **Exact Grid-Mixture Discordant-Pair Betting Supermartingale (`discordant_only=True`, $\delta_0 = 0$)**:
  Initialize a uniform mixture over fixed betting grid $\Lambda = (0.15, 0.30, 0.50, 0.75, 1.05, 1.40)$ with $E_{r,0}^{(\lambda)} = 1$ for each $\lambda \in \Lambda$. On each triggered arrival $t > t_r$:
  $$E_{r,t}^{(\lambda)} = E_{r,t-1}^{(\lambda)} \cdot \left(1 + \lambda \cdot \frac{D_{r,t}}{2}\right), \qquad E_{r,t} = \frac{1}{|\Lambda|} \sum_{\lambda \in \Lambda} E_{r,t}^{(\lambda)}.$$
  Because every component $E_{r,t}^{(\lambda)}$ is an exact nonnegative supermartingale under $H_{0,r}$ (with $\lambda \cdot \frac{D_{r,t}}{2} \ge -0.70 > -1$), their uniform convex combination $E_{r,t}$ is an exact anytime-valid e-process (Waudby-Smith & Ramdas 2024, *JRSS-B*) that is 100% arrival-order invariant, immune to single-loss Kelly over-betting crashes, and achieves `2.5–3.3×` higher power at lower null exceedance (`4.6%` vs `5.1%` at $e \ge 10$, `1.2%` vs `1.6%` at $e \ge 31.5$ over 1,000 Monte Carlo null trials). For imbalanced multi-class tasks (`chance_corrected_paired_gain`), we compute the exact $\mathcal{F}_{t-1}$ empirical marginal (`prior_smooth=0.0`, uniform only at $t=0$) so $\mathbb{E}[D_t^{\text{cc}} \mid \mathcal{F}_{t-1}, Y \perp X] \equiv 0$.

### 2.3 Arbitrary-Dependence Online FDR Control: e-LOND (Xu & Ramdas, arXiv:2311.06412)
Because concurrent rules share stream cases, we use **e-LOND** (valid under **arbitrary unknown dependence** across all hypotheses):
- Assign each proposed hypothesis $r = 1, 2, \dots$ at proposal time $t_r$ a fixed nonnegative weight $\gamma_r$ satisfying $\sum_{r=1}^{\infty} \gamma_r \le 1$:
  $$\gamma_r = \frac{C}{(r + 1) \cdot (\log_2(r + 2))^2}, \qquad C = \left(\sum_{m=1}^{\infty} \frac{1}{(m+1)(\log_2(m+2))^2}\right)^{-1} \approx 1.5933.$$
- Let $R(t)$ be the number of rules accepted strictly prior to decision time $t$. Under e-LOND at target online FDR $\alpha$:
  $$\text{Reject } H_{0,r} \text{ (ACCEPT rule } r\text{)} \iff E_{r,j} \ge \frac{1}{\alpha \cdot \gamma_r \cdot (R(t) + 1)}.$$
  *(Conservative fixed-threshold variant $E_{r,j} \ge 1/(\alpha \gamma_r)$ controls FWER $\le \alpha$; standard e-LOND $1 / (\alpha \gamma_r (R(t)+1))$ provably controls online $\text{FDR} \le \alpha$ under arbitrary dependence and asynchronous completion [Xu & Ramdas, Theorem 1].)*
- **Stopping Rules (All Pre-Registered)**:
  1. **Accept**: $E_{r,j} \ge \frac{1}{\alpha \cdot \gamma_r \cdot (R(t) + 1)}$ and $j \ge j_{\min}$ (`j_min = 6`, preventing degenerate 1-step spikes).
  2. **Abandon (Horizon)**: $n_{\text{obs}} \ge W_{\max}$ (`W_max = 500`) without crossing accept threshold.
  3. **Harmful / Flat Futility Early Stop** (stopping without rejecting $H_0$ strictly preserves Type-I / FDR validity while capping paired LLM cost): abandon if ($j_{\text{disc}} \ge 6$ and $E_{r,j} \le e_{\min} = 0.15$) OR ($j_{\text{disc}} \ge 20$ and $E_{r,j} < 0.80$).
- **Harmful-Direction Reverse e-Process (Online Pruning / Revocation)**:
  Every accepted rule $r^*$ automatically spawns a background monitoring e-process testing the reverse null $H^{\text{rev}}_{0,r^*}: \mathbb{E}[D_{r^*,t} \mid \mathcal{F}_{t-1}] \ge 0$ using $X^{\text{rev}} = (1 - D_{r^*,t}) / 2$ against $m_0^{\text{rev}} = 0.5$. If $E^{\text{rev}}_{r^*,j} \ge 1 / \alpha_{\text{prune}}$ (`alpha_prune = 0.05`), rule $r^*$ is revoked/pruned. Any merged or rewritten rule enters as a **brand-new hypothesis** with fresh $E_{r',0} = 1$ (never inheriting old e-values).
- **Human Expert Hot-Edits**: Bypass the statistical gate (recorded explicitly as `source="expert_override"` with audit timestamp) and are evaluated separately on obedience and non-routed locality.

### 2.4 Frozen Cross-Dataset Hyperparameters (ZERO Per-Dataset Tuning!)
| Parameter | Frozen Value | Role |
|---|---:|---|
| Target online FDR $\alpha$ | `0.10` | Global e-LOND FDR cap (arbitrary dependence) |
| Minimum meaningful effect $\delta_0$ | `0.00` | Conditional null margin ($m_0 = 0.50$; calibrated for sparse $\Delta=+10\text{pp}$ power) |
| Betting clip $c$ | `0.80` | Monte Carlo sweet spot (keeps martingale factor $\ge 0.20 > 0$) |
| Prior variance $\sigma_0^2$ | `0.05` | Monte Carlo sweet spot for sparse discordant flips $D_t \in [-1, 1]$ |
| Discordant-only Kelly mode | `True` | Skips zero-diff dilution when $\delta_0=0$; exact supermartingale preserved |
| Trigger proposal batch $k$ | `5` | Min attributed errors before triggering `Best-of-K` past-only reflection |
| Max concurrent candidates per skill $K$ | `2` | Bounds per-skill paired evaluation |
| Max concurrent candidates globally $K_{\text{global}}$ | `5` | Deadlock-free global concurrency cap with $\mathcal{F}_t$-measurable priority scheduling |
| Max prospective window $W_{\max}$ | `500` | Safety budget ceiling (total seen cases) preventing infinite token burn on zero-flip zombies |
| Minimum discordant flips $j_{\min}$ | `6` | Min prospective non-zero discordant cases before accept |
| Harmful futility floor $e_{\min}$ | `0.15` | Early-stop harmful candidates after $j_{\text{disc}} \ge 6$ |
| Flat futility cutoff (`j_disc >= 20`) | `e < 0.80` | Measured strictly on **discordant flips `j_eff`** (never kills sparse rules at `n_obs=60`) |
| Fixed-Milestone `e-BH` at $t = T$ | $\alpha = 0.10$ | Wang & Ramdas (2022) arbitrary-dependence FDR release evaluated strictly once at fixed $t = T$ (always reported alongside Online Bundle `e-LOND`) |
| Pruning threshold $\alpha_{\text{prune}}$ | `0.05` | Reverse e-process threshold ($E^{\text{rev}} \ge 20$) |
| Max active rules per Skill SOP $L_{\max}$ | `None` (unbounded) | No arbitrary rule cap; controlled naturally by deduplication/consolidation + reverse e-process pruning + hierarchical `rule_type` Markdown layout |
| Stream order seeds | `42, 1024, 2025` | 3 random permutations for IID / streaming splits |
| **Permuted-Null Pass Criteria** | `emp_FDR <= 0.10` AND `|Δ_deploy| <= 1.5pp` (n.s.) | Full pipeline (propose → e-process → e-LOND → deploy) under label permutation |

*(Sensitivity check in Appendix: `e-LORD` / `e-GAI` / `LORD++` / `SAFFRON` compared against `e-LOND`, explicitly noting their independence/PRDS assumption violation under shared streams.)*

---

## 3. Specification Availability Table & 4 Main Benchmarks (+ Appendix)

### 3.1 Specification Availability & Fault-Localization Transparency Table
| Benchmark | Domain | Public External Spec $\mathcal{S}_\mathcal{D}$ | Mapping $\phi(y)$ & Combiner (Part of $\mathcal{S}_\mathcal{D}$) | Atom-Level Gold Invertibility | Custom Adapter Disclosed |
|---|---|---|---|---|---|
| **1. `TCM-SD`** (`43,180` tr / `5,486` dev) | Modern TCM Inpatient EMR | Official `syndrome_knowledge.json` (`148/148`) + GB/T 16751.2 / Zhu Wenfeng 37 atomic syndrome elements | **Set Composition**: syndrome $y \leftrightarrow$ subset of 37 (Location, Nature) elements; symbolic penalized set-match decoder | **Exact on 92/148 (62.2%)** unique-sig syndromes; **Exact at factor-signature level on 148/148** (23 near-synonym groups disclosed; TCM expert review required on 12 idiomatic syndromes) | Lexicon regex parser mapping 148 official names $\to$ 37 GB/T elements (audited by TCM clinicians) |
| **2. `MedCalc-Bench-v1.2`** (`10,543` tr; `1,100` test sealed) | Western Clinical Calculation | Verbatim MDCalc formulas (`55` calcs) + `Relevant Entities` schema (`38` shared clinical variables across `50/55` calcs) | **Functional Composition**: Python sandbox formula $y = f_c(z_1, \dots, z_m)$ over extracted atomic variables | **Exact Variable-Level Gold** (`Relevant Entities` + `Ground Truth Explanation` explicitly provide every gold variable value!) | Verbatim formula LCP extraction from disjoint train (`0` hand-written approximations) |
| **2b. `TREC Clinical Trials 2021/2022`** *(Fallback if MedCalc fails §5 gate)* | Western Clinical Eligibility | Official ClinicalTrials.gov inclusion/exclusion criteria + standardized clinical criterion taxonomy (ECOG, age, pregnancy, organ labs, prior therapy) | **Boolean Conjunction**: $\bigwedge_i \text{Incl}_i \land \neg \bigvee_j \text{Excl}_j$ | **Partial Inversion**: Eligible $\Rightarrow$ exact (`all Incl=1, all Excl=0`); Excluded $\Rightarrow$ ambiguous (`at least one Excl=1`, handled via soft credit / eligible-vs-excluded contrast) | Mapping raw criterion text $\to$ ~15 shared clinical criterion skill types (`custom_adapter`) |
| **3. `LEDGAR`** (`60,000` tr / `10,000` val; `10,000` test sealed) | SEC Corporate Contract Law | 100 official SEC EDGAR material contract provision categories & standard legal definitions | **Identity Composition (Control)**: $y = s_k$ ($M=100$ modular routed clause skills; isolates pure evolution + $M=100$ scalability) | **Trivial Exact** (1-to-1 class skill) | Standardized 1-sentence legal seed definitions per SEC category |
| **4. `ACE` Home Turf: `FiNER` (XBRL)** *(+ optional `Formula`)* | Financial Accounting | Official US-GAAP XBRL taxonomy (`139` formal accounting tag definitions) | **Identity / Hierarchical Taxonomy**: numeric span $\to$ US-GAAP XBRL tag | **Exact** (tag-level gold from official `ace-agent/ace` benchmark) | None (verbatim official `ace-agent/ace` task & eval metric) |
| **5. `Stanford ContractNLI`** (`423` tr / `61` dev NDAs; `123` test NDAs sealed) | Corporate NDA Legal Compliance | 17 official ContractNLI (Koreeda & Manning, EMNLP'21) NDA compliance hypotheses | **Modular 17-Hypothesis Legal SOPs**: full untruncated NDA $\times$ hypothesis $\to$ `Entailment / Contradiction / NotMentioned` (contract-disjoint `doc_<id>` clusters) | **Exact 1-to-1** (exact hypothesis-level attribution, zero routing error) | None (verbatim official 17 ContractNLI hypotheses) |
| **Appendix: `PTM`** (`33,765` classical formulas) | Classical TCM Prescribing | Classical pharmacopoeia + 十八反/十九畏 + toxicity/pediatric KB ($\kappa_{\text{spec}} = 0$ for empirical formulas) | Non-compositional empirical prescription (`Case-RAG` right-tail boundary + E1/E4 governance) | N/A (negative boundary + already completed E1/E4) | Completed in v6.4/v6.5 |

### 3.2 Zero-Truncation, Leakage & Reproduction Audits (Mandatory Pre-Run)
1. **Zero Truncation**:
   - `MedCalc`: remove `[:2600]` and `[:1000]` in `src/tcmskill/evo_v7/medcalc.py`; pass 100% full `Patient Note` (`max=11,467` chars).
   - `TCM-SD`: remove `[:380]`, `[:260]`, `[:75]`, `[:55]`; pass 100% full EMR (`max=3,722` chars) and full `Definition` + `Typical_performance`.
   - `LEDGAR`: pass 100% full clause (`max=5,606` chars).
   - `FiNER`: pass 100% full sentence/context per `ace-agent/ace` official protocol.
2. **Leakage Audits**:
   - **`LEDGAR` Lexical Label-Cue Stratification** (already audited at `$0` on `val N=10,000`): `31.8%` contain exact label phrase (`82.9%` contain 5-char stem), **`17.1%` (`n=1,706`) contain ZERO label word/stem** (`Entire Agreements 0/389`, `Compliance With Laws 0/167`, `Applicable Laws 0/69`). Main table MUST report BOTH **Full** and **Hard No-Label-Cue (`n=1,706`)**, and separate **`Seed-only`**, **`Evolved`**, and **`Case-RAG`** curves (`Evolution Gain = Evolved - Seed-only`).
   - **`TCM-SD` Disjoint Unseen Splits**: Partition the 148 syndromes once with fixed seed into strictly disjoint `train_seen` (`98` syndromes) / `dev_unseen` (`25` syndromes, `n >= 300` dev examples) / `test_unseen` (`25` syndromes, sealed) ensuring 100% atomic factor coverage in `train_seen`. Cross-Disease OOD holds out `25%` (`101`) diseases (`lcd_name`) while keeping 100% Seen syndromes.
   - **`ACE` Official Reproduction Gate**: Clone and reproduce `ace-agent/ace` on `FiNER` (matching published protocol) BEFORE running `Ours` on `FiNER`; report any reproduction discrepancy transparently.

### 3.3 Main-Table Hot-Edit & Safety Experiment (Not Appendix-Only!)
Because our RQ promises **local hot-editability & deterministic safety** even at large $N$, we include a **Main-Table Norm-Update Hot-Edit Experiment** on at least one main benchmark (both where feasible):
- **Primary (`LEDGAR` Clause-Definition Hot-Edit)**: Apply 30 controlled single-line legal policy updates (e.g., redefining scope carve-outs or reclassifying a sub-clause between two confusable categories like `Applicable Laws` vs `Governing Laws` or `Indemnification` vs `Limitation of Liability`), measuring: (a) **Target-Slice Edit Obedience**, (b) **Non-Routed Byte-Identity Locality** (`100.00%` by construction), and (c) **Irrelevant-Slice Bleed**, directly compared against `Case-RAG`, `ACE`, and `GEPA`.
- **Clinical Companion (`MedCalc` Guideline Drift — if MedCalc passes §5)**: Hot-edit `CKD-EPI 2009 → 2021` (race-free eGFR formula + deterministic unit guard) in 1 line, measuring obedience, locality across the other 54 calculators (`100%`), and deterministic guard violation rate (`0%`).

---

## 4. Primary Contrasts, Multiplicity Control & Pre-Registered Directional Expectations

### 4.1 Primary Family of Contrasts (Sole Pre-Locked Estimator + Joint Holm-Bonferroni Across 4 Main Benchmarks)
To prevent post-hoc estimator cherry-picking across multiple metrics and $N$-points, we pre-lock:
- **Sole Primary Release Estimator**: **`Fixed-Milestone e-BH` ($\alpha = 0.10$, evaluated strictly once at stream end $t = T$)** — and strictly zero-frequency-leak alphabetical `alpha` order on `TCM-SD` — for all **8 primary contrasts** below (jointly Holm-Bonferroni corrected at family-wise $\alpha_{\text{FWER}} = 0.05$ with `B = 10,000` patient/document cluster-level paired bootstrap resamples across 3 stream seeds). **`Online e-LOND`** is exclusively used for streaming learning curves (and reported transparently in secondary columns; NEVER unioned with `e-BH`).
- **Mandatory De-Placebo Metric**: Every adaptive method (`Ours`, `ACE`, `HtT`, `GEPA`) reports **`True Label-Driven Evolution Gain = Score(Real) - Score(Permuted-Null)`** alongside `t = 0` empty-memory scores, preventing format/verbosity placebo inflation from masquerading as label-driven learning.

| Benchmark | Pre-Registered Primary $N^*$ / Split | Contrast 1 (vs Retrieval / Reflective) | Contrast 2 (True Label-Driven Evolution: Real vs Permuted-Null / Seed) |
|---|---|---|---|
| **1. `TCM-SD`** | GZSL (`Seen + Unseen`, `alpha` order Harmonic Mean `H`) + Cross-Disease OOD | `Ours (Milestone e-BH)` vs `Case-RAG (same N)` on GZSL `H` *(plus secondary vs `All-148`, `ACE`, `HtT`, `GEPA`, and `Ours + RAG` orthogonal fusion)* | `Ours (Milestone e-BH)` vs `Seed / Permuted-Null` on GZSL `H` & Cross-Disease OOD |
| **2. `TREC CT 2021/2022`** *(Primary #2 per §5; `MedCalc-55` in Appendix)* | Unseen Patients & Unseen Trials (`N_stream=720`, Macro-F1) | `Ours (Milestone e-BH)` vs `ACE / HtT / GEPA / Case-RAG (same N)` on Macro-F1 *(plus `Ours + RAG` orthogonal fusion)* | `Ours (Milestone e-BH)` vs `Seed / Permuted-Null` on Macro-F1 |
| **3. `LEDGAR`** | Low-$N$ Cold Start (`N=50..500`, Full Macro-F1) & Anti-Bloat (`N=1,600`) + 1-Line Hot-Edit | `Ours (Modular SOP)` vs `Case-RAG (N=200/500)` & `ACE (N=1,600)` on Full Macro-F1 | Anti-bloat zero-false-accept preservation (`0` bad rules vs `ACE` degradation) + 100% hot-edit obedience & locality |
| **4. `FiNER-139` (`ACE` Home Turf)** | Official US-GAAP Stream (`N_stream=1,800`, Macro-F1 + Routed-Subset Acc) | `Ours (Milestone e-BH)` vs `ACE / HtT / GEPA / Case-RAG` on Macro-F1 + Governance | `Ours (Milestone e-BH)` vs `Seed / Permuted-Null` on Overall Acc & Evolved-Routed Subset Acc |
| **5. `Stanford ContractNLI`** | Strictly Disjoint Unseen NDAs (`N_stream=3,600`, Macro-F1 + Evolved-Hyp Acc) | `Ours (Milestone e-BH)` vs `Case-RAG (same N) / ACE / HtT / GEPA` on Macro-F1 | `Ours (Milestone e-BH)` vs `Seed / Permuted-Null` on Macro-F1 + 1-Line Counsel Hot-Edit |

All other $N$-points, `CB2 vocab` order sensitivity checks, and `Skill+RAG` hybrid upper-bound rows are explicitly labeled **secondary / curve-characterization**.

### 4.2 Pre-Registered Directional Predictions for the Three-Tier Crossover & Falsifiable Evolution
- **`TCM-SD` GZSL `H`**: `Ours (e-BH) > Seed/Null` and `Ours (e-BH) >= Case-RAG` on GZSL `H` (due to unseen-syndrome compositional transfer), while `Case-RAG` wins Seen IID; on **Cross-Disease OOD**, `Ours (e-BH) >> Seed/All-148`.
- **`TREC CT 2021/2022`**: `Ours (e-BH)` delivers strong positive `True Label-Driven Evolution Gain (Real - Null)` on unseen patients & trials with `2–4` crisp rules, beating `ACE` (which suffers bloat and permuted-null placebo inflation) and `HtT` (high seed variance); when a backbone exhibits strong retrieval priors (`Qwen3.8`), `Ours + Case-RAG` demonstrates orthogonal synergy.
- **`LEDGAR` (`M = 100` classes)**: Positioned explicitly as the **within-dataset cold-start crossover + anti-bloat + legal hot-edit benchmark**: at low-to-mid `N` (`N = 50..500`), `Ours Modular SOP` beats `Same-N Case-RAG` on Macro-F1; at large `N` (`N >= 1,600`), `Case-RAG` catches up and wins synonym-header Hard cases, while our gate prevents `ACE`-style rule bloat (`0` bad rules vs `ACE`'s `-3.11pp` F1 drop) and achieves `100%` hot-edit obedience with `100%` locality.
- **`FiNER-139`**: `Ours (e-BH)` improves accuracy on evolved confusable tag pairs (`+5–6pp` on routed subset) while maintaining #1 Macro-F1 (immune to `ACE`/`HtT` tail degradation), `0%` null false accepts, and `100%` US-GAAP hot-edit obedience & locality.

---

## 5. Hard Circuit Breakers & Fallback Rules

1. **Circuit Breaker 1 — `MedCalc` Untruncated Headroom Gate (First API Run!)**:
   - Run full-note untruncated `Official_Doc_RAG + PoT`, `Strong 2-Stage`, and `Oracle_Entities + PoT` on `MedCalc-55` dev (`N=275`).
   - **Hard Rule**: If untruncated **Real PMC** `Official_Doc_RAG + PoT >= 85.0%` OR `Oracle_Entities - Official_Doc_RAG_PoT < 10.0pp` → **demote `MedCalc` to Appendix** (cross-calculator variable transfer + CKD-EPI hot-edit) and **activate `TREC Clinical Trials 2021/2022`** as Main Benchmark #2 (using partial-inversion attribution: exact on Eligible, contrastive soft credit on Excluded, 15 shared clinical criterion skills).
2. **Circuit Breaker 2 — `TCM-SD` Factorization Sanity Gate**:
   - If untruncated `Factorized_NoEvo` fails to beat untruncated `All-148 Full Context` by `>= +5.0pp` on `dev_unseen`, halt TCM-SD evolution and audit atomic factor prompt / decoder before spending evolution budget.
3. **Circuit Breaker 3 — `Evolved - Seed-only` Evolution Utility Gate**:
   - Across `TCM-SD` and `LEDGAR (Hard No-Label-Cue)`, if `Evolved - Seed-only < +3.0pp` after full stream evolution, diagnose credit assignment / proposal quality before scaling to test sets.

---

## 6. Baselines, Ablations, Token Budget & Expert Study Protocol

### 6.1 Mandatory Baselines & 10-Item Ablation Plan
- **All 4 Main Benchmarks** (identical $N$, 3 stream seeds): `Seed-only`, `Case-RAG (same N)`, `Supervised (SGD / legal-tuned CalibStack DAP)`, **`ACE` (official)**, **`GEPA` (`dspy.GEPA`, strongest reflective modular optimizer)**, `Ours (Pure Skill)`, `Ours (Permuted-Label Null)`. Plus **`HtT`** on 2 benchmarks (`TCM-SD` + `LEDGAR` or `CLUTRR`).
- **Full 10 Pre-Registered Ablations** on 2 flagship benchmarks (`TCM-SD` [compositional] + `LEDGAR` [identity + $M=100$ scale]); top 3 ablations (`w/o gate`, `LLM reflection instead of spec-inversion`, `monolithic playbook`) on the remaining 2:
  1. Modular Skill SOP vs Monolithic single-prompt playbook (same rules);
  2. Spec-inverted atomic credit vs LLM-reflection credit (`ACE`-style);
  3. Online `e-LOND + Betting` gate vs Ungated vs LLM-judge gate (+ Permuted-Null empirical FDR);
  4. `Evolved` vs `Seed-only (t=0)` full learning curve vs same-$N$ `Case-RAG / ACE / GEPA / HtT`;
  5. Cross-task pooled gate vs single-task gate (power amplification);
  6. Surface shortcut masking ON vs OFF (`lcd_name` in TCM, company/party names in LEDGAR);
  7. **Counterfactual Rule Faithfulness**: delete or invert each accepted rule $r^*$ and measure prediction flip rate on $r^*$-triggered cases vs untriggered cases;
  8. **Three-Domain Expert Readability & Hot-Edit Blind Study** (§6.3);
  9. **Library Size, Token & Call Scaling Curve**: active rules $|R_t|$, prompt tokens/case, and cumulative reflection/gating LLM calls vs $N$;
  10. **Frozen Hyperparameter Verification**: report exact performance with zero per-dataset tuning.

### 6.2 Token & LLM Call Budget Estimation (Per Backbone, 1 Stream Seed; ×3 Seeds for Final)
| Benchmark | Eval $N_{\text{eval}}$ | Stream $N_{\text{stream}}$ | Est. Calls/Case (Pure Skill) | Gating Overhead ($K_{\text{global}}=3, W_{\max}=300$) | Est. Total Calls (1 Seed, All 7 Main Arms) |
|---|---:|---:|---:|---:|---:|
| `TCM-SD` (GZSL + Cross-Disease) | `600` (300 Seen + 300 Unseen) | `1,000` | `1–2` (routed factor groups) | `~1,200` paired calls | `~11,000` calls (~18M tok) |
| `MedCalc` (or `TREC CT`) | `300` (Set B) | `600` (Set A) | `2` (extract + PoT) | `~900` paired calls | `~8,500` calls (~22M tok) |
| `LEDGAR` ($M=100$, Full + Hard) | `600` (300 Full + 300 Hard) | `1,000` (eval curves at 100/200/500/1000) | `1–2` (top-k routed clauses) | `~1,400` paired calls | `~12,000` calls (~16M tok) |
| `FiNER` (`ACE` Home Turf) | Official eval subset (`~500`) | Official stream (`~1,000`) | `1` | `~800` paired calls | `~7,500` calls (~10M tok) |
| **Total (4 Main Benchmarks, 1 Seed)** | `2,000` | `3,600` | — | `~4,300` | **`~39,000` calls (~66M tok)** |

*(Budget governance: If total 3-seed budget exceeds cap, keep 3 seeds on all 4 Main Benchmarks and trim Appendix extras only — never cut main-table baselines or 3-seed variance.)*

### 6.3 Three-Domain Expert Readability & Hot-Edit Study Protocol
- **Recruited Panel**: `6` domain experts (`2` licensed TCM physicians for `TCM-SD`, `2` clinical physicians for `MedCalc`/`TREC CT`, `2` legal professionals for `LEDGAR`). *Recruit immediately during zero-API prep.*
- **Blinded Arms (3-Way)**: Anonymized artifacts sampled from (A) **Our Modular Skill SOPs**, (B) **`ACE` Playbook bullets**, and (C) **`GEPA` Optimized Module Prompts** (`30` rules/instructions per domain = `90` items total, randomly ordered, method identity stripped).
- **Primary Quantitative Metrics**:
  1. **Verification Latency**: seconds required by expert to audit one artifact as clinically/legally valid or flawed;
  2. **Audit Accuracy & Inter-Rater Agreement**: precision/recall of catching injected subtle domain errors (`20%` planted flawed rules) + Cohen's $\kappa$;
  3. **1-Line Hot-Edit Authoring & Execution Success**: each expert authors `10` realistic 1-line clinical/legal edits (`60` total); measure time to locate edit target, post-edit target-slice obedience, and non-routed locality (`100%` for Ours).
- **Ethics / IRB**: Expert annotation of anonymized/public benchmark artifacts (no human-subject intervention or patient PHI) qualifies for IRB exemption / minimal-risk review; written informed consent obtained from all 6 expert annotators before study start.

---

## 7. Verified 20-Paper Related Work Positioning Matrix

*(All 20 papers verified against primary publications; unverified drafts excluded.)*

| Family | Verified Works | Key Mechanism | Exact Boundary vs Ours |
|---|---|---|---|
| **1. Monolithic Experiential Playbooks** | `ACE` (ICLR'26), `Dynamic Cheatsheet` (EACL'25/26), `ExpeL` (AAAI'24), `ReasoningBank` ('25), `Agent Hospital / MedAgent-Zero` ('24) | Flat evolving playbook / cheatsheet / case memory updated via end-to-end LLM reflection | No external spec inversion (ambiguous attribution; ACE notes *bad reflection* risk), monolithic context bloat at $M=100$, no online FDR/e-value gate, no zero-shot compositional transfer, no local hot-editability |
| **2. Rule Induction & Sequential Falsification** | `HtT` (ICLR'24), `AutoManual` (NeurIPS'24), `RuAG` (ICLR'25), **`POPPER`** (ICML'25), **`LSP`** ('24), `AWM` ('24) | `HtT/RuAG` offline rule mining; `AutoManual` interactive global manual; `LSP` offline symbolic decision tree; `POPPER` sequential e-value scientific falsification | `HtT` offline & prone to spurious rules/context limits; `AutoManual` simulator-bound & global-context bottleneck; `LSP` offline tree; `POPPER` tests isolated scientific hypotheses (we adapt its e-value discipline to **online multi-skill SOP evolution under e-LOND**) |
| **3. Modular Reflective Prompt Optimizers** | **`GEPA`** (2025, `dspy.GEPA`), `DSPy MIPROv2` ('24), `TextGrad` (Nature'25), `ProTeGi` (EMNLP'23), `OPRO / EvoPrompt` | `GEPA` reflective trajectory mutation + Pareto selection/crossover; `TextGrad` backward LLM gradients | Credit assignment relies on LLM trajectory guesses rather than external spec inversion; no online FDR / permuted-null control; outputs task-coupled prompts rather than auditable, composable, locally hot-editable SOPs |
| **4. Concept Bottlenecks & Clinical Features** | `DAP / GZSL` (Lampert'09), `TBM` ('23), `CB-LLM` (ICLR'25), **`CHiLL`** (EMNLP'23), **`BC-LLM`** (NeurIPS) | `DAP/CB-LLM` trained concept extractors; `TBM/CHiLL` static LLM concept prompts + linear head; `BC-LLM` Bayesian iterative concept discovery | Trained extractors suffer shortcut collapse (`TCM-SD` DAP `88.4% → 32.8%`); `TBM/CHiLL` prompts are static (no online grounding evolution); `BC-LLM` searches concept sets with posterior weights rather than evolving readable SOP grounding rules for fixed authoritative specs |
| **5. Terminology Disambiguation** | `Voyager` ('23), `SkillWeaver`, `Anthropic Agent Skills` | Executable embodied/code action routines | Our Skills are **domain-judgment grounding SOPs**, not action-trajectory macros |
