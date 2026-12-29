# Pre-Registered Research Protocol (v7.1 — Final AC-Reviewed Freeze)

> **Status**: FROZEN prior to `src/tcmskill/evo_v7/` implementation and all evolution runs (2026-12-28).  
> **Sealed Blind Test Sets (NEVER opened during development, reflection, gating, or routing calibration)**:
> - `MedCalc-Bench-v1.2`: `data/external/MedCalc-Bench-v1.2/test_data_11_18_final.csv` (`N=1,100`, 55 calculators)
> - `TCM-SD`: `data/external/ZY-BERT/test.json` (plus strictly disjoint unseen-syndrome test partition)
> - `PTM`: locked blind `test` (`desc_dup=False`) — zero further PTM accuracy optimization

---

## 1. Core Thesis: Cross-Task Transferable, Gate-Verified Operational Grounding Patches

### Problem → Analysis → Solution Arc
1. **Problem**: On real clinical notes, providing verbatim official clinical specifications + Python execution (`Official_Doc_RAG + PoT`) still leaves a **`21.8pp` extraction/grounding gap** on MedCalc-55 (`66.9%` vs `Oracle_Entities 88.7%`; real PMC notes `72.7% → 91.3%`), while static cases fail by construction on unseen tasks (`TCM-SD Unseen`, unseen MedCalc calculators).
2. **Analysis**: Static clinical specifications describe *ideal inputs $\rightarrow$ outputs*, omitting the **operational grounding protocols** needed to map messy real EMRs onto standardized clinical variables (unit conversions, negation scoping, missing-value defaults, clinical synonym mapping, boundary clamps, and differential exclusions). We test two falsifiable propositions:
   - **(P1) Verifiable Induction**: Operational grounding patches can be inductively distilled from error streams and statistically verified on disjoint holdout gates with near-zero false acceptance under permuted-label nulls.
   - **(P2) Cross-Task Transfer (The Paper's Hinge)**: Typed grounding patches learned on **Task Set A** transfer zero-shot to **unseen Task Set B** (`MedCalc` Calc Set A $\rightarrow$ Held-Out Calc Set B; `TCM-SD` Seen Syndromes $\rightarrow$ Unseen Syndromes), separating general grounding patches from task-specific patches.
3. **Solution**:
   - **Core Method**: Domain-agnostic **Typed Operational Grounding Patch Evolution** (5 universal patch operators + power-checked disjoint gate + mandatory permuted-label null control).
   - **Engineering Component 1 (Instance-Level Router)**: Uses test-time neighbor coverage proxy $\hat{c}(x)$ (with task-level binary spec availability $\kappa_{\text{spec}}$ and train-CV threshold $\tau^*$) to route between Skill and RAG so the system achieves $\ge \max(\text{Skill}, \text{RAG})$ across all quadrants (reported alongside the **Oracle Routing Upper Bound**).
   - **Engineering Component 2 (L3 Frozen Control Plane)**: Guarantees `100%` non-routed prompt byte-identity on patch/content edits and enables 1-line clinician hot-edits for guideline updates (evaluated on **MedCalc guideline drift e.g. CKD-EPI 2009 $\rightarrow$ 2021** and existing **PTM E1 `Control-over-RAG`**; deterministic safety layer reported in Appendix/property section).

---

## 2. Domain-Agnostic Typed Patch Operators & Unified Evolution Loop

All domains execute the **exact same evolution loop, gate, null control, and locality engine**; only the domain executor (`PythonSandboxExecutor` vs `StructuredSyndromeExecutor`) differs. We report the **accepted patch distribution by operator type** per domain:
1. `add_extraction_rule`: Variable/cue extraction from messy EMRs (units, negation exclusion, western-lab-to-TCM mapping, temporal scope).
2. `add_condition_or_exception`: Conditional branching / clinical exception (e.g., acute renal failure Cr doubling, dialysis clamp, secondary modifier).
3. `update_default_or_threshold`: Missing-value clinical convention or cutoff adjustment *(any patch conflicting with the official spec is explicitly tagged `benchmark_convention` and reported separately!)*.
4. `add_differential_criterion`: Contrastive decision boundary separating commonly confused syndromes/scores.
5. `deprecate_rule`: Prune harmful/obsolete patches or apply 1-line clinician hot-edits.

### Exact Permuted-Label Null Definitions (Mandatory from Day 1)
- **MedCalc-Bench**: Permute `Ground Truth Answer` (and `Lower/Upper Limit`) **strictly within the same calculator** across `train` instances, keeping notes & questions intact.
- **TCM-SD**: Permute `norm_syndrome` labels **strictly within `train_seen` syndromes**, keeping EMR text intact.
- **PTM**: Permute `herbs` across `train` cases within each department (already locked).
- **Gate Acceptance Criterion**: Gate unit = candidate patch evaluated on all disjoint `train_gate` instances where the patch triggers (pooled across triggered instances for statistical power, $n_{\text{trig}} \ge 25$, cluster bootstrap + BH-FDR $q = 0.10$). Empirical false-acceptance rate under Permuted Null must be $\le$ nominal FDR.

---

## 3. Main Benchmarks (3 Main + RareBench Appendix) & Mandatory Strong Baselines

| Dataset | Split & Transfer Design | Mandatory Strong Baselines | Primary Metrics & Audit Reporting |
|---|---|---|---|
| **1. MedCalc-Bench-v1.2** *(55 calcs; focus on 30 real PMC + 14 complex multi-var; template 11 reported separately)* | **Cross-Calc Transfer (Hinge)**: Evolve universal grounding patches on Calc Set A (`35 calcs` train) $\rightarrow$ zero-shot evaluate on **Held-Out Calc Set B (`20 calcs`)**; plus **Streaming New-Calc Evolution** ($k$ revealed errors $\rightarrow$ remaining cases). Large `train-dev` split (`Note ID`-isolated, $n \ge 30$/calc where available) for dev; `test` ($N=1{,}100$) sealed. | `ZeroShot_CoT`, `Case_RAG (Unseen & SameCalc)`, `Official_Doc_RAG + PoT`, **`Strong_TwoStage_ExtractQuote + Official_Doc + PoT`**, **`Self_Consistency (3-vote)`**, **`Doc + PoT + k-shot Errors (ACE-lite)`**, **`Official ACE (Ungated)`**, `Compiled_NoEvo`, **`Oracle_Entities + Official_Doc + PoT`** (upper-bound reference). | Official Tolerance Acc + **`% of Oracle Gap Closed`** + **Dual Reporting**: *(a) Official-Spec Faithful Score* vs *(b) Benchmark-Gold Score* (separating real clinical grounding from benchmark quirks). |
| **2. TCM-SD** *(54k real hospital EMR, 148 syndromes + `syndrome_knowledge.json`)* | **Seen $\rightarrow$ Unseen Transfer (Hinge)**: Evolve EMR-grounding & negation/differential patches strictly on **Seen Syndromes** $\rightarrow$ zero-shot evaluate on **Unseen Syndromes** (`dev` unseen and `test` unseen syndrome sets strictly **disjoint**!). | `ZeroShot_LLM`, `Case_RAG (train_seen)`, **`All-148 Definitions Full-Context`**, **`2-Stage Positive-Sign Extraction + Top-30 Def Rerank`**, `ACE (Ungated)`, `Compiled_NoEvo`, `ZY-BERT` (published ref). | Seen@1, Unseen@1, Macro-F1, Routed Overall@1 vs **Oracle Router Upper Bound**; plus contamination check (`0.93%` passed) & human inter-annotator ceiling note. |
| **3. PTM** *(27k ancient formulas)* | Locked (zero new accuracy tuning). | Completed P0 coverage stratification + E1 (`64.4%` obedience) + E4 (`0%` safety). | Router graceful fallback to lossless RAG + E1/E4 property verification + evaluation-protocol lessons. |
| *Appendix*: **RareBench** (+ optional `Gancao-EMR` if `doc_id` probe passes) | Existing E2 OOD scope abstention + optional HPOA cross-domain replication. | Existing E2 baselines. | Seen/Unseen Hit@1. |

---

## 4. Revised Pre-Registered Go / No-Go Gates & Circuit Breakers

1. **MedCalc Gate 1 (Large `train-dev`, Streaming + Cross-Calc Transfer)**:
   - `Evolved_Skill - Strongest_Extraction_Baseline (TwoStage / Doc+PoT+k-shot / SC) >= +8.0pp` on non-template calculators (real PMC + complex multi-var), reporting exact **`% of Oracle Gap Closed`**.
   - Cross-Calc Transfer (`Calc A -> Unseen Calc B`): universal grounding patches show **statistically significant positive transfer ($p < 0.05$)** on held-out Calc Set B!
   - `Evolved_Skill >= Official_ACE` with strictly lower harmful-patch rate and strictly lower permuted-null acceptance ($\le$ nominal FDR).
   - **Circuit Breaker 1**: Separate `spec_faithful` vs `benchmark_convention` patches; if gains above `Oracle_Entities` are predominantly benchmark artifacts, report transparently and stop before scaling.
2. **TCM-SD Gate 2 (Before Writing TCM Evolution Code!)**:
   - Measure **All-148 Full-Context** and **2-Stage Positive-Sign Extraction + Top-30 Def Rerank** strong knowledge baselines on `dev` Unseen syndromes (`n >= 75`, expandable to `n=200`).
   - Proceed to TCM-SD evolution ONLY if strong knowledge baselines leave **$\ge 10.0$pp headroom** below achievable ceiling AND Seen$\rightarrow$Unseen transfer shows positive signal.
3. **Cost & Budget Reporting**:
   - Matched token budgets across prompt baselines; log exact reflection/gate LLM call counts and total token cost vs `ACE` and `Self-Consistency`.
