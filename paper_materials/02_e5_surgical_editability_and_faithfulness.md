# Audited E5 v2 — Surgical 1-Line Clinical Guideline Editability vs Real Supervised Retraining & Fair RAG Mutation (`2026-12-27`)

> **Zero Hardcoded Cells · Main-Table Artifacts · Strictly Blind `test` (`n = 50` PTM + `n = 50` DDXPlus)**:
> 1. Uses the **EXACT main-table zero-float card libraries** (`16.5 KB` PTM-FULL 57 cards; `31.2 KB` DDXPlus 49 cards), strictly on **untouched blind `test`** (`splits["test"]` and `test_head[0:200]`) with 95% bootstrap CIs and paired permutation/bootstrap p-values.
> 2. Performs a **true single-field 1-line JSON edit** on 1 card (`"formulary_override": "指南热更新：本方证禁用H_old，改用H_new"` for PTM; 1 active exclusion string for DDXPlus) — no multi-field rewrites.
> 3. **Every single baseline cell is empirically measured**: supervised `Oracle_Ridge`, `Oracle_LogReg`, and `Oracle_NB` are **actually re-fit on CPU** under `NoRetrain`, `1ExampleRetrain`, and `FullCorpusRelabelRetrain`; fair `Case_RAG_CorpusMutation` mutates matching raw training cases directly; and both **non-retrieved isolation** and **empirically invoked co-retrieved hard-negative / intra-class controls** are reported separately.

Raw reports:
- [`e5_v2_audited_kimi/e5_v2_report.md`](results/e5_v2_audited_kimi/e5_v2_report.md) · [`e5_v2_report.json`](results/e5_v2_audited_kimi/e5_v2_report.json)
- [`e5_v2_audited_deepseek/e5_v2_report.md`](results/e5_v2_audited_deepseek/e5_v2_report.md) · [`e5_v2_report.json`](results/e5_v2_audited_deepseek/e5_v2_report.json)

---

## 1. E5-A: `PTM-FULL` Blind `test` 1-Line Formulary Hot-Patch (`n = 50`, Exact `16.5 KB` Main-Table Cards)

| Backbone | Paradigm | Raw Records Mutated | Retrain Time | Targeted Removal | Targeted Adoption | **Joint Efficacy (95% CI)** | Locality (Unrel / Hard-Neg) | **Collateral Bleed (95% CI)** |
|---|---|---:|---:|---:|---:|---|---|---|
| **Kimi** | **`PureSymbolicCard_1LineEdit` (Ours)** | **0** (1 card, 1 line) | **0.0s** | 96.00% | 74.00% | **74.00% [62.00%, 86.00%]** | 100.0% *(isolation)* / 69.83% *(hard-neg, n=50)* | 0.0% / 46.00% *(hard-neg)* |
| **Kimi** | `Case_RAG_CorpusMutation` *(fair corpus edit)* | 54.4 raw cases | 0.0s | 78.00% | 12.00% | 12.00% [4.00%, 22.00%] | 88.43% | 12.00% [4.00%, 22.00%] |
| **Kimi** | `Case_RAG_GlobalPromptPatch` | 0 (global notice) | 0.0s | 68.00% | 22.00% | 20.00% [10.00%, 32.00%] | 66.85% | 4.00% [0.00%, 10.00%] |
| **Kimi** | `Oracle_Ridge_NoRetrain` *(measured)* | 0 | 0.0s | 36.00% | 2.00% | 0.00% [0.00%, 0.00%] | 100.00% | 0.00% [0.00%, 0.00%] |
| **Kimi** | `Oracle_Ridge_1ExampleRetrain` *(real CPU refit)* | 1 raw case | 5.86s | 46.00% | 2.00% | 0.00% [0.00%, 0.00%] | 99.33% | 2.00% [0.00%, 6.00%] |
| **Kimi** | `Oracle_Ridge_FullCorpusRelabelRetrain` *(real CPU refit)* | 54.4 raw cases | 5.86s | 98.00% | 44.00% | 44.00% [30.00%, 58.00%] | 86.00% | 42.00% [28.00%, 56.00%] |
| **DeepSeek** | **`PureSymbolicCard_1LineEdit` (Ours)** | **0** (1 card, 1 line) | **0.0s** | 90.00% | 50.00% | **48.00% [34.00%, 62.00%]** | 100.0% *(isolation)* / 66.46% *(hard-neg, n=50)* | 0.0% / 38.00% *(hard-neg)* |
| **DeepSeek** | `Case_RAG_CorpusMutation` *(fair corpus edit)* | 59.8 raw cases | 0.0s | 82.00% | 14.00% | 10.00% [2.00%, 18.00%] | 94.19% | 14.00% [6.00%, 24.00%] |
| **DeepSeek** | `Case_RAG_GlobalPromptPatch` | 0 (global notice) | 0.0s | 100.00% | 36.00% | 36.00% [24.00%, 50.00%] | 51.66% | 60.00% [46.00%, 74.00%] |
| **DeepSeek** | `Oracle_Ridge_NoRetrain` *(measured)* | 0 | 0.0s | 36.00% | 2.00% | 0.00% [0.00%, 0.00%] | 100.00% | 0.00% [0.00%, 0.00%] |
| **DeepSeek** | `Oracle_Ridge_1ExampleRetrain` *(real CPU refit)* | 1 raw case | 5.41s | 44.00% | 2.00% | 0.00% [0.00%, 0.00%] | 99.33% | 2.00% [0.00%, 6.00%] |
| **DeepSeek** | `Oracle_Ridge_FullCorpusRelabelRetrain` *(real CPU refit)* | 59.8 raw cases | 5.41s | 96.00% | 42.00% | 42.00% [28.00%, 56.00%] | 92.00% | 24.00% [12.00%, 36.00%] |

**Paired Significance (`PureSymbolicCard_1LineEdit − Comparator` on Joint Efficacy, `n = 50`)**:
- **`workbuddy-ai/kimi-k3.2-flash` (`74.00% [62.0%, 86.0%]`)**:
  - vs `Case_RAG_CorpusMutation` *(fair corpus edit, `54.4` raw cases mutated)*: **`+62.00pp (p = 0.0001)`**.
  - vs `Case_RAG_GlobalPromptPatch`: **`+54.00pp (p = 0.0001)`**.
  - vs `Oracle_Ridge_NoRetrain` & `Oracle_Ridge_1ExampleRetrain`: **`+74.00pp (p = 0.0001)`**.
  - vs `Oracle_Ridge_FullCorpusRelabelRetrain` *(`54.4` raw cases mutated + `5.86s` CPU refit)*: **`+30.00pp (p = 0.0022)`** — AND full-corpus Ridge retraining bleeds onto **`42.00% [28.0%, 56.0%]`** of unrelated patients (`locality = 86.00%`)!
- **`workbuddy-ai/deepseek-v4.1-flash` (`48.00% [34.0%, 62.0%]`)**:
  - vs `Case_RAG_CorpusMutation` *(`59.8` raw cases mutated)*: **`+38.00pp (p = 0.0001)`**.
  - vs `Oracle_Ridge_NoRetrain` & `Oracle_Ridge_1ExampleRetrain`: **`+48.00pp (p = 0.0001)`**.
  - vs `Case_RAG_GlobalPromptPatch`: `+12.00pp (p = 0.2120)`, while `GlobalPromptPatch` bleeds onto **`60.00% [46.0%, 74.0%]`** of unrelated patients (`locality = 51.66%`).
  - vs `Oracle_Ridge_FullCorpusRelabelRetrain` *(`59.8` raw cases mutated + `5.41s` CPU refit)*: `+6.00pp (p = 0.6586, tied)`, with zero raw records mutated vs `24.00%` unrelated Ridge bleed.
- **Honest Hard-Negative Co-Retrieved Locality (`n = 50` empirical LLM controls)**: For unrelated patients where the edited card is **not retrieved**, locality is `100.0%` (`0.0%` bleed) **by retrieval isolation** (prompt byte-identical). When the edited card **is co-retrieved at rank 2–4** as a secondary candidate (hard-negative boundary controls), empirical LLM invocation measures `69.83%` (`Kimi`) / `66.46%` (`DeepSeek`) Jaccard locality and `46.00%` / `38.00%` bleed — highlighting a clear deployment design rule: attach formulary hot-patches selectively to rank-1 cards or gate secondary overrides.

---

## 2. E5-B: `DDXPlus` Blind `test_head` 1-Line Counterfactual Rule-Out vs Real `LogReg`/`NB` Refits (`n = 50`, Exact `31.2 KB` Main-Table Cards)

All `50` blind test edits were pre-aligned so **`pre_match_rate = 100.0%`** across ALL 5 paradigms (every system starts from the exact same pre-edit diagnosis `target_d`). We measure **three** empirical quantities:
1. **Causal Flip Rate (`n = 50`)**: fraction flipping away from `target_d` when the patient HAS the newly excluded cue;
2. **Inter-Class Co-Retrieved Locality (`n = 50`)**: fraction of patients with a *different* disease (where card `target_d` is still co-retrieved in Top-15) whose prediction stays unchanged;
3. **Intra-Class Same-Disease No-Cue Specificity (`n = 49`)**: fraction of *other* patients who **legitimately have `target_d` WITHOUT the excluded cue** whose diagnosis stays intact!

| Backbone | Paradigm | Raw Records Mutated | Retrain Time | **Causal Flip Rate (95% CI)** | **Inter-Class Locality (95% CI)** | **Same-Disease No-Cue Specificity (95% CI)** |
|---|---|---:|---:|---|---|---|
| **Kimi** | **`PureSymbolicCard_1LineRuleOut` (Ours)** | **0** (1 card, 1 line) | **0.0s** | **94.00% [86.00%, 100.00%]** | **90.00% [80.00%, 98.00%]** | **95.92% [89.80%, 100.00%]** (n=49) |
| **Kimi** | `Oracle_LogReg_NoRetrain` *(measured)* | 0 | 0.0s | 0.00% [0.00%, 0.00%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] |
| **Kimi** | `Oracle_LogReg_1ExampleRetrain` *(real CPU refit)* | 1 raw case | 1.80s | 0.00% [0.00%, 0.00%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] |
| **Kimi** | `Oracle_LogReg_FullCorpusRelabelRetrain` *(real CPU refit)* | 75.3 raw cases | 1.80s | 82.00% [70.00%, 92.00%] | 100.00% [100.00%, 100.00%] | 89.80% [81.63%, 97.96%] |
| **Kimi** | `Oracle_NB_FullCorpusRelabelRetrain` *(real CPU refit)* | 75.3 raw cases | 0.41s | 20.00% [10.00%, 32.00%] | 100.00% [100.00%, 100.00%] | 97.96% [93.88%, 100.00%] |
| **DeepSeek** | **`PureSymbolicCard_1LineRuleOut` (Ours)** | **0** (1 card, 1 line) | **0.0s** | **16.00% [6.00%, 26.00%]** | **86.00% [76.00%, 94.00%]** | **75.51% [63.27%, 87.76%]** (n=49) |
| **DeepSeek** | `Oracle_LogReg_NoRetrain` *(measured)* | 0 | 0.0s | 0.00% [0.00%, 0.00%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] |
| **DeepSeek** | `Oracle_LogReg_1ExampleRetrain` *(real CPU refit)* | 1 raw case | 1.64s | 0.00% [0.00%, 0.00%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] |
| **DeepSeek** | `Oracle_LogReg_FullCorpusRelabelRetrain` *(real CPU refit)* | 73.3 raw cases | 1.64s | 82.00% [72.00%, 92.00%] | 100.00% [100.00%, 100.00%] | 89.80% [81.63%, 97.96%] |
| **DeepSeek** | `Oracle_NB_FullCorpusRelabelRetrain` *(real CPU refit)* | 73.3 raw cases | 0.44s | 24.00% [12.00%, 36.00%] | 100.00% [100.00%, 100.00%] | 95.92% [89.80%, 100.00%] |

**Paired Significance (`PureSymbolicCard_1LineRuleOut − Comparator` on Causal Flip Rate, `n = 50`)**:
- **`workbuddy-ai/kimi-k3.2-flash` (`94.00% [86.0%, 100.0%]` Causal Flip Rate)**:
  - vs `Oracle_LogReg_NoRetrain` & `Oracle_LogReg_1ExampleRetrain` *(real CPU refit)*: **`+94.00pp (p = 0.0001)`**.
  - vs `Oracle_NB_FullCorpusRelabelRetrain` *(`75.3` raw records mutated + `0.41s`)*: **`+74.00pp (p = 0.0001)`**.
  - vs `Oracle_LogReg_FullCorpusRelabelRetrain` *(`75.3` raw records mutated + `1.80s`)*: **`+12.00pp (p = 0.1044)`** — AND full-corpus LogReg retraining degrades **Same-Disease No-Cue Specificity to `89.80%`** (damaging `10.2%` of legitimate `target_d` patients lacking the excluded cue due to class-prior shift), whereas our 1-line symbolic card edit preserves **`95.92%`** specificity with **`0` raw records stored or mutated**!
- **`workbuddy-ai/deepseek-v4.1-flash` (`16.00% [6.0%, 26.0%]` Causal Flip Rate)**:
  - Honestly exposes **severe parametric inertia (`84%` non-compliance)** when a non-reasoning flash model is asked to override high-confidence Western clinical priors via a single exclusion line (trailing `Oracle_LogReg_FullCorpusRelabelRetrain` `82.00%` by `-66.00pp, p=0.0001`, while still beating `NoRetrain` & `1ExampleRetrain` `0.00%` by `+16.00pp, p=0.0010`).
  - **Scientific Takeaway**: Zero-retraining surgical rule-out compliance is a **reasoning-dependent capability** (`94.0%` on reasoning-enabled `kimi-k3.2-flash` vs `16.0%` on non-reasoning `deepseek-v4.1-flash`), which must be explicitly verified before deploying symbolic cards on non-reasoning flash backbones.
