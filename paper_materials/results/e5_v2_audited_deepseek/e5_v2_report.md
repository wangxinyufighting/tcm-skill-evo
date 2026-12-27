# Audited E5 v2 — Surgical 1-Line Clinical Guideline Editability vs Real Supervised Retraining & Fair RAG Mutation (`workbuddy-ai/deepseek-v4.1-flash`)

> **Audit-Clean Protocol**: Uses the EXACT main-table zero-float cards (`16.5 KB` PTM-FULL 57 cards; `31.2 KB` DDXPlus 49 cards) strictly on **BLIND `test`** (`n=50` PTM edits; `n=50` DDXPlus edits). **ZERO hardcoded `0.0` or `1.0` cells** — all supervised baselines are re-fit on CPU, `Case_RAG_CorpusMutation` mutates matching raw training cases, and hard-negative co-retrieved controls invoke the LLM.

## E5-A: PTM-FULL Blind `test` 1-Line Formulary Hot-Patch (`n=50`, `16.5 KB` Main-Table Cards)

| Paradigm | Raw Records Mutated | Retrain Time | Targeted Removal | Targeted Adoption | **Joint Efficacy (95% CI)** | Locality (Unrel / Hard-Neg) | **Collateral Bleed (95% CI)** |
|---|---:|---:|---:|---:|---|---:|---|
| **`PureSymbolicCard_1LineEdit` (Ours)** | **0** (1 card, 1 line) | **0.0s** | 90.00% | 50.00% | **48.00% [34.00%, 62.00%]** | 100.0% (by isolation) / 66.46% (n=50) | 0.0% / 38.00% (hard-neg) |
| `Case_RAG_CorpusMutation` *(fair corpus edit)* | 59.8 raw cases | 0.0s | 82.00% | 14.00% | 10.00% [2.00%, 18.00%] | 94.19% | 14.00% [6.00%, 24.00%] |
| `Case_RAG_GlobalPromptPatch` | 0 (global notice) | 0.0s | 100.00% | 36.00% | 36.00% [24.00%, 50.00%] | 51.66% | 60.00% [46.00%, 74.00%] |
| `Oracle_Ridge_NoRetrain` *(measured)* | 0 | 0.0s | 36.00% | 2.00% | 0.00% [0.00%, 0.00%] | 100.00% | 0.00% [0.00%, 0.00%] |
| `Oracle_Ridge_1ExampleRetrain` *(real refit)* | 1 raw case | 5.41s | 44.00% | 2.00% | 0.00% [0.00%, 0.00%] | 99.33% | 2.00% [0.00%, 6.00%] |
| `Oracle_Ridge_FullCorpusRelabelRetrain` *(real refit)* | 59.8 raw cases | 5.41s | 96.00% | 42.00% | 42.00% [28.00%, 56.00%] | 92.00% | 24.00% [12.00%, 36.00%] |

## E5-B: DDXPlus Blind `test_head` 1-Line Counterfactual Rule-Out (`n=50`, `31.2 KB` Main-Table Cards)

| Paradigm | Raw Records Mutated | Retrain Time | **Causal Flip Rate (95% CI)** | **Inter-Class Locality (95% CI)** | **Same-Disease No-Cue Specificity (95% CI)** |
|---|---:|---:|---|---|---|
| **`PureSymbolicCard_1LineRuleOut` (Ours)** | **0** (1 card, 1 line) | **0.0s** | **16.00% [6.00%, 26.00%]** | **86.00% [76.00%, 94.00%]** | **75.51% [63.27%, 87.76%]** (n=49) |
| `Oracle_LogReg_NoRetrain` *(measured)* | 0 | 0.0s | 0.00% [0.00%, 0.00%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] |
| `Oracle_LogReg_1ExampleRetrain` *(real refit)* | 1 raw case | 1.64s | 0.00% [0.00%, 0.00%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] |
| `Oracle_LogReg_FullCorpusRelabelRetrain` *(real refit)* | 73.3 raw cases | 1.64s | 82.00% [72.00%, 92.00%] | 100.00% [100.00%, 100.00%] | 89.80% [81.63%, 97.96%] |
| `Oracle_NB_FullCorpusRelabelRetrain` *(real refit)* | 73.3 raw cases | 0.44s | 24.00% [12.00%, 36.00%] | 100.00% [100.00%, 100.00%] | 95.92% [89.80%, 100.00%] |
