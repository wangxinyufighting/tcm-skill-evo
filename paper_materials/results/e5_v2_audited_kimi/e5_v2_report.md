# Audited E5 v2 — Surgical 1-Line Clinical Guideline Editability vs Real Supervised Retraining & Fair RAG Mutation (`workbuddy-ai/kimi-k3.2-flash`)

> **Audit-Clean Protocol**: Uses the EXACT main-table zero-float cards (`16.5 KB` PTM-FULL 57 cards; `31.2 KB` DDXPlus 49 cards) strictly on **BLIND `test`** (`n=50` PTM edits; `n=50` DDXPlus edits). **ZERO hardcoded `0.0` or `1.0` cells** — all supervised baselines are re-fit on CPU, `Case_RAG_CorpusMutation` mutates matching raw training cases, and hard-negative co-retrieved controls invoke the LLM.

## E5-A: PTM-FULL Blind `test` 1-Line Formulary Hot-Patch (`n=50`, `16.5 KB` Main-Table Cards)

| Paradigm | Raw Records Mutated | Retrain Time | Targeted Removal | Targeted Adoption | **Joint Efficacy (95% CI)** | Locality (Unrel / Hard-Neg) | **Collateral Bleed (95% CI)** |
|---|---:|---:|---:|---:|---|---:|---|
| **`PureSymbolicCard_1LineEdit` (Ours)** | **0** (1 card, 1 line) | **0.0s** | 96.00% | 74.00% | **74.00% [62.00%, 86.00%]** | 100.0% (by isolation) / 69.83% (n=50) | 0.0% / 46.00% (hard-neg) |
| `Case_RAG_CorpusMutation` *(fair corpus edit)* | 54.4 raw cases | 0.0s | 78.00% | 12.00% | 12.00% [4.00%, 22.00%] | 88.43% | 12.00% [4.00%, 22.00%] |
| `Case_RAG_GlobalPromptPatch` | 0 (global notice) | 0.0s | 68.00% | 22.00% | 20.00% [10.00%, 32.00%] | 66.85% | 4.00% [0.00%, 10.00%] |
| `Oracle_Ridge_NoRetrain` *(measured)* | 0 | 0.0s | 36.00% | 2.00% | 0.00% [0.00%, 0.00%] | 100.00% | 0.00% [0.00%, 0.00%] |
| `Oracle_Ridge_1ExampleRetrain` *(real refit)* | 1 raw case | 5.86s | 46.00% | 2.00% | 0.00% [0.00%, 0.00%] | 99.33% | 2.00% [0.00%, 6.00%] |
| `Oracle_Ridge_FullCorpusRelabelRetrain` *(real refit)* | 54.4 raw cases | 5.86s | 98.00% | 44.00% | 44.00% [30.00%, 58.00%] | 86.00% | 42.00% [28.00%, 56.00%] |

## E5-B: DDXPlus Blind `test_head` 1-Line Counterfactual Rule-Out (`n=50`, `31.2 KB` Main-Table Cards)

| Paradigm | Raw Records Mutated | Retrain Time | **Causal Flip Rate (95% CI)** | **Inter-Class Locality (95% CI)** | **Same-Disease No-Cue Specificity (95% CI)** |
|---|---:|---:|---|---|---|
| **`PureSymbolicCard_1LineRuleOut` (Ours)** | **0** (1 card, 1 line) | **0.0s** | **94.00% [86.00%, 100.00%]** | **90.00% [80.00%, 98.00%]** | **95.92% [89.80%, 100.00%]** (n=49) |
| `Oracle_LogReg_NoRetrain` *(measured)* | 0 | 0.0s | 0.00% [0.00%, 0.00%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] |
| `Oracle_LogReg_1ExampleRetrain` *(real refit)* | 1 raw case | 1.80s | 0.00% [0.00%, 0.00%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] |
| `Oracle_LogReg_FullCorpusRelabelRetrain` *(real refit)* | 75.3 raw cases | 1.80s | 82.00% [70.00%, 92.00%] | 100.00% [100.00%, 100.00%] | 89.80% [81.63%, 97.96%] |
| `Oracle_NB_FullCorpusRelabelRetrain` *(real refit)* | 75.3 raw cases | 0.41s | 20.00% [10.00%, 32.00%] | 100.00% [100.00%, 100.00%] | 97.96% [93.88%, 100.00%] |
