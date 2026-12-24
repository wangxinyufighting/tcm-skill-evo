# ArchSkill v4 (RSME) Cross-Domain Generalization Report: Western Clinical Differential Diagnosis (DDXPlus)

- **Dataset**: `ddxplus` (`multi_label`, vocab=49, train stream=12000, LLM eval=300, zero-API eval=1000)
- **Skill Library Compression**: `12000` train cases -> `173` Markdown Skill Cards (**69.4x compression**, 0 raw cases at inference)

## 1. Zero-API Monotonic Scaling Curve

| Stream N | Cards C | Comp | v4 CDM+OSP Micro-F1 | v4 Tail-F1 | v2 Micro-F1 | v2 Tail-F1 | Case-RAG-5 Micro-F1 | kNN-10 Micro-F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 | 16.67x | **61.95** | **51.18** | 58.52 | 50.39 | 64.41 | 63.53 |
| 2000 | 73 | 27.4x | **64.86** | **55.49** | 60.72 | 54.82 | 66.80 | 66.72 |
| 6000 | 126 | 47.62x | **66.71** | **57.74** | 63.01 | 58.60 | 68.34 | 68.59 |
| 12000 | 173 | 69.36x | **67.07** | **60.76** | 63.85 | 60.63 | 69.05 | 69.36 |

## 2. Real Frozen-LLM 7-Arm Comparison (DeepSeek-V4.1-Flash, n=300)

| Arm | Micro-F1 (%) | Sample-F1 (%) | Tail-F1 (%) | P@5 (%) | Avg Prompt Chars | Δ Sample-F1 (v4 - Arm) | 95% CI | p_holm |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| zero_shot | 39.37 | 41.32 | 46.78 | 46.73 | 2323 | +26.81pp | [+24.34, +29.29] | 0.0012 |
| faithful_ace | 41.40 | 42.82 | 47.84 | 49.40 | 10702 | +25.31pp | [+22.92, +27.69] | 0.0012 |
| reasoning_bank | 42.75 | 43.63 | 46.32 | 51.13 | 4180 | +24.50pp | [+21.98, +27.01] | 0.0012 |
| expel | 65.05 | 66.76 | 64.40 | 69.33 | 10588 | +1.37pp | [-1.00, +3.75] | 0.2641 |
| case_rag_5 | 62.33 | 65.23 | 64.85 | 67.40 | 5718 | +2.90pp | [+0.49, +5.23] | 0.0368 |
| archskill_v2 | 60.48 | 64.25 | 66.19 | 69.07 | 8232 | +3.88pp | [+1.84, +5.89] | 0.0012 |
| **archskill_v4** | **63.93** | **68.13** | **67.66** | **72.73** | 8547 | — | — | — |
