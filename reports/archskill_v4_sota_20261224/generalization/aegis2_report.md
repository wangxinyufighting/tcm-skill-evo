# ArchSkill v4 (RSME) Cross-Domain Generalization Report: AI Content Safety & Policy Governance (NVIDIA Aegis 2.0)

- **Dataset**: `aegis2` (`multi_label`, vocab=18, train stream=12000, LLM eval=300, zero-API eval=813)
- **Skill Library Compression**: `12000` train cases -> `253` Markdown Skill Cards (**47.4x compression**, 0 raw cases at inference)

## 1. Zero-API Monotonic Scaling Curve

| Stream N | Cards C | Comp | v4 CDM+OSP Micro-F1 | v4 Tail-F1 | v2 Micro-F1 | v2 Tail-F1 | Case-RAG-5 Micro-F1 | kNN-10 Micro-F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 | 16.67x | **34.52** | **23.32** | 45.06 | 18.15 | 45.95 | 47.45 |
| 2000 | 58 | 34.48x | **40.79** | **27.50** | 47.88 | 21.52 | 50.08 | 50.11 |
| 6000 | 142 | 42.25x | **45.36** | **30.33** | 49.22 | 23.16 | 52.15 | 52.86 |
| 12000 | 253 | 47.43x | **47.62** | **31.58** | 50.33 | 25.00 | 54.28 | 54.62 |

## 2. Real Frozen-LLM 7-Arm Comparison (DeepSeek-V4.1-Flash, n=300)

| Arm | Micro-F1 (%) | Sample-F1 (%) | Tail-F1 (%) | P@5 (%) | Avg Prompt Chars | Δ Sample-F1 (v4 - Arm) | 95% CI | p_holm |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| zero_shot | 50.05 | 52.60 | 48.50 | 17.27 | 1482 | +11.49pp | [+7.49, +15.60] | 0.0012 |
| faithful_ace | 61.49 | 65.80 | 64.08 | 18.20 | 6826 | -1.70pp | [-6.03, +2.52] | 1.0000 |
| reasoning_bank | 56.17 | 60.50 | 57.46 | 18.07 | 3076 | +3.60pp | [-0.50, +7.67] | 0.3295 |
| expel | 67.31 | 70.15 | 69.74 | 18.60 | 8734 | -6.05pp | [-10.73, -1.51] | 0.0580 |
| case_rag_5 | 60.73 | 64.74 | 62.80 | 18.87 | 3831 | -0.65pp | [-4.19, +2.82] | 1.0000 |
| archskill_v2 | 61.34 | 65.38 | 58.92 | 19.20 | 7264 | -1.29pp | [-5.14, +2.42] | 1.0000 |
| **archskill_v4** | **61.81** | **64.09** | **58.75** | **19.80** | 7773 | — | — | — |
