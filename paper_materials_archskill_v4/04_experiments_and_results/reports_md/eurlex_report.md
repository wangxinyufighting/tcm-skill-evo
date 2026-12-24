# ArchSkill v4 (RSME) Cross-Domain Generalization Report: EU Legal Legislation (EuroVoc Taxonomy)

- **Dataset**: `eurlex` (`multi_label`, vocab=100, train stream=12000, LLM eval=300, zero-API eval=1000)
- **Skill Library Compression**: `12000` train cases -> `355` Markdown Skill Cards (**33.8x compression**, 0 raw cases at inference)

## 1. Zero-API Monotonic Scaling Curve

| Stream N | Cards C | Comp | v4 CDM+OSP Micro-F1 | v4 Tail-F1 | v2 Micro-F1 | v2 Tail-F1 | Case-RAG-5 Micro-F1 | kNN-10 Micro-F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 | 16.67x | **44.74** | **42.49** | 40.29 | 37.20 | 42.53 | 43.98 |
| 2000 | 90 | 22.22x | **48.96** | **49.10** | 44.24 | 44.65 | 51.65 | 51.47 |
| 6000 | 222 | 27.03x | **56.73** | **55.87** | 51.72 | 49.95 | 55.27 | 55.62 |
| 12000 | 355 | 33.8x | **60.77** | **60.50** | 56.69 | 56.70 | 58.25 | 58.02 |

## 2. Real Frozen-LLM 7-Arm Comparison (DeepSeek-V4.1-Flash, n=300)

| Arm | Micro-F1 (%) | Sample-F1 (%) | Tail-F1 (%) | P@5 (%) | Avg Prompt Chars | Δ Sample-F1 (v4 - Arm) | 95% CI | p_holm |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| zero_shot | 37.81 | 37.58 | 37.49 | 34.13 | 5087 | +24.64pp | [+21.93, +27.42] | 0.0012 |
| faithful_ace | 47.35 | 47.49 | 49.07 | 45.00 | 13770 | +14.73pp | [+12.17, +17.36] | 0.0012 |
| reasoning_bank | 45.34 | 45.59 | 45.68 | 44.00 | 6974 | +16.63pp | [+13.92, +19.35] | 0.0012 |
| expel | 63.72 | 63.49 | 62.30 | 58.13 | 13062 | -1.27pp | [-2.96, +0.44] | 0.1530 |
| case_rag_5 | 60.91 | 60.02 | 58.37 | 57.33 | 8159 | +2.20pp | [+0.31, +4.10] | 0.0460 |
| archskill_v2 | 57.97 | 57.05 | 55.63 | 54.80 | 9871 | +5.17pp | [+3.32, +7.06] | 0.0012 |
| **archskill_v4** | **62.57** | **62.22** | **60.61** | **57.40** | 9998 | — | — | — |
