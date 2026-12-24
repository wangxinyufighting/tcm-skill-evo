# ArchSkill v4 (RSME) Cross-Domain Generalization Report: US-GAAP Financial Accounting (FiNER-139 XBRL)

- **Dataset**: `finer` (`single_label`, vocab=139, train stream=12000, LLM eval=300, zero-API eval=1000)
- **Skill Library Compression**: `12000` train cases -> `140` Markdown Skill Cards (**85.7x compression**, 0 raw cases at inference)

## 1. Zero-API Monotonic Scaling Curve

| Stream N | Cards C | Comp | v4 CDM+OSP Acc@1 | v4 Top-2 Acc@1 | v2 EB-DAMR Acc@1 | Case-RAG-5 Vote | kNN-10 | v4 Recall@2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 | 16.67x | **22.10** | 22.40 | 20.40 | 28.90 | 32.60 | 28.50 |
| 2000 | 105 | 19.05x | **49.30** | 49.30 | 41.70 | 38.60 | 39.10 | 64.30 |
| 6000 | 139 | 43.17x | **59.60** | 59.50 | 49.40 | 41.60 | 44.20 | 75.40 |
| 12000 | 140 | 85.71x | **64.90** | 64.90 | 55.90 | 44.40 | 46.10 | 80.50 |

## 2. Real Frozen-LLM 7-Arm Comparison (DeepSeek-V4.1-Flash, n=300)

| Arm | Acc@1 (%) | Macro-F1 (%) | Recall@2 (%) | Avg Prompt Chars | Δ Acc@1 (v4 - Arm) | 95% CI | p_holm |
|---|---:|---:|---:|---:|---:|---|---:|
| zero_shot | 77.33 | 70.64 | 81.33 | 7161 | +6.67pp | [+3.00, +10.67] | 0.0090 |
| faithful_ace | 80.33 | 74.54 | 83.00 | 13419 | +3.67pp | [-0.33, +7.67] | 0.2897 |
| reasoning_bank | 76.33 | 71.79 | 77.67 | 8894 | +7.67pp | [+3.67, +12.00] | 0.0036 |
| expel | 82.67 | 77.95 | 84.67 | 13886 | +1.33pp | [-2.00, +4.67] | 1.0000 |
| case_rag_5 | 83.67 | 80.66 | 87.33 | 9006 | +0.33pp | [-3.33, +4.00] | 1.0000 |
| archskill_v2 | 80.67 | 75.03 | 85.33 | 11580 | +3.33pp | [+0.33, +6.34] | 0.2336 |
| **archskill_v4** | **84.00** | **74.91** | **88.33** | 11949 | — | — | — |
