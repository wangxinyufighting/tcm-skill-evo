# ArchSkill v4 (RSME) Cross-Domain Generalization Report: Biomedical Chemical-Protein Directional Interaction (BioCreative VI ChemProt)

- **Dataset**: `chemprot` (`single_label`, vocab=5, train stream=6599, LLM eval=300, zero-API eval=1000)
- **Skill Library Compression**: `6599` train cases -> `30` Markdown Skill Cards (**220.0x compression**, 0 raw cases at inference)

## 1. Zero-API Monotonic Scaling Curve

| Stream N | Cards C | Comp | v4 CDM+OSP Acc@1 | v4 Top-2 Acc@1 | v2 EB-DAMR Acc@1 | Case-RAG-5 Vote | kNN-10 | v4 Recall@2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 | 16.67x | **59.80** | 59.80 | 57.60 | 58.20 | 57.60 | 76.40 |
| 2000 | 30 | 66.67x | **65.20** | 65.20 | 63.90 | 59.20 | 61.20 | 82.30 |
| 4000 | 30 | 133.33x | **67.30** | 67.30 | 58.60 | 60.80 | 60.20 | 84.00 |
| 6599 | 30 | 219.97x | **69.20** | 69.20 | 64.10 | 58.40 | 61.40 | 84.60 |

## 2. Real Frozen-LLM 7-Arm Comparison (DeepSeek-V4.1-Flash, n=300)

| Arm | Acc@1 (%) | Macro-F1 (%) | Recall@2 (%) | Avg Prompt Chars | Δ Acc@1 (v4 - Arm) | 95% CI | p_holm |
|---|---:|---:|---:|---:|---:|---|---:|
| zero_shot | 63.33 | 67.25 | 64.00 | 2372 | +28.00pp | [+22.33, +33.67] | 0.0012 |
| faithful_ace | 92.00 | 89.43 | 93.33 | 5278 | -0.67pp | [-4.00, +2.67] | 1.0000 |
| reasoning_bank | 89.67 | 85.70 | 90.00 | 4153 | +1.67pp | [-1.67, +5.00] | 1.0000 |
| expel | 93.67 | 90.84 | 94.00 | 9890 | -2.33pp | [-5.67, +1.00] | 1.0000 |
| case_rag_5 | 85.67 | 82.37 | 87.00 | 5053 | +5.67pp | [+1.67, +9.67] | 0.0500 |
| archskill_v2 | 91.00 | 87.58 | 95.00 | 8431 | +0.33pp | [-2.67, +3.33] | 1.0000 |
| **archskill_v4** | **91.33** | **88.94** | **94.33** | 8217 | — | — | — |
