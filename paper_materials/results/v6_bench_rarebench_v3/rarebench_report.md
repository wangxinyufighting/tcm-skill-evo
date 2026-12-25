# RareBench Cross-Domain Benchmark (`workbuddy-ai/deepseek-v4.1-flash`, cohorts=RAMEDIS,LIRICAL,HMS,MME, n_train=785, n_eval=337 [seen=255, unseen_OOD=82])

> **100% Pure-LLM External Memory (Zero System-1 Classifier)**: 68 OOF-verified JSON Diagnostic Skill Cards (11.5× compression vs 785 raw patients). Deterministic alias-aware official HPO/OMIM/Orphanet matching.

| Arm | Calls/Case | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Seen Hit@5 | Unseen OOD Hit@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_ZeroShot_1Call` | 1.00 | **27.60%** | 40.06% | **49.55%** | 59.05% | **36.57%** | 54.90% | 32.93% |
| `Self_Consistency_2Call` | 2.00 | **28.19%** | 41.84% | **50.74%** | 61.72% | **37.87%** | 54.90% | 37.80% |
| `Case_RAG_1Call` | 1.00 | **64.39%** | 70.92% | **75.37%** | 78.93% | **68.90%** | 89.41% | 31.71% |
| `MemRL_1Call` | 1.00 | **62.91%** | 69.14% | **71.22%** | 75.37% | **66.83%** | 83.53% | 32.93% |
| `Dynamic_Cheatsheet_1Call` | 1.00 | **31.16%** | 51.04% | **55.79%** | 62.91% | **42.63%** | 63.14% | 32.93% |
| `ACE_Playbook_1Call` | 1.00 | **27.30%** | 42.43% | **51.63%** | 57.57% | **36.66%** | 54.90% | 41.46% |
| `SkillCard_1Call` | 1.00 | **57.27%** | 67.95% | **71.51%** | 74.48% | **63.46%** | 84.31% | 31.71% |
| `CLS_Card_Anchor_1Call` | 1.00 | **63.50%** | 70.62% | **73.00%** | 75.67% | **67.67%** | 87.06% | 29.27% |
| `SkillCard_2Call_Ortho` | 1.77 | **52.52%** | 66.47% | **71.51%** | 76.56% | **60.85%** | 84.31% | 31.71% |
| `CLS_Card_Anchor_2Call` | 1.88 | **61.72%** | 70.92% | **73.59%** | 78.04% | **67.10%** | 87.06% | 31.71% |

## Paired Patient-Clustered Bootstrap with Holm-Bonferroni (`CLS_Card_Anchor_2Call − Baseline`)

| Comparison | ΔHit@1 (p / p_holm) | ΔHit@5 (p / p_holm) | ΔHit@10 (p / p_holm) | ΔMRR@10 (p / p_holm) |
|---|---|---|---|---|
| `CLS_Card_Anchor_2Call − S0_ZeroShot_1Call` | +34.12pp [+27.07, +41.07]pp (p=0.0001, p_holm=0.0009) | +24.04pp [+18.87, +29.50]pp (p=0.0001, p_holm=0.0009) | +18.99pp [+14.50, +23.77]pp (p=0.0001, p_holm=0.0009) | +30.54pp [+25.06, +35.87]pp (p=0.0001, p_holm=0.0009) |
| `CLS_Card_Anchor_2Call − Self_Consistency_2Call` | +33.53pp [+26.48, +40.52]pp (p=0.0001, p_holm=0.0009) | +22.85pp [+17.23, +28.49]pp (p=0.0001, p_holm=0.0009) | +16.32pp [+11.55, +21.26]pp (p=0.0001, p_holm=0.0009) | +29.24pp [+23.50, +34.86]pp (p=0.0001, p_holm=0.0009) |
| `CLS_Card_Anchor_2Call − Case_RAG_1Call` | -2.67pp [-6.57, +1.25]pp (p=0.1934, p_holm=0.5801) | -1.78pp [-5.72, +2.17]pp (p=0.3966, p_holm=0.7931) | -0.89pp [-4.57, +2.74]pp (p=0.6675, p_holm=0.6675) | -1.80pp [-4.91, +1.34]pp (p=0.2542, p_holm=0.7625) |
| `CLS_Card_Anchor_2Call − MemRL_1Call` | -1.19pp [-5.06, +2.74]pp (p=0.5762, p_holm=0.5801) | +2.37pp [-1.18, +6.05]pp (p=0.2160, p_holm=0.7164) | +2.67pp [-1.19, +6.42]pp (p=0.1835, p_holm=0.4680) | +0.27pp [-2.76, +3.31]pp (p=0.8557, p_holm=1.0000) |
| `CLS_Card_Anchor_2Call − Dynamic_Cheatsheet_1Call` | +30.56pp [+23.94, +37.11]pp (p=0.0001, p_holm=0.0009) | +17.80pp [+12.60, +23.26]pp (p=0.0001, p_holm=0.0009) | +15.13pp [+10.14, +20.36]pp (p=0.0001, p_holm=0.0009) | +24.47pp [+19.51, +29.32]pp (p=0.0001, p_holm=0.0009) |
| `CLS_Card_Anchor_2Call − ACE_Playbook_1Call` | +34.42pp [+27.38, +41.32]pp (p=0.0001, p_holm=0.0009) | +21.96pp [+15.71, +28.24]pp (p=0.0001, p_holm=0.0009) | +20.47pp [+14.83, +26.05]pp (p=0.0001, p_holm=0.0009) | +30.45pp [+24.71, +36.13]pp (p=0.0001, p_holm=0.0009) |
| `CLS_Card_Anchor_2Call − SkillCard_1Call` | +4.45pp [+0.87, +8.31]pp (p=0.0210, p_holm=0.0840) | +2.08pp [-0.59, +4.84]pp (p=0.1433, p_holm=0.7164) | +3.56pp [+1.12, +6.21]pp (p=0.0079, p_holm=0.0395) | +3.64pp [+1.20, +6.31]pp (p=0.0051, p_holm=0.0204) |
| `CLS_Card_Anchor_2Call − CLS_Card_Anchor_1Call` | -1.78pp [-4.68, +1.19]pp (p=0.2596, p_holm=0.5801) | +0.59pp [-2.03, +3.19]pp (p=0.6882, p_holm=0.7931) | +2.37pp [+0.00, +4.80]pp (p=0.0554, p_holm=0.2216) | -0.56pp [-2.59, +1.52]pp (p=0.5937, p_holm=1.0000) |
| `CLS_Card_Anchor_2Call − SkillCard_2Call_Ortho` | +9.20pp [+4.13, +15.09]pp (p=0.0013, p_holm=0.0065) | +2.08pp [-0.58, +4.79]pp (p=0.1456, p_holm=0.7164) | +1.48pp [-0.30, +3.53]pp (p=0.1560, p_holm=0.4680) | +6.25pp [+3.01, +9.77]pp (p=0.0003, p_holm=0.0015) |
