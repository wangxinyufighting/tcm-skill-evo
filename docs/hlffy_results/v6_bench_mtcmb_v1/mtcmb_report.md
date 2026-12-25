# MTCMB External Clinical Benchmark (`workbuddy-ai/deepseek-v4.1-flash`, PTM Pure-JSON Cards = 162)

## Suite 1 — MTCMB `TCM-FRD + TCM-Diagnosis` (`n=200`, Zero-Shot Cross-Domain Transfer from PTM, 4-Stage `理—法—方—药`)

| Arm | Calls | P@5 | F1@5 | Set-F1 | Jaccard | 辨理 F1 (`证名`) | 立法 F1 (`治法`) | 选方 F1 (`方剂`) | LFFY Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_ZeroShot_1Call` | 1.00 | **64.60%** | **46.44%** | 55.41% | 41.66% | 46.73% | 58.50% | 58.18% | **54.47%** |
| `Self_Consistency_2Call` | 2.00 | **64.00%** | **45.93%** | 54.69% | 40.77% | 46.73% | 58.50% | 58.18% | **54.47%** |
| `Case_RAG_PTM_1Call` | 1.00 | **64.30%** | **45.79%** | 55.10% | 41.26% | 43.82% | 54.81% | 53.54% | **50.72%** |
| `ACE_Playbook_PTM_1Call` | 1.00 | **61.00%** | **43.90%** | 51.23% | 37.66% | 43.04% | 55.48% | 46.65% | **48.39%** |
| `Distilled_Card_PTM_1Call` | 1.00 | **61.30%** | **44.13%** | 52.26% | 38.60% | 44.25% | 56.14% | 51.46% | **50.62%** |
| `Distilled_Card_PTM_2Call` | 2.00 | **63.40%** | **45.72%** | 53.79% | 39.55% | 43.83% | 55.54% | 57.44% | **52.27%** |

### Paired Clustered Bootstrap (`Distilled_Card_PTM_2Call − Baseline`)
| Comparison | ΔP@5 | ΔF1@5 | ΔSet-F1 | ΔLFFY Avg |
|---|---|---|---|---|
| `Distilled_Card_PTM_2Call − S0_ZeroShot_1Call` | -1.20pp [-2.60, +0.10]pp (p=0.0974, p_holm=0.4870) | -0.72pp [-1.65, +0.21]pp (p=0.1306, p_holm=0.6349) | -1.61pp [-2.58, -0.64]pp (p=0.0012, p_holm=0.0060) | -2.20pp [-3.12, -1.29]pp (p=0.0001, p_holm=0.0005) |
| `Distilled_Card_PTM_2Call − Self_Consistency_2Call` | -0.60pp [-2.80, +1.60]pp (p=0.6277, p_holm=1.0000) | -0.21pp [-1.80, +1.43]pp (p=0.8054, p_holm=1.0000) | -0.89pp [-2.21, +0.45]pp (p=0.1941, p_holm=0.5210) | -2.20pp [-3.12, -1.29]pp (p=0.0001, p_holm=0.0005) |
| `Distilled_Card_PTM_2Call − Case_RAG_PTM_1Call` | -0.90pp [-4.20, +2.40]pp (p=0.6069, p_holm=1.0000) | -0.07pp [-2.41, +2.33]pp (p=0.9544, p_holm=1.0000) | -1.30pp [-3.40, +0.77]pp (p=0.2191, p_holm=0.5210) | +1.55pp [-0.74, +3.84]pp (p=0.1847, p_holm=0.3366) |
| `Distilled_Card_PTM_2Call − ACE_Playbook_PTM_1Call` | +2.40pp [-0.90, +5.60]pp (p=0.1636, p_holm=0.6543) | +1.82pp [-0.52, +4.18]pp (p=0.1270, p_holm=0.6349) | +2.57pp [+0.36, +4.85]pp (p=0.0261, p_holm=0.1044) | +3.88pp [+1.80, +6.00]pp (p=0.0007, p_holm=0.0021) |
| `Distilled_Card_PTM_2Call − Distilled_Card_PTM_1Call` | +2.10pp [-1.10, +5.40]pp (p=0.2214, p_holm=0.6641) | +1.59pp [-0.70, +3.95]pp (p=0.1805, p_holm=0.6349) | +1.54pp [-0.63, +3.75]pp (p=0.1737, p_holm=0.5210) | +1.65pp [-0.68, +4.01]pp (p=0.1683, p_holm=0.3366) |

## Suite 2 — MTCMB `TCM-PR` (`n=100`, Real-World ~1,300-Char Hospital EMRs, Strictly Causal Prequential Stream)

| Arm | Calls | P@5 | F1@5 | Set-F1 | Jaccard | Official `Task2_Score` |
|---|---:|---:|---:|---:|---:|---:|
| `S0_ZeroShot_1Call` | 1.00 | **42.60%** | **21.31%** | 32.30% | 19.90% | **45.16%** |
| `Self_Consistency_2Call` | 2.00 | **41.40%** | **20.66%** | 34.05% | 21.14% | **45.73%** |
| `Case_RAG_Online_1Call` | 1.00 | **42.60%** | **21.07%** | 33.74% | 21.04% | **46.28%** |
| `SkillCard_Online_CLS_2Call` | 2.00 | **41.60%** | **20.68%** | 34.68% | 21.64% | **46.72%** |

### Paired Clustered Bootstrap (`SkillCard_Online_CLS_2Call − Baseline`)
| Comparison | ΔP@5 | ΔF1@5 | ΔSet-F1 | ΔTask2_Score |
|---|---|---|---|---|
| `SkillCard_Online_CLS_2Call − S0_ZeroShot_1Call` | -1.00pp [-3.60, +1.60]pp (p=0.4852, p_holm=1.0000) | -0.63pp [-1.96, +0.70]pp (p=0.3458, p_holm=1.0000) | +2.39pp [+1.37, +3.47]pp (p=0.0001, p_holm=0.0003) | +1.56pp [+0.87, +2.29]pp (p=0.0001, p_holm=0.0003) |
| `SkillCard_Online_CLS_2Call − Self_Consistency_2Call` | +0.20pp [-2.80, +3.20]pp (p=0.9505, p_holm=1.0000) | +0.03pp [-1.55, +1.55]pp (p=0.9717, p_holm=1.0000) | +0.64pp [-0.69, +2.00]pp (p=0.3525, p_holm=0.7049) | +1.00pp [+0.00, +2.02]pp (p=0.0537, p_holm=0.1074) |
| `SkillCard_Online_CLS_2Call − Case_RAG_Online_1Call` | -1.00pp [-4.60, +2.40]pp (p=0.6063, p_holm=1.0000) | -0.39pp [-2.20, +1.40]pp (p=0.6730, p_holm=1.0000) | +0.94pp [-1.25, +3.13]pp (p=0.3905, p_holm=0.7049) | +0.44pp [-0.89, +1.74]pp (p=0.5088, p_holm=0.5088) |
