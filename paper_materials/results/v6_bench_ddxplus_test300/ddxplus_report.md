# DDXPlus Cross-Domain Clinical Benchmark (`workbuddy-ai/deepseek-v4.1-flash`, split=test, n_train=4000, n_eval=300, 300 groups)

> **100% Pure-LLM External Memory (Zero System-1 Classifier, Zero `release_conditions.json` Leakage)**: 48 OOF-verified pure-JSON Diagnostic Skill Cards (83.3× compression vs 4000 raw patients) with pathognomonic positive cues, missing-mandatory rule-outs, and contraindications.

| Arm | Calls/Case | Primary Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |
|---|---:|---:|---:|---:|---:|---:|
| `S0_ZeroShot_1Call` | 1.00 | **64.33%** | 96.67% | 44.11% | 47.43% | **40.85%** |
| `Self_Consistency_2Call` | 2.00 | **64.00%** | 97.33% | 42.22% | 49.71% | **40.93%** |
| `Case_RAG_1Call` | 1.00 | **87.67%** | 100.00% | 55.49% | 62.80% | **53.68%** |
| `MemRL_1Call` | 1.00 | **87.00%** | 100.00% | 54.33% | 62.32% | **53.19%** |
| `Case_RAG_2Call` | 2.00 | **81.67%** | 97.67% | 45.44% | 50.87% | **43.30%** |
| `Dynamic_Cheatsheet_1Call` | 1.00 | **71.33%** | 97.33% | 43.96% | 49.19% | **41.70%** |
| `ACE_Playbook_1Call` | 1.00 | **58.33%** | 93.33% | 42.20% | 45.46% | **39.19%** |
| `ExpeL_1Call` | 1.00 | **85.00%** | 99.33% | 53.07% | 58.73% | **50.98%** |
| `SkillCard_1Call` | 1.00 | **95.00%** | 99.33% | 73.32% | 78.40% | **70.92%** |
| `SkillCard_2Call_Ortho` | 2.00 | **94.67%** | 99.33% | 67.60% | 61.85% | **59.28%** |
| `SkillCard_NoRuleOut_1Call` | 1.00 | **82.67%** | 99.00% | 58.93% | 77.72% | **60.66%** |

## Paired Patient-Clustered Bootstrap with Holm-Bonferroni (`SkillCard_1Call − Baseline`)

| Comparison | ΔTop-1 (p / p_holm) | ΔDDP (p / p_holm) | ΔDDR (p / p_holm) | **ΔDDF1 (p / p_holm)** |
|---|---|---|---|---|
| `SkillCard_1Call − S0_ZeroShot_1Call` | +30.67pp [+25.33, +36.00]pp (p=0.0001, p_holm=0.0010) | +29.20pp [+26.68, +31.64]pp (p=0.0001, p_holm=0.0010) | +30.96pp [+28.24, +33.65]pp (p=0.0001, p_holm=0.0010) | +30.07pp [+27.68, +32.38]pp (p=0.0001, p_holm=0.0010) |
| `SkillCard_1Call − Self_Consistency_2Call` | +31.00pp [+25.67, +36.33]pp (p=0.0001, p_holm=0.0010) | +31.10pp [+28.63, +33.47]pp (p=0.0001, p_holm=0.0010) | +28.69pp [+25.96, +31.30]pp (p=0.0001, p_holm=0.0010) | +29.99pp [+27.65, +32.26]pp (p=0.0001, p_holm=0.0010) |
| `SkillCard_1Call − Case_RAG_1Call` | +7.33pp [+4.33, +10.67]pp (p=0.0001, p_holm=0.0010) | +17.83pp [+15.23, +20.34]pp (p=0.0001, p_holm=0.0010) | +15.60pp [+12.83, +18.20]pp (p=0.0001, p_holm=0.0010) | +17.24pp [+14.86, +19.61]pp (p=0.0001, p_holm=0.0010) |
| `SkillCard_1Call − MemRL_1Call` | +8.00pp [+4.33, +11.67]pp (p=0.0001, p_holm=0.0010) | +18.98pp [+16.63, +21.34]pp (p=0.0001, p_holm=0.0010) | +16.07pp [+13.56, +18.59]pp (p=0.0001, p_holm=0.0010) | +17.73pp [+15.53, +19.92]pp (p=0.0001, p_holm=0.0010) |
| `SkillCard_1Call − Case_RAG_2Call` | +13.33pp [+9.33, +17.67]pp (p=0.0001, p_holm=0.0010) | +27.88pp [+25.45, +30.26]pp (p=0.0001, p_holm=0.0010) | +27.53pp [+24.79, +30.20]pp (p=0.0001, p_holm=0.0010) | +27.62pp [+25.24, +29.94]pp (p=0.0001, p_holm=0.0010) |
| `SkillCard_1Call − Dynamic_Cheatsheet_1Call` | +23.67pp [+18.67, +28.67]pp (p=0.0001, p_holm=0.0010) | +29.35pp [+26.84, +31.81]pp (p=0.0001, p_holm=0.0010) | +29.20pp [+26.52, +31.87]pp (p=0.0001, p_holm=0.0010) | +29.22pp [+26.91, +31.50]pp (p=0.0001, p_holm=0.0010) |
| `SkillCard_1Call − ACE_Playbook_1Call` | +36.67pp [+31.00, +42.33]pp (p=0.0001, p_holm=0.0010) | +31.12pp [+28.51, +33.66]pp (p=0.0001, p_holm=0.0010) | +32.93pp [+30.24, +35.59]pp (p=0.0001, p_holm=0.0010) | +31.73pp [+29.43, +34.02]pp (p=0.0001, p_holm=0.0010) |
| `SkillCard_1Call − ExpeL_1Call` | +10.00pp [+5.33, +14.67]pp (p=0.0001, p_holm=0.0010) | +20.24pp [+17.58, +22.90]pp (p=0.0001, p_holm=0.0010) | +19.67pp [+16.91, +22.30]pp (p=0.0001, p_holm=0.0010) | +19.94pp [+17.45, +22.40]pp (p=0.0001, p_holm=0.0010) |
| `SkillCard_1Call − SkillCard_2Call_Ortho` | +0.33pp [-1.67, +2.33]pp (p=0.8681, p_holm=0.8681) | +5.72pp [+3.20, +8.28]pp (p=0.0001, p_holm=0.0010) | +16.54pp [+14.02, +19.05]pp (p=0.0001, p_holm=0.0010) | +11.63pp [+9.30, +13.93]pp (p=0.0001, p_holm=0.0010) |
| `SkillCard_1Call − SkillCard_NoRuleOut_1Call` | +12.33pp [+8.67, +16.33]pp (p=0.0001, p_holm=0.0010) | +14.38pp [+12.09, +16.69]pp (p=0.0001, p_holm=0.0010) | +0.67pp [-1.41, +2.70]pp (p=0.5285, p_holm=0.5285) | +10.26pp [+8.26, +12.33]pp (p=0.0001, p_holm=0.0010) |
