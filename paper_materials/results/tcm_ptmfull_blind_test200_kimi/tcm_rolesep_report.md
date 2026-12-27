# TCM Role-Separated Pure-Symbolic Gated Benchmark — `PTM_FULL` (`workbuddy-ai/kimi-k3.2-flash`, `test[0:200]`, 167 text groups)

> **Zero Floats / True Byte Compression Verified**: `57` syndrome cards + `0` high-lift `±` jiajian rules = **`16.5 KB`** vs `516.9 KB` raw train `text+herbs` (**TRUE `31.4×` byte compression**, `0` build LLM calls, `0` raw patient records stored, `min_sim=0.16`, gate coverage `106/200`).
> **True Pre-Filter Safety**: `RawSafe` measures compatibility BEFORE unified safety post-filtering.

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Calls | P@5 | Head | Tail | F1@5 | **IPS_P@5** | Macro_R@5 | NDCG@5 | RawSafe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_TFIDF_Ridge` | 137578.0 | 0 | 0.0 | 0.00 | **35.10%** | 31.00% | 4.10% | **24.91%** | **16.38%** | 4.73% | 25.52% | 98.50% |
| `Oracle_Ridge_PopDebias` | 137578.0 | 0 | 0.0 | 0.00 | **34.50%** | 29.30% | 5.20% | **24.61%** | **17.04%** | 5.56% | 25.48% | 97.50% |
| `SymbolicCard_NoLLM_RuleScore` | 16.5 | 0 | 0.0 | 0.00 | **13.90%** | 8.90% | 5.00% | **9.17%** | **7.97%** | 3.27% | 9.91% | 99.00% |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 0.3 | 1.00 | **28.00%** | 15.50% | 12.50% | **20.29%** | **21.72%** | 12.27% | 24.01% | 99.00% |
| `Case_RAG_k5_1Call` | 516.9 | 0 | 0.8 | 1.00 | **29.40%** | 14.70% | 14.70% | **21.43%** | **24.62%** | 14.86% | 24.74% | 98.50% |
| `ACE_Expanded_1Call` | 6.2 | 20 | 2.2 | 1.00 | **27.20%** | 14.50% | 12.70% | **20.00%** | **20.74%** | 11.24% | 24.01% | 95.00% |
| `SymbolicCard_Gated_1Call` | 16.5 | 0 | 0.5 | 1.00 | **28.60%** | 15.00% | 13.60% | **20.69%** | **21.79%** | 11.68% | 23.50% | 99.00% |
| `SymbolicCard_Gated_2Call_Adaptive` | 16.5 | 0 | 0.6 | 1.53 | **28.50%** | 15.50% | 13.00% | **20.65%** | **22.27%** | 12.66% | 24.24% | 99.00% |

## Pre-Registered Paired Bootstrap (`SymbolicCard_Gated_2Call_Adaptive − Comparator`)
| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|
| `Oracle_TFIDF_Ridge` | -6.60pp [-10.93, -2.49]pp (p=0.0022, p_holm=0.0132) | -4.26pp [-7.52, -1.14]pp (p=0.0091, p_holm=0.0546) | +8.90pp [+6.20, +11.63]pp (p=0.0001, p_holm=0.0007) | +5.89pp [+2.43, +9.33]pp (p=0.0008, p_holm=0.0048) |
| `Oracle_Ridge_PopDebias` | -6.00pp [-10.22, -1.95]pp (p=0.0053, p_holm=0.0265) | -3.96pp [-7.17, -0.89]pp (p=0.0127, p_holm=0.0635) | +7.80pp [+5.02, +10.54]pp (p=0.0001, p_holm=0.0007) | +5.23pp [+1.76, +8.66]pp (p=0.0029, p_holm=0.0145) |
| `SymbolicCard_NoLLM_RuleScore` | +14.60pp [+10.10, +19.14]pp (p=0.0001, p_holm=0.0007) | +11.48pp [+8.18, +14.80]pp (p=0.0001, p_holm=0.0007) | +8.00pp [+5.36, +10.65]pp (p=0.0001, p_holm=0.0007) | +14.30pp [+10.73, +17.92]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | +0.50pp [-0.10, +1.19]pp (p=0.1447, p_holm=0.5787) | +0.36pp [-0.05, +0.89]pp (p=0.1323, p_holm=0.5291) | +0.50pp [+0.00, +1.14]pp (p=0.1104, p_holm=0.4416) | +0.56pp [+0.01, +1.28]pp (p=0.0826, p_holm=0.3304) |
| `Case_RAG_k5_1Call` | -0.90pp [-3.70, +1.82]pp (p=0.5332, p_holm=1.0000) | -0.78pp [-3.05, +1.36]pp (p=0.4935, p_holm=1.0000) | -1.70pp [-3.88, +0.32]pp (p=0.1251, p_holm=0.4416) | -2.35pp [-5.18, +0.35]pp (p=0.0980, p_holm=0.3304) |
| `ACE_Expanded_1Call` | +1.30pp [-1.42, +3.98]pp (p=0.3649, p_holm=1.0000) | +0.65pp [-1.46, +2.74]pp (p=0.5468, p_holm=1.0000) | +0.30pp [-1.62, +2.15]pp (p=0.7745, p_holm=1.0000) | +1.53pp [-0.83, +3.93]pp (p=0.2108, p_holm=0.4216) |
| `SymbolicCard_Gated_1Call` | -0.10pp [-2.78, +2.42]pp (p=0.9563, p_holm=1.0000) | -0.04pp [-1.85, +1.67]pp (p=0.9636, p_holm=1.0000) | -0.60pp [-2.64, +1.26]pp (p=0.5561, p_holm=1.0000) | +0.48pp [-1.96, +2.83]pp (p=0.6801, p_holm=0.6801) |

## Pre-Registered Paired Bootstrap (`SymbolicCard_Gated_1Call − Comparator`)
| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|
| `Oracle_TFIDF_Ridge` | -6.50pp [-10.50, -2.69]pp (p=0.0009, p_holm=0.0054) | -4.21pp [-7.19, -1.29]pp (p=0.0036, p_holm=0.0216) | +9.50pp [+7.17, +11.98]pp (p=0.0001, p_holm=0.0007) | +5.41pp [+2.35, +8.62]pp (p=0.0004, p_holm=0.0024) |
| `Oracle_Ridge_PopDebias` | -5.90pp [-9.85, -2.18]pp (p=0.0035, p_holm=0.0175) | -3.92pp [-6.88, -1.11]pp (p=0.0076, p_holm=0.0380) | +8.40pp [+6.06, +10.77]pp (p=0.0001, p_holm=0.0007) | +4.75pp [+1.72, +7.85]pp (p=0.0020, p_holm=0.0100) |
| `SymbolicCard_NoLLM_RuleScore` | +14.70pp [+10.83, +18.70]pp (p=0.0001, p_holm=0.0007) | +11.53pp [+8.66, +14.51]pp (p=0.0001, p_holm=0.0007) | +8.60pp [+6.31, +10.95]pp (p=0.0001, p_holm=0.0007) | +13.82pp [+10.79, +16.96]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | +0.60pp [-1.93, +3.32]pp (p=0.6681, p_holm=1.0000) | +0.40pp [-1.33, +2.27]pp (p=0.6615, p_holm=1.0000) | +1.10pp [-0.79, +3.19]pp (p=0.2900, p_holm=1.0000) | +0.07pp [-2.30, +2.52]pp (p=0.9515, p_holm=1.0000) |
| `Case_RAG_k5_1Call` | -0.80pp [-3.48, +1.94]pp (p=0.5714, p_holm=1.0000) | -0.74pp [-2.91, +1.43]pp (p=0.5017, p_holm=1.0000) | -1.10pp [-3.23, +1.03]pp (p=0.3171, p_holm=1.0000) | -2.83pp [-5.74, +0.07]pp (p=0.0553, p_holm=0.2212) |
| `ACE_Expanded_1Call` | +1.40pp [-1.43, +4.38]pp (p=0.3570, p_holm=1.0000) | +0.69pp [-1.45, +2.93]pp (p=0.5380, p_holm=1.0000) | +0.90pp [-1.29, +3.11]pp (p=0.4306, p_holm=1.0000) | +1.05pp [-1.54, +3.75]pp (p=0.4307, p_holm=1.0000) |
| `SymbolicCard_Gated_2Call_Adaptive` | +0.10pp [-2.42, +2.78]pp (p=0.9563, p_holm=1.0000) | +0.04pp [-1.67, +1.85]pp (p=0.9636, p_holm=1.0000) | +0.60pp [-1.26, +2.64]pp (p=0.5561, p_holm=1.0000) | -0.48pp [-2.83, +1.96]pp (p=0.6801, p_holm=1.0000) |
