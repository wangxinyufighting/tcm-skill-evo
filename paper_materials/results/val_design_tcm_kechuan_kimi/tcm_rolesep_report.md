# TCM Role-Separated Pure-Symbolic Gated Benchmark — `KECHUAN` (`workbuddy-ai/kimi-k3.2-flash`, `val[0:100]`, 87 text groups)

> **Zero Floats / True Byte Compression Verified**: `31` syndrome cards + `75` high-lift `±` jiajian rules = **`14.5 KB`** vs `694.4 KB` raw train `text+herbs` (**TRUE `48.1×` byte compression**, `0` build LLM calls, `0` raw patient records stored, `min_sim=0.16`, gate coverage `76/100`).
> **True Pre-Filter Safety**: `RawSafe` measures compatibility BEFORE unified safety post-filtering.

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Calls | P@5 | Head | Tail | F1@5 | **IPS_P@5** | Macro_R@5 | NDCG@5 | RawSafe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_TFIDF_Ridge` | 167192.1 | 0 | 0.0 | 0.00 | **38.40%** | 34.40% | 4.00% | **29.17%** | **17.66%** | 6.00% | 31.48% | 99.00% |
| `Oracle_Ridge_PopDebias` | 167192.1 | 0 | 0.0 | 0.00 | **38.40%** | 33.00% | 5.40% | **29.29%** | **18.55%** | 6.61% | 32.10% | 96.00% |
| `SymbolicCard_NoLLM_RuleScore` | 14.5 | 0 | 0.0 | 0.00 | **19.60%** | 14.60% | 5.00% | **14.50%** | **10.90%** | 5.17% | 16.67% | 100.00% |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 0.3 | 1.00 | **27.80%** | 15.20% | 12.60% | **20.98%** | **23.06%** | 12.16% | 26.62% | 99.00% |
| `Case_RAG_k5_1Call` | 694.4 | 0 | 0.8 | 1.00 | **37.00%** | 18.40% | 18.60% | **27.85%** | **30.45%** | 16.39% | 36.10% | 99.00% |
| `ACE_Expanded_1Call` | 7.8 | 20 | 2.7 | 1.00 | **27.80%** | 15.20% | 12.60% | **21.32%** | **21.28%** | 9.86% | 25.96% | 97.00% |
| `SymbolicCard_Gated_1Call` | 14.5 | 0 | 0.7 | 1.00 | **28.60%** | 18.20% | 10.40% | **22.18%** | **20.03%** | 10.20% | 26.35% | 99.00% |
| `SymbolicCard_Gated_2Call_NoJiajian` | 8.9 | 0 | 0.7 | 1.70 | **29.60%** | 15.40% | 14.20% | **22.27%** | **24.93%** | 13.45% | 27.00% | 99.00% |
| `SymbolicCard_Gated_2Call_Adaptive` | 14.5 | 0 | 0.8 | 1.76 | **27.40%** | 14.40% | 13.00% | **20.48%** | **23.22%** | 12.57% | 25.76% | 99.00% |

## Pre-Registered Paired Bootstrap (`SymbolicCard_Gated_2Call_Adaptive − Comparator`)
| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|
| `Oracle_TFIDF_Ridge` | -11.00pp [-17.43, -4.65]pp (p=0.0010, p_holm=0.0080) | -8.70pp [-13.75, -3.70]pp (p=0.0008, p_holm=0.0064) | +9.00pp [+4.76, +13.60]pp (p=0.0003, p_holm=0.0021) | +5.56pp [-0.26, +11.91]pp (p=0.0759, p_holm=0.3795) |
| `Oracle_Ridge_PopDebias` | -11.00pp [-17.50, -4.65]pp (p=0.0011, p_holm=0.0080) | -8.81pp [-14.12, -3.57]pp (p=0.0012, p_holm=0.0084) | +7.60pp [+3.20, +12.21]pp (p=0.0012, p_holm=0.0072) | +4.67pp [-1.38, +11.20]pp (p=0.1423, p_holm=0.5691) |
| `SymbolicCard_NoLLM_RuleScore` | +7.80pp [+1.18, +14.20]pp (p=0.0214, p_holm=0.0856) | +5.97pp [+0.42, +11.42]pp (p=0.0327, p_holm=0.1308) | +8.00pp [+4.20, +11.92]pp (p=0.0001, p_holm=0.0008) | +12.32pp [+6.70, +18.20]pp (p=0.0002, p_holm=0.0016) |
| `S0_ZeroShot_1Call` | -0.40pp [-2.24, +1.37]pp (p=0.6978, p_holm=1.0000) | -0.50pp [-1.84, +0.64]pp (p=0.4229, p_holm=1.0000) | +0.40pp [-0.80, +1.70]pp (p=0.5875, p_holm=1.0000) | +0.16pp [-1.32, +1.70]pp (p=0.8229, p_holm=0.8229) |
| `Case_RAG_k5_1Call` | -9.60pp [-15.84, -3.88]pp (p=0.0017, p_holm=0.0102) | -7.37pp [-12.68, -2.57]pp (p=0.0044, p_holm=0.0220) | -5.60pp [-9.41, -1.68]pp (p=0.0062, p_holm=0.0310) | -7.23pp [-13.14, -1.41]pp (p=0.0145, p_holm=0.0870) |
| `ACE_Expanded_1Call` | -0.40pp [-5.15, +4.00]pp (p=0.8831, p_holm=1.0000) | -0.84pp [-5.02, +2.79]pp (p=0.6708, p_holm=1.0000) | +0.40pp [-2.63, +3.67]pp (p=0.8281, p_holm=1.0000) | +1.95pp [-2.17, +6.53]pp (p=0.3636, p_holm=0.7271) |
| `SymbolicCard_Gated_1Call` | -1.20pp [-6.00, +3.43]pp (p=0.6328, p_holm=1.0000) | -1.70pp [-5.66, +2.02]pp (p=0.3825, p_holm=1.0000) | +2.60pp [-0.77, +5.89]pp (p=0.1264, p_holm=0.3792) | +3.19pp [-1.23, +7.84]pp (p=0.1658, p_holm=0.5691) |
| `SymbolicCard_Gated_2Call_NoJiajian` | -2.20pp [-3.67, -0.99]pp (p=0.0026, p_holm=0.0130) | -1.80pp [-3.04, -0.77]pp (p=0.0028, p_holm=0.0168) | -1.20pp [-2.20, -0.39]pp (p=0.0124, p_holm=0.0496) | -1.71pp [-2.98, -0.66]pp (p=0.0056, p_holm=0.0392) |

## Pre-Registered Paired Bootstrap (`SymbolicCard_Gated_1Call − Comparator`)
| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|
| `Oracle_TFIDF_Ridge` | -9.80pp [-15.19, -4.38]pp (p=0.0004, p_holm=0.0032) | -7.00pp [-11.13, -2.71]pp (p=0.0014, p_holm=0.0098) | +6.40pp [+2.74, +10.50]pp (p=0.0018, p_holm=0.0108) | +2.37pp [-1.94, +7.30]pp (p=0.3172, p_holm=0.9515) |
| `Oracle_Ridge_PopDebias` | -9.80pp [-15.29, -4.31]pp (p=0.0004, p_holm=0.0032) | -7.11pp [-11.48, -2.63]pp (p=0.0020, p_holm=0.0120) | +5.00pp [+0.99, +9.29]pp (p=0.0216, p_holm=0.0955) | +1.48pp [-3.16, +6.57]pp (p=0.5511, p_holm=1.0000) |
| `SymbolicCard_NoLLM_RuleScore` | +9.00pp [+3.75, +14.46]pp (p=0.0012, p_holm=0.0072) | +7.67pp [+3.54, +11.98]pp (p=0.0002, p_holm=0.0016) | +5.40pp [+2.77, +8.43]pp (p=0.0005, p_holm=0.0040) | +9.13pp [+5.12, +13.43]pp (p=0.0001, p_holm=0.0008) |
| `S0_ZeroShot_1Call` | +0.80pp [-4.00, +5.74]pp (p=0.7625, p_holm=1.0000) | +1.20pp [-2.61, +5.21]pp (p=0.5497, p_holm=1.0000) | -2.20pp [-5.45, +1.01]pp (p=0.1935, p_holm=0.3870) | -3.03pp [-7.61, +1.32]pp (p=0.1791, p_holm=0.8289) |
| `Case_RAG_k5_1Call` | -8.40pp [-13.74, -3.30]pp (p=0.0025, p_holm=0.0125) | -5.68pp [-10.04, -1.46]pp (p=0.0103, p_holm=0.0515) | -8.20pp [-12.73, -3.80]pp (p=0.0007, p_holm=0.0049) | -10.42pp [-16.30, -5.04]pp (p=0.0010, p_holm=0.0070) |
| `ACE_Expanded_1Call` | +0.80pp [-5.56, +6.81]pp (p=0.8057, p_holm=1.0000) | +0.85pp [-4.85, +6.01]pp (p=0.7490, p_holm=1.0000) | -2.20pp [-5.80, +1.41]pp (p=0.2489, p_holm=0.3870) | -1.25pp [-6.33, +3.72]pp (p=0.6204, p_holm=1.0000) |
| `SymbolicCard_Gated_2Call_NoJiajian` | -1.00pp [-5.49, +3.71]pp (p=0.6882, p_holm=1.0000) | -0.10pp [-3.72, +3.72]pp (p=0.9575, p_holm=1.0000) | -3.80pp [-7.06, -0.78]pp (p=0.0191, p_holm=0.0955) | -4.91pp [-9.45, -0.54]pp (p=0.0310, p_holm=0.1860) |
| `SymbolicCard_Gated_2Call_Adaptive` | +1.20pp [-3.43, +6.00]pp (p=0.6328, p_holm=1.0000) | +1.70pp [-2.02, +5.66]pp (p=0.3825, p_holm=1.0000) | -2.60pp [-5.89, +0.77]pp (p=0.1264, p_holm=0.3792) | -3.19pp [-7.84, +1.23]pp (p=0.1658, p_holm=0.8289) |
