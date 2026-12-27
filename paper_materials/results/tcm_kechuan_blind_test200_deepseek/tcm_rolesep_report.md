# TCM Role-Separated Pure-Symbolic Gated Benchmark — `KECHUAN` (`workbuddy-ai/deepseek-v4.1-flash`, `test[0:200]`, 162 text groups)

> **Zero Floats / True Byte Compression Verified**: `31` syndrome cards + `0` high-lift `±` jiajian rules = **`8.9 KB`** vs `694.4 KB` raw train `text+herbs` (**TRUE `78.3×` byte compression**, `0` build LLM calls, `0` raw patient records stored, `min_sim=0.16`, gate coverage `137/200`).
> **True Pre-Filter Safety**: `RawSafe` measures compatibility BEFORE unified safety post-filtering.

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Calls | P@5 | Head | Tail | F1@5 | **IPS_P@5** | Macro_R@5 | NDCG@5 | RawSafe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_TFIDF_Ridge` | 167192.1 | 0 | 0.0 | 0.00 | **39.30%** | 35.80% | 3.50% | **28.03%** | **18.07%** | 4.95% | 29.23% | 99.50% |
| `Oracle_Ridge_PopDebias` | 167192.1 | 0 | 0.0 | 0.00 | **39.20%** | 34.00% | 5.20% | **27.91%** | **18.90%** | 5.64% | 29.35% | 97.00% |
| `SymbolicCard_NoLLM_RuleScore` | 8.9 | 0 | 0.0 | 0.00 | **22.30%** | 16.60% | 5.70% | **16.22%** | **12.47%** | 3.95% | 16.78% | 99.00% |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 0.3 | 1.00 | **34.70%** | 21.40% | 13.30% | **24.96%** | **23.76%** | 9.39% | 28.01% | 99.00% |
| `Case_RAG_k5_1Call` | 694.4 | 0 | 0.8 | 1.00 | **37.90%** | 23.40% | 14.50% | **27.47%** | **26.78%** | 10.55% | 32.70% | 99.00% |
| `ACE_Expanded_1Call` | 7.7 | 20 | 2.6 | 1.00 | **32.20%** | 21.80% | 10.40% | **23.14%** | **20.32%** | 7.58% | 25.92% | 98.50% |
| `SymbolicCard_Gated_1Call` | 8.9 | 0 | 0.6 | 1.00 | **31.50%** | 20.70% | 10.80% | **22.67%** | **20.51%** | 7.57% | 24.79% | 99.00% |
| `SymbolicCard_Gated_2Call_Adaptive` | 8.9 | 0 | 0.7 | 1.69 | **34.20%** | 21.00% | 13.20% | **24.53%** | **23.54%** | 9.52% | 27.23% | 99.50% |

## Pre-Registered Paired Bootstrap (`SymbolicCard_Gated_2Call_Adaptive − Comparator`)
| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|
| `Oracle_TFIDF_Ridge` | -5.10pp [-8.81, -1.28]pp (p=0.0081, p_holm=0.0450) | -3.49pp [-6.18, -0.72]pp (p=0.0123, p_holm=0.0738) | +9.70pp [+7.16, +12.40]pp (p=0.0001, p_holm=0.0007) | +5.47pp [+2.26, +9.01]pp (p=0.0015, p_holm=0.0090) |
| `Oracle_Ridge_PopDebias` | -5.00pp [-8.64, -1.25]pp (p=0.0075, p_holm=0.0450) | -3.37pp [-6.06, -0.66]pp (p=0.0137, p_holm=0.0738) | +8.00pp [+5.38, +10.74]pp (p=0.0001, p_holm=0.0007) | +4.64pp [+1.38, +8.24]pp (p=0.0079, p_holm=0.0316) |
| `SymbolicCard_NoLLM_RuleScore` | +11.90pp [+7.53, +16.21]pp (p=0.0001, p_holm=0.0007) | +8.32pp [+5.15, +11.46]pp (p=0.0001, p_holm=0.0007) | +7.50pp [+5.05, +10.25]pp (p=0.0001, p_holm=0.0007) | +11.07pp [+7.61, +14.68]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | -0.50pp [-2.15, +1.19]pp (p=0.5726, p_holm=0.5726) | -0.42pp [-1.68, +0.82]pp (p=0.5013, p_holm=0.5013) | -0.10pp [-1.20, +0.96]pp (p=0.8938, p_holm=0.8938) | -0.22pp [-1.36, +0.92]pp (p=0.7029, p_holm=0.7029) |
| `Case_RAG_k5_1Call` | -3.70pp [-6.94, -0.63]pp (p=0.0235, p_holm=0.0940) | -2.93pp [-5.34, -0.65]pp (p=0.0152, p_holm=0.0738) | -1.30pp [-3.65, +0.96]pp (p=0.2783, p_holm=0.5565) | -3.25pp [-6.75, -0.08]pp (p=0.0557, p_holm=0.1341) |
| `ACE_Expanded_1Call` | +2.00pp [-0.95, +5.00]pp (p=0.1926, p_holm=0.3852) | +1.39pp [-0.88, +3.68]pp (p=0.2298, p_holm=0.4596) | +2.80pp [+0.77, +4.93]pp (p=0.0088, p_holm=0.0352) | +3.22pp [+0.05, +6.32]pp (p=0.0447, p_holm=0.1341) |
| `SymbolicCard_Gated_1Call` | +2.70pp [+0.09, +5.38]pp (p=0.0493, p_holm=0.1479) | +1.86pp [-0.09, +3.83]pp (p=0.0636, p_holm=0.1908) | +2.40pp [+0.60, +4.34]pp (p=0.0135, p_holm=0.0405) | +3.02pp [+0.96, +5.20]pp (p=0.0054, p_holm=0.0270) |

## Pre-Registered Paired Bootstrap (`SymbolicCard_Gated_1Call − Comparator`)
| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|
| `Oracle_TFIDF_Ridge` | -7.80pp [-12.14, -3.56]pp (p=0.0005, p_holm=0.0025) | -5.36pp [-8.50, -2.24]pp (p=0.0009, p_holm=0.0045) | +7.30pp [+4.85, +9.85]pp (p=0.0001, p_holm=0.0007) | +2.45pp [-0.94, +6.01]pp (p=0.1649, p_holm=0.4947) |
| `Oracle_Ridge_PopDebias` | -7.70pp [-11.81, -3.60]pp (p=0.0004, p_holm=0.0024) | -5.24pp [-8.22, -2.19]pp (p=0.0006, p_holm=0.0036) | +5.60pp [+3.06, +8.16]pp (p=0.0003, p_holm=0.0015) | +1.61pp [-1.72, +5.17]pp (p=0.3542, p_holm=0.7083) |
| `SymbolicCard_NoLLM_RuleScore` | +9.20pp [+5.13, +13.33]pp (p=0.0001, p_holm=0.0007) | +6.45pp [+3.41, +9.47]pp (p=0.0001, p_holm=0.0007) | +5.10pp [+3.10, +7.40]pp (p=0.0001, p_holm=0.0007) | +8.05pp [+5.00, +11.36]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | -3.20pp [-6.21, -0.30]pp (p=0.0370, p_holm=0.1110) | -2.29pp [-4.54, -0.10]pp (p=0.0423, p_holm=0.1269) | -2.50pp [-4.75, -0.39]pp (p=0.0275, p_holm=0.0550) | -3.25pp [-5.74, -0.90]pp (p=0.0079, p_holm=0.0316) |
| `Case_RAG_k5_1Call` | -6.40pp [-10.52, -2.45]pp (p=0.0028, p_holm=0.0112) | -4.80pp [-7.79, -1.96]pp (p=0.0015, p_holm=0.0060) | -3.70pp [-6.59, -1.00]pp (p=0.0099, p_holm=0.0396) | -6.27pp [-10.39, -2.55]pp (p=0.0015, p_holm=0.0090) |
| `ACE_Expanded_1Call` | -0.70pp [-3.90, +2.54]pp (p=0.6843, p_holm=0.6843) | -0.47pp [-2.81, +1.86]pp (p=0.6990, p_holm=0.6990) | +0.40pp [-1.82, +2.50]pp (p=0.7286, p_holm=0.7286) | +0.20pp [-3.04, +3.27]pp (p=0.9033, p_holm=0.9033) |
| `SymbolicCard_Gated_2Call_Adaptive` | -2.70pp [-5.38, -0.09]pp (p=0.0493, p_holm=0.1110) | -1.86pp [-3.83, +0.09]pp (p=0.0636, p_holm=0.1272) | -2.40pp [-4.34, -0.60]pp (p=0.0135, p_holm=0.0405) | -3.02pp [-5.20, -0.96]pp (p=0.0054, p_holm=0.0270) |
