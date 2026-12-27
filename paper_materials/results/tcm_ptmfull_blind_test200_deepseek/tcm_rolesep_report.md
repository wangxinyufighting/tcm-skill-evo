# TCM Role-Separated Pure-Symbolic Gated Benchmark — `PTM_FULL` (`workbuddy-ai/deepseek-v4.1-flash`, `test[0:200]`, 167 text groups)

> **Zero Floats / True Byte Compression Verified**: `57` syndrome cards + `0` high-lift `±` jiajian rules = **`16.5 KB`** vs `516.9 KB` raw train `text+herbs` (**TRUE `31.4×` byte compression**, `0` build LLM calls, `0` raw patient records stored, `min_sim=0.16`, gate coverage `106/200`).
> **True Pre-Filter Safety**: `RawSafe` measures compatibility BEFORE unified safety post-filtering.

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Calls | P@5 | Head | Tail | F1@5 | **IPS_P@5** | Macro_R@5 | NDCG@5 | RawSafe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_TFIDF_Ridge` | 137578.0 | 0 | 0.0 | 0.00 | **35.10%** | 31.00% | 4.10% | **24.91%** | **16.38%** | 4.73% | 25.52% | 98.50% |
| `Oracle_Ridge_PopDebias` | 137578.0 | 0 | 0.0 | 0.00 | **34.50%** | 29.30% | 5.20% | **24.61%** | **17.04%** | 5.56% | 25.48% | 97.50% |
| `SymbolicCard_NoLLM_RuleScore` | 16.5 | 0 | 0.0 | 0.00 | **13.90%** | 8.90% | 5.00% | **9.17%** | **7.97%** | 3.27% | 9.91% | 99.00% |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 0.3 | 1.00 | **27.40%** | 14.70% | 12.70% | **19.91%** | **21.00%** | 10.72% | 22.87% | 99.50% |
| `Case_RAG_k5_1Call` | 516.9 | 0 | 0.8 | 1.00 | **31.70%** | 16.60% | 15.10% | **23.08%** | **25.12%** | 13.97% | 26.47% | 99.00% |
| `ACE_Expanded_1Call` | 7.4 | 20 | 2.5 | 1.00 | **30.30%** | 16.90% | 13.40% | **21.86%** | **22.92%** | 12.78% | 25.36% | 97.00% |
| `SymbolicCard_Gated_1Call` | 16.5 | 0 | 0.5 | 1.00 | **28.10%** | 16.00% | 12.10% | **20.42%** | **19.96%** | 9.56% | 22.80% | 98.50% |
| `SymbolicCard_Gated_2Call_Adaptive` | 16.5 | 0 | 0.6 | 1.53 | **27.00%** | 14.50% | 12.50% | **19.63%** | **19.99%** | 9.58% | 22.08% | 99.50% |

## Pre-Registered Paired Bootstrap (`SymbolicCard_Gated_2Call_Adaptive − Comparator`)
| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|
| `Oracle_TFIDF_Ridge` | -8.10pp [-12.32, -4.10]pp (p=0.0001, p_holm=0.0007) | -5.28pp [-8.69, -1.99]pp (p=0.0019, p_holm=0.0114) | +8.40pp [+5.83, +11.06]pp (p=0.0001, p_holm=0.0007) | +3.61pp [+0.31, +6.86]pp (p=0.0316, p_holm=0.1264) |
| `Oracle_Ridge_PopDebias` | -7.50pp [-11.81, -3.40]pp (p=0.0004, p_holm=0.0020) | -4.98pp [-8.43, -1.63]pp (p=0.0038, p_holm=0.0190) | +7.30pp [+4.62, +10.00]pp (p=0.0001, p_holm=0.0007) | +2.95pp [-0.50, +6.33]pp (p=0.0919, p_holm=0.2721) |
| `SymbolicCard_NoLLM_RuleScore` | +13.10pp [+8.80, +17.38]pp (p=0.0001, p_holm=0.0007) | +10.46pp [+7.22, +13.66]pp (p=0.0001, p_holm=0.0007) | +7.50pp [+4.98, +10.05]pp (p=0.0001, p_holm=0.0007) | +12.02pp [+8.70, +15.33]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | -0.40pp [-1.37, +0.57]pp (p=0.4393, p_holm=0.7605) | -0.28pp [-1.03, +0.48]pp (p=0.4454, p_holm=0.7677) | -0.20pp [-1.08, +0.69]pp (p=0.6895, p_holm=1.0000) | -1.01pp [-2.23, +0.12]pp (p=0.0907, p_holm=0.2721) |
| `Case_RAG_k5_1Call` | -4.70pp [-7.91, -1.64]pp (p=0.0039, p_holm=0.0156) | -3.45pp [-6.02, -0.94]pp (p=0.0096, p_holm=0.0384) | -2.60pp [-4.82, -0.47]pp (p=0.0221, p_holm=0.0884) | -5.13pp [-8.58, -1.96]pp (p=0.0038, p_holm=0.0228) |
| `ACE_Expanded_1Call` | -3.30pp [-5.92, -0.81]pp (p=0.0140, p_holm=0.0420) | -2.23pp [-4.37, -0.19]pp (p=0.0364, p_holm=0.1092) | -0.90pp [-2.77, +0.91]pp (p=0.3500, p_holm=1.0000) | -2.93pp [-5.41, -0.50]pp (p=0.0204, p_holm=0.1020) |
| `SymbolicCard_Gated_1Call` | -1.10pp [-3.59, +1.20]pp (p=0.3803, p_holm=0.7605) | -0.79pp [-2.62, +0.94]pp (p=0.3839, p_holm=0.7677) | +0.40pp [-1.38, +2.04]pp (p=0.6724, p_holm=1.0000) | +0.03pp [-2.05, +1.96]pp (p=0.9772, p_holm=0.9772) |

## Pre-Registered Paired Bootstrap (`SymbolicCard_Gated_1Call − Comparator`)
| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|
| `Oracle_TFIDF_Ridge` | -7.00pp [-10.95, -3.13]pp (p=0.0004, p_holm=0.0024) | -4.49pp [-7.55, -1.45]pp (p=0.0039, p_holm=0.0234) | +8.00pp [+5.70, +10.37]pp (p=0.0001, p_holm=0.0007) | +3.58pp [+0.56, +6.71]pp (p=0.0224, p_holm=0.1120) |
| `Oracle_Ridge_PopDebias` | -6.40pp [-10.42, -2.52]pp (p=0.0019, p_holm=0.0095) | -4.20pp [-7.31, -1.14]pp (p=0.0088, p_holm=0.0440) | +6.90pp [+4.55, +9.31]pp (p=0.0001, p_holm=0.0007) | +2.92pp [-0.23, +6.14]pp (p=0.0753, p_holm=0.2432) |
| `SymbolicCard_NoLLM_RuleScore` | +14.20pp [+10.53, +18.03]pp (p=0.0001, p_holm=0.0007) | +11.25pp [+8.46, +14.12]pp (p=0.0001, p_holm=0.0007) | +7.10pp [+4.89, +9.41]pp (p=0.0001, p_holm=0.0007) | +11.99pp [+9.05, +15.06]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | +0.70pp [-1.89, +3.50]pp (p=0.6136, p_holm=0.7605) | +0.50pp [-1.40, +2.50]pp (p=0.6109, p_holm=0.9212) | -0.60pp [-2.54, +1.48]pp (p=0.5769, p_holm=1.0000) | -1.04pp [-3.46, +1.52]pp (p=0.4072, p_holm=0.8143) |
| `Case_RAG_k5_1Call` | -3.60pp [-6.85, -0.50]pp (p=0.0256, p_holm=0.1024) | -2.66pp [-5.35, -0.09]pp (p=0.0469, p_holm=0.1876) | -3.00pp [-5.44, -0.53]pp (p=0.0177, p_holm=0.0708) | -5.16pp [-8.48, -2.06]pp (p=0.0021, p_holm=0.0126) |
| `ACE_Expanded_1Call` | -2.20pp [-5.70, +1.44]pp (p=0.2330, p_holm=0.6989) | -1.44pp [-4.19, +1.31]pp (p=0.3071, p_holm=0.9212) | -1.30pp [-3.69, +1.18]pp (p=0.3004, p_holm=0.9011) | -2.95pp [-6.01, +0.13]pp (p=0.0608, p_holm=0.2432) |
| `SymbolicCard_Gated_2Call_Adaptive` | +1.10pp [-1.20, +3.59]pp (p=0.3803, p_holm=0.7605) | +0.79pp [-0.94, +2.62]pp (p=0.3839, p_holm=0.9212) | -0.40pp [-2.04, +1.38]pp (p=0.6724, p_holm=1.0000) | -0.03pp [-1.96, +2.05]pp (p=0.9772, p_holm=0.9772) |
