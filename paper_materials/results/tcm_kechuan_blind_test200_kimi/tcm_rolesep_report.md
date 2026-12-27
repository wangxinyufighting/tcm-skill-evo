# TCM Role-Separated Pure-Symbolic Gated Benchmark — `KECHUAN` (`workbuddy-ai/kimi-k3.2-flash`, `test[0:200]`, 162 text groups)

> **Zero Floats / True Byte Compression Verified**: `31` syndrome cards + `0` high-lift `±` jiajian rules = **`8.9 KB`** vs `694.4 KB` raw train `text+herbs` (**TRUE `78.3×` byte compression**, `0` build LLM calls, `0` raw patient records stored, `min_sim=0.16`, gate coverage `137/200`).
> **True Pre-Filter Safety**: `RawSafe` measures compatibility BEFORE unified safety post-filtering.

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Calls | P@5 | Head | Tail | F1@5 | **IPS_P@5** | Macro_R@5 | NDCG@5 | RawSafe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_TFIDF_Ridge` | 167192.1 | 0 | 0.0 | 0.00 | **39.30%** | 35.80% | 3.50% | **28.03%** | **18.07%** | 4.95% | 29.23% | 99.50% |
| `Oracle_Ridge_PopDebias` | 167192.1 | 0 | 0.0 | 0.00 | **39.20%** | 34.00% | 5.20% | **27.91%** | **18.90%** | 5.64% | 29.35% | 97.00% |
| `SymbolicCard_NoLLM_RuleScore` | 8.9 | 0 | 0.0 | 0.00 | **22.30%** | 16.60% | 5.70% | **16.22%** | **12.47%** | 3.95% | 16.78% | 99.00% |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 0.3 | 1.00 | **31.10%** | 17.70% | 13.40% | **22.55%** | **23.44%** | 10.37% | 26.58% | 99.50% |
| `Case_RAG_k5_1Call` | 694.4 | 0 | 0.8 | 1.00 | **39.20%** | 22.40% | 16.80% | **28.90%** | **29.44%** | 12.76% | 35.60% | 98.00% |
| `ACE_Expanded_1Call` | 7.5 | 20 | 2.6 | 1.00 | **33.20%** | 20.00% | 13.20% | **24.35%** | **23.60%** | 9.71% | 27.97% | 98.50% |
| `SymbolicCard_Gated_1Call` | 8.9 | 0 | 0.6 | 1.00 | **32.20%** | 20.20% | 12.00% | **23.59%** | **22.27%** | 8.33% | 27.81% | 98.00% |
| `SymbolicCard_Gated_2Call_Adaptive` | 8.9 | 0 | 0.7 | 1.69 | **31.90%** | 18.00% | 13.90% | **23.03%** | **23.81%** | 10.40% | 26.92% | 99.50% |

## Pre-Registered Paired Bootstrap (`SymbolicCard_Gated_2Call_Adaptive − Comparator`)
| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|
| `Oracle_TFIDF_Ridge` | -7.40pp [-11.14, -3.56]pp (p=0.0001, p_holm=0.0007) | -4.99pp [-7.79, -2.08]pp (p=0.0005, p_holm=0.0025) | +10.40pp [+7.86, +13.02]pp (p=0.0001, p_holm=0.0007) | +5.75pp [+2.30, +9.63]pp (p=0.0024, p_holm=0.0120) |
| `Oracle_Ridge_PopDebias` | -7.30pp [-11.17, -3.44]pp (p=0.0001, p_holm=0.0007) | -4.87pp [-7.74, -2.00]pp (p=0.0010, p_holm=0.0040) | +8.70pp [+6.06, +11.37]pp (p=0.0001, p_holm=0.0007) | +4.91pp [+1.36, +8.85]pp (p=0.0098, p_holm=0.0392) |
| `SymbolicCard_NoLLM_RuleScore` | +9.60pp [+4.52, +14.42]pp (p=0.0002, p_holm=0.0008) | +6.82pp [+3.22, +10.27]pp (p=0.0002, p_holm=0.0012) | +8.20pp [+5.44, +11.10]pp (p=0.0001, p_holm=0.0007) | +11.35pp [+7.36, +15.53]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | +0.80pp [-0.21, +1.86]pp (p=0.1418, p_holm=0.4254) | +0.48pp [-0.31, +1.24]pp (p=0.2061, p_holm=0.6182) | +0.50pp [-0.20, +1.25]pp (p=0.1894, p_holm=0.3788) | +0.37pp [-0.53, +1.23]pp (p=0.3986, p_holm=0.7971) |
| `Case_RAG_k5_1Call` | -7.30pp [-10.52, -4.10]pp (p=0.0001, p_holm=0.0007) | -5.87pp [-8.43, -3.37]pp (p=0.0001, p_holm=0.0007) | -2.90pp [-5.63, -0.38]pp (p=0.0300, p_holm=0.1200) | -5.63pp [-9.10, -2.51]pp (p=0.0005, p_holm=0.0030) |
| `ACE_Expanded_1Call` | -1.30pp [-4.40, +1.70]pp (p=0.4024, p_holm=0.8047) | -1.31pp [-3.61, +0.87]pp (p=0.2466, p_holm=0.6182) | +0.70pp [-1.76, +3.15]pp (p=0.5901, p_holm=0.5901) | +0.21pp [-3.00, +3.34]pp (p=0.8980, p_holm=0.8980) |
| `SymbolicCard_Gated_1Call` | -0.30pp [-3.37, +2.60]pp (p=0.8641, p_holm=0.8641) | -0.56pp [-2.82, +1.62]pp (p=0.6304, p_holm=0.6304) | +1.90pp [+0.00, +3.84]pp (p=0.0524, p_holm=0.1572) | +1.54pp [-1.05, +4.25]pp (p=0.2487, p_holm=0.7460) |

## Pre-Registered Paired Bootstrap (`SymbolicCard_Gated_1Call − Comparator`)
| Comparator | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔTail P@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|
| `Oracle_TFIDF_Ridge` | -7.10pp [-11.17, -2.77]pp (p=0.0009, p_holm=0.0040) | -4.44pp [-7.33, -1.31]pp (p=0.0039, p_holm=0.0190) | +8.50pp [+5.99, +11.00]pp (p=0.0001, p_holm=0.0007) | +4.21pp [+0.83, +7.97]pp (p=0.0215, p_holm=0.1075) |
| `Oracle_Ridge_PopDebias` | -7.00pp [-10.86, -2.86]pp (p=0.0008, p_holm=0.0040) | -4.32pp [-7.11, -1.26]pp (p=0.0038, p_holm=0.0190) | +6.80pp [+4.21, +9.33]pp (p=0.0001, p_holm=0.0007) | +3.37pp [+0.07, +7.10]pp (p=0.0595, p_holm=0.2380) |
| `SymbolicCard_NoLLM_RuleScore` | +9.90pp [+5.90, +13.88]pp (p=0.0001, p_holm=0.0007) | +7.37pp [+4.49, +10.25]pp (p=0.0001, p_holm=0.0007) | +6.30pp [+3.98, +8.71]pp (p=0.0001, p_holm=0.0007) | +9.81pp [+6.52, +13.41]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | +1.10pp [-2.14, +4.53]pp (p=0.5319, p_holm=1.0000) | +1.04pp [-1.31, +3.46]pp (p=0.3946, p_holm=1.0000) | -1.40pp [-3.54, +0.65]pp (p=0.2000, p_holm=0.4000) | -1.17pp [-4.31, +1.76]pp (p=0.4471, p_holm=0.8941) |
| `Case_RAG_k5_1Call` | -7.00pp [-10.72, -3.27]pp (p=0.0006, p_holm=0.0036) | -5.31pp [-8.14, -2.53]pp (p=0.0004, p_holm=0.0024) | -4.80pp [-8.00, -1.95]pp (p=0.0025, p_holm=0.0100) | -7.17pp [-11.24, -3.57]pp (p=0.0001, p_holm=0.0007) |
| `ACE_Expanded_1Call` | -1.00pp [-4.73, +2.66]pp (p=0.5999, p_holm=1.0000) | -0.76pp [-3.45, +1.94]pp (p=0.5766, p_holm=1.0000) | -1.20pp [-4.13, +1.57]pp (p=0.4215, p_holm=0.4215) | -1.32pp [-5.46, +2.48]pp (p=0.5105, p_holm=0.8941) |
| `SymbolicCard_Gated_2Call_Adaptive` | +0.30pp [-2.60, +3.37]pp (p=0.8641, p_holm=1.0000) | +0.56pp [-1.62, +2.82]pp (p=0.6304, p_holm=1.0000) | -1.90pp [-3.84, -0.00]pp (p=0.0524, p_holm=0.1572) | -1.54pp [-4.25, +1.05]pp (p=0.2487, p_holm=0.7460) |
