# DDXPlus Pure-Symbolic Skill Card Litmus Test (`workbuddy-ai/deepseek-v4.1-flash`, split=`validate`, n=100, 100 groups)

> **Zero NB Weights / Zero Float Tables Verified**: `49` human-auditable pure-symbolic JSON cards = **`40.1 KB`** vs `4.81 MB` raw train JSON (**TRUE `122.8×` byte compression**, `0` curation LLM calls).
> **Pre-registered Evaluation Hygiene**: Strictly `validate_head.csv` (`test_head.csv` untouched); zero `best_ours=max(...)`; `NoRuleOut` freezes the exact card list and strips ONLY `mandatory` & `contraindications`.

## Suite A — Standard Structured DDXPlus

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Calls | Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_BernoulliNB` | 2885.3 | 0 | 0.0 | 0.00 | **97.00%** | 99.00% | 64.84% | 91.58% | **72.22%** |
| `Oracle_LogReg_TFIDF` | 2158.1 | 0 | 0.0 | 0.00 | **98.00%** | 100.00% | 83.22% | 95.06% | **87.36%** |
| `SymbolicCard_NoLLM_RuleScore` | 40.1 | 0 | 0.0 | 0.00 | **47.00%** | 96.00% | 70.47% | 64.58% | **64.06%** |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 2.8 | 1.00 | **61.00%** | 97.00% | 42.66% | 48.67% | **41.10%** |
| `Case_RAG_k5_1Call` | 4926.5 | 0 | 6.5 | 1.00 | **90.00%** | 100.00% | 57.40% | 65.24% | **56.02%** |
| `Case_RAG_k15_1Call` | 4926.5 | 0 | 14.0 | 1.00 | **92.00%** | 100.00% | 56.92% | 64.76% | **55.72%** |
| `DC_Expanded_1Call` | 5.5 | 10 | 8.2 | 1.00 | **68.00%** | 98.00% | 47.18% | 53.35% | **44.92%** |
| `ACE_Expanded_1Call` | 10.9 | 40 | 12.5 | 1.00 | **64.00%** | 100.00% | 47.01% | 54.91% | **45.64%** |
| `SymbolicCard_Top15_1Call` | 40.1 | 0 | 15.9 | 1.00 | **73.00%** | 95.00% | 59.26% | 52.29% | **50.43%** |
| `SymbolicCard_Top15_NoRuleOut_1Call` | 27.4 | 0 | 11.7 | 1.00 | **72.00%** | 96.00% | 56.49% | 56.78% | **51.12%** |
| `SymbolicCard_FullLib_1Call` | 40.1 | 0 | 43.5 | 1.00 | **73.00%** | 100.00% | 55.60% | 51.37% | **47.96%** |
| `SymbolicCard_FullLib_NoRuleOut_1Call` | 27.4 | 0 | 30.5 | 1.00 | **77.00%** | 100.00% | 52.43% | 55.11% | **48.29%** |

### Pre-Registered Paired Bootstrap (`SymbolicCard_FullLib_1Call − Comparator`)
| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |
|---|---|---|
| `Oracle_BernoulliNB` | -24.00pp [-32.00, -16.00]pp (p=0.0001, p_holm=0.0011) | -24.26pp [-28.71, -19.71]pp (p=0.0001, p_holm=0.0011) |
| `Oracle_LogReg_TFIDF` | -25.00pp [-34.00, -17.00]pp (p=0.0001, p_holm=0.0011) | -39.40pp [-42.86, -35.77]pp (p=0.0001, p_holm=0.0011) |
| `SymbolicCard_NoLLM_RuleScore` | +26.00pp [+14.00, +38.00]pp (p=0.0001, p_holm=0.0011) | -16.10pp [-19.43, -12.76]pp (p=0.0001, p_holm=0.0011) |
| `S0_ZeroShot_1Call` | +12.00pp [+3.00, +21.00]pp (p=0.0135, p_holm=0.0810) | +6.86pp [+4.18, +9.55]pp (p=0.0001, p_holm=0.0011) |
| `Case_RAG_k5_1Call` | -17.00pp [-26.00, -8.00]pp (p=0.0007, p_holm=0.0049) | -8.06pp [-11.26, -4.87]pp (p=0.0001, p_holm=0.0011) |
| `Case_RAG_k15_1Call` | -19.00pp [-27.00, -11.00]pp (p=0.0001, p_holm=0.0011) | -7.76pp [-11.07, -4.60]pp (p=0.0001, p_holm=0.0011) |
| `DC_Expanded_1Call` | +5.00pp [-6.00, +16.00]pp (p=0.4337, p_holm=1.0000) | +3.04pp [+0.45, +5.62]pp (p=0.0221, p_holm=0.0884) |
| `ACE_Expanded_1Call` | +9.00pp [-2.00, +20.00]pp (p=0.1349, p_holm=0.6744) | +2.32pp [-0.19, +4.76]pp (p=0.0658, p_holm=0.1974) |
| `SymbolicCard_Top15_1Call` | +0.00pp [-7.00, +7.00]pp (p=1.0000, p_holm=1.0000) | -2.47pp [-5.31, +0.30]pp (p=0.0885, p_holm=0.1974) |
| `SymbolicCard_Top15_NoRuleOut_1Call` | +1.00pp [-7.00, +9.00]pp (p=0.9012, p_holm=1.0000) | -3.16pp [-5.57, -0.73]pp (p=0.0121, p_holm=0.0605) |
| `SymbolicCard_FullLib_NoRuleOut_1Call` | -4.00pp [-11.00, +3.00]pp (p=0.3081, p_holm=1.0000) | -0.33pp [-2.57, +1.96]pp (p=0.7708, p_holm=0.7708) |

### Pre-Registered Paired Bootstrap (`SymbolicCard_Top15_1Call − Comparator`)
| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |
|---|---|---|
| `Oracle_BernoulliNB` | -24.00pp [-33.00, -15.00]pp (p=0.0001, p_holm=0.0011) | -21.79pp [-26.44, -17.12]pp (p=0.0001, p_holm=0.0011) |
| `Oracle_LogReg_TFIDF` | -25.00pp [-34.00, -16.00]pp (p=0.0001, p_holm=0.0011) | -36.93pp [-40.77, -33.16]pp (p=0.0001, p_holm=0.0011) |
| `SymbolicCard_NoLLM_RuleScore` | +26.00pp [+14.00, +37.02]pp (p=0.0002, p_holm=0.0016) | -13.63pp [-17.50, -9.66]pp (p=0.0001, p_holm=0.0011) |
| `S0_ZeroShot_1Call` | +12.00pp [+3.00, +21.00]pp (p=0.0156, p_holm=0.0936) | +9.33pp [+6.69, +12.00]pp (p=0.0001, p_holm=0.0011) |
| `Case_RAG_k5_1Call` | -17.00pp [-26.00, -8.00]pp (p=0.0006, p_holm=0.0042) | -5.59pp [-8.52, -2.61]pp (p=0.0004, p_holm=0.0020) |
| `Case_RAG_k15_1Call` | -19.00pp [-28.00, -11.00]pp (p=0.0001, p_holm=0.0011) | -5.29pp [-8.57, -1.91]pp (p=0.0023, p_holm=0.0092) |
| `DC_Expanded_1Call` | +5.00pp [-7.00, +17.00]pp (p=0.4550, p_holm=1.0000) | +5.51pp [+2.85, +8.23]pp (p=0.0001, p_holm=0.0011) |
| `ACE_Expanded_1Call` | +9.00pp [-2.00, +20.00]pp (p=0.1231, p_holm=0.6154) | +4.79pp [+2.34, +7.22]pp (p=0.0002, p_holm=0.0012) |
| `SymbolicCard_Top15_NoRuleOut_1Call` | +1.00pp [-7.00, +9.00]pp (p=0.8963, p_holm=1.0000) | -0.69pp [-2.99, +1.59]pp (p=0.5600, p_holm=0.5600) |
| `SymbolicCard_FullLib_1Call` | +0.00pp [-7.00, +7.00]pp (p=1.0000, p_holm=1.0000) | +2.47pp [-0.30, +5.31]pp (p=0.0885, p_holm=0.2655) |
| `SymbolicCard_FullLib_NoRuleOut_1Call` | -4.00pp [-12.00, +4.00]pp (p=0.3742, p_holm=1.0000) | +2.14pp [-0.65, +4.91]pp (p=0.1344, p_holm=0.2688) |

## Suite B — Free-Text Paraphrased ED Notes (Distribution Shift, Zero Retraining)

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Calls | Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_BernoulliNB` | 2885.3 | 0 | 0.0 | 0.00 | **0.00%** | 20.00% | 32.50% | 24.89% | **25.77%** |
| `Oracle_LogReg_TFIDF` | 2158.1 | 0 | 0.0 | 0.00 | **95.00%** | 96.00% | 84.38% | 47.90% | **55.70%** |
| `SymbolicCard_NoLLM_RuleScore` | 40.1 | 0 | 0.0 | 0.00 | **10.00%** | 10.00% | 40.00% | 4.34% | **7.53%** |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 2.3 | 1.00 | **67.00%** | 100.00% | 45.56% | 51.76% | **43.34%** |
| `Case_RAG_k5_1Call` | 4926.5 | 0 | 6.0 | 1.00 | **91.00%** | 100.00% | 55.79% | 62.95% | **53.96%** |
| `Case_RAG_k15_1Call` | 4926.5 | 0 | 13.3 | 1.00 | **92.00%** | 100.00% | 55.78% | 62.05% | **53.49%** |
| `DC_Expanded_1Call` | 5.5 | 10 | 7.7 | 1.00 | **71.00%** | 98.00% | 49.11% | 54.98% | **46.77%** |
| `ACE_Expanded_1Call` | 10.9 | 40 | 12.1 | 1.00 | **72.00%** | 100.00% | 47.28% | 55.25% | **45.62%** |
| `SymbolicCard_Top15_1Call` | 40.1 | 0 | 15.8 | 1.00 | **71.00%** | 97.00% | 56.17% | 52.70% | **49.36%** |
| `SymbolicCard_Top15_NoRuleOut_1Call` | 27.4 | 0 | 11.6 | 1.00 | **74.00%** | 97.00% | 54.26% | 56.16% | **49.45%** |
| `SymbolicCard_FullLib_1Call` | 40.1 | 0 | 43.1 | 1.00 | **72.00%** | 100.00% | 52.70% | 51.50% | **46.96%** |
| `SymbolicCard_FullLib_NoRuleOut_1Call` | 27.4 | 0 | 30.1 | 1.00 | **68.00%** | 99.00% | 54.03% | 56.34% | **50.08%** |

### Pre-Registered Paired Bootstrap (`SymbolicCard_FullLib_1Call − Comparator`)
| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |
|---|---|---|
| `Oracle_BernoulliNB` | +72.00pp [+63.00, +80.00]pp (p=0.0001, p_holm=0.0011) | +21.19pp [+15.57, +26.74]pp (p=0.0001, p_holm=0.0011) |
| `Oracle_LogReg_TFIDF` | -23.00pp [-33.00, -14.00]pp (p=0.0001, p_holm=0.0011) | -8.74pp [-14.27, -3.16]pp (p=0.0022, p_holm=0.0154) |
| `SymbolicCard_NoLLM_RuleScore` | +62.00pp [+52.00, +72.00]pp (p=0.0001, p_holm=0.0011) | +39.43pp [+35.40, +43.36]pp (p=0.0001, p_holm=0.0011) |
| `S0_ZeroShot_1Call` | +5.00pp [-2.00, +12.00]pp (p=0.2061, p_holm=1.0000) | +3.62pp [+1.18, +6.09]pp (p=0.0038, p_holm=0.0228) |
| `Case_RAG_k5_1Call` | -19.00pp [-28.00, -10.00]pp (p=0.0001, p_holm=0.0011) | -7.00pp [-9.78, -4.29]pp (p=0.0001, p_holm=0.0011) |
| `Case_RAG_k15_1Call` | -20.00pp [-29.00, -11.00]pp (p=0.0001, p_holm=0.0011) | -6.53pp [-9.29, -3.78]pp (p=0.0001, p_holm=0.0011) |
| `DC_Expanded_1Call` | +1.00pp [-9.00, +11.00]pp (p=0.9213, p_holm=1.0000) | +0.20pp [-2.43, +2.90]pp (p=0.8827, p_holm=0.8827) |
| `ACE_Expanded_1Call` | +0.00pp [-8.00, +8.00]pp (p=1.0000, p_holm=1.0000) | +1.35pp [-1.22, +3.98]pp (p=0.3147, p_holm=0.6293) |
| `SymbolicCard_Top15_1Call` | +1.00pp [-6.00, +8.00]pp (p=0.8882, p_holm=1.0000) | -2.39pp [-5.22, +0.53]pp (p=0.0993, p_holm=0.3272) |
| `SymbolicCard_Top15_NoRuleOut_1Call` | -2.00pp [-10.00, +6.00]pp (p=0.7077, p_holm=1.0000) | -2.49pp [-5.26, +0.38]pp (p=0.0818, p_holm=0.3272) |
| `SymbolicCard_FullLib_NoRuleOut_1Call` | +4.00pp [+0.00, +9.00]pp (p=0.1421, p_holm=0.8525) | -3.12pp [-5.31, -0.91]pp (p=0.0049, p_holm=0.0245) |

### Pre-Registered Paired Bootstrap (`SymbolicCard_Top15_1Call − Comparator`)
| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |
|---|---|---|
| `Oracle_BernoulliNB` | +71.00pp [+62.00, +80.00]pp (p=0.0001, p_holm=0.0011) | +23.59pp [+18.45, +28.76]pp (p=0.0001, p_holm=0.0011) |
| `Oracle_LogReg_TFIDF` | -24.00pp [-33.00, -15.00]pp (p=0.0001, p_holm=0.0011) | -6.34pp [-11.87, -1.04]pp (p=0.0203, p_holm=0.1015) |
| `SymbolicCard_NoLLM_RuleScore` | +61.00pp [+51.00, +70.00]pp (p=0.0001, p_holm=0.0011) | +41.82pp [+38.07, +45.57]pp (p=0.0001, p_holm=0.0011) |
| `S0_ZeroShot_1Call` | +4.00pp [-4.00, +12.00]pp (p=0.3807, p_holm=1.0000) | +6.02pp [+2.97, +8.96]pp (p=0.0001, p_holm=0.0011) |
| `Case_RAG_k5_1Call` | -20.00pp [-29.00, -11.00]pp (p=0.0001, p_holm=0.0011) | -4.60pp [-7.61, -1.76]pp (p=0.0015, p_holm=0.0120) |
| `Case_RAG_k15_1Call` | -21.00pp [-30.00, -12.00]pp (p=0.0001, p_holm=0.0011) | -4.13pp [-6.97, -1.33]pp (p=0.0042, p_holm=0.0294) |
| `DC_Expanded_1Call` | +0.00pp [-10.00, +10.00]pp (p=1.0000, p_holm=1.0000) | +2.59pp [-0.26, +5.52]pp (p=0.0819, p_holm=0.3276) |
| `ACE_Expanded_1Call` | -1.00pp [-9.00, +7.00]pp (p=0.8978, p_holm=1.0000) | +3.74pp [+0.84, +6.62]pp (p=0.0116, p_holm=0.0696) |
| `SymbolicCard_Top15_NoRuleOut_1Call` | -3.00pp [-8.00, +2.00]pp (p=0.3328, p_holm=1.0000) | -0.10pp [-2.12, +1.91]pp (p=0.9269, p_holm=1.0000) |
| `SymbolicCard_FullLib_1Call` | -1.00pp [-8.00, +6.00]pp (p=0.8882, p_holm=1.0000) | +2.39pp [-0.53, +5.22]pp (p=0.0993, p_holm=0.3276) |
| `SymbolicCard_FullLib_NoRuleOut_1Call` | +3.00pp [-3.00, +9.00]pp (p=0.4048, p_holm=1.0000) | -0.72pp [-3.24, +1.74]pp (p=0.5694, p_holm=1.0000) |
