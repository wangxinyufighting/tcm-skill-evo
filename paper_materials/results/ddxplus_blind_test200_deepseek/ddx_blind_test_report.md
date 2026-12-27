# Route B3 — DDXPlus Official Untouched Blind `test` Lock-In (`workbuddy-ai/deepseek-v4.1-flash`, test[0:200], 200 groups)

> **Pre-Registered Single Arm**: `SymbolicCard_RoleSep_Top15_1Call` locked strictly on `validate` (`test_head.csv` touched ONCE here; ZERO `best_ours = max(...)`).
> **Zero Floats / True Byte Compression**: `49` role-separated pure-symbolic cards = **`31.2 KB`** vs `4.81 MB` raw 4,000 train patients (**TRUE `157.9×` byte compression**, `0` build LLM calls, `0` raw patient records stored).

## Suite A — Standard Structured DDXPlus (Blind Test)

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_BernoulliNB` | 2885.8 | 0 | 0.0 | **99.00%** | 99.50% | 68.03% | 91.89% | **74.53%** |
| `Oracle_LogReg_TFIDF` | 2158.1 | 0 | 0.0 | **99.50%** | 100.00% | 83.83% | 96.16% | **88.50%** |
| `SymbolicCard_NoLLM_RuleScore` | 31.2 | 0 | 0.0 | **97.00%** | 99.50% | 70.62% | 74.81% | **67.32%** |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 2.6 | **64.00%** | 95.50% | 43.23% | 47.16% | **40.22%** |
| `Case_RAG_k5_1Call` | 4926.5 | 0 | 6.2 | **89.50%** | 100.00% | 54.75% | 61.80% | **52.72%** |
| `ACE_Expanded_1Call` | 9.7 | 20 | 11.4 | **65.50%** | 98.50% | 44.17% | 51.28% | **42.46%** |
| `SymbolicCard_RoleSep_NoCoDDX_1Call` | 24.1 | 0 | 10.5 | **90.00%** | 100.00% | 44.18% | 52.37% | **42.65%** |
| `SymbolicCard_RoleSep_Top15_1Call` | 31.2 | 0 | 13.0 | **91.00%** | 99.50% | 49.51% | 63.43% | **49.96%** |

### Pre-Registered Paired Bootstrap (`SymbolicCard_RoleSep_Top15_1Call − Comparator`)
| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |
|---|---|---|
| `Oracle_BernoulliNB` | -8.00pp [-12.00, -4.00]pp (p=0.0007, p_holm=0.0028) | -24.57pp [-27.15, -21.96]pp (p=0.0001, p_holm=0.0007) |
| `Oracle_LogReg_TFIDF` | -8.50pp [-12.50, -4.50]pp (p=0.0005, p_holm=0.0025) | -38.54pp [-41.00, -36.08]pp (p=0.0001, p_holm=0.0007) |
| `SymbolicCard_NoLLM_RuleScore` | -6.00pp [-10.50, -2.00]pp (p=0.0083, p_holm=0.0249) | -17.36pp [-19.99, -14.76]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | +27.00pp [+20.50, +33.50]pp (p=0.0001, p_holm=0.0007) | +9.74pp [+7.72, +11.77]pp (p=0.0001, p_holm=0.0007) |
| `Case_RAG_k5_1Call` | +1.50pp [-3.50, +6.50]pp (p=0.6299, p_holm=1.0000) | -2.76pp [-4.90, -0.60]pp (p=0.0117, p_holm=0.0117) |
| `ACE_Expanded_1Call` | +25.50pp [+19.00, +32.50]pp (p=0.0001, p_holm=0.0007) | +7.50pp [+5.63, +9.35]pp (p=0.0001, p_holm=0.0007) |
| `SymbolicCard_RoleSep_NoCoDDX_1Call` | +1.00pp [-2.50, +4.50]pp (p=0.6817, p_holm=1.0000) | +7.31pp [+5.60, +9.05]pp (p=0.0001, p_holm=0.0007) |

## Suite B — Free-Text Paraphrased ED Notes (Blind Test, Zero Retraining)

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_BernoulliNB` | 2885.8 | 0 | 0.0 | **1.00%** | 22.50% | 34.56% | 28.47% | **27.71%** |
| `Oracle_LogReg_TFIDF` | 2158.1 | 0 | 0.0 | **94.00%** | 95.50% | 83.04% | 51.92% | **58.70%** |
| `SymbolicCard_NoLLM_RuleScore` | 31.2 | 0 | 0.0 | **4.50%** | 28.00% | 36.78% | 30.61% | **30.49%** |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 2.1 | **55.50%** | 87.50% | 41.07% | 45.07% | **38.14%** |
| `Case_RAG_k5_1Call` | 4926.5 | 0 | 5.7 | **73.50%** | 99.00% | 51.33% | 56.77% | **48.41%** |
| `ACE_Expanded_1Call` | 9.7 | 20 | 10.9 | **62.00%** | 93.00% | 42.30% | 50.41% | **40.87%** |
| `SymbolicCard_RoleSep_NoCoDDX_1Call` | 24.1 | 0 | 10.7 | **68.50%** | 95.00% | 38.38% | 46.11% | **36.78%** |
| `SymbolicCard_RoleSep_Top15_1Call` | 31.2 | 0 | 13.1 | **73.00%** | 94.00% | 45.85% | 59.24% | **46.00%** |

### Pre-Registered Paired Bootstrap (`SymbolicCard_RoleSep_Top15_1Call − Comparator`)
| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |
|---|---|---|
| `Oracle_BernoulliNB` | +72.00pp [+65.50, +78.00]pp (p=0.0001, p_holm=0.0007) | +18.29pp [+14.19, +22.42]pp (p=0.0001, p_holm=0.0007) |
| `Oracle_LogReg_TFIDF` | -21.00pp [-27.50, -14.50]pp (p=0.0001, p_holm=0.0007) | -12.70pp [-17.39, -7.85]pp (p=0.0001, p_holm=0.0007) |
| `SymbolicCard_NoLLM_RuleScore` | +68.50pp [+61.50, +75.00]pp (p=0.0001, p_holm=0.0007) | +15.51pp [+10.86, +20.14]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | +17.50pp [+11.50, +24.00]pp (p=0.0001, p_holm=0.0007) | +7.86pp [+5.62, +10.16]pp (p=0.0001, p_holm=0.0007) |
| `Case_RAG_k5_1Call` | -0.50pp [-6.50, +5.50]pp (p=0.9307, p_holm=0.9307) | -2.41pp [-4.65, -0.15]pp (p=0.0361, p_holm=0.0361) |
| `ACE_Expanded_1Call` | +11.00pp [+5.50, +17.00]pp (p=0.0005, p_holm=0.0015) | +5.13pp [+2.96, +7.32]pp (p=0.0001, p_holm=0.0007) |
| `SymbolicCard_RoleSep_NoCoDDX_1Call` | +4.50pp [+0.00, +9.00]pp (p=0.0748, p_holm=0.1496) | +9.22pp [+7.26, +11.27]pp (p=0.0001, p_holm=0.0007) |
