# Route B3 — DDXPlus Official Untouched Blind `test` Lock-In (`workbuddy-ai/kimi-k3.2-flash`, test[0:200], 200 groups)

> **Pre-Registered Single Arm**: `SymbolicCard_RoleSep_Top15_1Call` locked strictly on `validate` (`test_head.csv` touched ONCE here; ZERO `best_ours = max(...)`).
> **Zero Floats / True Byte Compression**: `49` role-separated pure-symbolic cards = **`31.2 KB`** vs `4.81 MB` raw 4,000 train patients (**TRUE `157.8×` byte compression**, `0` build LLM calls, `0` raw patient records stored).

## Suite A — Standard Structured DDXPlus (Blind Test)

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_BernoulliNB` | 2885.8 | 0 | 0.0 | **99.00%** | 99.50% | 68.03% | 91.89% | **74.53%** |
| `Oracle_LogReg_TFIDF` | 2158.1 | 0 | 0.0 | **99.50%** | 100.00% | 83.83% | 96.16% | **88.50%** |
| `SymbolicCard_NoLLM_RuleScore` | 31.2 | 0 | 0.0 | **97.00%** | 99.50% | 70.62% | 74.81% | **67.32%** |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 2.6 | **61.00%** | 91.50% | 55.40% | 37.16% | **39.66%** |
| `Case_RAG_k5_1Call` | 4926.5 | 0 | 6.2 | **93.50%** | 100.00% | 64.64% | 51.96% | **52.43%** |
| `ACE_Expanded_1Call` | 8.4 | 20 | 10.1 | **77.00%** | 98.50% | 54.27% | 40.92% | **41.59%** |
| `SymbolicCard_RoleSep_NoCoDDX_1Call` | 24.1 | 0 | 10.5 | **96.50%** | 100.00% | 58.54% | 42.15% | **43.98%** |
| `SymbolicCard_RoleSep_Top15_1Call` | 31.2 | 0 | 13.0 | **94.50%** | 100.00% | 63.01% | 64.09% | **57.72%** |

### Pre-Registered Paired Bootstrap (`SymbolicCard_RoleSep_Top15_1Call − Comparator`)
| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |
|---|---|---|
| `Oracle_BernoulliNB` | -4.50pp [-8.00, -1.50]pp (p=0.0098, p_holm=0.0392) | -16.81pp [-19.30, -14.33]pp (p=0.0001, p_holm=0.0007) |
| `Oracle_LogReg_TFIDF` | -5.00pp [-8.50, -2.00]pp (p=0.0062, p_holm=0.0310) | -30.78pp [-33.21, -28.33]pp (p=0.0001, p_holm=0.0007) |
| `SymbolicCard_NoLLM_RuleScore` | -2.50pp [-6.00, +1.00]pp (p=0.2164, p_holm=0.6491) | -9.60pp [-11.82, -7.39]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | +33.50pp [+26.50, +40.50]pp (p=0.0001, p_holm=0.0007) | +18.06pp [+15.13, +21.01]pp (p=0.0001, p_holm=0.0007) |
| `Case_RAG_k5_1Call` | +1.00pp [-3.50, +5.50]pp (p=0.7500, p_holm=0.7500) | +5.29pp [+2.79, +7.80]pp (p=0.0001, p_holm=0.0007) |
| `ACE_Expanded_1Call` | +17.50pp [+11.50, +23.50]pp (p=0.0001, p_holm=0.0007) | +16.13pp [+13.52, +18.75]pp (p=0.0001, p_holm=0.0007) |
| `SymbolicCard_RoleSep_NoCoDDX_1Call` | -2.00pp [-5.00, +1.00]pp (p=0.2645, p_holm=0.6491) | +13.74pp [+11.13, +16.33]pp (p=0.0001, p_holm=0.0007) |

## Suite B — Free-Text Paraphrased ED Notes (Blind Test, Zero Retraining)

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_BernoulliNB` | 2885.8 | 0 | 0.0 | **1.00%** | 22.50% | 34.56% | 28.47% | **27.71%** |
| `Oracle_LogReg_TFIDF` | 2158.1 | 0 | 0.0 | **94.00%** | 95.50% | 83.04% | 51.92% | **58.70%** |
| `SymbolicCard_NoLLM_RuleScore` | 31.2 | 0 | 0.0 | **4.50%** | 28.00% | 36.78% | 30.61% | **30.49%** |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 2.1 | **57.00%** | 84.00% | 52.38% | 34.90% | **36.99%** |
| `Case_RAG_k5_1Call` | 4926.5 | 0 | 5.7 | **82.50%** | 100.00% | 64.25% | 50.70% | **51.55%** |
| `ACE_Expanded_1Call` | 8.4 | 20 | 9.6 | **68.50%** | 94.50% | 54.98% | 41.49% | **42.04%** |
| `SymbolicCard_RoleSep_NoCoDDX_1Call` | 24.1 | 0 | 10.7 | **74.50%** | 96.00% | 54.17% | 38.04% | **39.13%** |
| `SymbolicCard_RoleSep_Top15_1Call` | 31.2 | 0 | 13.1 | **72.00%** | 94.00% | 59.57% | 59.10% | **53.47%** |

### Pre-Registered Paired Bootstrap (`SymbolicCard_RoleSep_Top15_1Call − Comparator`)
| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |
|---|---|---|
| `Oracle_BernoulliNB` | +71.00pp [+64.50, +77.00]pp (p=0.0001, p_holm=0.0007) | +25.77pp [+21.67, +29.81]pp (p=0.0001, p_holm=0.0007) |
| `Oracle_LogReg_TFIDF` | -22.00pp [-28.50, -16.00]pp (p=0.0001, p_holm=0.0007) | -5.23pp [-9.64, -0.68]pp (p=0.0223, p_holm=0.0446) |
| `SymbolicCard_NoLLM_RuleScore` | +67.50pp [+60.50, +74.00]pp (p=0.0001, p_holm=0.0007) | +22.99pp [+18.25, +27.77]pp (p=0.0001, p_holm=0.0007) |
| `S0_ZeroShot_1Call` | +15.00pp [+9.00, +21.50]pp (p=0.0001, p_holm=0.0007) | +16.48pp [+13.59, +19.43]pp (p=0.0001, p_holm=0.0007) |
| `Case_RAG_k5_1Call` | -10.50pp [-16.50, -4.50]pp (p=0.0008, p_holm=0.0024) | +1.93pp [-0.52, +4.36]pp (p=0.1185, p_holm=0.1185) |
| `ACE_Expanded_1Call` | +3.50pp [-2.50, +10.00]pp (p=0.2983, p_holm=0.4866) | +11.43pp [+8.76, +14.17]pp (p=0.0001, p_holm=0.0007) |
| `SymbolicCard_RoleSep_NoCoDDX_1Call` | -2.50pp [-6.50, +1.00]pp (p=0.2433, p_holm=0.4866) | +14.34pp [+11.66, +17.01]pp (p=0.0001, p_holm=0.0007) |
