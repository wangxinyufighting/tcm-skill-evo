# Route A — Contrastive Pure-Symbolic Skill Evolution (CSSE) on DDXPlus (`workbuddy-ai/kimi-k3.2-flash`, validate n=100)

> **Zero Floats / Zero NB Weights Verified**: `49` evolved pure-symbolic cards = **`63.7 KB`** vs `4.81 MB` raw train JSON (**TRUE `77.3×` byte compression**).
> **Train-Only Stage-2 Evolution**: `146` stratified train cases (`build_calls=146`), observed `10` LLM confusions across `49` pathologies. Top confusions: `Stable angina -> Unstable angina (2x), Croup -> Bronchiolitis (1x), Chronic rhinosinusitis -> Acute rhinosinusitis (1x), Possible NSTEMI / STEMI -> Unstable angina (1x), Allergic sinusitis -> Bronchospasm / acute asthma exacerbation (1x), Influenza -> URTI (1x)`.
> **Pre-Registered Primary Arm**: `CSSE_Evolved_Top15_1Call` (ZERO `best_ours = max(...)`; `test_head.csv` completely untouched).

## Suite A — Standard Structured DDXPlus

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CSSE_NoLLM_RuleScore` | 63.7 | 0 | 0.0 | **88.00%** | 98.00% | 67.93% | 72.07% | **64.31%** |
| `Oracle_BernoulliNB` | 2885.8 | 0 | 0.0 | **97.00%** | 99.00% | 64.84% | 91.58% | **72.22%** |
| `Oracle_LogReg_TFIDF` | 2158.1 | 0 | 0.0 | **98.00%** | 100.00% | 83.22% | 95.06% | **87.36%** |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 2.6 | **54.00%** | 94.00% | 54.92% | 36.89% | **38.29%** |
| `Case_RAG_k5_1Call` | 4926.5 | 0 | 6.4 | **94.00%** | 100.00% | 67.67% | 53.06% | **54.74%** |
| `ACE_Expanded_1Call` | 8.6 | 20 | 10.1 | **78.00%** | 97.00% | 55.37% | 39.81% | **41.01%** |
| `SymbolicCard_v1_Top15_1Call` | 40.1 | 0 | 15.0 | **69.00%** | 96.00% | 65.54% | 46.81% | **49.62%** |
| `CSSE_Stage1_NoEvo_Top15_1Call` | 32.2 | 0 | 13.0 | **92.00%** | 99.00% | 64.30% | 61.77% | **57.93%** |
| `CSSE_Evolved_Top15_NoCoDDX_1Call` | 56.7 | 146 | 21.1 | **93.00%** | 99.00% | 61.00% | 43.72% | **45.16%** |
| `CSSE_Evolved_Top15_1Call` | 63.7 | 146 | 23.5 | **92.00%** | 100.00% | 62.84% | 58.67% | **55.03%** |

### Pre-Registered Paired Bootstrap (`CSSE_Evolved_Top15_1Call − Comparator`)
| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |
|---|---|---|
| `CSSE_NoLLM_RuleScore` | +4.00pp [-1.00, +10.00]pp (p=0.2049, p_holm=0.8195) | -9.28pp [-12.40, -6.14]pp (p=0.0001, p_holm=0.0009) |
| `Oracle_BernoulliNB` | -5.00pp [-10.00, -1.00]pp (p=0.0340, p_holm=0.1700) | -17.19pp [-21.50, -12.74]pp (p=0.0001, p_holm=0.0009) |
| `Oracle_LogReg_TFIDF` | -6.00pp [-11.00, -2.00]pp (p=0.0182, p_holm=0.1092) | -32.32pp [-35.49, -29.14]pp (p=0.0001, p_holm=0.0009) |
| `S0_ZeroShot_1Call` | +38.00pp [+27.00, +48.00]pp (p=0.0001, p_holm=0.0009) | +16.74pp [+13.20, +20.27]pp (p=0.0001, p_holm=0.0009) |
| `Case_RAG_k5_1Call` | -2.00pp [-7.00, +3.00]pp (p=0.5346, p_holm=1.0000) | +0.29pp [-3.10, +3.52]pp (p=0.8673, p_holm=0.8673) |
| `ACE_Expanded_1Call` | +14.00pp [+5.00, +23.00]pp (p=0.0027, p_holm=0.0189) | +14.03pp [+10.37, +17.74]pp (p=0.0001, p_holm=0.0009) |
| `SymbolicCard_v1_Top15_1Call` | +23.00pp [+14.00, +32.00]pp (p=0.0001, p_holm=0.0009) | +5.42pp [+2.23, +8.68]pp (p=0.0009, p_holm=0.0027) |
| `CSSE_Stage1_NoEvo_Top15_1Call` | +0.00pp [-3.00, +3.00]pp (p=1.0000, p_holm=1.0000) | -2.89pp [-5.42, -0.32]pp (p=0.0255, p_holm=0.0510) |
| `CSSE_Evolved_Top15_NoCoDDX_1Call` | -1.00pp [-3.00, +0.00]pp (p=0.6300, p_holm=1.0000) | +9.87pp [+7.10, +12.69]pp (p=0.0001, p_holm=0.0009) |

## Suite B — Free-Text Paraphrased ED Notes (Distribution Shift)

| Arm | Mem (KB) | Build Calls | Prompt (KB) | Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CSSE_NoLLM_RuleScore` | 63.7 | 0 | 0.0 | **2.00%** | 25.00% | 33.78% | 28.11% | **28.05%** |
| `Oracle_BernoulliNB` | 2885.8 | 0 | 0.0 | **0.00%** | 20.00% | 32.50% | 24.89% | **25.77%** |
| `Oracle_LogReg_TFIDF` | 2158.1 | 0 | 0.0 | **95.00%** | 96.00% | 84.38% | 47.90% | **55.70%** |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 2.2 | **66.00%** | 97.00% | 57.73% | 40.20% | **42.09%** |
| `Case_RAG_k5_1Call` | 4926.5 | 0 | 5.8 | **93.00%** | 100.00% | 65.84% | 53.96% | **54.46%** |
| `ACE_Expanded_1Call` | 8.6 | 20 | 9.7 | **85.00%** | 98.00% | 58.29% | 43.45% | **44.72%** |
| `SymbolicCard_v1_Top15_1Call` | 40.1 | 0 | 15.0 | **75.00%** | 97.00% | 64.59% | 45.62% | **48.47%** |
| `CSSE_Stage1_NoEvo_Top15_1Call` | 32.2 | 0 | 13.1 | **89.00%** | 99.00% | 63.60% | 60.99% | **56.77%** |
| `CSSE_Evolved_Top15_NoCoDDX_1Call` | 56.7 | 146 | 21.5 | **91.00%** | 99.00% | 59.05% | 42.94% | **43.98%** |
| `CSSE_Evolved_Top15_1Call` | 63.7 | 146 | 23.9 | **92.00%** | 100.00% | 63.21% | 59.34% | **55.06%** |

### Pre-Registered Paired Bootstrap (`CSSE_Evolved_Top15_1Call − Comparator`)
| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |
|---|---|---|
| `CSSE_NoLLM_RuleScore` | +90.00pp [+84.00, +95.00]pp (p=0.0001, p_holm=0.0009) | +27.01pp [+21.49, +32.33]pp (p=0.0001, p_holm=0.0009) |
| `Oracle_BernoulliNB` | +92.00pp [+86.00, +97.00]pp (p=0.0001, p_holm=0.0009) | +29.29pp [+24.43, +33.99]pp (p=0.0001, p_holm=0.0009) |
| `Oracle_LogReg_TFIDF` | -3.00pp [-9.00, +3.00]pp (p=0.3978, p_holm=1.0000) | -0.64pp [-6.12, +4.75]pp (p=0.8189, p_holm=1.0000) |
| `S0_ZeroShot_1Call` | +26.00pp [+17.00, +35.00]pp (p=0.0001, p_holm=0.0009) | +12.97pp [+9.75, +16.29]pp (p=0.0001, p_holm=0.0009) |
| `Case_RAG_k5_1Call` | -1.00pp [-7.00, +5.00]pp (p=0.8646, p_holm=1.0000) | +0.60pp [-1.94, +3.18]pp (p=0.6462, p_holm=1.0000) |
| `ACE_Expanded_1Call` | +7.00pp [-1.00, +15.00]pp (p=0.1087, p_holm=0.5434) | +10.34pp [+7.13, +13.53]pp (p=0.0001, p_holm=0.0009) |
| `SymbolicCard_v1_Top15_1Call` | +17.00pp [+9.00, +25.00]pp (p=0.0003, p_holm=0.0018) | +6.59pp [+3.33, +9.90]pp (p=0.0004, p_holm=0.0016) |
| `CSSE_Stage1_NoEvo_Top15_1Call` | +3.00pp [-1.00, +7.00]pp (p=0.2430, p_holm=0.9719) | -1.71pp [-3.97, +0.55]pp (p=0.1386, p_holm=0.4158) |
| `CSSE_Evolved_Top15_NoCoDDX_1Call` | +1.00pp [-3.00, +6.00]pp (p=0.8157, p_holm=1.0000) | +11.08pp [+8.00, +14.24]pp (p=0.0001, p_holm=0.0009) |
