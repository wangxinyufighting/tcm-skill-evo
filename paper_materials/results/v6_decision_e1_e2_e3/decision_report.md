# H-LFFY v6 Decision Experiments Report (Upgraded E1, E2, Local E3)

> **Draft Provenance**: **PROVISIONAL DIAGNOSTIC ONLY**: Uses cached v4 rollouts whose prompts included dynamically accumulated syndrome skills & playbook rules (so E2/E3 are confounded by prompt-memory leakage; must be re-run with clean zero-memory Track-1 drafts).
> **Zero Test-Set Peeking**: Never loads `splits["test"]`. Note that `KECHUAN val[100:747]` is the legacy `blind647` development slice; `PTM_FULL_dev1000` (`train[2000:3000]`, `text_key`-isolated) is strictly cleaner.

---

## E1. Head / Tail & Macro-Recall Pareto Frontiers (with Standard Popularity Debiasing `s − β·log p(h)`)

### E1 — `KECHUAN_val647` (`n_train=3556`, `n_eval=647`, `542` text groups)

- **H-LFFY_1Call** (`ep_w_oof=0.5`): `P@5=43.68%`, `Tail P@5=9.12%`, `Macro_R@5=6.94%` (`ge5=10.67%`), `IPS_P@5=23.75%`, `Cov@5=21.56%` (`113` herbs), true pre-filter `RawSafe=97.37%`.
- **vs Combined Flat Upper Convex Hull (incl. PopDebias)**:
  - At matched `Tail P@5=9.12%`: Flat Hull `P@5=43.53%` (`ΔP@5 = +0.15pp`).
  - At matched `Macro_R@5=6.94%`: Flat Hull `P@5=43.52%` (`ΔP@5 = +0.16pp`).

| Method / PopDebias Point | P@5 | Head P@5 | Tail P@5 | Macro_R@5 | Macro_R@5(≥5) | IPS_P@5 | Cov@5 | F1@1 | NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H-LFFY_1Call` (v6)** | **43.68%** | 34.56% | **9.12%** | **6.94%** | 10.67% | **23.75%** | 21.56% | 35.80% | 34.03% |
| `TFIDF_Ridge` | 42.66% | 36.01% | 6.65% | 4.78% | 8.69% | 21.38% | 17.94% | 34.64% | 32.48% |
| `TFIDF_Ridge_Plus_LLMDraft` | 43.12% | 35.49% | 7.64% | 5.01% | 9.49% | 22.17% | 18.32% | 35.19% | 33.54% |
| `ScoreInterp_Ridge_LLMDraft` | 43.15% | 36.14% | 7.02% | 5.24% | 9.03% | 21.82% | 17.37% | 35.13% | 33.71% |
| `Residual_Ridge_LLMDraft` | 43.43% | 36.01% | 7.42% | 5.31% | 9.39% | 22.34% | 20.04% | 35.46% | 33.50% |
| `Residual_Ridge_Stack` | 43.37% | 35.46% | 7.91% | 5.48% | 9.60% | 22.71% | 20.23% | 35.42% | 33.68% |
| `TFIDF_Ridge_Plus_LLMFull` | 43.00% | 35.24% | 7.76% | 5.40% | 9.57% | 22.38% | 19.66% | 35.29% | 33.65% |
| `PopDebias(Ridge+Draft) β=0.02` | 43.28% | 34.59% | 8.69% | 6.34% | 10.31% | 23.25% | 22.33% | 35.18% | 33.85% |
| `PopDebias(Ridge+Draft) β=0.045` | 40.59% | 31.19% | 9.40% | 7.50% | 10.80% | 23.21% | 53.05% | 28.34% | 32.72% |
| `PopDebias(Ridge+Draft) β=0.08` | 14.06% | 10.36% | 3.71% | 3.46% | 3.95% | 8.40% | 52.29% | 7.66% | 13.61% |
| `PopDebias(Ridge+Draft) β=0.13` | 0.28% | 0.09% | 0.19% | 0.40% | 0.23% | 0.39% | 37.60% | 0.15% | 0.34% |
| `PopDebias(Ridge+Draft) β=0.22` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 33.02% | 0.00% | 0.00% |
| `PopDebias(ResidStack) β=0.02` | 43.55% | 34.03% | 9.52% | 6.87% | 10.81% | 24.12% | 26.15% | 35.43% | 34.13% |
| `PopDebias(ResidStack) β=0.045` | 41.21% | 30.79% | 10.42% | 8.36% | 11.52% | 24.35% | 42.56% | 29.53% | 33.27% |
| `PopDebias(ResidStack) β=0.08` | 14.84% | 10.42% | 4.42% | 4.15% | 4.74% | 9.48% | 29.20% | 8.10% | 14.24% |
| `PopDebias(ResidStack) β=0.13` | 0.37% | 0.06% | 0.31% | 0.45% | 0.34% | 0.50% | 9.16% | 0.23% | 0.40% |
| `PopDebias(ResidStack) β=0.22` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 6.30% | 0.03% | 0.00% |

**Paired Clustered Bootstrap with Holm-Bonferroni (`H-LFFY_1Call − Flat / PopDebias Comparator`)**:

| Comparison | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔF1@1 (p / p_holm) | ΔNDCG@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) | ΔTail P@5 (p / p_holm) |
|---|---|---|---|---|---|---|
| `H-LFFY − CV_Ridge_Plus_LLMDraft` | +0.56pp [-0.77, +1.85]pp (p=0.4158, p_holm=1.0000) | +0.57pp [-0.46, +1.56]pp (p=0.2687, p_holm=1.0000) | +0.60pp [-0.26, +1.44]pp (p=0.1660, p_holm=0.8299) | +0.49pp [-0.56, +1.55]pp (p=0.3581, p_holm=1.0000) | +1.58pp [+0.48, +2.75]pp (p=0.0076, p_holm=0.0608) | +1.48pp [+0.63, +2.36]pp (p=0.0010, p_holm=0.0080) |
| `H-LFFY − CV_Residual_Ridge_Stack` | +0.31pp [-0.97, +1.58]pp (p=0.6436, p_holm=1.0000) | +0.42pp [-0.54, +1.38]pp (p=0.3998, p_holm=1.0000) | +0.38pp [-0.44, +1.21]pp (p=0.3652, p_holm=1.0000) | +0.35pp [-0.69, +1.40]pp (p=0.5094, p_holm=1.0000) | +1.04pp [+0.00, +2.12]pp (p=0.0534, p_holm=0.3204) | +1.21pp [+0.37, +2.06]pp (p=0.0063, p_holm=0.0441) |
| `H-LFFY − CV_ScoreInterp_Ridge_LLMDraft` | +0.53pp [-0.74, +1.81]pp (p=0.4277, p_holm=1.0000) | +0.54pp [-0.43, +1.54]pp (p=0.2849, p_holm=1.0000) | +0.67pp [-0.22, +1.54]pp (p=0.1362, p_holm=0.8171) | +0.32pp [-0.76, +1.40]pp (p=0.5676, p_holm=1.0000) | +1.93pp [+0.83, +3.10]pp (p=0.0011, p_holm=0.0099) | +2.10pp [+1.22, +3.01]pp (p=0.0001, p_holm=0.0009) |
| `H-LFFY − BestP5_PopDebias(ResidRidge_Stack,b=0.02)` | +0.12pp [-1.13, +1.40]pp (p=0.8628, p_holm=1.0000) | +0.10pp [-0.88, +1.10]pp (p=0.8360, p_holm=1.0000) | +0.37pp [-0.49, +1.20]pp (p=0.4008, p_holm=1.0000) | -0.10pp [-1.15, +0.96]pp (p=0.8552, p_holm=1.0000) | -0.37pp [-1.40, +0.69]pp (p=0.4888, p_holm=1.0000) | -0.40pp [-1.28, +0.50]pp (p=0.3778, p_holm=1.0000) |
| `H-LFFY − TailMatched_PopDebias_Draft(b=0.03)` | +0.80pp [-0.54, +2.14]pp (p=0.2386, p_holm=1.0000) | +0.65pp [-0.36, +1.66]pp (p=0.2098, p_holm=1.0000) | +1.37pp [+0.46, +2.27]pp (p=0.0026, p_holm=0.0208) | +0.42pp [-0.66, +1.49]pp (p=0.4481, p_holm=1.0000) | +0.14pp [-0.96, +1.27]pp (p=0.8075, p_holm=1.0000) | -0.19pp [-1.17, +0.81]pp (p=0.7256, p_holm=1.0000) |
| `H-LFFY − TailMatched_PopDebias_Resid(b=0.01)` | +0.15pp [-1.12, +1.41]pp (p=0.8173, p_holm=1.0000) | +0.16pp [-0.81, +1.12]pp (p=0.7399, p_holm=1.0000) | +0.29pp [-0.55, +1.12]pp (p=0.5022, p_holm=1.0000) | +0.01pp [-1.03, +1.07]pp (p=0.9817, p_holm=1.0000) | +0.30pp [-0.67, +1.30]pp (p=0.5552, p_holm=1.0000) | +0.34pp [-0.50, +1.21]pp (p=0.4455, p_holm=1.0000) |
| `H-LFFY − TailMatched_PopDebias_Full(b=0.02)` | +0.59pp [-0.74, +1.89]pp (p=0.3796, p_holm=1.0000) | +0.44pp [-0.54, +1.41]pp (p=0.3677, p_holm=1.0000) | +0.57pp [-0.28, +1.39]pp (p=0.1928, p_holm=0.8299) | +0.10pp [-0.89, +1.10]pp (p=0.8416, p_holm=1.0000) | +0.21pp [-0.80, +1.23]pp (p=0.6695, p_holm=1.0000) | -0.19pp [-1.07, +0.70]pp (p=0.6880, p_holm=1.0000) |
| `H-LFFY − MacroR5Matched_PopDebias(Ridge+LLMFull,b=0.03)` | +0.74pp [-0.59, +2.07]pp (p=0.2787, p_holm=1.0000) | +0.54pp [-0.46, +1.53]pp (p=0.2800, p_holm=1.0000) | +1.15pp [+0.23, +2.07]pp (p=0.0133, p_holm=0.0931) | +0.16pp [-0.85, +1.21]pp (p=0.7590, p_holm=1.0000) | -0.24pp [-1.28, +0.80]pp (p=0.6538, p_holm=1.0000) | -0.68pp [-1.58, +0.22]pp (p=0.1440, p_holm=0.8639) |
| `H-LFFY − TailMatched_ScoreInterp(lam=0.6)` | +4.27pp [+2.70, +5.80]pp (p=0.0001, p_holm=0.0009) | +3.06pp [+1.78, +4.31]pp (p=0.0001, p_holm=0.0009) | +5.00pp [+3.79, +6.22]pp (p=0.0001, p_holm=0.0009) | +2.06pp [+0.66, +3.44]pp (p=0.0036, p_holm=0.0324) | +1.87pp [+0.50, +3.37]pp (p=0.0117, p_holm=0.0819) | -0.19pp [-1.21, +0.89]pp (p=0.7404, p_holm=1.0000) |

### E1 — `PTM_FULL_dev1000` (`n_train=2000`, `n_eval=1000`, `720` text groups)

- **H-LFFY_1Call** (`ep_w_oof=0.2`): `P@5=33.16%`, `Tail P@5=11.10%`, `Macro_R@5=5.31%` (`ge5=9.17%`), `IPS_P@5=19.68%`, `Cov@5=25.40%` (`128` herbs), true pre-filter `RawSafe=98.40%`.
- **vs Combined Flat Upper Convex Hull (incl. PopDebias)**:
  - At matched `Tail P@5=11.10%`: Flat Hull `P@5=32.75%` (`ΔP@5 = +0.41pp`).
  - At matched `Macro_R@5=5.31%`: Flat Hull `P@5=32.87%` (`ΔP@5 = +0.29pp`).

| Method / PopDebias Point | P@5 | Head P@5 | Tail P@5 | Macro_R@5 | Macro_R@5(≥5) | IPS_P@5 | Cov@5 | F1@1 | NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H-LFFY_1Call` (v6)** | **33.16%** | 22.06% | **11.10%** | **5.31%** | 9.17% | **19.68%** | 25.40% | 27.63% | 26.94% |
| `TFIDF_Ridge` | 30.26% | 23.04% | 7.22% | 3.82% | 6.69% | 16.28% | 26.79% | 25.09% | 24.86% |
| `TFIDF_Ridge_Plus_LLMDraft` | 32.72% | 23.44% | 9.28% | 4.38% | 7.48% | 18.16% | 21.83% | 27.30% | 26.50% |
| `ScoreInterp_Ridge_LLMDraft` | 32.44% | 22.32% | 10.12% | 5.21% | 8.92% | 19.05% | 33.93% | 27.34% | 26.84% |
| `Residual_Ridge_LLMDraft` | 32.06% | 23.62% | 8.44% | 4.27% | 7.48% | 17.59% | 29.17% | 27.34% | 26.03% |
| `Residual_Ridge_Stack` | 32.86% | 22.56% | 10.30% | 5.21% | 8.79% | 19.12% | 28.37% | 27.67% | 26.85% |
| `TFIDF_Ridge_Plus_LLMFull` | 32.72% | 23.72% | 9.00% | 4.38% | 7.47% | 18.04% | 22.62% | 27.41% | 26.41% |
| `PopDebias(Ridge+Draft) β=0.02` | 32.62% | 22.16% | 10.46% | 4.99% | 8.40% | 18.96% | 30.56% | 27.27% | 26.71% |
| `PopDebias(Ridge+Draft) β=0.045` | 30.50% | 19.32% | 11.18% | 5.91% | 9.28% | 19.06% | 70.04% | 21.04% | 25.84% |
| `PopDebias(Ridge+Draft) β=0.08` | 9.44% | 6.62% | 2.82% | 1.80% | 2.55% | 5.37% | 58.53% | 5.04% | 10.13% |
| `PopDebias(Ridge+Draft) β=0.13` | 0.06% | 0.02% | 0.04% | 0.46% | 0.00% | 0.16% | 41.07% | 0.03% | 0.04% |
| `PopDebias(Ridge+Draft) β=0.22` | 0.02% | 0.00% | 0.02% | 0.23% | 0.00% | 0.08% | 39.88% | 0.01% | 0.01% |
| `PopDebias(ResidStack) β=0.02` | 32.52% | 21.04% | 11.48% | 5.95% | 9.88% | 19.98% | 39.29% | 27.53% | 26.82% |
| `PopDebias(ResidStack) β=0.045` | 31.16% | 18.88% | 12.28% | 7.51% | 11.04% | 20.68% | 57.34% | 22.51% | 26.15% |
| `PopDebias(ResidStack) β=0.08` | 11.46% | 7.02% | 4.44% | 3.51% | 4.20% | 7.68% | 37.30% | 6.12% | 11.94% |
| `PopDebias(ResidStack) β=0.13` | 0.08% | 0.00% | 0.08% | 0.69% | 0.00% | 0.30% | 10.12% | 0.04% | 0.10% |
| `PopDebias(ResidStack) β=0.22` | 0.06% | 0.00% | 0.06% | 0.46% | 0.00% | 0.23% | 7.34% | 0.03% | 0.08% |

**Paired Clustered Bootstrap with Holm-Bonferroni (`H-LFFY_1Call − Flat / PopDebias Comparator`)**:

| Comparison | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔF1@1 (p / p_holm) | ΔNDCG@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) | ΔTail P@5 (p / p_holm) |
|---|---|---|---|---|---|---|
| `H-LFFY − CV_Ridge_Plus_LLMDraft` | +0.44pp [-0.43, +1.37]pp (p=0.3326, p_holm=1.0000) | +0.34pp [-0.38, +1.12]pp (p=0.3665, p_holm=1.0000) | +0.33pp [-0.23, +0.91]pp (p=0.2505, p_holm=1.0000) | +0.43pp [-0.35, +1.28]pp (p=0.2941, p_holm=1.0000) | +1.51pp [+0.77, +2.36]pp (p=0.0005, p_holm=0.0045) | +1.82pp [+1.01, +2.70]pp (p=0.0002, p_holm=0.0018) |
| `H-LFFY − CV_Residual_Ridge_Stack` | +0.30pp [-0.45, +1.12]pp (p=0.4380, p_holm=1.0000) | +0.08pp [-0.53, +0.74]pp (p=0.7920, p_holm=1.0000) | -0.04pp [-0.53, +0.43]pp (p=0.8740, p_holm=1.0000) | +0.08pp [-0.63, +0.81]pp (p=0.8104, p_holm=1.0000) | +0.56pp [-0.06, +1.25]pp (p=0.0928, p_holm=0.6495) | +0.80pp [+0.17, +1.50]pp (p=0.0203, p_holm=0.1218) |
| `H-LFFY − CV_ScoreInterp_Ridge_LLMDraft` | +0.72pp [-0.22, +1.72]pp (p=0.1517, p_holm=1.0000) | +0.56pp [-0.27, +1.42]pp (p=0.2042, p_holm=1.0000) | +0.30pp [-0.28, +0.93]pp (p=0.3375, p_holm=1.0000) | +0.10pp [-0.93, +1.15]pp (p=0.8546, p_holm=1.0000) | +0.63pp [-0.15, +1.46]pp (p=0.1273, p_holm=0.7637) | +0.98pp [+0.21, +1.81]pp (p=0.0169, p_holm=0.1183) |
| `H-LFFY − BestP5_PopDebias(Ridge+LLMFull,b=0.01)` | +0.28pp [-0.54, +1.20]pp (p=0.5251, p_holm=1.0000) | +0.18pp [-0.49, +0.92]pp (p=0.6178, p_holm=1.0000) | +0.07pp [-0.49, +0.67]pp (p=0.8144, p_holm=1.0000) | +0.16pp [-0.59, +1.00]pp (p=0.6850, p_holm=1.0000) | +1.04pp [+0.34, +1.85]pp (p=0.0072, p_holm=0.0576) | +1.28pp [+0.55, +2.11]pp (p=0.0011, p_holm=0.0088) |
| `H-LFFY − TailMatched_PopDebias_Draft(b=0.03)` | +0.60pp [-0.27, +1.55]pp (p=0.1992, p_holm=1.0000) | +0.34pp [-0.38, +1.13]pp (p=0.3783, p_holm=1.0000) | +0.97pp [+0.36, +1.61]pp (p=0.0020, p_holm=0.0140) | +0.15pp [-0.67, +1.03]pp (p=0.7338, p_holm=1.0000) | +0.20pp [-0.49, +0.97]pp (p=0.5895, p_holm=1.0000) | +0.04pp [-0.67, +0.83]pp (p=0.9270, p_holm=1.0000) |
| `H-LFFY − TailMatched_PopDebias_Resid(b=0.01)` | +0.30pp [-0.46, +1.11]pp (p=0.4561, p_holm=1.0000) | +0.07pp [-0.55, +0.73]pp (p=0.8252, p_holm=1.0000) | -0.07pp [-0.57, +0.40]pp (p=0.7614, p_holm=1.0000) | -0.06pp [-0.78, +0.67]pp (p=0.8641, p_holm=1.0000) | +0.12pp [-0.50, +0.79]pp (p=0.7112, p_holm=1.0000) | +0.22pp [-0.39, +0.88]pp (p=0.5142, p_holm=1.0000) |
| `H-LFFY − TailMatched_PopDebias_Full(b=0.045)` | +2.64pp [+1.56, +3.80]pp (p=0.0001, p_holm=0.0009) | +1.92pp [+1.10, +2.79]pp (p=0.0001, p_holm=0.0009) | +6.65pp [+5.79, +7.61]pp (p=0.0001, p_holm=0.0009) | +1.17pp [+0.31, +2.10]pp (p=0.0113, p_holm=0.1017) | +0.55pp [-0.33, +1.51]pp (p=0.2433, p_holm=1.0000) | -0.02pp [-0.76, +0.73]pp (p=0.9691, p_holm=1.0000) |
| `H-LFFY − MacroR5Matched_PopDebias(ResidRidge_Stack,b=0.005)` | +0.34pp [-0.42, +1.16]pp (p=0.3988, p_holm=1.0000) | +0.12pp [-0.50, +0.78]pp (p=0.7095, p_holm=1.0000) | -0.13pp [-0.63, +0.34]pp (p=0.5756, p_holm=1.0000) | +0.05pp [-0.67, +0.80]pp (p=0.8852, p_holm=1.0000) | +0.37pp [-0.24, +1.05]pp (p=0.2565, p_holm=1.0000) | +0.52pp [-0.10, +1.20]pp (p=0.1231, p_holm=0.6154) |
| `H-LFFY − TailMatched_ScoreInterp(lam=0.6)` | +2.26pp [+1.29, +3.33]pp (p=0.0001, p_holm=0.0009) | +1.54pp [+0.73, +2.39]pp (p=0.0003, p_holm=0.0024) | +1.98pp [+1.28, +2.76]pp (p=0.0001, p_holm=0.0009) | +0.42pp [-0.62, +1.53]pp (p=0.4464, p_holm=1.0000) | -0.21pp [-1.09, +0.74]pp (p=0.6546, p_holm=1.0000) | +0.08pp [-0.68, +0.91]pp (p=0.8517, p_holm=1.0000) |

---

## E2. Small-Sample Learning Curve with Expressive Flat Baselines (`ScoreInterp` & `Residual Ridge`)

### E2 — `KECHUAN_val647` (`n_eval=647`, `LLM_Draft_Only P@5=29.00%`)

| N | Win | H-LFFY | ScoreInterp (CV) | ResidRidge_Text (CV) | ResidRidge_Stack (CV) | Concat Ridge+LLM | Strongest Flat | Mean ΔP@5 vs BestFlat | Prefix ΔP@5 vs BestFlat (p / p_holm) |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 100 | 3 | **35.72%** | 36.96% | 36.44% | 36.54% | 32.53% | `ScoreInterp_Ridge_LLMDraft` | -1.24pp | -0.25pp [-1.54, +1.02]pp (p=0.7174, p_holm=1.0000) |
| 250 | 3 | **38.75%** | 38.14% | 38.56% | 38.38% | 36.91% | `Residual_Ridge_LLMDraft` | +0.19pp | +0.25pp [-0.97, +1.46]pp (p=0.7066, p_holm=1.0000) |
| 500 | 3 | **39.52%** | 39.50% | 39.53% | 39.58% | 38.53% | `Residual_Ridge_Stack` | -0.06pp | +0.09pp [-1.08, +1.28]pp (p=0.8872, p_holm=1.0000) |
| 1000 | 1 | **40.99%** | 40.37% | 41.14% | 41.61% | 40.56% | `Residual_Ridge_Stack` | -0.62pp | -0.62pp [-1.68, +0.42]pp (p=0.2517, p_holm=1.0000) |
| 2000 | 1 | **41.95%** | 41.33% | 42.01% | 41.89% | 41.61% | `Residual_Ridge_LLMDraft` | -0.06pp | -0.06pp [-1.28, +1.19]pp (p=0.9318, p_holm=1.0000) |
| 3556 | 1 | **43.68%** | 43.15% | 43.43% | 43.37% | 43.12% | `Residual_Ridge_LLMDraft` | +0.25pp | +0.25pp [-1.06, +1.58]pp (p=0.7274, p_holm=1.0000) |

### E2 — `PTM_FULL_dev1000` (`n_eval=1000`, `LLM_Draft_Only P@5=25.42%`)

| N | Win | H-LFFY | ScoreInterp (CV) | ResidRidge_Text (CV) | ResidRidge_Stack (CV) | Concat Ridge+LLM | Strongest Flat | Mean ΔP@5 vs BestFlat | Prefix ΔP@5 vs BestFlat (p / p_holm) |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 100 | 3 | **28.93%** | 29.32% | 29.61% | 30.02% | 24.41% | `Residual_Ridge_Stack` | -1.09pp | -0.84pp [-1.59, -0.10]pp (p=0.0293, p_holm=0.1465) |
| 250 | 3 | **29.77%** | 29.67% | 30.42% | 30.30% | 27.95% | `Residual_Ridge_LLMDraft` | -0.65pp | -0.30pp [-1.47, +0.88]pp (p=0.6236, p_holm=1.0000) |
| 500 | 3 | **30.39%** | 30.33% | 30.45% | 30.51% | 29.40% | `Residual_Ridge_Stack` | -0.12pp | -0.00pp [-1.02, +1.03]pp (p=1.0000, p_holm=1.0000) |
| 1000 | 1 | **31.76%** | 30.38% | 30.66% | 31.28% | 30.84% | `Residual_Ridge_Stack` | +0.48pp | +0.48pp [-0.41, +1.38]pp (p=0.2992, p_holm=1.0000) |
| 2000 | 1 | **33.16%** | 32.44% | 32.06% | 32.86% | 32.72% | `Residual_Ridge_Stack` | +0.30pp | +0.30pp [-0.45, +1.12]pp (p=0.4380, p_holm=1.0000) |

---

## E3. Local Leave-One-Specialty-Out OOD Generalization (with `ScoreInterp` & `Residual Ridge`)

| Held-out Block | n_tr | n_ev | LLM_Only | Ridge | ConcatDraft | ScoreInterp | ResidText | ResidStack | ConcatFull | **H-LFFY** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `咳喘` | 2509 | 491 | 29.25% | 30.79% | 34.62% | 37.43% | 36.05% | 35.60% | 34.87% | **35.68%** |
| `脾胃` | 2427 | 573 | 33.47% | 33.26% | 37.35% | 37.10% | 37.21% | 38.39% | 38.08% | **38.67%** |
| `头面五官` | 2528 | 472 | 28.05% | 29.36% | 32.03% | 33.52% | 31.86% | 33.35% | 32.16% | **32.46%** |

### Pooled Leave-One-Specialty-Out (`n=1536`, `1087` unique text groups)

| Method | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | IPS_P@5 | Tail P@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LLM_Draft_Only` | **30.46%** | 20.11% | 22.29% | 26.12% | 26.27% | 25.49% | 16.52% |
| `TFIDF_Ridge` | **31.28%** | 19.39% | 22.36% | 24.93% | 24.20% | 14.79% | 3.78% |
| `TFIDF_LR` | **31.63%** | 19.58% | 22.57% | 24.69% | 24.40% | 14.43% | 2.93% |
| `TFIDF_Ridge_Plus_LLMDraft` | **34.84%** | 21.55% | 24.90% | 28.07% | 26.97% | 18.31% | 7.25% |
| `ScoreInterp_Ridge_LLMDraft` | **36.11%** | 22.63% | 25.95% | 29.33% | 28.13% | 20.20% | 9.34% |
| `Residual_Ridge_LLMDraft` | **35.20%** | 21.97% | 25.23% | 28.63% | 27.09% | 18.66% | 7.46% |
| `Residual_Ridge_Stack` | **35.95%** | 22.50% | 25.81% | 29.08% | 27.99% | 19.98% | 8.97% |
| `TFIDF_Ridge_Plus_LLMFull` | **35.23%** | 22.01% | 25.27% | 28.43% | 27.38% | 18.42% | 7.04% |
| `H-LFFY_1Call` | **35.81%** | 22.63% | 25.83% | 29.25% | 28.23% | 19.99% | 9.51% |

| Pooled OOD Comparison | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔF1@1 (p / p_holm) | ΔNDCG@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |
|---|---|---|---|---|---|
| `H-LFFY_1Call − LLM_Draft_Only` | +5.35pp [+3.99, +6.72]pp (p=0.0001, p_holm=0.0008) | +3.54pp [+2.47, +4.64]pp (p=0.0001, p_holm=0.0008) | +3.13pp [+2.24, +4.04]pp (p=0.0001, p_holm=0.0008) | +1.96pp [+0.68, +3.27]pp (p=0.0035, p_holm=0.0140) | -5.50pp [-6.74, -4.30]pp (p=0.0001, p_holm=0.0008) |
| `H-LFFY_1Call − TFIDF_Ridge` | +4.53pp [+3.35, +5.76]pp (p=0.0001, p_holm=0.0008) | +3.47pp [+2.56, +4.40]pp (p=0.0001, p_holm=0.0008) | +4.33pp [+3.46, +5.21]pp (p=0.0001, p_holm=0.0008) | +4.03pp [+3.01, +5.11]pp (p=0.0001, p_holm=0.0008) | +5.20pp [+4.29, +6.13]pp (p=0.0001, p_holm=0.0008) |
| `H-LFFY_1Call − TFIDF_LR` | +4.18pp [+3.05, +5.36]pp (p=0.0001, p_holm=0.0008) | +3.26pp [+2.41, +4.15]pp (p=0.0001, p_holm=0.0008) | +4.56pp [+3.78, +5.39]pp (p=0.0001, p_holm=0.0008) | +3.83pp [+2.86, +4.88]pp (p=0.0001, p_holm=0.0008) | +5.56pp [+4.69, +6.49]pp (p=0.0001, p_holm=0.0008) |
| `H-LFFY_1Call − TFIDF_Ridge_Plus_LLMDraft` | +0.96pp [+0.18, +1.75]pp (p=0.0173, p_holm=0.0865) | +0.93pp [+0.32, +1.54]pp (p=0.0024, p_holm=0.0120) | +1.18pp [+0.66, +1.74]pp (p=0.0002, p_holm=0.0010) | +1.26pp [+0.61, +1.94]pp (p=0.0006, p_holm=0.0036) | +1.68pp [+1.09, +2.30]pp (p=0.0001, p_holm=0.0008) |
| `H-LFFY_1Call − ScoreInterp_Ridge_LLMDraft` | -0.30pp [-1.05, +0.45]pp (p=0.4276, p_holm=0.8551) | -0.11pp [-0.70, +0.47]pp (p=0.6939, p_holm=1.0000) | -0.08pp [-0.59, +0.46]pp (p=0.7802, p_holm=1.0000) | +0.10pp [-0.51, +0.73]pp (p=0.7497, p_holm=0.8719) | -0.21pp [-0.89, +0.43]pp (p=0.5334, p_holm=1.0000) |
| `H-LFFY_1Call − Residual_Ridge_LLMDraft` | +0.61pp [-0.20, +1.44]pp (p=0.1405, p_holm=0.5447) | +0.60pp [-0.02, +1.23]pp (p=0.0641, p_holm=0.2356) | +0.62pp [+0.02, +1.23]pp (p=0.0448, p_holm=0.1344) | +1.14pp [+0.46, +1.88]pp (p=0.0017, p_holm=0.0085) | +1.33pp [+0.69, +1.96]pp (p=0.0001, p_holm=0.0008) |
| `H-LFFY_1Call − Residual_Ridge_Stack` | -0.14pp [-0.89, +0.60]pp (p=0.7078, p_holm=0.8551) | +0.02pp [-0.55, +0.59]pp (p=0.9482, p_holm=1.0000) | +0.17pp [-0.33, +0.69]pp (p=0.5138, p_holm=1.0000) | +0.24pp [-0.38, +0.86]pp (p=0.4360, p_holm=0.8719) | +0.01pp [-0.56, +0.57]pp (p=0.9711, p_holm=1.0000) |
| `H-LFFY_1Call − TFIDF_Ridge_Plus_LLMFull` | +0.57pp [-0.17, +1.33]pp (p=0.1362, p_holm=0.5447) | +0.56pp [-0.01, +1.15]pp (p=0.0589, p_holm=0.2356) | +0.82pp [+0.32, +1.32]pp (p=0.0018, p_holm=0.0072) | +0.85pp [+0.27, +1.48]pp (p=0.0066, p_holm=0.0198) | +1.57pp [+1.01, +2.17]pp (p=0.0001, p_holm=0.0008) |
