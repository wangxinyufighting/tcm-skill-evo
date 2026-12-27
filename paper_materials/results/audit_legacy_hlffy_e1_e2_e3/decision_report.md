# H-LFFY v6 Decision Experiments Report (E1, E2, Local E3)

> **Zero Test-Set Peeking & Zero API Cost**: All runs use strictly `val` (`KECHUAN val[100:747]`) or `text_key`-isolated splits inside cached `PTM-FULL train[0:3000]`. `splits["test"]` is never loaded. All methods share identical unified 十八反/十九畏 safety post-filtering.

---

## E1. Head / Tail Pareto Frontier & Holm-Corrected Ranking Metrics

Sweeps two strong flat-stacking frontiers against `H-LFFY_1Call`:
- **Frontier A (`Ridge + gamma * LLMDraft`)**: `gamma ∈ {0.0, 0.2, 0.5, 0.9, 1.3, 1.8, 2.5, 4.0, 6.0, 10.0, 20.0}` (train-only 3-fold `text_key`-grouped CV for L2 `alpha`).
- **Frontier B (`(1-lam)*Ridge + lam*LLMDraft`)**: direct convex score interpolation `lam ∈ [0.0, 1.0]`.
- **Frontier C (`Ridge + gamma*LLMDraft + 0.5*gamma*LLMDiag`)**: `gamma ∈ {0.5, 1.0, 1.8, 3.0, 6.0}`.

### E1 — `KECHUAN_val647` (`n_train=3556`, `n_eval=647`, `542` text groups)

- **H-LFFY_1Call** (`ep_w_oof=0.5`): `P@5=43.68%`, `Head P@5=34.56%`, `Tail P@5=9.12%`, `F1@1=35.80%`, `NDCG@5=34.03%`, true pre-filter `RawSafe=97.37%`.
- **Flat Upper Convex Hull at matched `Tail P@5=9.12%`**: `P@5=40.14%` (`ΔP@5 = +3.54pp` -> **ABOVE flat upper convex hull**).

| Arm / Frontier Point | P@5 | Head P@5 | Tail P@5 | F1@5 | F1@1 | NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| **`H-LFFY_1Call` (v6)** | **43.68%** | 34.56% | **9.12%** | **31.72%** | **35.80%** | **34.03%** |
| `LLM_Draft_Only` (`lam=1.0`) | 29.00% | 18.02% | 10.97% | 21.18% | 26.14% | 25.32% |
| `FrontierA gamma=0.0` (α=3.0) | 42.66% | 36.01% | 6.65% | 30.65% | 34.64% | 32.48% |
| `FrontierA gamma=0.2` (α=3.0) | 43.03% | 36.01% | 7.02% | 31.00% | 35.59% | 33.01% |
| `FrontierA gamma=0.5` (α=3.0) | 43.12% | 35.49% | 7.64% | 31.15% | 35.19% | 33.54% |
| `FrontierA gamma=0.9` (α=6.0) | 42.97% | 36.20% | 6.77% | 30.99% | 35.00% | 33.41% |
| `FrontierA gamma=1.3` (α=6.0) | 42.57% | 35.70% | 6.86% | 30.74% | 34.82% | 33.09% |
| `FrontierA gamma=1.8` (α=3.0) | 43.09% | 34.81% | 8.28% | 31.30% | 34.81% | 33.28% |
| `FrontierA gamma=2.5` (α=3.0) | 42.47% | 34.44% | 8.04% | 30.86% | 34.50% | 33.00% |
| `FrontierA gamma=4.0` (α=6.0) | 41.36% | 34.03% | 7.33% | 29.91% | 34.07% | 32.31% |
| `FrontierA gamma=6.0` (α=6.0) | 40.90% | 33.54% | 7.36% | 29.58% | 33.78% | 32.00% |
| `FrontierA gamma=10.0` (α=6.0) | 40.59% | 33.08% | 7.51% | 29.30% | 33.62% | 31.66% |
| `FrontierA gamma=20.0` (α=1.5) | 41.17% | 32.33% | 8.84% | 29.77% | 33.37% | 31.81% |
| `FrontierB lam=0.2` | 43.15% | 36.14% | 7.02% | 31.18% | 35.13% | 33.71% |
| `FrontierB lam=0.4` | 42.01% | 34.06% | 7.94% | 30.49% | 33.74% | 33.59% |
| `FrontierB lam=0.5` | 40.90% | 32.30% | 8.59% | 29.75% | 32.13% | 32.96% |
| `FrontierB lam=0.6` | 39.41% | 30.11% | 9.30% | 28.66% | 30.80% | 31.97% |
| `FrontierB lam=0.8` | 32.27% | 21.64% | 10.63% | 23.73% | 29.66% | 27.72% |

**Paired Clustered Bootstrap with Holm-Bonferroni (`H-LFFY_1Call − Flat Frontier`)**:

| Comparison | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔF1@1 (p / p_holm) | ΔNDCG@5 (p / p_holm) | ΔTail P@5 (p / p_holm) |
|---|---|---|---|---|---|
| `H-LFFY − CV_Ridge_Plus_LLMDraft` | +0.56pp [-0.77, +1.85]pp (p=0.4158, p_holm=1.0000) | +0.57pp [-0.46, +1.56]pp (p=0.2687, p_holm=1.0000) | +0.60pp [-0.26, +1.44]pp (p=0.1660, p_holm=0.6639) | +0.49pp [-0.56, +1.55]pp (p=0.3581, p_holm=1.0000) | +1.48pp [+0.63, +2.36]pp (p=0.0010, p_holm=0.0050) |
| `H-LFFY − BestP5_FrontierA(gamma=0.5)` | +0.56pp [-0.77, +1.85]pp (p=0.4158, p_holm=1.0000) | +0.57pp [-0.46, +1.56]pp (p=0.2687, p_holm=1.0000) | +0.60pp [-0.26, +1.44]pp (p=0.1660, p_holm=0.6639) | +0.49pp [-0.56, +1.55]pp (p=0.3581, p_holm=1.0000) | +1.48pp [+0.63, +2.36]pp (p=0.0010, p_holm=0.0050) |
| `H-LFFY − TailMatched_FrontierA(gamma=20.0)` | +2.50pp [+0.95, +4.06]pp (p=0.0015, p_holm=0.0075) | +1.94pp [+0.76, +3.14]pp (p=0.0012, p_holm=0.0060) | +2.43pp [+1.36, +3.45]pp (p=0.0001, p_holm=0.0006) | +2.22pp [+0.91, +3.54]pp (p=0.0014, p_holm=0.0084) | +0.28pp [-0.83, +1.40]pp (p=0.6396, p_holm=1.0000) |
| `H-LFFY − BestP5_FrontierB(lam=0.1)` | +0.31pp [-1.12, +1.70]pp (p=0.6800, p_holm=1.0000) | +0.52pp [-0.56, +1.58]pp (p=0.3454, p_holm=1.0000) | +0.52pp [-0.36, +1.41]pp (p=0.2525, p_holm=0.6639) | +0.87pp [-0.32, +2.08]pp (p=0.1521, p_holm=0.6083) | +2.47pp [+1.52, +3.45]pp (p=0.0001, p_holm=0.0006) |
| `H-LFFY − TailMatched_FrontierB(lam=0.6)` | +4.27pp [+2.70, +5.80]pp (p=0.0001, p_holm=0.0006) | +3.06pp [+1.78, +4.31]pp (p=0.0001, p_holm=0.0006) | +5.00pp [+3.79, +6.22]pp (p=0.0001, p_holm=0.0006) | +2.06pp [+0.66, +3.44]pp (p=0.0036, p_holm=0.0180) | -0.19pp [-1.21, +0.89]pp (p=0.7404, p_holm=1.0000) |
| `H-LFFY − BestP5_FrontierC(gamma=1.0)` | +0.43pp [-0.90, +1.71]pp (p=0.5235, p_holm=1.0000) | +0.43pp [-0.56, +1.38]pp (p=0.3871, p_holm=1.0000) | +0.58pp [-0.27, +1.41]pp (p=0.1763, p_holm=0.6639) | +0.28pp [-0.73, +1.28]pp (p=0.5909, p_holm=1.0000) | +0.77pp [-0.06, +1.63]pp (p=0.0760, p_holm=0.2280) |

### E1 — `PTM_FULL_dev1000` (`n_train=2000`, `n_eval=1000`, `720` text groups)

- **H-LFFY_1Call** (`ep_w_oof=0.2`): `P@5=33.16%`, `Head P@5=22.06%`, `Tail P@5=11.10%`, `F1@1=27.63%`, `NDCG@5=26.94%`, true pre-filter `RawSafe=98.40%`.
- **Flat Upper Convex Hull at matched `Tail P@5=11.10%`**: `P@5=30.93%` (`ΔP@5 = +2.23pp` -> **ABOVE flat upper convex hull**).

| Arm / Frontier Point | P@5 | Head P@5 | Tail P@5 | F1@5 | F1@1 | NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| **`H-LFFY_1Call` (v6)** | **33.16%** | 22.06% | **11.10%** | **24.77%** | **27.63%** | **26.94%** |
| `LLM_Draft_Only` (`lam=1.0`) | 25.42% | 12.26% | 13.16% | 19.22% | 22.76% | 22.38% |
| `FrontierA gamma=0.0` (α=3.0) | 30.26% | 23.04% | 7.22% | 22.57% | 25.09% | 24.86% |
| `FrontierA gamma=0.2` (α=3.0) | 31.46% | 23.60% | 7.86% | 23.40% | 26.33% | 25.48% |
| `FrontierA gamma=0.5` (α=3.0) | 32.44% | 23.50% | 8.94% | 24.19% | 27.36% | 26.33% |
| `FrontierA gamma=0.9` (α=6.0) | 32.72% | 23.44% | 9.28% | 24.43% | 27.30% | 26.50% |
| `FrontierA gamma=1.3` (α=6.0) | 32.44% | 22.64% | 9.80% | 24.31% | 27.17% | 26.47% |
| `FrontierA gamma=1.8` (α=12.0) | 31.90% | 22.78% | 9.12% | 23.92% | 26.94% | 25.95% |
| `FrontierA gamma=2.5` (α=12.0) | 32.02% | 22.18% | 9.84% | 24.02% | 26.46% | 25.92% |
| `FrontierA gamma=4.0` (α=12.0) | 31.02% | 21.00% | 10.02% | 23.37% | 25.95% | 25.55% |
| `FrontierA gamma=6.0` (α=12.0) | 29.72% | 19.92% | 9.80% | 22.43% | 25.26% | 25.04% |
| `FrontierA gamma=10.0` (α=12.0) | 28.80% | 19.08% | 9.72% | 21.71% | 24.42% | 24.51% |
| `FrontierA gamma=20.0` (α=12.0) | 28.24% | 18.70% | 9.54% | 21.26% | 23.77% | 23.89% |
| `FrontierB lam=0.2` | 32.36% | 23.72% | 8.64% | 23.98% | 26.90% | 26.34% |
| `FrontierB lam=0.4` | 32.44% | 22.32% | 10.12% | 24.22% | 27.34% | 26.84% |
| `FrontierB lam=0.5` | 31.44% | 20.96% | 10.48% | 23.45% | 26.48% | 26.50% |
| `FrontierB lam=0.6` | 30.90% | 19.88% | 11.02% | 23.24% | 25.65% | 26.52% |
| `FrontierB lam=0.8` | 27.42% | 14.68% | 12.74% | 20.78% | 25.05% | 23.95% |

**Paired Clustered Bootstrap with Holm-Bonferroni (`H-LFFY_1Call − Flat Frontier`)**:

| Comparison | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔF1@1 (p / p_holm) | ΔNDCG@5 (p / p_holm) | ΔTail P@5 (p / p_holm) |
|---|---|---|---|---|---|
| `H-LFFY − CV_Ridge_Plus_LLMDraft` | +0.44pp [-0.43, +1.37]pp (p=0.3326, p_holm=0.9977) | +0.34pp [-0.38, +1.12]pp (p=0.3665, p_holm=1.0000) | +0.33pp [-0.23, +0.91]pp (p=0.2505, p_holm=1.0000) | +0.43pp [-0.35, +1.28]pp (p=0.2941, p_holm=1.0000) | +1.82pp [+1.01, +2.70]pp (p=0.0002, p_holm=0.0008) |
| `H-LFFY − BestP5_FrontierA(gamma=0.9)` | +0.44pp [-0.43, +1.37]pp (p=0.3326, p_holm=0.9977) | +0.34pp [-0.38, +1.12]pp (p=0.3665, p_holm=1.0000) | +0.33pp [-0.23, +0.91]pp (p=0.2505, p_holm=1.0000) | +0.43pp [-0.35, +1.28]pp (p=0.2941, p_holm=1.0000) | +1.82pp [+1.01, +2.70]pp (p=0.0002, p_holm=0.0008) |
| `H-LFFY − TailMatched_FrontierA(gamma=4.0)` | +2.14pp [+1.00, +3.43]pp (p=0.0003, p_holm=0.0015) | +1.40pp [+0.50, +2.40]pp (p=0.0032, p_holm=0.0160) | +1.68pp [+1.01, +2.43]pp (p=0.0001, p_holm=0.0006) | +1.39pp [+0.39, +2.56]pp (p=0.0133, p_holm=0.0798) | +1.08pp [+0.30, +1.97]pp (p=0.0124, p_holm=0.0248) |
| `H-LFFY − BestP5_FrontierB(lam=0.3)` | +0.64pp [-0.42, +1.73]pp (p=0.2470, p_holm=0.9879) | +0.59pp [-0.34, +1.53]pp (p=0.2185, p_holm=0.8739) | +0.02pp [-0.55, +0.62]pp (p=0.9597, p_holm=1.0000) | +0.12pp [-1.09, +1.45]pp (p=0.8511, p_holm=1.0000) | +1.86pp [+0.92, +2.84]pp (p=0.0001, p_holm=0.0006) |
| `H-LFFY − TailMatched_FrontierB(lam=0.6)` | +2.26pp [+1.29, +3.33]pp (p=0.0001, p_holm=0.0006) | +1.54pp [+0.73, +2.39]pp (p=0.0003, p_holm=0.0018) | +1.98pp [+1.28, +2.76]pp (p=0.0001, p_holm=0.0006) | +0.42pp [-0.62, +1.53]pp (p=0.4464, p_holm=1.0000) | +0.08pp [-0.68, +0.91]pp (p=0.8517, p_holm=0.8517) |
| `H-LFFY − BestP5_FrontierC(gamma=0.5)` | +0.36pp [-0.59, +1.38]pp (p=0.4839, p_holm=0.9977) | +0.31pp [-0.52, +1.18]pp (p=0.4935, p_holm=1.0000) | +0.23pp [-0.39, +0.90]pp (p=0.4745, p_holm=1.0000) | +0.44pp [-0.76, +1.62]pp (p=0.4846, p_holm=1.0000) | +1.98pp [+1.07, +2.97]pp (p=0.0001, p_holm=0.0006) |

---

## E2. Small-Sample Learning Curve (`N = 100, 250, 500, 1000, ...`)

For `N <= 500`, reports both the canonical `[0:N]` prefix (with clustered bootstrap + Holm-Bonferroni) and the mean ± std across 3 disjoint chronological windows.

### E2 — `KECHUAN_val647` (`n_eval=647`, `LLM_Draft_Only P@5=29.00%`)

| N | Windows | H-LFFY P@5 (winMean±std) | Ridge+LLM P@5 (winMean±std) | Ridge Text-Only P@5 | Mean ΔP@5 | Prefix ΔP@5 (95% CI, p / p_holm) |
|---:|---:|---:|---:|---:|---:|---|
| 100 | 3 | 35.33% (35.72%±0.43) | 31.56% (32.53%±0.82) | 31.28% | +3.19pp | +3.77pp [+2.43, +5.12]pp (p=0.0001, p_holm=0.0006) |
| 250 | 3 | 38.08% (38.75%±0.78) | 35.64% (36.91%±1.20) | 33.52% | +1.84pp | +2.44pp [+1.03, +3.83]pp (p=0.0007, p_holm=0.0035) |
| 500 | 3 | 40.34% (39.52%±0.79) | 39.04% (38.53%±0.46) | 35.55% | +1.00pp | +1.30pp [-0.03, +2.65]pp (p=0.0577, p_holm=0.2308) |
| 1000 | 1 | 40.99% | 40.56% | 39.78% | +0.43pp | +0.43pp [-0.80, +1.65]pp (p=0.4969, p_holm=1.0000) |
| 2000 | 1 | 41.95% | 41.61% | 40.68% | +0.34pp | +0.34pp [-0.91, +1.62]pp (p=0.6134, p_holm=1.0000) |
| 3556 | 1 | 43.68% | 43.12% | 42.66% | +0.56pp | +0.56pp [-0.77, +1.85]pp (p=0.4158, p_holm=1.0000) |

### E2 — `PTM_FULL_dev1000` (`n_eval=1000`, `LLM_Draft_Only P@5=25.42%`)

| N | Windows | H-LFFY P@5 (winMean±std) | Ridge+LLM P@5 (winMean±std) | Ridge Text-Only P@5 | Mean ΔP@5 | Prefix ΔP@5 (95% CI, p / p_holm) |
|---:|---:|---:|---:|---:|---:|---|
| 100 | 3 | 29.10% (28.93%±0.18) | 25.16% (24.89%±0.19) | 21.94% | +4.03pp | +3.94pp [+2.80, +5.24]pp (p=0.0001, p_holm=0.0005) |
| 250 | 3 | 30.22% (29.77%±0.42) | 28.82% (28.03%±0.57) | 24.15% | +1.74pp | +1.40pp [+0.25, +2.67]pp (p=0.0244, p_holm=0.0976) |
| 500 | 3 | 30.78% (30.39%±0.28) | 30.20% (29.54%±0.47) | 25.84% | +0.85pp | +0.58pp [-0.53, +1.74]pp (p=0.3109, p_holm=0.6217) |
| 1000 | 1 | 31.76% | 30.84% | 27.90% | +0.92pp | +0.92pp [+0.06, +1.81]pp (p=0.0394, p_holm=0.1182) |
| 2000 | 1 | 33.16% | 32.72% | 30.26% | +0.44pp | +0.44pp [-0.43, +1.37]pp (p=0.3326, p_holm=0.6217) |

---

## E3. Local Leave-One-Specialty-Out OOD Generalization (strictly inside `PTM-FULL train[0:3000]`)

| Held-out Block | n_train | n_eval | LLM_Draft_Only | TFIDF_Ridge | TFIDF_LR | Ridge+LLMDraft | Ridge+LLMFull | **H-LFFY_1Call** | ΔP@5 vs Ridge+Draft (p / p_holm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `咳喘` | 2509 | 491 | 29.25% | 30.79% | 31.81% | 34.62% | 34.87% | **35.68%** | +1.06pp [-0.31, +2.47]pp (p=0.1375, p_holm=0.2750) |
| `脾胃` | 2427 | 573 | 33.47% | 33.26% | 33.54% | 37.35% | 38.08% | **38.67%** | +1.33pp [+0.11, +2.58]pp (p=0.0364, p_holm=0.0728) |
| `头面五官` | 2528 | 472 | 28.05% | 29.36% | 29.11% | 32.03% | 32.16% | **32.46%** | +0.42pp [-0.89, +1.74]pp (p=0.5181, p_holm=1.0000) |

### Pooled Leave-One-Specialty-Out (`n=1536`, `1087` unique text groups)

| Method | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 |
|---|---:|---:|---:|---:|---:|---:|
| `LLM_Draft_Only` | **30.46%** | 20.11% | 22.29% | 26.12% | 26.27% | 16.52% |
| `TFIDF_Ridge` | **31.28%** | 19.39% | 22.36% | 24.93% | 24.20% | 3.78% |
| `TFIDF_LR` | **31.63%** | 19.58% | 22.57% | 24.69% | 24.40% | 2.93% |
| `TFIDF_Ridge_Plus_LLMDraft` | **34.84%** | 21.55% | 24.90% | 28.07% | 26.97% | 7.25% |
| `TFIDF_Ridge_Plus_LLMFull` | **35.23%** | 22.01% | 25.27% | 28.43% | 27.38% | 7.04% |
| `H-LFFY_1Call` | **35.81%** | 22.63% | 25.83% | 29.25% | 28.23% | 9.51% |

| Pooled OOD Comparison | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔF1@1 (p / p_holm) | ΔNDCG@5 (p / p_holm) |
|---|---|---|---|---|
| `H-LFFY_1Call − LLM_Draft_Only` | +5.35pp [+3.99, +6.72]pp (p=0.0001, p_holm=0.0005) | +3.54pp [+2.47, +4.64]pp (p=0.0001, p_holm=0.0005) | +3.13pp [+2.24, +4.04]pp (p=0.0001, p_holm=0.0005) | +1.96pp [+0.68, +3.27]pp (p=0.0035, p_holm=0.0070) |
| `H-LFFY_1Call − TFIDF_Ridge` | +4.53pp [+3.35, +5.76]pp (p=0.0001, p_holm=0.0005) | +3.47pp [+2.56, +4.40]pp (p=0.0001, p_holm=0.0005) | +4.33pp [+3.46, +5.21]pp (p=0.0001, p_holm=0.0005) | +4.03pp [+3.01, +5.11]pp (p=0.0001, p_holm=0.0005) |
| `H-LFFY_1Call − TFIDF_LR` | +4.18pp [+3.05, +5.36]pp (p=0.0001, p_holm=0.0005) | +3.26pp [+2.41, +4.15]pp (p=0.0001, p_holm=0.0005) | +4.56pp [+3.78, +5.39]pp (p=0.0001, p_holm=0.0005) | +3.83pp [+2.86, +4.88]pp (p=0.0001, p_holm=0.0005) |
| `H-LFFY_1Call − TFIDF_Ridge_Plus_LLMDraft` | +0.96pp [+0.18, +1.75]pp (p=0.0173, p_holm=0.0346) | +0.93pp [+0.32, +1.54]pp (p=0.0024, p_holm=0.0048) | +1.18pp [+0.66, +1.74]pp (p=0.0002, p_holm=0.0005) | +1.26pp [+0.61, +1.94]pp (p=0.0006, p_holm=0.0018) |
| `H-LFFY_1Call − TFIDF_Ridge_Plus_LLMFull` | +0.57pp [-0.17, +1.33]pp (p=0.1362, p_holm=0.1362) | +0.56pp [-0.01, +1.15]pp (p=0.0589, p_holm=0.0589) | +0.82pp [+0.32, +1.32]pp (p=0.0018, p_holm=0.0018) | +0.85pp [+0.27, +1.48]pp (p=0.0066, p_holm=0.0070) |
