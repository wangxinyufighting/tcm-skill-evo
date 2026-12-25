# Tier-1 Pure-CPU & Sealed-Log Rebuttal Diagnostics (v4.8, 0 LLM API calls)

> Elapsed: 2235.97s. Strictly zero LLM calls, strictly prefix-only TF-IDF/IDF, zero hyperparameter sweeps on locked test splits.

## Q1a: Locked Gancao-EMR 1,000-Case Blind Test (`S_stats_only_cards − A1_direct_ridge_llm`)

- **Resampling Unit**: case (n=1,000, 100 cases/doctor x 10 doctors); doctor-stratified case bootstrap and exact N_doc=10 doctor sign-flip also reported.

| Metric | `S_stats_only_cards` | `A1_direct_ridge_llm` | Δ (pp) | Case Bootstrap 95% CI (`p` / `p_holm`) | Doc-Stratified 95% CI (`p_holm`) | Doc Wins / 10 (Sign-Flip `p`) |
|---|---:|---:|---:|---|---|---:|
| `nc_f1@15` | 43.24 | 43.04 | +0.19 | `[-0.54, +0.96]` (`0.6044` / `1.0000`) | `[-0.55, +0.91]` (`1.0000`) | 5/10 (`0.7754`) |
| `f1@15` | 46.76 | 46.57 | +0.19 | `[-0.47, +0.88]` (`0.5700` / `1.0000`) | `[-0.49, +0.83]` (`1.0000`) | 5/10 (`0.7598`) |
| `p@5` | 64.30 | 64.14 | +0.16 | `[-1.34, +1.62]` (`0.8368` / `1.0000`) | `[-1.28, +1.54]` (`1.0000`) | 5/10 (`0.9316`) |

## Q1b: Existing 5-Card Editability Exact 2×2 Paired Contingency Tables & Two-Sided McNemar + Wilson 95% CI

| Cohort | Comparison (`A vs B`) | `A` Wilson 95% CI | `B` Wilson 95% CI | Δ (pp) | 2×2 `(11, 10, 01, 00)` | Exact 2-Sided McNemar `p` |
|---|---|---|---|---:|---|---:|
| `positive_trigger` (n=48) | `RSME_edit_DS vs A1_local` | 38/48=79.2% `[65.7, 88.3]` | 40/48=83.3% `[70.4, 91.3]` | -4.17 | `(32, 6, 8, 2)` | **0.7905** |
| `positive_trigger` (n=48) | `RSME_edit_DS vs A1_global` | 38/48=79.2% `[65.7, 88.3]` | 38/48=79.2% `[65.7, 88.3]` | +0.00 | `(30, 8, 8, 2)` | **1.0000** |
| `positive_trigger` (n=48) | `RSME_edit_Kimi vs A1_local` | 45/48=93.8% `[83.2, 97.8]` | 40/48=83.3% `[70.4, 91.3]` | +10.42 | `(38, 7, 2, 1)` | **0.1797** |
| `positive_trigger` (n=48) | `RSME_edit_Kimi vs A1_global` | 45/48=93.8% `[83.2, 97.8]` | 38/48=79.2% `[65.7, 88.3]` | +14.58 | `(35, 10, 3, 0)` | **0.0923** |
| `negative_unmodified` (n=48) | `RSME_edit_DS vs A1_local` | 48/48=100.0% `[92.6, 100.0]` | 44/48=91.7% `[80.5, 96.7]` | +8.33 | `(44, 4, 0, 0)` | **0.1250** |
| `negative_unmodified` (n=48) | `RSME_edit_DS vs A1_global` | 48/48=100.0% `[92.6, 100.0]` | 43/48=89.6% `[77.8, 95.5]` | +10.42 | `(43, 5, 0, 0)` | **0.0625** |
| `negative_unmodified` (n=48) | `RSME_edit_Kimi vs A1_local` | 47/48=97.9% `[89.1, 99.6]` | 44/48=91.7% `[80.5, 96.7]` | +6.25 | `(44, 3, 0, 1)` | **0.2500** |
| `negative_unmodified` (n=48) | `RSME_edit_Kimi vs A1_global` | 47/48=97.9% `[89.1, 99.6]` | 43/48=89.6% `[77.8, 95.5]` | +8.33 | `(43, 4, 0, 1)` | **0.1250** |
| `hard_negated` (n=25) | `RSME_edit_DS vs A1_local` | 25/25=100.0% `[86.7, 100.0]` | 25/25=100.0% `[86.7, 100.0]` | +0.00 | `(25, 0, 0, 0)` | **1.0000** |
| `hard_negated` (n=25) | `RSME_edit_DS vs A1_global` | 25/25=100.0% `[86.7, 100.0]` | 24/25=96.0% `[80.5, 99.3]` | +4.00 | `(24, 1, 0, 0)` | **1.0000** |
| `hard_negated` (n=25) | `RSME_edit_Kimi vs A1_local` | 25/25=100.0% `[86.7, 100.0]` | 25/25=100.0% `[86.7, 100.0]` | +0.00 | `(25, 0, 0, 0)` | **1.0000** |
| `hard_negated` (n=25) | `RSME_edit_Kimi vs A1_global` | 25/25=100.0% `[86.7, 100.0]` | 24/25=96.0% `[80.5, 99.3]` | +4.00 | `(24, 1, 0, 0)` | **1.0000** |
| `c2_secondary_hit_neg` (n=20) | `RSME_edit_DS vs A1_local` | 20/20=100.0% `[83.9, 100.0]` | 20/20=100.0% `[83.9, 100.0]` | +0.00 | `(20, 0, 0, 0)` | **1.0000** |
| `c2_secondary_hit_neg` (n=20) | `RSME_edit_DS vs A1_global` | 20/20=100.0% `[83.9, 100.0]` | 20/20=100.0% `[83.9, 100.0]` | +0.00 | `(20, 0, 0, 0)` | **1.0000** |
| `c2_secondary_hit_neg` (n=20) | `RSME_edit_Kimi vs A1_local` | 20/20=100.0% `[83.9, 100.0]` | 20/20=100.0% `[83.9, 100.0]` | +0.00 | `(20, 0, 0, 0)` | **1.0000** |
| `c2_secondary_hit_neg` (n=20) | `RSME_edit_Kimi vs A1_global` | 20/20=100.0% `[83.9, 100.0]` | 20/20=100.0% `[83.9, 100.0]` | +0.00 | `(20, 0, 0, 0)` | **1.0000** |

## Q2: Block-CG Tight Tolerance Verification (`tol=1e-3, 35it` vs `tol=1e-6, 400it`) & Unpromoted Novelty Pool Label Audit

- **Solver Residual Definition**: Normal-equation per-column relative residual $\rho_j = \|(X_{\text{tr}}^\top X_{\text{tr}} + \lambda I_D) P_{:,j} - B_{:,j}\|_2 / \|B_{:,j}\|_2$, where $B = X_{\text{tr}}^\top (\tilde{Z}_{\text{tr}} V_r)$, directly recomputed post-solve.

| Benchmark | 35-it True `p50 / max` $\rho$ | Tight (`tol=1e-6`) Iters & True `max` $\rho$ | $\|P_{35}-P_{\text{tight}}\|_F/\|P\|_F$ | `c1` Agree (%) | `(c1,c2)` Agree (%) | `max|Δp1|` | Metric Δ (`35it − tight`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `gancao_val_2k` | `0.00296 / 0.01040` | `80it / 7.20e-06` | `0.00269` | **99.90** | **99.50** | `0.03834` | `nc_f1@15:+0.009, f1@15:+0.004, p@5:+0.000` |
| `ddxplus_1k` | `0.00441 / 0.05787` | `139it / 5.60e-06` | `0.05151` | **99.40** | **98.00** | `0.19920` | `micro_f1:-0.035, sample_f1:-0.026, tail_f1:+0.216, p@5:-0.020` |
| `eurlex_1k` | `0.00097 / 0.00233` | `73it / 4.30e-06` | `0.00305` | **100.00** | **99.60** | `0.06118` | `micro_f1:+0.060, sample_f1:+0.065, tail_f1:+0.070, p@5:+0.060` |

### Q2b: Unpromoted Novelty Pool Label Frequency Distribution (Zero-Flush Final State)

| Benchmark | Pool Cases (%) | Pool-Exclusive Labels (0 in Cards) | Rare `<1%` Share (Pool vs Cards) | Rare `<5%` Share (Pool vs Cards) | Tail `<20%` Share (Pool vs Cards) | Mean Corpus Freq (Pool vs Cards) | Labels/Case (Pool vs Cards) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gancao_val_2k` | 113 (0.628%) | **24** | 25.0% vs 6.2% | 49.9% vs 28.8% | 79.2% vs 69.4% | 11.4% vs 16.3% | 10.78 vs 15.98 |
| `ddxplus_1k` | 13 (0.108%) | **0** | 0.0% vs 0.0% | 3.2% vs 3.7% | 38.1% vs 30.1% | 26.5% vs 27.0% | 4.85 vs 9.00 |
| `eurlex_1k` | 12 (0.1%) | **0** | 44.2% vs 4.4% | 67.3% vs 23.8% | 96.2% vs 71.3% | 4.2% vs 12.8% | 4.33 vs 4.41 |

## Q3: Identical 2-Card Budget / Identical Cards & Stage-1 Scores — DSR, QA-MMR & Exhaustive 2-Card NNLS Oracle

### `gancao_val_2k` — Full Evaluation Set
| Selector (Identical Centered Cards + Exact 2-Card NNLS) | `NC-F1@15` | `F1@15` | `P@5` | Orphan Tail Rescue (%) | Pair Raw Cos | Recon $R^2$ | ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rsme_damped_pursuit_a0.8` | 44.96 | 48.61 | 67.64 | 21.8 | 0.387 | 0.4337 | 0.044 |
| `qa_mmr_poscos_a0.8` | 44.97 | 48.61 | 67.63 | 21.7 | 0.392 | 0.4332 | 0.073 |
| `qa_mmr_margin` | 43.71 | 47.60 | 65.65 | 16.3 | 0.178 | 0.3908 | 0.046 |
| `dsr_dpp_det_paramfree` | 45.38 | 48.93 | 68.39 | 20.7 | 0.488 | 0.4216 | 0.032 |
| `dsr_dpp_exp_b2.0` | 45.17 | 48.77 | 67.95 | 21.8 | 0.418 | 0.4287 | 0.029 |
| `dsr_dpp_exp_b5.0` | 45.43 | 48.99 | 68.30 | 20.5 | 0.493 | 0.4214 | 0.030 |
| `dsr_dpp_exp_b10.0` | 45.44 | 48.99 | 68.10 | 19.5 | 0.538 | 0.4141 | 0.029 |
| `dsr_dequery_cos_g0.50` | 43.95 | 47.81 | 66.30 | 19.3 | 0.235 | 0.4157 | 0.670 |
| `dsr_dequery_cos_g0.70` | 44.49 | 48.26 | 67.31 | 21.0 | 0.305 | 0.4287 | 0.515 |
| `dsr_dequery_cos_g0.85` | 45.02 | 48.68 | 67.51 | 21.8 | 0.406 | 0.4318 | 0.628 |
| `greedy_c1_nnls_oracle` | 44.93 | 48.60 | 67.50 | 21.8 | 0.361 | 0.4342 | 0.053 |

**`gancao_val_2k` — Subset $n=300$ vs Exhaustive All-Pairs $\binom{C}{2}$ 2-Card NNLS Upper Bound:**
| Selector ($n=300$) | `NC-F1@15` | `F1@15` | `P@5` | Orphan Tail Rescue (%) | Recon $R^2$ | ms/query |
|---|---:|---:|---:|---:|---:|---:|
| `rsme_damped_pursuit_a0.8` | 43.36 | 47.08 | 64.40 | 20.1 | 0.4314 | 0.035 |
| `dsr_dpp_det_paramfree` | 43.78 | 47.44 | 66.07 | 20.3 | 0.4196 | 0.030 |
| `dsr_dequery_cos_g0.85` | 43.52 | 47.33 | 65.20 | 21.2 | 0.4293 | 0.775 |
| `greedy_c1_nnls_oracle` | 43.52 | 47.31 | 64.87 | 20.9 | 0.4319 | 0.066 |
| `exhaustive_allpairs_nnls_oracle` | 43.26 | 47.20 | 65.13 | 22.3 | 0.4341 | 7.941 |

### `ddxplus_1k` — Full Evaluation Set
| Selector (Identical Centered Cards + Exact 2-Card NNLS) | `Micro-F1` | `Sample-F1` | `Tail-F1` | Orphan Tail Rescue (%) | Pair Raw Cos | Recon $R^2$ | ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rsme_damped_pursuit_a0.8` | 67.18 | 66.12 | 60.69 | 34.0 | 0.584 | 0.8497 | 0.026 |
| `qa_mmr_poscos_a0.8` | 67.16 | 66.12 | 60.08 | 34.0 | 0.591 | 0.8488 | 0.025 |
| `qa_mmr_margin` | 66.61 | 65.58 | 61.93 | 31.0 | 0.341 | 0.8292 | 0.027 |
| `dsr_dpp_det_paramfree` | 67.07 | 66.08 | 58.61 | 33.3 | 0.656 | 0.8366 | 0.021 |
| `dsr_dpp_exp_b2.0` | 67.02 | 66.01 | 59.24 | 33.5 | 0.653 | 0.8394 | 0.024 |
| `dsr_dpp_exp_b5.0` | 66.86 | 65.87 | 56.95 | 30.4 | 0.739 | 0.8269 | 0.019 |
| `dsr_dpp_exp_b10.0` | 66.77 | 65.76 | 56.80 | 27.7 | 0.764 | 0.8191 | 0.028 |
| `dsr_dequery_cos_g0.50` | 67.20 | 66.12 | 60.68 | 33.1 | 0.502 | 0.8489 | 0.124 |
| `dsr_dequery_cos_g0.70` | 66.99 | 65.92 | 60.38 | 34.3 | 0.607 | 0.8481 | 0.131 |
| `dsr_dequery_cos_g0.85` | 66.94 | 65.92 | 59.12 | 31.3 | 0.696 | 0.8386 | 0.095 |
| `greedy_c1_nnls_oracle` | 67.34 | 66.31 | 60.44 | 32.8 | 0.507 | 0.8515 | 0.050 |

**`ddxplus_1k` — Subset $n=300$ vs Exhaustive All-Pairs $\binom{C}{2}$ 2-Card NNLS Upper Bound:**
| Selector ($n=300$) | `Micro-F1` | `Sample-F1` | `Tail-F1` | Orphan Tail Rescue (%) | Recon $R^2$ | ms/query |
|---|---:|---:|---:|---:|---:|---:|
| `rsme_damped_pursuit_a0.8` | 66.46 | 65.45 | 57.99 | 32.6 | 0.8512 | 0.015 |
| `dsr_dpp_det_paramfree` | 66.65 | 65.68 | 57.80 | 33.4 | 0.8391 | 0.032 |
| `dsr_dequery_cos_g0.85` | 66.69 | 65.67 | 57.40 | 30.9 | 0.8395 | 0.070 |
| `greedy_c1_nnls_oracle` | 66.89 | 65.94 | 58.19 | 32.3 | 0.8532 | 0.048 |
| `exhaustive_allpairs_nnls_oracle` | 66.58 | 65.61 | 58.61 | 34.5 | 0.8589 | 0.507 |

### `eurlex_1k` — Full Evaluation Set
| Selector (Identical Centered Cards + Exact 2-Card NNLS) | `Micro-F1` | `Sample-F1` | `Tail-F1` | Orphan Tail Rescue (%) | Pair Raw Cos | Recon $R^2$ | ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rsme_damped_pursuit_a0.8` | 60.25 | 59.65 | 60.00 | 34.4 | 0.405 | 0.7397 | 0.030 |
| `qa_mmr_poscos_a0.8` | 60.19 | 59.59 | 59.99 | 34.5 | 0.408 | 0.7394 | 0.028 |
| `qa_mmr_margin` | 57.95 | 57.34 | 55.59 | 25.4 | 0.120 | 0.7008 | 0.030 |
| `dsr_dpp_det_paramfree` | 59.49 | 58.90 | 59.34 | 30.3 | 0.495 | 0.7262 | 0.028 |
| `dsr_dpp_exp_b2.0` | 59.19 | 58.54 | 57.90 | 27.9 | 0.428 | 0.7326 | 0.034 |
| `dsr_dpp_exp_b5.0` | 59.33 | 58.80 | 59.10 | 30.0 | 0.537 | 0.7222 | 0.037 |
| `dsr_dpp_exp_b10.0` | 59.05 | 58.53 | 58.70 | 28.4 | 0.579 | 0.7137 | 0.031 |
| `dsr_dequery_cos_g0.50` | 60.41 | 59.83 | 59.06 | 33.6 | 0.274 | 0.7360 | 0.204 |
| `dsr_dequery_cos_g0.70` | 60.19 | 59.55 | 59.81 | 35.2 | 0.377 | 0.7386 | 0.168 |
| `dsr_dequery_cos_g0.85` | 60.21 | 59.56 | 59.72 | 32.8 | 0.459 | 0.7353 | 0.163 |
| `greedy_c1_nnls_oracle` | 60.49 | 59.94 | 59.38 | 33.1 | 0.324 | 0.7414 | 0.043 |

**`eurlex_1k` — Subset $n=300$ vs Exhaustive All-Pairs $\binom{C}{2}$ 2-Card NNLS Upper Bound:**
| Selector ($n=300$) | `Micro-F1` | `Sample-F1` | `Tail-F1` | Orphan Tail Rescue (%) | Recon $R^2$ | ms/query |
|---|---:|---:|---:|---:|---:|---:|
| `rsme_damped_pursuit_a0.8` | 59.35 | 58.53 | 58.64 | 33.9 | 0.7295 | 0.020 |
| `dsr_dpp_det_paramfree` | 58.68 | 57.93 | 57.97 | 30.0 | 0.7169 | 0.018 |
| `dsr_dequery_cos_g0.85` | 59.35 | 58.46 | 58.43 | 32.9 | 0.7264 | 0.170 |
| `greedy_c1_nnls_oracle` | 59.69 | 58.91 | 58.04 | 31.2 | 0.7312 | 0.041 |
| `exhaustive_allpairs_nnls_oracle` | 59.62 | 58.85 | 57.96 | 32.8 | 0.7342 | 1.734 |

## Parallel Scaling Control: Evolving RSME $C(N)$ vs Frozen Initial Cards $C(N_0)$ vs Direct Supervised Ridge vs Case-RAG-5

### `gancao_val_2k`
| $N$ | Cards $C(N)$ vs $C_0$ | **RSME Evolving** (`NC / F1 / P@5`) | Frozen $C_0$ + Refit Router (`NC / F1`) | Pure Skill-Evolution Δ (`NC / F1`) | Direct Ridge `Y_c` (`NC / F1`) | Direct Ridge `dZ` (`NC / F1`) | Case-RAG-5 (`NC / F1`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 vs 30 | **33.98 / 38.78 / 56.49** | 33.98 / 38.78 | **+0.00 / +0.00pp** | 36.50 / 41.37 | 37.02 / 41.35 | 31.32 / 36.09 |
| 2000 | 70 vs 30 | **38.59 / 43.00 / 61.62** | 35.70 / 40.40 | **+2.90 / +2.60pp** | 40.46 / 44.76 | 40.85 / 44.40 | 35.23 / 39.65 |
| 6000 | 178 vs 30 | **41.56 / 45.64 / 64.55** | 37.11 / 41.64 | **+4.45 / +4.00pp** | 43.39 / 47.37 | 43.74 / 46.42 | 39.55 / 43.63 |
| 12000 | 341 vs 30 | **43.83 / 47.63 / 66.44** | 37.79 / 42.28 | **+6.04 / +5.35pp** | 45.36 / 49.12 | 45.39 / 47.80 | 43.55 / 47.22 |
| 18000 | 471 vs 30 | **45.05 / 48.73 / 67.78** | 38.10 / 42.55 | **+6.95 / +6.18pp** | 46.38 / 50.01 | 46.46 / 48.68 | 45.95 / 49.45 |

### `ddxplus_1k`
| $N$ | Cards $C(N)$ vs $C_0$ | **RSME Evolving** (`SF1 / MF1 / Tail`) | Frozen $C_0$ + Refit Router (`SF1 / Tail`) | Pure Skill-Evolution Δ (`SF1`) | Direct Ridge `Y_c` (`SF1 / Tail`) | Direct Ridge `dZ` (`SF1 / Tail`) | Case-RAG-5 (`SF1 / Tail`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 vs 30 | **61.01 / 61.95 / 51.18** | 61.01 / 51.18 | **+0.00pp** | 65.17 / 54.68 | 64.28 / 62.61 | 61.93 / 54.12 |
| 2000 | 72 vs 30 | **63.90 / 64.86 / 55.49** | 61.73 / 51.95 | **+2.17pp** | 66.90 / 55.53 | 66.15 / 63.04 | 63.79 / 56.41 |
| 6000 | 126 vs 30 | **65.65 / 66.68 / 57.86** | 61.95 / 52.10 | **+3.69pp** | 67.98 / 57.04 | 67.46 / 65.52 | 65.27 / 57.56 |
| 12000 | 183 vs 30 | **66.20 / 67.24 / 60.85** | 61.92 / 52.58 | **+4.28pp** | 68.19 / 56.31 | 67.63 / 65.50 | 65.94 / 58.39 |

### `eurlex_1k`
| $N$ | Cards $C(N)$ vs $C_0$ | **RSME Evolving** (`SF1 / MF1 / Tail`) | Frozen $C_0$ + Refit Router (`SF1 / Tail`) | Pure Skill-Evolution Δ (`SF1`) | Direct Ridge `Y_c` (`SF1 / Tail`) | Direct Ridge `dZ` (`SF1 / Tail`) | Case-RAG-5 (`SF1 / Tail`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 vs 30 | **44.08 / 44.74 / 42.49** | 44.08 / 42.49 | **+0.00pp** | 46.29 / 43.53 | 47.12 / 46.20 | 41.34 / 41.12 |
| 2000 | 89 vs 30 | **48.44 / 48.90 / 49.01** | 45.66 / 44.28 | **+2.77pp** | 54.45 / 53.97 | 54.27 / 54.17 | 50.23 / 48.69 |
| 6000 | 213 vs 30 | **57.44 / 58.11 / 57.08** | 48.53 / 46.55 | **+8.91pp** | 59.89 / 58.92 | 60.03 / 59.42 | 53.62 / 50.85 |
| 12000 | 356 vs 30 | **59.65 / 60.25 / 60.00** | 48.06 / 46.24 | **+11.58pp** | 60.62 / 59.66 | 61.46 / 61.23 | 56.34 / 54.05 |

### `finer_1k`
| $N$ | Cards $C(N)$ vs $C_0$ | **RSME Evolving** (`Acc@1 / R@2`) | Frozen $C_0$ + Refit Router (`Acc@1`) | Pure Skill-Evolution Δ | Direct Ridge `Y_c` (`Acc@1`) | Direct Ridge `dZ` (`Acc@1`) | Case-RAG-5 (`Acc@1`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 vs 30 | **22.10 / 28.50** | 22.10 | **+0.00pp** | 39.30 | 39.30 | 28.90 |
| 2000 | 99 vs 30 | **48.70 / 62.80** | 24.50 | **+24.20pp** | 53.60 | 53.60 | 38.60 |
| 6000 | 139 vs 30 | **59.60 / 75.40** | 25.70 | **+33.90pp** | 60.20 | 60.20 | 41.60 |
| 12000 | 140 vs 30 | **64.90 / 80.50** | 26.10 | **+38.80pp** | 65.30 | 65.30 | 44.40 |

