# Batch 1 Pure-CPU Rebuttal Diagnostics Suite (II.1 + II.2 + II.3)

> Zero LLM API calls. Prefix-only TF-IDF/IDF isolation programmatically verified (`{'prefix_only_vocab_invariant': True, 'prefix_only_train_tfidf_invariant': True, 'prefix_only_label_idf_invariant': True}`). Elapsed: 2263.68s.

## II.1 Complete 2 × 2 × 2 Orthogonal Grid + Query-Selected Top-2 Pair Geometry

### Gancao-EMR (val 2K)
| Config (`Manifold × Selection × Composition`) | `NC-F1@15` | `F1@15` | `P@5` | Sel-Pair Raw Cos | Sel-Pair Cent Cos | Margin `s1-s2` | Near 50/50 (%) | Orphan Tail Rescue (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uncentered__top2__score_ratio` | 43.33 | 47.09 | 65.00 | 0.639 | 0.510 | 0.0227 | 96.5 | 16.4 |
| `uncentered__top2__nnls` | 43.55 | 47.28 | 65.27 | 0.639 | 0.510 | 0.0227 | 48.2 | 16.4 |
| `uncentered__pursuit__score_ratio` | 42.64 | 46.50 | 65.61 | 0.374 | 0.171 | 0.0624 | 63.8 | 21.2 |
| `uncentered__pursuit__nnls` | 43.27 | 47.08 | 66.19 | 0.374 | 0.171 | 0.0624 | 28.8 | 21.2 |
| `centered__top2__score_ratio` | 43.66 | 47.17 | 65.02 | 0.625 | 0.527 | 0.0251 | 88.4 | 17.2 |
| `centered__top2__nnls` | 43.93 | 47.43 | 64.94 | 0.625 | 0.527 | 0.0251 | 43.5 | 17.2 |
| `centered__pursuit__score_ratio` | 43.40 | 47.00 | 65.76 | 0.382 | 0.219 | 0.0584 | 51.9 | 22.0 |
| `centered__pursuit__nnls` | 43.72 | 47.27 | 65.81 | 0.382 | 0.219 | 0.0584 | 32.5 | 22.0 |

**Alpha Sweep (Centered + NNLS, Downstream F1 + Orphan Tail Rescue):**

| `alpha` | Primary Metric | Secondary Metric | `c2 != Top-2` (%) | Near 50/50 (%) | Orphan Tail Rescue (%) |
|---:|---:|---:|---:|---:|---:|
| `alpha_0.0` | 43.93 NC | 47.43 F1 / 64.94 P@5 | 0.0 | 43.5 | 17.2 |
| `alpha_0.2` | 44.08 NC | 47.59 F1 / 65.77 P@5 | 28.8 | 49.0 | 19.2 |
| `alpha_0.4` | 44.13 NC | 47.62 F1 / 66.17 P@5 | 48.5 | 44.5 | 20.7 |
| `alpha_0.6` | 44.06 NC | 47.58 F1 / 66.03 P@5 | 65.0 | 37.9 | 21.8 |
| `alpha_0.8` | 43.72 NC | 47.27 F1 / 65.81 P@5 | 76.8 | 32.5 | 22.0 |
| `alpha_1.0` | 43.46 NC | 47.07 F1 / 65.69 P@5 | 83.5 | 27.3 | 21.4 |

**II.2 Diverse Skill Routing (MMR) vs. RSME Damped Pursuit (Identical Cards & Stage-1 Scores, NNLS):**

| Strategy (NNLS) | Primary Metric | Secondary Metric | Sel-Pair Raw Cos | Orphan Tail Rescue (%) |
|---|---:|---:|---:|---:|
| `uncentered__mmr_g0.30__nnls` | 42.20 NC | 46.06 F1 / 62.10 P@5 | 0.006 | 1.9 |
| `uncentered__mmr_g0.50__nnls` | 41.86 NC | 45.83 F1 / 62.91 P@5 | 0.100 | 12.4 |
| `uncentered__mmr_g0.70__nnls` | 42.94 NC | 46.79 F1 / 65.39 P@5 | 0.306 | 20.8 |
| `uncentered__mmr_g0.85__nnls` | 43.55 NC | 47.30 F1 / 66.41 P@5 | 0.471 | 20.7 |
| `centered__mmr_g0.30__nnls` | 42.27 NC | 45.93 F1 / 61.56 P@5 | 0.122 | 10.3 |
| `centered__mmr_g0.50__nnls` | 42.31 NC | 46.05 F1 / 62.65 P@5 | 0.138 | 14.6 |
| `centered__mmr_g0.70__nnls` | 42.85 NC | 46.53 F1 / 64.46 P@5 | 0.265 | 20.1 |
| `centered__mmr_g0.85__nnls` | 43.73 NC | 47.31 F1 / 65.96 P@5 | 0.420 | 21.6 |
| **`RSME (centered__pursuit__nnls, α=0.8)`** | **43.72 NC** | **47.27 F1 / 65.81 P@5** | **0.382** | **22.0** |

### Gancao-EMR (test 5K LOCKED)
| Config (`Manifold × Selection × Composition`) | `NC-F1@15` | `F1@15` | `P@5` | Sel-Pair Raw Cos | Sel-Pair Cent Cos | Margin `s1-s2` | Near 50/50 (%) | Orphan Tail Rescue (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uncentered__top2__score_ratio` | 43.93 | 47.40 | 65.35 | 0.636 | 0.502 | 0.0225 | 96.6 | 16.5 |
| `uncentered__top2__nnls` | 44.20 | 47.65 | 65.58 | 0.636 | 0.502 | 0.0225 | 50.9 | 16.5 |
| `uncentered__pursuit__score_ratio` | 43.29 | 46.84 | 65.66 | 0.374 | 0.168 | 0.0617 | 64.8 | 21.5 |
| `uncentered__pursuit__nnls` | 43.86 | 47.36 | 66.08 | 0.374 | 0.168 | 0.0617 | 29.2 | 21.5 |
| `centered__top2__score_ratio` | 43.98 | 47.27 | 64.97 | 0.627 | 0.528 | 0.0251 | 89.0 | 16.7 |
| `centered__top2__nnls` | 44.19 | 47.46 | 64.99 | 0.627 | 0.528 | 0.0251 | 44.8 | 16.7 |
| `centered__pursuit__score_ratio` | 43.82 | 47.17 | 65.70 | 0.379 | 0.212 | 0.0580 | 51.1 | 22.2 |
| `centered__pursuit__nnls` | 44.09 | 47.41 | 65.92 | 0.379 | 0.212 | 0.0580 | 32.7 | 22.2 |

**II.2 Diverse Skill Routing (MMR) vs. RSME Damped Pursuit (Identical Cards & Stage-1 Scores, NNLS):**

| Strategy (NNLS) | Primary Metric | Secondary Metric | Sel-Pair Raw Cos | Orphan Tail Rescue (%) |
|---|---:|---:|---:|---:|
| `uncentered__mmr_g0.50__nnls` | 42.19 NC | 45.85 F1 / 62.94 P@5 | 0.102 | 13.1 |
| `uncentered__mmr_g0.70__nnls` | 43.09 NC | 46.71 F1 / 65.32 P@5 | 0.304 | 20.4 |
| `centered__mmr_g0.50__nnls` | 42.84 NC | 46.30 F1 / 62.68 P@5 | 0.140 | 14.7 |
| `centered__mmr_g0.70__nnls` | 43.11 NC | 46.61 F1 / 64.66 P@5 | 0.264 | 20.2 |
| **`RSME (centered__pursuit__nnls, α=0.8)`** | **44.09 NC** | **47.41 F1 / 65.92 P@5** | **0.379** | **22.2** |

### DDXPLUS (1K)
| Config (`Manifold × Selection × Composition`) | `Micro-F1` | `Sample-F1` | `Tail-F1` | Sel-Pair Raw Cos | Sel-Pair Cent Cos | Margin `s1-s2` | Near 50/50 (%) | Orphan Tail Rescue (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uncentered__top2__score_ratio` | 66.36 | 65.35 | 55.29 | 0.787 | 0.704 | 0.0571 | 93.0 | 24.9 |
| `uncentered__top2__nnls` | 66.40 | 65.32 | 56.16 | 0.787 | 0.704 | 0.0571 | 25.1 | 24.9 |
| `uncentered__pursuit__score_ratio` | 66.53 | 65.50 | 58.87 | 0.581 | 0.444 | 0.1398 | 58.0 | 36.3 |
| `uncentered__pursuit__nnls` | 67.00 | 65.86 | 59.67 | 0.581 | 0.444 | 0.1398 | 11.2 | 36.3 |
| `centered__top2__score_ratio` | 66.32 | 65.34 | 55.18 | 0.785 | 0.712 | 0.0657 | 83.3 | 25.4 |
| `centered__top2__nnls` | 66.45 | 65.43 | 56.19 | 0.785 | 0.712 | 0.0657 | 23.1 | 25.4 |
| `centered__pursuit__score_ratio` | 66.83 | 65.82 | 60.39 | 0.588 | 0.461 | 0.1403 | 45.5 | 35.1 |
| `centered__pursuit__nnls` | 66.96 | 65.89 | 60.51 | 0.588 | 0.461 | 0.1403 | 11.9 | 35.1 |

**Alpha Sweep (Centered + NNLS, Downstream F1 + Orphan Tail Rescue):**

| `alpha` | Primary Metric | Secondary Metric | `c2 != Top-2` (%) | Near 50/50 (%) | Orphan Tail Rescue (%) |
|---:|---:|---:|---:|---:|---:|
| `alpha_0.0` | 65.43 SF1 | 66.45 MF1 / 56.19 Tail | 0.0 | 23.1 | 25.4 |
| `alpha_0.2` | 65.62 SF1 | 66.62 MF1 / 56.91 Tail | 14.3 | 23.7 | 27.5 |
| `alpha_0.4` | 65.73 SF1 | 66.73 MF1 / 58.27 Tail | 29.5 | 21.2 | 29.7 |
| `alpha_0.6` | 65.67 SF1 | 66.72 MF1 / 59.17 Tail | 47.9 | 17.1 | 32.5 |
| `alpha_0.8` | 65.89 SF1 | 66.96 MF1 / 60.51 Tail | 69.5 | 11.9 | 35.1 |
| `alpha_1.0` | 66.08 SF1 | 67.22 MF1 / 60.16 Tail | 92.1 | 5.4 | 34.6 |

**II.2 Diverse Skill Routing (MMR) vs. RSME Damped Pursuit (Identical Cards & Stage-1 Scores, NNLS):**

| Strategy (NNLS) | Primary Metric | Secondary Metric | Sel-Pair Raw Cos | Orphan Tail Rescue (%) |
|---|---:|---:|---:|---:|
| `uncentered__mmr_g0.30__nnls` | 64.40 SF1 | 65.57 MF1 / 58.89 Tail | 0.015 | 17.4 |
| `uncentered__mmr_g0.50__nnls` | 65.22 SF1 | 66.36 MF1 / 60.25 Tail | 0.185 | 31.0 |
| `uncentered__mmr_g0.70__nnls` | 65.58 SF1 | 66.72 MF1 / 57.51 Tail | 0.684 | 31.5 |
| `uncentered__mmr_g0.85__nnls` | 65.53 SF1 | 66.61 MF1 / 56.12 Tail | 0.757 | 28.0 |
| `centered__mmr_g0.30__nnls` | 64.78 SF1 | 65.95 MF1 / 60.53 Tail | 0.074 | 5.6 |
| `centered__mmr_g0.50__nnls` | 65.55 SF1 | 66.62 MF1 / 61.53 Tail | 0.131 | 20.0 |
| `centered__mmr_g0.70__nnls` | 65.65 SF1 | 66.77 MF1 / 59.95 Tail | 0.614 | 35.2 |
| `centered__mmr_g0.85__nnls` | 65.72 SF1 | 66.72 MF1 / 57.45 Tail | 0.737 | 28.7 |
| **`RSME (centered__pursuit__nnls, α=0.8)`** | **65.89 SF1** | **66.96 MF1 / 60.51 Tail** | **0.588** | **35.1** |

### EURLEX (1K)
| Config (`Manifold × Selection × Composition`) | `Micro-F1` | `Sample-F1` | `Tail-F1` | Sel-Pair Raw Cos | Sel-Pair Cent Cos | Margin `s1-s2` | Near 50/50 (%) | Orphan Tail Rescue (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uncentered__top2__score_ratio` | 59.57 | 58.99 | 59.78 | 0.665 | 0.626 | 0.0441 | 90.8 | 24.0 |
| `uncentered__top2__nnls` | 59.47 | 58.84 | 59.06 | 0.665 | 0.626 | 0.0441 | 25.6 | 24.0 |
| `uncentered__pursuit__score_ratio` | 59.85 | 59.23 | 58.97 | 0.389 | 0.321 | 0.0972 | 49.8 | 31.2 |
| `uncentered__pursuit__nnls` | 59.99 | 59.38 | 59.01 | 0.389 | 0.321 | 0.0972 | 15.1 | 31.2 |
| `centered__top2__score_ratio` | 59.25 | 58.93 | 60.04 | 0.644 | 0.618 | 0.0472 | 86.9 | 26.5 |
| `centered__top2__nnls` | 59.17 | 58.80 | 59.32 | 0.644 | 0.618 | 0.0472 | 25.7 | 26.5 |
| `centered__pursuit__score_ratio` | 60.95 | 60.49 | 61.02 | 0.407 | 0.362 | 0.0899 | 50.3 | 34.1 |
| `centered__pursuit__nnls` | 60.77 | 60.27 | 60.50 | 0.407 | 0.362 | 0.0899 | 16.7 | 34.1 |

**Alpha Sweep (Centered + NNLS, Downstream F1 + Orphan Tail Rescue):**

| `alpha` | Primary Metric | Secondary Metric | `c2 != Top-2` (%) | Near 50/50 (%) | Orphan Tail Rescue (%) |
|---:|---:|---:|---:|---:|---:|
| `alpha_0.0` | 58.80 SF1 | 59.17 MF1 / 59.32 Tail | 0.0 | 25.7 | 26.5 |
| `alpha_0.2` | 59.53 SF1 | 59.95 MF1 / 60.09 Tail | 18.3 | 27.8 | 28.9 |
| `alpha_0.4` | 60.12 SF1 | 60.61 MF1 / 60.59 Tail | 35.1 | 25.5 | 30.4 |
| `alpha_0.6` | 60.35 SF1 | 60.85 MF1 / 60.77 Tail | 51.2 | 21.4 | 32.4 |
| `alpha_0.8` | 60.27 SF1 | 60.77 MF1 / 60.50 Tail | 66.7 | 16.7 | 34.1 |
| `alpha_1.0` | 58.36 SF1 | 59.01 MF1 / 56.52 Tail | 87.3 | 13.6 | 33.4 |

**II.2 Diverse Skill Routing (MMR) vs. RSME Damped Pursuit (Identical Cards & Stage-1 Scores, NNLS):**

| Strategy (NNLS) | Primary Metric | Secondary Metric | Sel-Pair Raw Cos | Orphan Tail Rescue (%) |
|---|---:|---:|---:|---:|
| `uncentered__mmr_g0.30__nnls` | 54.89 SF1 | 55.62 MF1 / 51.98 Tail | 0.015 | 18.3 |
| `uncentered__mmr_g0.50__nnls` | 56.46 SF1 | 57.11 MF1 / 54.29 Tail | 0.056 | 23.2 |
| `uncentered__mmr_g0.70__nnls` | 59.76 SF1 | 60.33 MF1 / 59.87 Tail | 0.366 | 33.6 |
| `uncentered__mmr_g0.85__nnls` | 60.52 SF1 | 61.11 MF1 / 60.90 Tail | 0.515 | 31.2 |
| `centered__mmr_g0.30__nnls` | 54.15 SF1 | 54.72 MF1 / 52.28 Tail | 0.038 | 8.1 |
| `centered__mmr_g0.50__nnls` | 55.86 SF1 | 56.45 MF1 / 54.20 Tail | 0.053 | 20.3 |
| `centered__mmr_g0.70__nnls` | 59.90 SF1 | 60.39 MF1 / 59.77 Tail | 0.340 | 33.9 |
| `centered__mmr_g0.85__nnls` | 60.53 SF1 | 61.03 MF1 / 60.88 Tail | 0.501 | 32.2 |
| **`RSME (centered__pursuit__nnls, α=0.8)`** | **60.27 SF1** | **60.77 MF1 / 60.50 Tail** | **0.407** | **34.1** |

## II.3 Engineering Telemetry: NNLS Edge Cases, Block-CG Convergence, Pool Residuals & Full Deployable Bundle Bytes

| Benchmark | Block-CG Conv <=35 it (%) / Max Res | NNLS Zero/Clamp (%) | NNLS `u2==0` (%) | NNLS `u2>u1` (%) | No-Flush Pool Rem (%) | RSME Full Bundle f16 raw/gz (MB) | Case-RAG Full Bundle raw/gz (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gancao-EMR (val 2K) | 3.5% (35 it, max=0.0097) | 0.00 | 0.00 | 0.00 | 0.63% (113) | 53.03 / 32.67 | 55.61 / 28.68 |
| Gancao-EMR (test 5K LOCKED) | 3.5% (35 it, max=0.0097) | 0.00 | 0.02 | 0.00 | 0.63% (113) | 53.03 / 32.67 | 55.61 / 28.68 |
| DDXPLUS (1K) | 0.0% (35 it, max=0.0579) | 0.00 | 1.00 | 0.00 | 0.11% (13) | 1.20 / 0.40 | 30.79 / 6.36 |
| EURLEX (1K) | 58.0% (35 it, max=0.0023) | 0.00 | 0.20 | 0.00 | 0.10% (12) | 45.04 / 30.14 | 116.58 / 39.54 |

## II.3d Non-Stationary Source-Blocked Streaming Curves (`Gancao-EMR`, Zero Intermediate Flush)

- **Doctor-Blocked Backward Transfer on Doc 1 (`N=1,800 -> 18,000`)**: `ΔF1@15 = -5.92pp`

| N | Seen Docs | Active Cards | Pool Rem | All-10-Doc Val (`NC / F1 / P@5`) | Seen-Docs Val (`NC / F1`) | Doc-1 Retention (`NC / F1`) |
|---:|---:|---:|---:|---:|---:|---:|
| 1804 | 1 (`+100065`) | 75 | 63 | 20.23 / 23.92 / 32.53 | 38.21 / 40.10 | 38.21 / 40.10 |
| 3604 | 2 (`+108589`) | 135 | 69 | 24.48 / 28.74 / 39.87 | 37.48 / 40.18 | 38.24 / 39.89 |
| 5402 | 3 (`+108635`) | 169 | 60 | 27.80 / 32.10 / 44.45 | 43.61 / 46.32 | 36.51 / 38.53 |
| 7202 | 4 (`+110228`) | 228 | 54 | 31.87 / 35.92 / 50.15 | 44.03 / 46.62 | 36.30 / 38.22 |
| 9002 | 5 (`+110951`) | 276 | 57 | 33.77 / 37.87 / 52.76 | 43.45 / 46.96 | 34.75 / 36.89 |
| 10802 | 6 (`+117718`) | 338 | 52 | 35.28 / 39.29 / 55.37 | 42.69 / 45.57 | 33.84 / 35.81 |
| 12600 | 7 (`+124126`) | 371 | 50 | 39.30 / 43.05 / 60.34 | 45.84 / 48.72 | 33.71 / 35.51 |
| 14400 | 8 (`+124665`) | 415 | 46 | 41.36 / 45.04 / 62.33 | 46.00 / 49.13 | 32.53 / 34.35 |
| 16200 | 9 (`+1571`) | 461 | 62 | 43.01 / 46.62 / 64.71 | 45.46 / 49.08 | 33.27 / 35.34 |
| 18000 | 10 (`+182`) | 509 | 67 | 43.93 / 47.56 / 66.15 | 43.93 / 47.56 | 32.13 / 34.18 |

| Disease-Blocked N | Active Cards | Pool Rem (%) | Val (`NC / F1 / P@5`) |
|---:|---:|---:|---:|
| 500 | 30 | 0 (0.00%) | 25.57 / 31.32 / 47.92 |
| 2000 | 76 | 117 (5.85%) | 31.92 / 36.89 / 54.73 |
| 4000 | 143 | 197 (4.92%) | 38.03 / 42.26 / 60.67 |
| 6000 | 198 | 225 (3.75%) | 39.78 / 43.78 / 61.89 |
| 9000 | 289 | 261 (2.90%) | 41.17 / 45.03 / 63.58 |
| 12000 | 381 | 250 (2.08%) | 42.45 / 46.15 / 64.61 |
| 15000 | 454 | 261 (1.74%) | 43.24 / 46.85 / 65.08 |
| 18000 | 528 | 265 (1.47%) | 43.91 / 47.48 / 65.77 |
