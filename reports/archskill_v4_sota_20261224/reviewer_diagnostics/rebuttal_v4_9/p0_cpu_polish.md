# v4.9 P0 Pure-CPU Polish Diagnostics (0 LLM API Calls)

> Elapsed: 1103.65s. Equal-capacity Batch k-Means control, Table 5 Exhaustive Oracle downstream F1, NNLS gating (`rho_1`) diagnostic, and cross-benchmark 4-Task/5-Task macro-average 95% CIs.

## P0-① Equal-Capacity Batch k-Means Control (`k = C(N)`) vs Online Evolving RSME (`LOO-OSL`)

> At every checkpoint $N$, offline spherical batch k-means is re-clustered from scratch with the EXACT same card count $k = C(N)$ as online LOO-OSL and compiled with the identical `CDM-SP + OSP + NNLS` router. Unlike batch k-means (`0.0%` card-ID survival across checkpoints, invalidating all human-edited cards and requiring full re-induction), online LOO-OSL preserves card identities across stream growth.

### `gancao_val_2k`
| $N$ | Capacity $k=C(N)$ | **Online LOO-OSL** (`NC / F1 / P@5`) | Offline Batch k-Means (`NC / F1 / P@5`) | Δ (`Online − kMeans`) | Frozen $C_0$ (`NC`) | Direct Ridge `Y_c` (`NC`) | UID Survival (`OSL` vs `kMeans`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 | **33.98 / 38.78 / 56.49** | 33.88 / 38.72 / 56.57 | `+0.10 / +0.06pp` | 33.98 | 36.50 | **100.0%** vs 100.0% |
| 2000 | 70 | **38.59 / 43.00 / 61.62** | 38.16 / 42.71 / 60.73 | `+0.44 / +0.29pp` | 35.70 | 40.46 | **36.7%** vs 0.0% |
| 6000 | 178 | **41.56 / 45.64 / 64.55** | 41.70 / 45.71 / 64.56 | `-0.14 / -0.07pp` | 37.11 | 43.39 | **24.3%** vs 0.0% |
| 12000 | 341 | **43.83 / 47.63 / 66.44** | 43.90 / 47.77 / 66.48 | `-0.07 / -0.14pp` | 37.79 | 45.36 | **41.0%** vs 0.0% |
| 18000 | 471 | **45.05 / 48.73 / 67.78** | 45.04 / 48.71 / 68.09 | `+0.01 / +0.02pp` | 38.10 | 46.38 | **66.3%** vs 0.0% |

### `ddxplus_1k`
| $N$ | Capacity $k=C(N)$ | **Online LOO-OSL** (`SF1 / MF1 / Tail`) | Offline Batch k-Means (`SF1 / MF1 / Tail`) | Δ (`Online − kMeans` SF1) | Frozen $C_0$ (`SF1`) | Direct Ridge `Y_c` (`SF1`) | UID Survival (`OSL` vs `kMeans`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 | **61.01 / 61.95 / 51.18** | 61.76 / 62.74 / 51.69 | `-0.75pp` | 61.01 | 65.17 | **100.0%** vs 100.0% |
| 2000 | 72 | **63.90 / 64.86 / 55.49** | 64.75 / 65.79 / 54.02 | `-0.85pp` | 61.73 | 66.90 | **50.0%** vs 0.0% |
| 6000 | 126 | **65.65 / 66.68 / 57.86** | 66.08 / 67.12 / 58.49 | `-0.43pp` | 61.95 | 67.98 | **63.9%** vs 0.0% |
| 12000 | 183 | **66.20 / 67.24 / 60.85** | 66.67 / 67.71 / 59.77 | `-0.47pp` | 61.92 | 68.19 | **70.6%** vs 0.0% |

### `eurlex_1k`
| $N$ | Capacity $k=C(N)$ | **Online LOO-OSL** (`SF1 / MF1 / Tail`) | Offline Batch k-Means (`SF1 / MF1 / Tail`) | Δ (`Online − kMeans` SF1) | Frozen $C_0$ (`SF1`) | Direct Ridge `Y_c` (`SF1`) | UID Survival (`OSL` vs `kMeans`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 | **44.08 / 44.74 / 42.49** | 42.46 / 43.15 / 41.49 | `+1.62pp` | 44.08 | 46.29 | **100.0%** vs 100.0% |
| 2000 | 89 | **48.44 / 48.90 / 49.01** | 48.28 / 48.96 / 48.26 | `+0.15pp` | 45.66 | 54.45 | **36.7%** vs 0.0% |
| 6000 | 213 | **57.44 / 58.11 / 57.08** | 55.59 / 55.97 / 56.67 | `+1.85pp` | 48.53 | 59.89 | **24.7%** vs 0.0% |
| 12000 | 356 | **59.65 / 60.25 / 60.00** | 58.03 / 58.59 / 57.42 | `+1.62pp` | 48.06 | 60.62 | **54.9%** vs 0.0% |

### `finer_1k`
| $N$ | Capacity $k=C(N)$ | **Online LOO-OSL** (`Acc@1 / R@2`) | Offline Batch k-Means (`Acc@1 / R@2`) | Δ (`Online − kMeans`) | Frozen $C_0$ (`Acc@1`) | Direct Ridge `Y_c` (`Acc@1`) | UID Survival (`OSL` vs `kMeans`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 30 | **22.10 / 28.50** | 22.00 / 28.60 | `+0.10pp` | 22.10 | 39.30 | **100.0%** vs 100.0% |
| 2000 | 99 | **48.70 / 62.80** | 47.30 / 61.40 | `+1.40pp` | 24.50 | 53.60 | **96.7%** vs 0.0% |
| 6000 | 139 | **59.60 / 75.40** | 59.10 / 74.70 | `+0.50pp` | 25.70 | 60.20 | **99.0%** vs 0.0% |
| 12000 | 140 | **64.90 / 80.50** | 61.60 / 76.00 | `+3.30pp` | 26.10 | 65.30 | **99.3%** vs 0.0% |

## P0-② Table 5 Exhaustive All-Pairs $\binom{C}{2}$ 2-Card NNLS Oracle Downstream F1 (`n=300` Subset)

| Benchmark (`n=300`) | **RSME (`α=0.8`)** | Exhaustive $\binom{C}{2}$ NNLS Oracle | Δ (`RSME − Oracle`) | $R^2$ Capture (%) | Speedup (`ms/q`) |
|---|---|---|---|---:|---:|
| `gancao_val_2k` | 43.36 NC / 47.08 F1 / 64.40 P@5 (`R²=0.4314`) | 43.26 NC / 47.20 F1 / 65.13 P@5 (`R²=0.4341`) | `+0.10 / -0.12 / -0.73pp` | **99.4%** | **225×** (`0.035` vs `7.941`) |
| `ddxplus_1k` | 66.46 MF1 / 65.45 SF1 / 57.99 Tail (`R²=0.8512`) | 66.58 MF1 / 65.61 SF1 / 58.61 Tail (`R²=0.8589`) | `-0.12 / -0.16 / -0.62pp` | **99.1%** | **33×** (`0.015` vs `0.507`) |
| `eurlex_1k` | 59.35 MF1 / 58.53 SF1 / 58.64 Tail (`R²=0.7295`) | 59.62 MF1 / 58.85 SF1 / 57.96 Tail (`R²=0.7342`) | `-0.27 / -0.32 / +0.68pp` | **99.4%** | **87×** (`0.020` vs `1.734`) |

## P0-③ NNLS Gating (`ρ_1 = u_1* / (u_1* + u_2*)`) Diagnostic Predicting Secondary-Card (`c_2`) Effectiveness

| Benchmark | Metric | Overall $\Delta(c_1+c_2 - c_1)$ | Dual Mode ($\rho_1 < 0.72$) $\Delta$ / Orphan | Dominant ($\rho_1 \ge 0.72$) $\Delta$ / Orphan | Dual − Dom $\Delta$ `[95% CI]` (`p`) | Spearman $(1-\rho_1, \Delta)$ (`p`) | AUROC (Helps / Orphan) |
|---|---|---:|---:|---:|---|---:|---:|
| `gancao_val_2k` | `NC-F1@15` | `+1.185pp` | `+1.290pp` / 22.1% (93%) | `-0.221pp` / 22.7% (7%) | `+1.511pp [+0.539, +2.479]` (`0.0022`) | `+0.0917` (`3.99e-05`) | `0.590` / `0.547` |
| `gancao_test_5k` | `NC-F1@15` | `+1.099pp` | `+1.151pp` / 22.3% (93%) | `+0.384pp` / 22.9% (7%) | `+0.766pp [+0.281, +1.269]` (`0.0026`) | `+0.0768` (`5.40e-08`) | `0.584` / `0.572` |
| `ddxplus_1k` | `Sample-F1` | `+1.359pp` | `+1.498pp` / 35.5% (71%) | `+1.017pp` / 34.0% (29%) | `+0.480pp [-0.511, +1.448]` (`0.3387`) | `+0.0382` (`2.27e-01`) | `0.602` / `0.505` |
| `eurlex_1k` | `Sample-F1` | `+6.742pp` | `+6.117pp` / 31.1% (74%) | `+8.561pp` / 46.6% (26%) | `-2.444pp [-4.141, -0.648]` (`0.0058`) | `+0.0131` (`6.79e-01`) | `0.522` / `0.493` |

## P0-④ Cross-Benchmark 4-Task & 5-Task Macro-Average Confidence Intervals (Task-Stratified Case Bootstrap, B=10,000)

### 4-Task Primary Multi-Domain Avg (`Gancao F1@15 + FiNER Acc@1 + EUR-LEX SF1 + DDXPlus SF1`)
| Arm | Macro Avg (%) `[95% CI]` | `RSME − Arm` Δ (pp) `[95% CI]` | Holm `p` |
|---|---:|---:|---:|
| `zero_shot` | 47.38 `[45.99, 48.76]` | **`+17.77 [+16.40, +19.16]`** | **0.0004** |
| `case_rag_5` | 62.95 `[61.60, 64.24]` | **`+2.21 [+1.02, +3.40]`** | **0.0006** |
| `archskill_v2` | 61.69 `[60.23, 63.11]` | **`+3.46 [+2.41, +4.51]`** | **0.0004** |
| `direct_ridge_llm` | 63.63 `[62.37, 64.83]` | **`+1.52 [+0.46, +2.57]`** | **0.0056** |
| **`archskill_v4`** | **65.15 `[63.77, 66.50]`** | — | — |

### 4-Task External Core Avg (`FiNER Acc@1 + EUR-LEX SF1 + DDXPlus SF1 + ChemProt Acc@1`)
| Arm | Macro Avg (%) `[95% CI]` | `RSME − Arm` Δ (pp) `[95% CI]` | Holm `p` |
|---|---:|---:|---:|
| `zero_shot` | 54.89 `[52.96, 56.84]` | **`+21.53 [+19.57, +23.50]`** | **0.0007** |
| `reasoning_bank` | 63.80 `[62.11, 65.47]` | **`+12.62 [+11.03, +14.24]`** | **0.0007** |
| `faithful_ace` | 65.66 `[64.05, 67.24]` | **`+10.76 [+9.23, +12.31]`** | **0.0007** |
| `archskill_v2` | 73.24 `[71.59, 74.84]` | **`+3.18 [+1.87, +4.49]`** | **0.0007** |
| `case_rag_5` | 73.64 `[72.00, 75.28]` | **`+2.78 [+1.23, +4.36]`** | **0.0018** |
| `expel` | 76.65 `[75.13, 78.14]` | **`-0.23 [-1.64, +1.16]`** | **0.7529** |
| `direct_ridge_llm` | 74.82 `[73.34, 76.29]` | **`+1.60 [+0.29, +2.91]`** | **0.0366** |
| **`archskill_v4`** | **76.42 `[74.82, 77.95]`** | — | — |

### 5-Task All-External Avg (`FiNER + EUR-LEX + DDXPlus + Aegis2 SF1 + ChemProt`)
| Arm | Macro Avg (%) `[95% CI]` | `RSME − Arm` Δ (pp) `[95% CI]` | Holm `p` |
|---|---:|---:|---:|
| `zero_shot` | 54.43 `[52.66, 56.17]` | **`+19.52 [+17.76, +21.28]`** | **0.0007** |
| `reasoning_bank` | 63.14 `[61.55, 64.70]` | **`+10.81 [+9.31, +12.32]`** | **0.0007** |
| `faithful_ace` | 65.69 `[64.19, 67.20]` | **`+8.27 [+6.75, +9.76]`** | **0.0007** |
| `archskill_v2` | 71.67 `[70.16, 73.17]` | **`+2.29 [+0.97, +3.58]`** | **0.0036** |
| `case_rag_5` | 71.86 `[70.30, 73.38]` | **`+2.09 [+0.66, +3.51]`** | **0.0138** |
| `expel` | 75.35 `[73.85, 76.86]` | **`-1.39 [-2.81, +0.03]`** | **0.1116** |
| `direct_ridge_llm` | 73.59 `[72.23, 74.91]` | **`+0.36 [-0.92, +1.64]`** | **0.5674** |
| **`archskill_v4`** | **73.95 `[72.44, 75.44]`** | — | — |

