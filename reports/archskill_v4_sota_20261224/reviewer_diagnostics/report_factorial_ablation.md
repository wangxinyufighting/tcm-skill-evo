# ArchSkill v4 (RSME) 7-Arm Strictly Decoupled Frozen-LLM Factorial Ablation (Part 2)

> Dataset: `Gancao-EMR Tier-2 val` (`n=500`, 50/doc × 10 docs, **identical `C=451` unrevised PolicyV2 cards across all card arms**, frozen `DeepSeek-V4.1-Flash`, pre-reveal `seal()`, cross-family Judge `workbuddy-ai/kimi-k3.2-flash` + offline doctor-FE/length/item OLS control).

## 1. Main 7-Arm Factorial Table (Prescription + Unseen Rationale + Prompt Budget)

| Arm (Single-Factor Progression on Identical 451 Cards) | Prompt Chars / Tokens | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) | Syndrome Score (Eq.%) | Treatment Score (Eq.%) |
|---|---:|---:|---:|---:|---:|---:|
| *External Ref: `S2 v2 (EB-DAMR-4)` (different card budget)* | — | 40.71 | 43.92 | 57.60 | — | — |
| **`A0_uncentered_top2_flat`** | 3158 / 2537 | **42.88** | **46.58** | **61.84** | 51.12 (26.6%) | 43.42 (16.4%) |
| **`A1_direct_ridge_stats`** | 4545 / 2288 | **43.52** | **47.38** | **63.16** | 55.12 (30.6%) | 43.24 (12.4%) |
| **`A2_centered_top1_flat`** | 1942 / 1536 | **42.37** | **46.08** | **60.60** | 49.66 (24.8%) | 39.52 (12.0%) |
| **`A3_centered_top2_alpha0`** | 3155 / 2538 | **43.12** | **46.79** | **61.60** | 51.21 (29.0%) | 42.28 (13.6%) |
| **`A4_osp_equal50_flat`** | 3144 / 2531 | **42.23** | **45.94** | **60.44** | 51.00 (27.4%) | 42.97 (13.6%) |
| **`A5_osp_nnls_flat`** | 3248 / 2594 | **42.46** | **46.19** | **62.08** | 50.18 (28.0%) | 43.84 (17.0%) |
| **`A6_full_rsme_tiered`** | 3452 / 2705 | **42.81** | **46.60** | **64.64** | 50.30 (27.2%) | 42.34 (15.0%) |

## 2. Single-Factor Causal Contrasts (5,000-Resample Paired Bootstrap, Holm-Corrected)

| Factor Isolated (`Arm A − Arm B`) | `Δ NC-F1@15` (pp / `p_holm`) | `Δ F1@15` (pp / `p_holm`) | `Δ P@5` (pp / `p_holm`) |
|---|---|---|---|
| `A3_vs_A0_pure_centering_451cards` | `+0.24` (p=1.0000) | `+0.21` (p=1.0000) | `-0.24` (p=1.0000) |
| `A2_vs_A1_card_prose_vs_ridge` | `-1.15` (p=0.0640) | `-1.29` (p=0.0624) | `-2.56` (p=0.0640) |
| `A3_vs_A2_dual_card_necessity` | `+0.75` (p=0.1848) | `+0.71` (p=0.1848) | `+1.00` (p=0.1848) |
| `A4_vs_A3_osp_residual_pursuit` | `-0.89` (p=0.1884) | `-0.86` (p=0.1884) | `-1.16` (p=0.2044) |
| `A5_vs_A4_nnls_weights_and_mode` | `+0.23` (p=0.8288) | `+0.25` (p=0.8288) | `+1.64` (p=0.1296) |
| `A6_vs_A5_grounded_tiered_synthesis_plus_ledger` | `+0.35` (p=0.2800) | `+0.42` (p=0.2800) | `+2.56` (p=0.0012) |
| `A6_vs_A0_full_rsme_vs_uncentered_451` | `-0.07` (p=1.0000) | `+0.02` (p=1.0000) | `+2.80` (p=0.0036) |
| `A6_vs_A1_full_rsme_vs_ridge` | `-0.71` (p=0.4152) | `-0.77` (p=0.4152) | `+1.48` (p=0.4152) |
| `A6_vs_A2_full_rsme_vs_top1` | `+0.44` (p=0.5984) | `+0.52` (p=0.5984) | `+4.04` (p=0.0006) |
| `A6_vs_A3_full_rsme_vs_top2` | `-0.31` (p=1.0000) | `-0.19` (p=1.0000) | `+3.04` (p=0.0012) |
| `A6_vs_A4_full_rsme_vs_osp50` | `+0.58` (p=0.1000) | `+0.67` (p=0.0768) | `+4.20` (p=0.0006) |
| `A6_vs_S2_v2_ref_different_card_budget` | `+2.10` (p=0.0012) | `+2.68` (p=0.0006) | `+7.04` (p=0.0006) |

## 3. Unseen Clinical Rationale Contrasts (`A6 Full RSME − Comparator`, Cross-Family Judge + OLS Length Control)

| Comparison | `Δ Syndrome` Raw (pp / `p_holm`) | `Δ Syndrome` OLS Length-Ctrl (pp / `p_holm`) | `Δ Treatment` Raw (pp / `p_holm`) | `Δ Treatment` OLS Length-Ctrl (pp / `p_holm`) |
|---|---|---|---|---|
| `A6_vs_A0_uncentered_top2_flat` | `-0.83` (p=0.5960) | `+0.47` (p=0.7007) | `-1.07` (p=0.5960) | `-1.06` (p=0.6400) |
| `A6_vs_A1_direct_ridge_stats` | `-4.82` (p=0.0024) | `-3.59` (p=0.0547) | `-0.90` (p=0.4040) | `+0.97` (p=0.6240) |
| `A6_vs_A2_centered_top1_flat` | `+0.64` (p=0.5540) | `+1.26` (p=0.2953) | `+2.82` (p=0.0088) | `+2.32` (p=0.0960) |
| `A6_vs_A3_centered_top2_alpha0` | `-0.92` (p=0.8472) | `+1.20` (p=0.6840) | `+0.07` (p=0.9296) | `+0.42` (p=0.6920) |
| `A6_vs_A4_osp_equal50_flat` | `-0.70` (p=0.9152) | `+0.67` (p=1.0000) | `-0.63` (p=0.9152) | `-0.23` (p=1.0000) |
| `A6_vs_A5_osp_nnls_flat` | `+0.11` (p=0.9232) | `+1.08` (p=0.6053) | `-1.49` (p=0.2072) | `-0.92` (p=0.6053) |

## 4. Live Stage-4 Frozen-LLM End-to-End Latency (Strictly Uncached Single Requests)

- Samples: `20` (`cached_hits=0`) | **p50 = `3829.8 ms`** | p95 = `9537.6 ms` | mean = `5041.9 ms`
