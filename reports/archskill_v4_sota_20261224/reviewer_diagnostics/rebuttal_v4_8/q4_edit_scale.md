# Tier-2 Rebuttal Experiment Q4: Scaled-Up Surgical Rule Editability (15 Independently Randomly Sampled Cards)

> Fixed `seed=2026`, zero hand-picking across isolated Gancao `val` (`n=2,000`). Identical RSME card-router trigger (`265/281` hits) & matched prompt budget (`A1_local=3174.0` chars, `RSME_stats_local=2138.3` chars, `RSME_1line=3607.4` chars). Elapsed: 807.71s.

## Per-Cohort Performance (Wilson Score 95% CI & `F1@15`)

| Arm | Prompt Chars | Pos Comply % (`n=90`) | Neg Clean Preserve % (`n=90`) | Neg `F1@15` | Hard-Neg Preserve % (`n=45`) | `c2` Sec-Hit No-Spurious-Sub % (`n=56`) | `c2` `F1@15` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A1_ridge_local_matched` | 3174 | 75.6% `[65.8, 83.3]` (68/90) | 66.7% `[56.4, 75.5]` (60/90) | 47.51 | 75.6% `[61.3, 85.8]` (34/45) | 96.4% `[87.9, 99.0]` (54/56) | 48.19 |
| `RSME_stats_local_matched` | 2138 | 70.0% `[59.9, 78.5]` (63/90) | 82.2% `[73.1, 88.8]` (74/90) | 47.62 | 91.1% `[79.3, 96.5]` (41/45) | 94.6% `[85.4, 98.2]` (53/56) | 48.20 |
| **`RSME_1line_edit`** | 3607 | 81.1% `[71.8, 87.9]` (73/90) | 85.6% `[76.8, 91.4]` (77/90) | 46.82 | 93.3% `[82.1, 97.7]` (42/45) | 96.4% `[87.9, 99.0]` (54/56) | 50.28 |

## Exact 2×2 Paired Contingency Tables & Two-Sided McNemar Tests

| Cohort | Comparison (`A vs B`) | Δ (pp) | 2×2 `(11, 10, 01, 00)` | Exact 2-Sided McNemar `p` |
|---|---|---:|---|---:|
| `positive_trigger` | `RSME_1line_vs_A1_local` | +5.56 | `(64, 9, 4, 13)` | **0.2668** |
| `positive_trigger` | `RSME_1line_vs_RSME_stats_local` | +11.11 | `(59, 14, 4, 13)` | **0.0309** |
| `positive_trigger` | `RSME_stats_local_vs_A1_local` | -5.56 | `(57, 6, 11, 16)` | **0.3323** |
| `negative_unmodified` | `RSME_1line_vs_A1_local` | +18.89 | `(54, 23, 6, 7)` | **0.0023** |
| `negative_unmodified` | `RSME_1line_vs_RSME_stats_local` | +3.33 | `(67, 10, 7, 6)` | **0.6291** |
| `negative_unmodified` | `RSME_stats_local_vs_A1_local` | +15.56 | `(53, 21, 7, 9)` | **0.0125** |
| `hard_negated` | `RSME_1line_vs_A1_local` | +17.78 | `(33, 9, 1, 2)` | **0.0215** |
| `hard_negated` | `RSME_1line_vs_RSME_stats_local` | +2.22 | `(40, 2, 1, 2)` | **1.0000** |
| `hard_negated` | `RSME_stats_local_vs_A1_local` | +15.56 | `(33, 8, 1, 3)` | **0.0391** |
| `c2_secondary_hit_neg` | `RSME_1line_vs_A1_local` | +0.00 | `(53, 1, 1, 1)` | **1.0000** |
| `c2_secondary_hit_neg` | `RSME_1line_vs_RSME_stats_local` | +1.79 | `(52, 2, 1, 1)` | **1.0000** |
| `c2_secondary_hit_neg` | `RSME_stats_local_vs_A1_local` | -1.79 | `(52, 1, 2, 1)` | **1.0000** |
