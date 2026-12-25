# v4.9 P1 Experiment: `RSME Full Card + External Local Bulletin` vs `RSME 1-Line Edit` (15 Random Cards, n=281)

> Holds router, cards, prose content, and prompt budget constant (`RSME_fullcard_external_local=3588` vs `RSME_1line_edit=3607` chars), changing ONLY rule placement (external local bulletin vs in-card surgical edit). Includes both case-level Wilson/McNemar AND **card-level cluster bootstrap 95% CI (B=10,000 over 15 cards) + exact $2^{15}$ card sign-flip p-values**. Elapsed: 586.19s.

## 4-Arm Performance (Case-Level Wilson 95% CI & Card-Level Cluster 95% CI)

| Arm | Chars | Pos Comply (`n=90`) `Wilson / Cluster CI` | Neg Clean Preserve (`n=90`) `Wilson / Cluster CI` | Hard-Neg (`n=45`) `Wilson / Cluster CI` | `c2` Sec-Hit (`n=56`) `Wilson / Cluster CI` | `c2` `F1@15` |
|---|---:|---:|---:|---:|---:|---:|
| `A1_ridge_local_matched` | 3174 | 75.6% `W[65.8,83.3]` / `C[62.2,87.8]` | 66.7% `W[56.4,75.5]` / `C[53.3,78.9]` | 75.6% `W[61.3,85.8]` / `C[60.0,88.9]` | 96.4% `W[87.9,99.0]` / `C[91.2,100.0]` | 48.19 |
| `RSME_stats_local_matched` | 2138 | 70.0% `W[59.9,78.5]` / `C[58.9,81.1]` | 82.2% `W[73.1,88.8]` / `C[73.3,90.0]` | 91.1% `W[79.3,96.5]` / `C[82.2,97.8]` | 94.6% `W[85.4,98.2]` / `C[88.9,100.0]` | 48.20 |
| **`RSME_fullcard_external_local`** | 3588 | 65.6% `W[55.3,74.5]` / `C[53.3,76.7]` | 70.0% `W[59.9,78.5]` / `C[58.9,80.0]` | 84.4% `W[71.2,92.2]` / `C[73.3,93.3]` | 98.2% `W[90.5,99.7]` / `C[94.4,100.0]` | 49.48 |
| **`RSME_1line_edit`** | 3607 | 81.1% `W[71.8,87.9]` / `C[70.0,91.1]` | 85.6% `W[76.8,91.4]` / `C[77.8,93.3]` | 93.3% `W[82.1,97.7]` / `C[86.7,100.0]` | 96.4% `W[87.9,99.0]` / `C[91.2,100.0]` | 50.28 |

## Exact 2×2 Paired McNemar + Card-Level Cluster Bootstrap & Exact $2^{15}$ Sign-Flip Tests

| Cohort | Comparison (`A vs B`) | Δ (pp) | 2×2 `(11, 10, 01, 00)` | Case McNemar `p` | Card-Cluster 95% CI | Card W-L-T | Exact Card Sign-Flip `p` |
|---|---|---:|---|---:|---|---|---:|
| `positive_trigger` | `RSME_1line_edit_vs_RSME_fullcard_external_local` | +15.56 | `(56,17,3,14)` | **0.0026** | `[+6.67, +24.44]` | `11-2-2` | **0.0120** |
| `positive_trigger` | `RSME_fullcard_external_local_vs_RSME_stats_local_matched` | -4.44 | `(48,11,15,16)` | **0.5572** | `[-16.67, +8.89]` | `3-6-6` | **0.6211** |
| `positive_trigger` | `RSME_1line_edit_vs_RSME_stats_local_matched` | +11.11 | `(59,14,4,13)` | **0.0309** | `[+0.00, +23.33]` | `6-3-6` | **0.1367** |
| `positive_trigger` | `RSME_1line_edit_vs_A1_ridge_local_matched` | +5.56 | `(64,9,4,13)` | **0.2668** | `[-2.22, +13.33]` | `5-1-9` | **0.3125** |
| `positive_trigger` | `RSME_fullcard_external_local_vs_A1_ridge_local_matched` | -10.00 | `(55,4,13,18)` | **0.0490** | `[-18.89, +0.00]` | `2-9-4` | **0.1094** |
| `negative_unmodified` | `RSME_1line_edit_vs_RSME_fullcard_external_local` | +15.56 | `(62,15,1,12)` | **0.0005** | `[+6.67, +24.44]` | `10-1-4` | **0.0078** |
| `negative_unmodified` | `RSME_fullcard_external_local_vs_RSME_stats_local_matched` | -12.22 | `(55,8,19,8)` | **0.0522** | `[-22.22, -2.22]` | `3-9-3` | **0.0591** |
| `negative_unmodified` | `RSME_1line_edit_vs_RSME_stats_local_matched` | +3.33 | `(67,10,7,6)` | **0.6291** | `[-4.44, +12.22]` | `4-2-9` | **0.6250** |
| `negative_unmodified` | `RSME_1line_edit_vs_A1_ridge_local_matched` | +18.89 | `(54,23,6,7)` | **0.0023** | `[+6.67, +31.11]` | `8-1-6` | **0.0195** |
| `negative_unmodified` | `RSME_fullcard_external_local_vs_A1_ridge_local_matched` | +3.33 | `(46,17,14,13)` | **0.7201** | `[-10.00, +16.67]` | `5-4-6` | **0.7500** |
| `hard_negated` | `RSME_1line_edit_vs_RSME_fullcard_external_local` | +8.89 | `(38,4,0,3)` | **0.1250** | `[+2.22, +15.56]` | `4-0-11` | **0.1250** |
| `hard_negated` | `RSME_fullcard_external_local_vs_RSME_stats_local_matched` | -6.67 | `(37,1,4,3)` | **0.3750** | `[-15.56, +2.22]` | `1-4-10` | **0.3750** |
| `hard_negated` | `RSME_1line_edit_vs_RSME_stats_local_matched` | +2.22 | `(40,2,1,2)` | **1.0000** | `[-4.44, +8.89]` | `2-1-12` | **1.0000** |
| `hard_negated` | `RSME_1line_edit_vs_A1_ridge_local_matched` | +17.78 | `(33,9,1,2)` | **0.0215** | `[+6.67, +31.11]` | `6-0-9` | **0.0312** |
| `hard_negated` | `RSME_fullcard_external_local_vs_A1_ridge_local_matched` | +8.89 | `(30,8,4,3)` | **0.3877** | `[-4.44, +22.22]` | `6-3-6` | **0.3984** |
| `c2_secondary_hit_neg` | `RSME_1line_edit_vs_RSME_fullcard_external_local` | -1.79 | `(54,0,1,1)` | **1.0000** | `[-5.56, +0.00]` | `0-1-14` | **1.0000** |
| `c2_secondary_hit_neg` | `RSME_fullcard_external_local_vs_RSME_stats_local_matched` | +3.57 | `(53,2,0,1)` | **0.5000** | `[+0.00, +8.77]` | `2-0-13` | **0.5000** |
| `c2_secondary_hit_neg` | `RSME_1line_edit_vs_RSME_stats_local_matched` | +1.79 | `(52,2,1,1)` | **1.0000** | `[-3.77, +7.84]` | `2-1-12` | **1.0000** |
| `c2_secondary_hit_neg` | `RSME_1line_edit_vs_A1_ridge_local_matched` | +0.00 | `(53,1,1,1)` | **1.0000** | `[-5.26, +5.26]` | `1-1-13` | **1.0000** |
| `c2_secondary_hit_neg` | `RSME_fullcard_external_local_vs_A1_ridge_local_matched` | +1.79 | `(54,1,0,1)` | **1.0000** | `[+0.00, +5.66]` | `1-0-14` | **1.0000** |
