# v4.9 P2 Post-Hoc Verbosity-Tax Diagnostic: `Concise-Rule` on Locked Gancao-EMR 1,000-Case Canonical Test

> Frozen `Concise-Rule` template (from Tier-1 `val` Q5, zero test tuning), exact same 2 RSME cards & NNLS weights/mode, mean prompt `1618.2` chars, schema retries `19/1000` (`1.9%`). Primary pre-registered headline remains `archskill_v4`. Elapsed: 1381.45s.

| Arm (Locked Test `n=1,000`) | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) | Unseen Syndrome Score (Equiv%) | Unseen Treatment Score (Equiv%) |
|---|---:|---:|---:|---:|---:|
| `zero_shot_llm` | 29.98 | 33.30 | 46.26 | 40.96 (17.7%) | 32.56 (7.4%) |
| `case_rag_5` | 40.68 | 42.87 | 57.16 | 40.35 (16.1%) | 33.55 (8.1%) |
| `archskill_v2` | 42.14 | 44.81 | 57.84 | 49.12 (26.6%) | 41.45 (13.3%) |
| **`archskill_v4`** | **42.90** | **46.26** | **61.48** | 49.98 (27.3%) | 42.18 (14.2%) |
| `A1_direct_ridge_llm` | 43.04 | 46.57 | 64.14 | 53.60 (30.2%) | 41.94 (13.3%) |
| `S_stats_only_cards` | 43.24 | 46.76 | 64.30 | 52.37 (29.4%) | 42.60 (14.5%) |
| **`archskill_v4_concise_posthoc`** | **43.24** | **46.67** | **63.02** | 52.79 (30.0%) | 41.81 (14.7%) |

- **`Concise-Rule (post-hoc)` − `ArchSkill v4 (Full Prose)` (Verbosity-Tax Recovery)**: `NC +0.33pp (p_holm=0.1352)` | `F1 +0.41pp (p_holm=0.0928)` | `P@5 +1.54pp (p_holm=0.0060)`
- **`Concise-Rule (post-hoc)` − `S_stats_only_cards` (Concise Prose Effect)**: `NC -0.00pp (p_holm=1.0000)` | `F1 -0.09pp (p_holm=1.0000)` | `P@5 -1.28pp (p_holm=0.0396)`
- **`Concise-Rule (post-hoc)` − `A1_direct_ridge_llm`**: `NC +0.19pp (p_holm=1.0000)` | `F1 +0.10pp (p_holm=1.0000)` | `P@5 -1.12pp (p_holm=0.4536)`
- **Kimi Judge (`Concise − archskill_v4`)**: Syn Raw `+2.81pp (p_holm=0.0008)` / OLS `+1.17pp (p_holm=0.4680)` | Trt Raw `-0.37pp (p_holm=1.0000)` / OLS `-2.83pp (p_holm=0.0213)`
- **Kimi Judge (`Concise − S_stats_only_cards`)**: Syn Raw `+0.42pp (p_holm=1.0000)` / OLS `+0.76pp (p_holm=1.0000)` | Trt Raw `-0.79pp (p_holm=1.0000)` / OLS `+0.60pp (p_holm=1.0000)`
- **Kimi Judge (`Concise − A1_direct_ridge_llm`)**: Syn Raw `-0.81pp (p_holm=1.0000)` / OLS `-0.97pp (p_holm=0.9547)` | Trt Raw `-0.13pp (p_holm=1.0000)` / OLS `+0.15pp (p_holm=0.9547)`
- **Kimi Judge (`Concise − case_rag_5`)**: Syn Raw `+12.44pp (p_holm=0.0008)` / OLS `+9.67pp (p_holm=0.0013)` | Trt Raw `+8.27pp (p_holm=0.0008)` / OLS `+3.41pp (p_holm=0.0387)`
