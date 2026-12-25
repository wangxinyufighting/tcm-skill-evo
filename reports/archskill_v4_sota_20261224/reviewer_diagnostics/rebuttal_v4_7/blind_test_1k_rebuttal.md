# Batch 2b Rebuttal Experiment III.1: Locked Gancao-EMR Canonical Test (n=1,000) — Post-Hoc Case-Free Baselines

> Identical locked 1,000-case canonical blind test split (100/doc × 10 docs, seed=42), zero hyperparameter tuning, pre-reveal `seal()`, independent cross-family `kimi-k3.2-flash` Rationale Judge + doctor-FE/length/item-count OLS control. Elapsed: 2278.83s.

| Arm | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) | Unseen Syndrome Score (Equiv%) | Unseen Treatment Score (Equiv%) |
|---|---:|---:|---:|---:|---:|
| `zero_shot_llm` | 29.98 | 33.30 | 46.26 | 40.96 (17.7%) | 32.56 (7.4%) |
| `case_rag_5` | 40.68 | 42.87 | 57.16 | 40.35 (16.1%) | 33.55 (8.1%) |
| `archskill_v2` | 42.14 | 44.81 | 57.84 | 49.12 (26.6%) | 41.45 (13.3%) |
| `S_stats_only_cards` | 43.24 | 46.76 | 64.30 | 52.37 (29.4%) | 42.60 (14.5%) |
| `A1_direct_ridge_llm` | 43.04 | 46.57 | 64.14 | 53.60 (30.2%) | 41.94 (13.3%) |
| **`archskill_v4`** | **42.90** | **46.26** | **61.48** | 49.98 (27.3%) | 42.18 (14.2%) |

## Independent Markdown Clinical Prose Contribution (`ArchSkill v4 − S_stats_only_cards`, Identical Cards & Weights!)
- **Prescription**: `NC-F1 -0.33pp (p_holm=0.1692)` | `F1@15 -0.50pp (p_holm=0.0608)` | `P@5 -2.82pp (p_holm=0.0006)` (10-doc wins: NC 4/10, F1 3/10, P@5 0/10)
- **Unseen Syndrome Judge**: Raw `-2.39pp (p_holm=0.0384)` | Length-Controlled OLS `-0.19pp (p_holm=1.0)`
- **Unseen Treatment Judge**: Raw `-0.42pp (p_holm=1.0)` | Length-Controlled OLS `+1.84pp (p_holm=0.621332)`

## Locked Test 1K Head-to-Head (`ArchSkill v4 − A1_direct_ridge_llm`)
- **Prescription**: `NC-F1 -0.14pp (p_holm=0.7984)` | `F1@15 -0.31pp (p_holm=0.7984)` | `P@5 -2.66pp (p_holm=0.0012)`
- **Unseen Syndrome Judge**: Raw `-3.62pp (p_holm=0.0008)` | Length-Controlled OLS `-2.49pp (p_holm=0.088)`
- **Unseen Treatment Judge**: Raw `+0.24pp (p_holm=0.9152)` | Length-Controlled OLS `+1.44pp (p_holm=0.831999)`
