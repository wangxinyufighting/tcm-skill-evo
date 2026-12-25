# Tier-2 Rebuttal Experiment Q5: Zero-Router Cross-Family Transfer Ablation (`Kimi-K3.2-Flash` & `GLM-5.4`)

> Exact same Tier-1 3-doctor split (`n=300`) and IDENTICAL zero-router card selection (`_route_pure_card_text`, herb-free observable card text TF-IDF). Mean prompt chars: `stats_only=2019.8`, `concise_rule=1632.2`, `full_prose=3613.9`. Elapsed: 534.91s.

## Student: `workbuddy-ai/kimi-k3.2-flash` (`n=300`)

| Arm | Router | Reader Content | Prompt Chars | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) |
|---|---|---|---:|---:|---:|---:|
| `zero_shot` | None | None | — | 22.97 | 34.62 | 45.40 |
| **`puretext_stats_only`** | Zero-Router (Card-Text TF-IDF) | Herb frequencies ONLY (0 prose) | 2020 | **33.92** | **49.44** | **70.27** |
| **`puretext_concise_rule`** | Zero-Router (Card-Text TF-IDF) | Concise rule cues + tiered stats | 1632 | **35.06** | **50.95** | **70.53** |
| `puretext_full_prose` | Zero-Router (Card-Text TF-IDF) | Full Markdown card prose | 3614 | 35.47 | 50.38 | 67.27 |
| `v4_full_router` (ref) | `CDM-SP + OSP + NNLS` | Full Markdown card prose | 3614 | 43.92 | 57.13 | 76.53 |

- **Zero-Router Stats-Only − Zero-Shot**: `NC +10.95pp (p_holm=0.0006)` | `F1 +14.82pp (p_holm=0.0006)` | `P@5 +24.87pp (p_holm=0.0006)`
- **Concise Rule − Stats-Only (Effect of Concise Prose)**: `NC +1.14pp (p_holm=0.0864)` | `F1 +1.51pp (p_holm=0.0006)` | `P@5 +0.27pp (p_holm=0.7716)`
- **Full Prose − Stats-Only (Effect of Full Prose)**: `NC +1.54pp (p_holm=0.0180)` | `F1 +0.94pp (p_holm=0.0280)` | `P@5 -3.00pp (p_holm=0.0180)`
- **Concise Rule − Full Prose (Effect of Removing Verbosity)**: `NC -0.41pp (p_holm=0.4764)` | `F1 +0.57pp (p_holm=0.2632)` | `P@5 +3.27pp (p_holm=0.0012)`

## Student: `workbuddy-ai/glm-5.4` (`n=300`)

| Arm | Router | Reader Content | Prompt Chars | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) |
|---|---|---|---:|---:|---:|---:|
| `zero_shot` | None | None | — | 23.16 | 34.34 | 47.80 |
| **`puretext_stats_only`** | Zero-Router (Card-Text TF-IDF) | Herb frequencies ONLY (0 prose) | 2020 | **36.28** | **50.62** | **70.40** |
| **`puretext_concise_rule`** | Zero-Router (Card-Text TF-IDF) | Concise rule cues + tiered stats | 1632 | **35.65** | **50.90** | **68.33** |
| `puretext_full_prose` | Zero-Router (Card-Text TF-IDF) | Full Markdown card prose | 3614 | 35.67 | 49.87 | 66.00 |
| `v4_full_router` (ref) | `CDM-SP + OSP + NNLS` | Full Markdown card prose | 3614 | 43.42 | 56.09 | 75.67 |

- **Zero-Router Stats-Only − Zero-Shot**: `NC +13.12pp (p_holm=0.0006)` | `F1 +16.28pp (p_holm=0.0006)` | `P@5 +22.60pp (p_holm=0.0006)`
- **Concise Rule − Stats-Only (Effect of Concise Prose)**: `NC -0.63pp (p_holm=0.4224)` | `F1 +0.28pp (p_holm=0.4224)` | `P@5 -2.07pp (p_holm=0.0396)`
- **Full Prose − Stats-Only (Effect of Full Prose)**: `NC -0.61pp (p_holm=0.2600)` | `F1 -0.75pp (p_holm=0.0648)` | `P@5 -4.40pp (p_holm=0.0006)`
- **Concise Rule − Full Prose (Effect of Removing Verbosity)**: `NC -0.02pp (p_holm=0.9764)` | `F1 +1.03pp (p_holm=0.0096)` | `P@5 +2.33pp (p_holm=0.0192)`

