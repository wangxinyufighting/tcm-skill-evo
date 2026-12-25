# Tier-2 Optional Bonus: EUR-LEX Supervised Case-Free DEPL-Style Baseline (`n=300` Official Test)

> Identical `N=12,000` EUR-LEX training stream & `n=300` official test split. 100 supervised editable EuroVoc label protocols + 100 unit train centroids induced strictly from train (`39.1 MB`, 0 raw docs retained at inference). Elapsed: 206.88s.

| Arm | Supervision & Case-Free Structure | Micro-F1 (%) | Sample-F1 (%) | Tail-F1 (%) | P@5 (%) |
|---|---|---:|---:|---:|---:|
| `zero_shot` | 0 train (catalog only) | 37.81 | 37.58 | 37.49 | 34.13 |
| `zero_train_label_desc_llm` | 0 train (100 zero-train EuroVoc defs) | 35.13 | 35.23 | 35.94 | 32.53 |
| `faithful_ace` | 12K stream (50 flat bullets) | 47.35 | 47.49 | 49.07 | 45.00 |
| `depl_supervised_proto_offline` | 12K train (100 per-label centroids Top-5) | 47.09 | 47.11 | 47.98 | 46.67 |
| **`depl_supervised_desc_llm`** | 12K train (100 supervised editable protocols, text-retrieved) | **41.75** | **41.38** | **43.76** | **40.80** |
| **`depl_supervised_proto_llm`** | 12K train (100 supervised centroids + editable protocols) | **53.13** | **52.51** | **52.11** | **51.07** |
| `case_rag_5` | 12K raw documents (NOT case-free) | 60.91 | 60.02 | 58.37 | 57.33 |
| `direct_ridge_llm` | 12K train (78 MB Ridge matrix) | 62.20 | 61.69 | 62.28 | 61.07 |
| **`archskill_v4`** | **12K train (355 compositional multi-label skill cards)** | **62.57** | **62.22** | **60.61** | **57.40** |

- **`ArchSkill v4 (RSME)` − `DEPL Supervised Text-Retrieved`**: `Sample-F1 +20.85pp [+18.32, +23.41] (p_holm=0.0006)` | `Tail-F1 +16.85pp (p_holm=0.0006)` | `P@5 +16.60pp (p_holm=0.0006)`
- **`ArchSkill v4 (RSME)` − `DEPL Supervised Prototype-Retrieved`**: `Sample-F1 +9.71pp [+7.69, +11.75] (p_holm=0.0006)` | `Tail-F1 +8.50pp (p_holm=0.0006)` | `P@5 +6.33pp (p_holm=0.0006)`
