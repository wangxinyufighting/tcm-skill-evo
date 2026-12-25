# Batch 2a Targeted LLM Rebuttal Experiments: III.2 (Rule Editability Strengthening) & III.3 (EUR-LEX Label-Desc)

> Elapsed: 1168.58s. All predictions atomically `seal()`-ed before evaluation.

## III.2 Surgical Rule Editability: `A1 + Locally Routed Bulletin` & Secondary-Card (`c2`) Negative Cohort (`n=20`)

| Arm | Pos: Full Comply % `[95% CI]` | Neg: Clean Preserve % `[95% CI]` | Hard-Neg: Clean Preserve % `[95% CI]` | **`c2` Secondary-Hit Neg: No Spurious Sub % `[95% CI]`** | **`c2` Neg `F1@15` %** |
|---|---:|---:|---:|---:|---:|
| `A1` + Global 5-Rule Bulletin | 79.2 `[66.7, 89.6]` | 89.6 `[81.2, 97.9]` | 96.0 `[88.0, 100.0]` | 100.0 `[100.0, 100.0]` | 56.86 |
| **`A1` + Locally Routed Single-Rule Bulletin** | 83.3 `[72.9, 93.8]` | 91.7 `[83.3, 97.9]` | 100.0 `[100.0, 100.0]` | 100.0 `[100.0, 100.0]` | 55.32 |
| `RSME` (Unedited Cards, DeepSeek) | 0.0 `[0.0, 0.0]` | 100.0 `[100.0, 100.0]` | 100.0 `[100.0, 100.0]` | 100.0 `[100.0, 100.0]` | 58.66 |
| **`RSME` (1-Line Card Edit, DeepSeek)** | 79.2 `[66.7, 89.6]` | 100.0 `[100.0, 100.0]` | 100.0 `[100.0, 100.0]` | 100.0 `[100.0, 100.0]` | 56.37 |
| **`RSME` (Same 1-Line Card Edit → Unseen Kimi)** | 93.8 `[85.4, 100.0]` | 97.9 `[93.8, 100.0]` | 100.0 `[100.0, 100.0]` | 100.0 `[100.0, 100.0]` | 58.80 |

- **Pos Full Compliance (`RSME_DS − A1_local`)**: `-4.17pp` (p=0.6712)
- **Pos Full Compliance (`RSME_Kimi − A1_local`)**: `+10.42pp` (p=0.104)
- **Neg Clean Preservation (`RSME_DS − A1_local`)**: `+8.33pp` (p=0.0332)
- **`c2` Secondary-Hit Neg `F1@15` Drift (`RSME_edit_DS − RSME_unedited_DS`)**: `-2.29pp` (p=0.1176)

## III.3 EUR-LEX Case-Free Zero-Train Label-Description Retriever (`n=300` Official Test)

| Arm | Case-Free? | Micro-F1 (%) | Sample-F1 (%) | Tail-F1 (%) | P@5 (%) |
|---|---|---:|---:|---:|---:|
| `zero_shot` | Yes (0 train) | 37.81 | 37.58 | 37.49 | 34.13 |
| `zero_train_label_desc_llm` | **Yes (0 train, 100 EuroVoc defs)** | 35.13 | 35.23 | 35.94 | 32.53 |
| `reasoning_bank` | Yes (160 items) | 45.34 | 45.59 | 45.68 | 44.00 |
| `faithful_ace` | Yes (50 bullets) | 47.35 | 47.49 | 49.07 | 45.00 |
| `archskill_v2` | Yes (355 cards) | 57.97 | 57.05 | 55.63 | 54.80 |
| `case_rag_5` | No (12K raw) | 60.91 | 60.02 | 58.37 | 57.33 |
| `direct_ridge_llm` | Yes (78 MB matrix) | 62.20 | 61.69 | 62.28 | 61.07 |
| `archskill_v4` | **Yes (355 cards, RSME)** | 62.57 | 62.22 | 60.61 | 57.40 |

- **`ArchSkill v4 (RSME) − Zero-Train Label-Desc Retriever`**: `Sample-F1 +26.99pp [+24.32, +29.62] (p_holm=0.0006)` | `Tail-F1 +24.67pp (p_holm=0.0006)` | `P@5 +24.87pp (p_holm=0.0006)`.
