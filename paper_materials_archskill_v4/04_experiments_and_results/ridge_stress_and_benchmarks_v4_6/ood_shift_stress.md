# Real-World OOD Stress Tests: Colloquial Paraphrase, Cross-Corpus & Unseen-Doctor Shift

> Zero retraining, zero domain hacks, exact frozen Gancao 18K Ridge ($P_Y$, 247 MB) vs. exact frozen 451 RSME Markdown Skill Cards (1.40 MB). Elapsed: 971.2s.

## 2A. Colloquial / Synonym Paraphrase Shift (`Gancao-EMR val n=200`, mean 2-gram Jaccard = `0.114`)

| Method | Original EMR (`NC / F1 / P@5`) | Paraphrased Colloquial (`NC / F1 / P@5`) | Degradation `Δ_shift` (`NC / F1 / P@5`) |
|---|---:|---:|---:|
| `Direct Ridge (X→Y)` Offline | 45.27 / 48.79 / 69.00 | 30.37 / 35.80 / 51.40 | `-14.90 / -12.99 / -17.60` |
| `A1: Direct Ridge → LLM` | 43.35 / 47.09 / 62.40 | 34.55 / 39.34 / 56.40 | `-8.80 / -7.75 / -6.00` |
| `RSME (TF-IDF CDM-SP + 451 Cards → LLM)` | 42.62 / 46.29 / 63.60 | 34.37 / 38.19 / 48.80 | `-8.25 / -8.10 / -14.80` |
| **`RSME-Semantic (0-Matrix Semantic Catalog + Same 451 Cards → LLM)`** | **31.02 / 35.91 / 48.70** | **31.15 / 35.86 / 45.30** | **`+0.13 / -0.04 / -3.40`** |

- **Paraphrased `RSME-Semantic − A1 Direct Ridge LLM`**: `NC -3.40pp (p_holm=0.0012)` | `F1 -3.47pp (p_holm=0.0008)` | `P@5 -11.10pp (p_holm=0.0006)`
- **Paraphrased `RSME-TFIDF − A1 Direct Ridge LLM`**: `NC -0.17pp` | `F1 -1.14pp` | `P@5 -7.60pp (p_holm=0.0006)`

## 2B. Cross-Corpus Zero-Shot Shift (`Train Gancao-EMR 18K → Test PTM-Unique val n=200`)

| Method (Trained strictly on Gancao-EMR 18K) | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) |
|---|---:|---:|---:|
| `Direct Ridge (X→Y)` Offline | 13.79 | 16.23 | 21.70 |
| `RSME (CDM-SP+OSP)` Offline | 11.58 | 14.02 | 17.90 |
| `Zero-Shot LLM` (no Gancao memory) | 22.10 | 23.78 | 25.90 |
| `A1: Direct Ridge → LLM` | 17.42 | 19.61 | 25.50 |
| `RSME (TF-IDF CDM-SP + 451 Cards → LLM)` | 14.56 | 16.69 | 18.00 |
| **`RSME-Semantic (0-Matrix Semantic Catalog + 451 Cards → LLM)`** | **14.57** | **16.60** | **17.70** |

- **`RSME-Semantic − A1 Direct Ridge LLM` on PTM**: `NC -2.84pp (p=0.0006)` | `F1 -3.02pp (p=0.0006)` | `P@5 -7.80pp (p=0.0006)`

## 2C. Leave-3-Doctors-Out Offline (`Train 7 Gancao Docs → Test 3 Unseen Docs, n=600`)

- `RSME (CDM-SP+OSP)` (383 cards): `22.53 / 27.17 / 42.30`
- `Direct Ridge (X→Z)`: `25.73 / 28.96 / 40.90` (RSME − Ridge Z: `NC -3.19 / F1 -1.80 / P@5 +1.40`)
- `Direct Ridge (X→Y)`: `26.08 / 31.64 / 49.27`
