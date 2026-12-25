# Experiment 2-ii: Clinic-Scoped & 2-Stage Hierarchical Semantic Routing Under Paraphrase Shift

> Zero retraining, exact frozen skill cards & frozen Direct Ridge models. Elapsed: 428.87s.

## Part A: Gancao-EMR Colloquial Paraphrase Shift (`n=200`, mean 2-gram Jaccard = `0.1137`)

### A1. Symmetric Clinic-Scoped Outpatient Deployment (BOTH Ridge & RSME Receive Clinic `doctor_id`)

| Method | Original EMR (`NC / F1 / P@5`) | Paraphrased Colloquial (`NC / F1 / P@5`) | Shift `Δ` (`NC / F1 / P@5`) |
|---|---:|---:|---:|
| `Clinic-DirectRidge (X→Y)` Offline | 52.12 / 55.12 / 75.30 | 42.21 / 46.26 / 66.40 | `-9.91 / -8.86 / -8.90` |
| `Clinic-RSME (CDM-SP+OSP)` Offline | 48.37 / 51.66 / 71.30 | 43.38 / 47.26 / 65.70 | `-4.98 / -4.40 / -5.60` |
| `Clinic-A1: Direct Ridge → LLM` | 48.95 / 51.87 / 67.10 | 43.37 / 46.97 / 62.60 | `-5.57 / -4.90 / -4.50` |
| **`Clinic-RSME-Semantic (0-Matrix Markdown Cards → LLM)`** | **39.90 / 43.91 / 60.00** | **39.63 / 43.49 / 58.10** | **`-0.27 / -0.41 / -1.90`** |

- **Paraphrased `Clinic-RSME-Semantic − Clinic-A1 Direct Ridge LLM`**: `NC -3.74pp (p_holm=0.0012)` | `F1 -3.48pp (p_holm=0.0012)` | `P@5 -4.50pp (p_holm=0.0248)`
- **Paraphrased `Clinic-RSME-Semantic − Clinic-DirectRidge Offline`**: `NC -2.58pp` | `F1 -2.77pp` | `P@5 -8.30pp`

### A2. Unscoped Zero-Metadata (`doctor_id` Hidden, All 451 Cards): 2-Stage Hierarchical Semantic Routing

- `RSME-HierSem-2Stage` (18 card-only macro-groups → ~70 cards → 2 cards): Orig `30.76 / 35.58 / 47.40` → Para `30.42 / 35.18 / 45.90` (shift `-0.34 / -0.40pp`; vs prior naive flat 451-card catalog `31.15 / 35.86 / 45.30`).

## Part B: DDXPlus Natural Patient-Spoken Paraphrase Shift (`n=200`, mean tok Jaccard = `0.1858`, ZERO Doctor-ID Confounding)

| Method (Trained strictly on structured DDXPlus Q&A 12K) | Original Q&A (`DDF1 / Tail / P@5`) | Patient-Spoken Narrative (`DDF1 / Tail / P@5`) | Shift `Δ` (`DDF1 / Tail / P@5`) |
|---|---:|---:|---:|
| `Direct Ridge (X→Y)` Offline | 66.37 / 54.80 / 81.30 | 58.98 / 55.35 / 72.70 | `-7.40 / +0.55 / -8.60` |
| `Direct Ridge (X→Z)` Offline | 65.73 / 64.14 / 80.10 | 59.06 / 57.20 / 72.70 | — |
| `A1: Direct Ridge → LLM` | 58.42 / 56.91 / 72.00 | 54.91 / 52.69 / 67.80 | `-3.51 / -4.22 / -4.20` |
| `RSME-TFIDF (CDM-SP+OSP + 173 Cards → LLM)` | 67.44 / 67.49 / 72.20 | 58.92 / 59.95 / 62.70 | `-8.52 / -7.54 / -9.50` |
| **`RSME-HierSem-2Stage (0-Matrix 173 Cards → LLM)`** | **53.56 / 54.38 / 58.70** | **54.93 / 56.48 / 59.60** | **`+1.37 / +2.10 / +0.90`** |

- **Spoken Paraphrase `RSME-HierSem-2Stage − A1 Direct Ridge LLM`**: `DDF1 +0.02pp (p_holm=0.990802)` | `Tail-F1 +3.79pp (p_holm=0.285542)` | `P@5 -8.20pp (p_holm=0.0006)`
- **Spoken Paraphrase `RSME-HierSem-2Stage − Direct Ridge (X→Y) Offline`**: `DDF1 -4.05pp (p_holm=0.137972)` | `Tail-F1 +1.13pp (p_holm=0.689462)` | `P@5 -13.10pp (p_holm=0.0006)`
