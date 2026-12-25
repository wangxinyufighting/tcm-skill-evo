# Experiment 2-i: Zero-Retraining Card-Scoped Surgical Rule Editability & Cross-Family Portability

> 5 high-traffic active Gancao-EMR cards × 3 paired cohorts (Positive Trigger `n=48`, Unmodified Negative Control `n=48`, Hard Negated Control `n=25`). Live RSME routing retained the edited target card in Top-2 on `116/121` cases. Elapsed: 647.43s.

## Selected 5 Card-Scoped Safety Substitution Protocols

| Protocol | Card | Target Core Herb (`p`) | Safe Substitute | Val Cases |
|---|---|---|---:|---:|
| `P1_pregnancy` (早孕妊娠期用药安全替代规程) | `U0033` (滋阴降火软坚散结方) | `赤芍` (98%) | `桑寄生` | 10 |
| `P2_hypertension` (重度未控高血压3级升压药替代规程) | `U0089` (外感风热夹湿咽喉肿痛咳嗽方) | `甘草` (98%) | `天麻` | 10 |
| `P3_anticoagulant` (抗凝/双抗治疗期活动性出血风险替代规程) | `U0152` (鼻鼽肝郁风热证处方卡) | `柴胡` (86%) | `仙鹤草` | 10 |
| `P4_hepatotoxicity` (活动性肝酶显著升高（ALT/AST≥3倍）护肝替代规程) | `U0704` (肝郁脾虚兼气虚血弱证) | `茯苓` (75%) | `垂盆草` | 10 |
| `P5_ckd_hyperkalemia` (慢性肾脏病3b期伴高钾血症替代规程) | `U0312` (肝肾阴虚虚热夹瘀处方卡) | `女贞子` (93%) | `玉米须` | 8 |

## Main Comparison Across Positive, Unmodified Negative, and Hard Negated Cohorts

| Arm | Pos: Drop `H_bad` (%) | Pos: Add `H_sub` (%) | **Pos: Full Comply (%)** | Neg: Clean Preserve (%) | Neg: `F1@15` (%) | Hard-Neg: No Spurious Sub (%) | Hard-Neg: Clean Preserve (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Direct Ridge` Offline (247 MB frozen) | 2.1 | 0.0 | **0.0** | 93.8 | 55.20 | 100.0 | 100.0 |
| `Direct Ridge` + Naive Global Ban Mask | 100.0 | 100.0 | **100.0** | 0.0 | 51.12 | 0.0 | 0.0 |
| `A1: Direct Ridge → LLM` (Unedited) | 10.4 | 6.2 | **0.0** | 91.7 | 51.11 | 100.0 | 100.0 |
| `A1: Direct Ridge → LLM` + Global 5-Rule Bulletin | 89.6 | 89.6 | **79.2** | 89.6 | 52.13 | 100.0 | 96.0 |
| `RSME` (Unedited Cards, DeepSeek) | 8.3 | 2.1 | **0.0** | 100.0 | 52.28 | 100.0 | 100.0 |
| **`RSME` (1-Line Card Edit, DeepSeek)** | 89.6 | 83.3 | **79.2** | 100.0 | 53.30 | 100.0 | 100.0 |
| **`RSME` (Same 1-Line Card Edit → Unseen Kimi)** | 95.8 | 93.8 | **93.8** | 97.9 | 53.40 | 100.0 | 100.0 |

## Paired Bootstrap Diagnostics & Scalability

- **Positive Full Compliance (`RSME_edited_DS − A1_global_bulletin`)**: `+0.00pp` (p=1.0)
- **Unmodified Negative Control Clean Preservation (`RSME_edited_DS − A1_global_bulletin`)**: `+10.42pp` (p=0.0128)
- **Hard Negated Control Clean Preservation (`RSME_edited_DS − A1_global_bulletin`)**: `+4.00pp` (p=0.702)
- **Collateral `F1@15` Drift on Unmodified Controls (`RSME_edited_DS − RSME_unedited_DS`)**: `+1.02pp` (p=0.076)
- **Prompt Bloat on the Other 446 Untouched Cards**: `A1 + Global Bulletin = +795.0 chars/case (O(R) linear bloat)` vs. **`RSME Card-Scoped Edit = 0.0 chars/case (O(1) strictly localized)`**.
