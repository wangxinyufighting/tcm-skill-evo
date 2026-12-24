# ArchSkill v3 (S3.1) — SOTA Milestone Snapshot (`2026-12-24`)

- **Milestone Tag**: `sota-archskill-v3-20261224`
- **Branch**: `research/archskill-v3-sota-20261224`
- **Base Commit**: `4dda942` (`ArchSkill v2` — LOO-OSL + EB-DAMR-4 + S1.6 / Route 2 / S2)
- **Frozen Reader LLM**: `workbuddy-ai/deepseek-v4.1-flash` (`temperature=0.0`, zero parameter fine-tuning)
- **Independent 5th-Family Rationale Judge**: `gpt-5.6-luna` (2-call field-separated + length/item/doctor-FE OLS audit)
- **Data Boundary & Discipline**:
  - Canonical `Gancao-EMR test` (5,000 cases) remains strictly frozen (0 accesses).
  - Pre-reveal predictions are atomically written, `fsync`-ed, and SHA-256 verified before any gold label reveal.
  - Legacy protocol-locked files (`configs/default.yaml`, `src/tcmskill/mock.py`) have 0-byte diff against baseline.
  - Offline unit test suite (`tests/test_archskill_v3.py`, `tests/test_s3_1_controls.py`): **43 passed**.

---

## 1. Headline SOTA Results (Isolated Validation Slices, Paired Same-Case)

| Benchmark Slice | Method | Inference Memory / Compression | Avg Tok | NC-F1@15 | F1@15 | P@5 | Key Comparison |
|---|---|---|---:|---:|---:|---:|---|
| **Tier 1: 3 Doctors**<br>($N=1,800$, $n_{\text{val}}=300$) | `Zero-Shot` | 0 | 489 | 23.52% | 34.51% | 46.47% | — |
| | `Casebook-25` | 25 raw cases | 9,600 | 35.84% | 47.60% | 64.80% | — |
| | `Case-RAG-5` | 1,800 raw cases | 2,235 | 39.95% | 49.81% | 63.67% | — |
| | `ExpeL` | Full insight ledger | 3,983 | 41.15% | 51.19% | 69.40% | — |
| | `ArchSkill v2 (S2)` | 51–67 cards (27–35×) | 2,538 | 43.06% | **55.26%** | **71.80%** | Beats `Case-RAG-5` (`+3.12/+5.45/+8.13pp`, Holm sig.) |
| | **`ArchSkill v3 (S3.1)`** | 51–67 cards (27–35×) | ~2,538 | **43.80%** | 54.77% | 71.47% | vs v2: `+0.74/-0.49/-0.33pp` (`NC Holm p=0.655`) |
| **Tier 2: Gancao 10 Doctors**<br>($N=18,000$, $n_{\text{val}}=500$) | `Zero-Shot` | 0 | 528 | 29.38% | 32.85% | 46.92% | — |
| | `Faithful ACE` | Playbook | 4,790 | 27.70% | 31.05% | 46.00% | Degrades below Zero-Shot |
| | `ReasoningBank` | Reflection bank | 1,728 | 30.84% | 33.61% | 46.88% | Plateaus at scale |
| | `Casebook-25` | 25 raw cases | 9,832 | 31.58% | 34.59% | 49.88% | — |
| | `Case-RAG-5` | 18,000 raw cases | 2,405 | 41.04% | 43.42% | 57.24% | Full-history $O(N)$ RAG |
| | `ArchSkill v2 (S2)` | 173 cards (104×) | 2,573 | 40.71% | 43.92% | 57.60% | Compact `TIER2_PARETO_POLICY` |
| | **`ArchSkill v3 (S3.1)`** | **451 cards (40×)** | **2,525** | **42.35%** | **45.51%** | **58.40%** | **vs v2: `+1.64pp NC (p_Holm=0.0088) / +1.59pp F1 (p_Holm=0.0060)`; beats `Case-RAG-5` on all 3 metrics (`+1.31/+2.09/+1.16pp`) with 0 raw cases at inference** |

- **Independent Rationale Judge (`gpt-5.6-luna`)**:
  - Tier 1 (`n=300`): Syndrome `55.07%` (equiv `33.3%`), Treatment `41.81%` (equiv `14.7%`) — matches v2 (`53.70% / 43.02%`) and substantially exceeds `Case-RAG-5` (`48.92% / 12.3%` syndrome equiv).
  - Tier 2 Gancao (`n=500`): Syndrome `51.16%` (equiv `24.6%`), Treatment `40.02%` (equiv `10.6%`) — matches v2 (`51.91% / 39.23%`) and exceeds `Case-RAG-5` (`46.21% / 9.6%`, `34.92% / 5.0%`).
- **Revision Ablation Finding (`s3_1_revision_ablation_report_zh.md`)**:
  - Contemporaneous paired re-test reverting the 24 promoted card revisions showed near-zero independent contribution from online reflection edits (Tier 1 `+0.0367pp`, Tier 2 `+0.0082pp`, `Holm p=1.0`).
  - The validated SOTA gain on Gancao (`+1.64pp NC / +1.59pp F1`) comes primarily from default `PolicyV2` card capacity (`451` vs `173` cards) combined with `EB-DAMR-4 + G1_B_norm_D` routing (`training_lock_s3_0b.json`, SHA-256 `e0bf381bc79e444d69e26486563fad646ed3de749417b6f6518ffefc8c5b38ea`).

---

## 2. Archived Files in This Snapshot

### Core Code & Scripts
- `src/rskill/methods/archskill_v3.py`: Exact 2-player counterfactual Shapley attribution, `SkillGrowthLedger`, `PrefixResidualAdapter` (`G1/G2/G3`), `B_norm` secondary selection, `D` negative-boundary guard, `IncrementalPrefixNodeCache`, and `ExactSubprototypeCache`.
- `src/rskill/s3/archskill_v3_llm.py`: Strict prefix-causal S3.1 real-LLM runner, `seal()` pre-reveal barrier, bounded `RequestPool`, and paired gate implementation.
- `src/rskill/s2/engine.py`: Dynamic concurrency ladder scaling for multi-key OpenCode Go judge pool.
- `scripts/run_scaling_s3_0_zero_api.py`, `scripts/run_scaling_s3_0b_zero_api.py`, `scripts/run_scaling_s3_1_llm.py`: S3.0, S3.0b (5-flow 8-arm training lock), and S3.1 real-LLM entry points.
- `scripts/replay_s3_1_routes.py`, `scripts/compare_s3_1_policies.py`, `scripts/check_s3_1_edits.py`, `scripts/analyze_s3_1_controls.py`: S3.1 routing replay, capacity policy comparison, and paired revision ablation verification scripts.
- `tests/test_archskill_v3.py`, `tests/test_s3_1_controls.py`: Offline deterministic unit tests (`43 passed`).

### Archived Result Reports & Structured Artifacts (`reports/archskill_v3_sota_20261224/`)
- **S3.0 Zero-API Ablation**: `s3_0_report_zh.md`, `s3_0_summary.json`, `s3_0_audit.json`
- **S3.0b Zero-API 5-Flow Training Lock (`G1_B_norm_D`)**: `s3_0b_report_zh.md`, `s3_0b_gate_handoff_zh.md`, `s3_0b_summary.json`, `s3_0b_training_lock.json`, `s3_0b_audit.json`
- **S3.1 Real-LLM Evaluation & Judge**: `s3_1_report_zh.md`, `s3_1_gate_handoff_zh.md`, `s3_1_gate_review_zh.md`, `s3_1_summary.json`, `s3_1_audit.json`, `s3_1_usage.json`
- **S3.1 Revision & Capacity Ablation**: `s3_1_revision_ablation_report_zh.md`, `s3_1_revision_ablation_controls.json`
- Prior `ArchSkill v2` S1.6 / Route 2 / S2 reports remain intact at `reports/s1_6_zero_api_report_zh.md`, `reports/p4_route2_teachability_report.md`, and `reports/s2_scaling_final_report_zh.md`.

---

## 3. Offline Verification Command

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_archskill_v3.py tests/test_s3_1_controls.py
```
