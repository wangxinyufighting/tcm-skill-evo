# ArchSkill v4 (RSME) — SOTA Milestone Snapshot (`2026-12-24`)

- **Milestone Tag**: `sota-archskill-v4-20261224`
- **Branch**: `research/archskill-v4-sota-20261224`
- **Base Milestone**: `sota-archskill-v3-20261224` (`a3f6f67`)
- **Unified Backbone**: **Residual Skill-Manifold Evolution (RSME)** — decouples the shared clinical prior ($\bar{z}_t$) from the differential skill manifold ($\Delta \mathcal{Z}_t$) across a clean 3-step loop:
  1. **Online Lossless Skill Discovery & Counterfactual Growth Ledger**: `LOO-OSL v2A (PolicyV2)` + prefix-causal exact 2-player Shapley credit ledger (human-readable lineage, usage, pos/neg contributions, failure symptom cues, pairwise conflict alerts).
  2. **Centered Dual-Manifold Skill Projection & Orthogonal Residual Pursuit (`CDM-SP + OSP`)**: Replaces 5 legacy v2/v3 modules (`KMeans sub-prototypes`, `EB-DAMR`, `G1 PA residual`, `B_norm`, `D negative boundary`) with 2 closed-form operations and 2 hyperparameters ($\lambda=1.0, \alpha=0.8$), compiled strictly case-free at `<0.2 ms` per query (**1,130× faster than v3**).
  3. **Grounded Tiered Frozen-LLM Synthesis**: Single-call frozen LLM reading Top-2 Markdown cards with calibrated OSP-NNLS composition ratios (`dominant_primary` vs `complementary_dual`), tiered empirical herb priorities ($\ge 70\%$ backbone / $40\text{–}69\%$ adjuncts / $<40\%$ conditional), and concise Skill Growth Ledger highlights.
- **Compliance & Integrity**:
  - Canonical `Gancao-EMR test` (5,000 cases) remains strictly frozen (**0 accesses**).
  - All real-LLM predictions atomically written, `fsync`-ed, and SHA-256 `seal()`-verified prior to label reveal.
  - Legacy protocol-locked files (`configs/default.yaml`, `src/tcmskill/mock.py`) have **0-byte diff**.
  - Offline unit tests (`tests/test_archskill_v4.py`, `tests/test_archskill_v3.py`, `tests/test_s3_1_controls.py`): **48 passed**.

---

## 1. Real Frozen-LLM Headline Results (`DeepSeek-V4.1-Flash`, 0 Fine-Tuning, 0 Raw Cases)

| Benchmark ($N / n_{\text{val}}$) | `S2 Case-RAG-5` | `S2 v2` (`EB-DAMR-4`) | `S3.1 v3` (`G1_B_norm_D`) | `v4_route_only` | **`v4_full`** | `v4_full` vs `v2` (Δ pp / Holm $p$) | `v4_full` vs `Case-RAG-5` (Δ pp / Holm $p$) |
|---|---:|---:|---:|---:|---:|---|---|
| **Tier 1: 3 Doctors** ($1.8\text{K}/300$) | 39.95 / 49.81 / 63.67 | 43.06 / 55.26 / 71.80 | 43.80 / 54.77 / 71.47 | 43.69 / 55.19 / 72.20 | **43.47 / 56.53 / 74.93** | `+0.40 / +1.26 / +3.13` ($p=.614/.0496/.0276$) | **`+3.52 / +6.72 / +11.27`** ($p \le .0024$) |
| **Tier 2: Gancao 10 Doctors** ($18\text{K}/500$, 40×) | 41.04 / 43.42 / 57.24 | 40.71 / 43.92 / 57.60 | 42.35 / 45.51 / 58.40 | 42.71 / 45.64 / 59.72 | **42.82 / 46.57 / 63.68** | **`+2.12 / +2.65 / +6.08`** ($p \le .0008$) | **`+1.79 / +3.15 / +6.44`** ($p \le .0116$) |
| **Tier 2: PTM-Unique** ($15\text{K}/500$, 34×) | 26.78 / 27.62 / 31.04 | 24.95 / 25.70 / 30.28 | — | — | **26.70 / 27.73 / 32.96** | **`+1.75 / +2.03 / +2.68`** ($p \le .0136$) | `-0.08 / +0.11 / +1.92` |

---

## 2. Independent Cross-Family Rationale Judge & Zero-Weight Teachability

- **Independent Cross-Family Judge (`workbuddy-ai/kimi-k3.2-flash`, Moonshot family)** calibrated against sealed `gpt-5.6-luna` on $n=800$ shared `S2 v2` cases:
  - Syndrome: $r = 0.8036$, $\rho = 0.8055$, $\kappa = 0.6100$; Treatment: $r = 0.8445$, $\rho = 0.8429$, $\kappa = 0.6863$.
- **Unseen Syndrome & Treatment Scores (Zero Rationale Supervision During Training)**:
  - Tier 1 ($n=300$): Syndrome **`55.48%` (eq `35.7%`)** vs `Case-RAG-5` `46.20% (23.3%)` (**`+9.28pp`, `p_Holm=0.0008`**) and `S2 v2` `52.00% (33.0%)`; Treatment **`45.93%` (eq `19.7%`)** vs `Case-RAG-5` `37.84% (11.7%)` (**`+8.09pp`, `p_Holm=0.0008`**).
  - Tier 2 Gancao ($n=500$): Syndrome **`51.35%` (eq `28.2%`)** vs `Case-RAG-5` `42.42% (17.0%)` (**`+8.92pp`, `p_Holm=0.0008`**) and `S2 v2` `50.14% (25.4%)`; Treatment **`42.32%` (eq `13.6%`)** vs `Case-RAG-5` `34.81% (8.2%)` (**`+7.51pp`, `p_Holm=0.0008`**).
- **Cross-Family Zero-Weight Teachability (`DeepSeek v4 cards → Frozen Student Models`, Tier 1 $n=300$)**:
  - `workbuddy-ai/kimi-k3.2-flash`: Zero-Shot `22.97 / 34.62 / 45.40` $\to$ `v4_full` **`43.92 / 57.13 / 76.53`** (**`+20.95 / +22.51 / +31.13 pp`**, `p_Holm=0.0006`).
  - `workbuddy-ai/glm-5.4`: Zero-Shot `23.16 / 34.34 / 47.80` $\to$ `v4_full` **`43.42 / 56.09 / 75.67`** (**`+20.26 / +21.75 / +27.87 pp`**, `p_Holm=0.0006`).

---

## 3. Zero-API 5-Stream Monotonic Scaling & Sub-Millisecond Routing

- 5-stream macro gain of `v4 CDM-SP + OSP` over `v2 EB-DAMR-4` on identical cards: **`+1.65pp NC / +1.17pp F1 / +1.56pp P@5` (5/5 streams positive)**.
- Monotonic large-scale growth with zero late-stream degradation:
  - Gancao ($N=500 \to 2\text{K} \to 6\text{K} \to 18\text{K}$): **`23.16 → 33.87 → 41.98 → 44.99`** (latency **`0.197 ms`**).
  - PTM ($N=500 \to 2\text{K} \to 5\text{K} \to 15\text{K}$): **`19.45 → 21.82 → 23.70 → 26.89`** (latency **`0.084 ms`**).

---

## 4. Archived Code & Result Inventory

### Code & Tests
- `src/rskill/methods/archskill_v4.py`: `V4Config`, `CompiledV4Router`, `compile_v4_router`, `ArchSkillV4Stream` (`CDM-SP + OSP + NNLS` + readable growth ledger).
- `src/rskill/s4/archskill_v4_llm.py`: `render_card_markdown_v4`, `build_v4_reader_prompt`.
- `src/rskill/s2/engine.py`: Optional `RSKILL_DIRECT_OPENCODE=1` direct transport toggle.
- `scripts/run_scaling_v4_zero_api.py`, `scripts/run_scaling_v4_llm.py`, `scripts/run_v4_judge_and_transfer.py`.
- `tests/test_archskill_v4.py`.

### Archived Results (`reports/archskill_v4_sota_20261224/`)
- `v4_0_zero_api_report_zh.md`, `v4_0_zero_api_summary.json`
- `v4_1_llm_gancao_tier1_report_zh.md`, `v4_1_llm_gancao_tier1_summary.json`
- `v4_1_llm_ptm_report_zh.md`, `v4_1_llm_ptm_summary.json`
- `v4_2_judge_transfer_report_zh.md`, `v4_2_judge_summary.json`, `v4_2_transfer_summary.json`
- `v4_sample_growth_ledgers_108635.json`, `v4_sample_growth_ledgers_gancao.json`

### Offline Verification Command
```bash
python -B -m pytest -q -p no:cacheprovider tests/test_archskill_v4.py tests/test_archskill_v3.py tests/test_s3_1_controls.py
```
