# ArchSkill v4 (RSME) — Full Camera-Ready SOTA Milestone (`2026-12-24`)

- **Milestone Tag**: `sota-archskill-v4-full-20261224` (extends `sota-archskill-v4-20261224` @ `18b892c`)
- **Branch**: `research/archskill-v4-sota-20261224`
- **Base Milestone**: `sota-archskill-v3-20261224` (`a3f6f67`)
- **Unified Technical Backbone**: **Residual Skill-Manifold Evolution (RSME)** — decouples the shared domain prior ($\bar{z}_t$) from the differential skill manifold ($\Delta \mathcal{Z}_t$) across a clean 3-stage loop (2 routing hyperparameters $\lambda=1.0, \alpha=0.8$, zero domain hacks, zero raw cases retained at inference):
  1. **Online Lossless Skill Discovery & Counterfactual Growth Ledger**: `LOO-OSL v2A (PolicyV2)` + prefix-causal exact 2-player Shapley credit ledger (human-readable lineage, usage, pos/neg contributions, failure symptom cues, pairwise conflict alerts).
  2. **Centered Dual-Manifold Skill Projection & Orthogonal Residual Pursuit (`CDM-SP + OSP`)**: Replaces 5 legacy v2/v3 modules (`KMeans sub-prototypes`, `EB-DAMR`, `G1 PA residual`, `B_norm`, `D negative boundary`) with 2 closed-form operators compiled strictly case-free at `<0.2 ms` per query (**1,130× faster than v3**).
  3. **Grounded Tiered Frozen-LLM Synthesis**: Single-call frozen LLM reading Top-2 human-readable Markdown Skill Cards with calibrated OSP-NNLS composition ratios (`dominant_primary` vs `complementary_dual`), tiered empirical priorities ($\ge 70\%$ core / $40\text{–}69\%$ adjuncts / $<40\%$ conditional), differential boundaries, and concise Growth Ledger alerts.
- **Compliance & Integrity**:
  - One-shot canonical `Gancao-EMR test` blind evaluation executed strictly on locked `sota-archskill-v4-20261224` (`18b892c`) after pre-reveal atomic `seal()` + SHA-256 verification (0 tuning on test).
  - Legacy protocol-locked files (`configs/default.yaml`, `src/tcmskill/mock.py`) have **0-byte diff**.
  - Offline unit test suite (`test_general_rsme.py`, `test_archskill_v4.py`, `test_archskill_v3.py`, `test_s3_1_controls.py`): **52 passed**.

---

## 1. One-Shot Canonical Blind Test (`Gancao-EMR test`, First-Ever Read)

### 1.1 Full 5,000-Case Blind Test (Zero-API Routing, `C=451` Cards = 40× Compression, `p50=0.117 ms`)
- **`ArchSkill v4 (CDM-SP + OSP)`**: **`44.07% NC-F1@15 / 47.40% F1@15 / 66.03% P@5`**
  - vs `ArchSkill v2 (EB-DAMR-4)` (`42.89 / 46.41 / 63.29`): **`+1.18 / +0.99 / +2.74 pp`** (all `p_holm = 0.0006`).
  - vs `ArchSkill v4 Top-2 (no OSP)` (`44.07 / 47.34 / 65.07`): OSP independently adds `+0.96pp P@5`.
  - Beats full-18K-case `Case-RAG-5` vote (`64.72% P@5`) by `+1.31pp` while storing 0 raw cases.

### 1.2 Stratified 1,000-Case Blind Test (Real Frozen `DeepSeek-V4.1-Flash` + Independent `kimi-k3.2-flash` Judge)

| Method | Inference Memory | NC-F1@15 | F1@15 | P@5 | Syndrome (Eq.%) | Treatment (Eq.%) | `v4` Gain (Δ pp / Holm $p$) |
|---|---|---:|---:|---:|---:|---:|---|
| Zero-Shot LLM | 0 | 29.98 | 33.30 | 46.26 | 40.96 (17.7) | 32.56 (7.4) | `+12.92 / +12.95 / +15.22` ($p=.0006$) |
| Case-RAG-5 | 18,000 raw cases | 40.68 | 42.87 | 57.16 | 40.35 (16.1) | 33.55 (8.1) | **`+2.23 / +3.39 / +4.32`** ($p=.0006$) |
| ArchSkill v2 (`EB-DAMR-4`) | 451 cards (40×) | 42.14 | 44.81 | 57.84 | 49.12 (26.6) | 41.45 (13.3) | **`+0.77 / +1.45 / +3.64`** ($p=.044/.0008/.0006$) |
| **ArchSkill v4 (RSME)** | **451 cards (40×, 0 raw)** | **42.90** | **46.26** | **61.48** | **49.98 (27.3)** | **42.18 (14.2)** | **10/10 docs F1 vs v2 ($p=.0020$)** |

- **Unseen Rationale Alignment (0 Syndrome/Treatment labels seen in training)**: `v4` beats `Case-RAG-5` by **`+9.63pp` Syndrome / `+8.64pp` Treatment** (`p_holm = 0.0008`); survives strict OLS length control (**`+5.20pp, p=0.030` / `+6.96pp, p=0.0013`**).

---

## 2. Cross-Domain, Cross-Lingual Generalization (3 External Benchmarks, Zero Domain Hacks, Same $\lambda=1.0, \alpha=0.8$)

Evaluated on three completely independent English benchmarks from high-stakes non-TCM domains against 6 published baselines (`DeepSeek-V4.1-Flash`, $n=300$ held-out official test each, strict pre-reveal `seal()`):

1. **`FiNER-139` (`stalaei/finer_FinLoRA`, US-GAAP Financial XBRL, 139 tags — primary domain benchmark of `ACE`, ICLR 2026)**:
   - Zero-API Monotonic Scaling ($N=500 \to 2\text{K} \to 6\text{K} \to 12\text{K}$, 140 cards = **85.7× compression**): `22.10% → 49.30% → 59.60% → 64.90% Acc@1` (`Recall@2 = 80.50%`), beating `v2` (`55.90%`, `+9.00pp`), `Case-RAG-5` (`44.40%`, `+20.50pp`), and `kNN-10` (`46.10%`, `+18.80pp`).
   - **Real Frozen-LLM 7-Arm (`Pass@1 Acc / Recall@2`)**: **`ArchSkill v4` #1 OVERALL (`84.00% / 88.33%`)** vs `Case-RAG-5` (`83.67%`, 12K raw), `ExpeL` (`82.67%`, 12K raw), `ArchSkill v2` (`80.67%`, `+3.33pp`), **`Faithful ACE` (`80.33%`, `+3.67pp`, 33% fewer training LLM calls while digesting 75× more data!)**, `Zero-Shot` (`77.33%`, `+6.67pp, p_holm=0.0090`), `ReasoningBank` (`76.33%`, `+7.67pp, p_holm=0.0036`).
2. **`LexGLUE: EUR-LEX` (ACL 2022, EU Statutory Law, 100 EuroVoc multi-label concepts)**:
   - Zero-API Monotonic Scaling ($N=500 \to 2\text{K} \to 6\text{K} \to 12\text{K}$, 355 cards = **33.8× compression**): `44.74% → 48.96% → 56.73% → 60.77% Micro-F1` (`Tail-F1 = 60.50%`), beating `v4 Top-2` (`59.25%`, `+1.52pp` OSP), `v2` (`56.69%`, `+4.08pp`), `Case-RAG-5` (`58.25%`, `+2.52pp`), and `kNN-10` (`58.02%`, `+2.75pp`).
   - **Real Frozen-LLM 7-Arm (`Micro-F1 / Sample-F1 / Tail-F1`)**: **`ArchSkill v4` (`62.57% / 62.22% / 60.61%`, 0 raw statutes)** crushes all case-free methods — `Zero-Shot` (`37.81%`, `+24.64pp, p=.0012`), `ReasoningBank` (`45.34%`, `+16.63pp, p=.0012`), `Faithful ACE` (`47.35%`, `+14.73pp, p=.0012`), `ArchSkill v2` (`57.97%`, `+5.17pp, p=.0012`) — significantly beats full-12K `Case-RAG-5` (`60.91% / 60.02% / 58.37%`, `+2.20pp Sample-F1, p=.0460`), and statistically matches full-12K `ExpeL` (`63.72% / 63.49%`, `p_holm=0.1530`) with 0 raw statutes stored and 23% shorter prompts.
3. **`DDXPlus` (NeurIPS 2022 Datasets & Benchmarks, English Western Clinical Differential Diagnosis, 49 Pathologies, Multi-Label DDX Set)**:
   - Zero-API Monotonic Scaling ($N=500 \to 2\text{K} \to 6\text{K} \to 12\text{K}$, 173 cards = **69.4× compression**): `61.95% → 64.86% → 66.71% → 67.07% Micro-F1` (`Tail-F1: 51.18% → 60.76%`), beating `v2` on 4/4 checkpoints (`+3.22pp` at 12K) and `OSP > Top-2` on 4/4 checkpoints.
   - **Real Frozen-LLM 7-Arm (`DDF1/Sample-F1 / Tail-F1 / P@5`)**: **`ArchSkill v4` #1 OVERALL (`68.13% / 67.66% / 72.73%`, 0 raw patients)** — beats `Zero-Shot` (`41.32%`, `+26.81pp, p=.0012`), `Faithful ACE` (`42.82%`, `+25.31pp, p=.0012`), `ReasoningBank` (`43.63%`, `+24.50pp, p=.0012`), `ArchSkill v2` (`64.25%`, `+3.88pp, p=.0012`), `Case-RAG-5` (`65.23%`, `+2.90pp, p=.0368`), AND full-12K `ExpeL` (`66.76% / 64.40% / 69.33%`, `+1.37pp DDF1 / +3.26pp Tail-F1 / +3.40pp P@5`).

- **2024–2026 Literature Novelty & Collision Audit**: `reports/archskill_v4_sota_20261224/novelty_collision_audit_2026.md`.

---

## 3. Cross-Family Zero-Weight Teachability + Pure-Text Card-Only Ablation (Tier 1, $n=300$)

| Frozen Student Family | Zero-Shot | v4 Pure-Text Card-Only (0 router) | **v4 Full (Cards + CDM-SP+OSP)** |
|---|---:|---:|---:|
| `kimi-k3.2-flash` (Moonshot) | 22.97 / 34.62 / 45.40 | **35.47 / 50.38 / 67.27** (`+12.50/+15.76/+21.87`, $p=.0006$) | **43.92 / 57.13 / 76.53** (`+20.95/+22.51/+31.13`) |
| `glm-5.4` (Zhipu) | 23.16 / 34.34 / 47.80 | **35.67 / 49.87 / 66.00** (`+12.52/+15.53/+18.20`, $p=.0006$) | **43.42 / 56.09 / 75.67** (`+20.26/+21.75/+27.87`) |

---

## 4. Validation Benchmarks & Zero-API 5-Stream Monotonic Scaling (TCM)

| Validation Benchmark ($N / n_{\text{val}}$) | `Case-RAG-5` | `v2 (EB-DAMR-4)` | `v3 (G1_B_norm_D)` | **`v4_full (RSME)`** | `v4` vs `v2` (Δ pp / Holm $p$) |
|---|---:|---:|---:|---:|---|
| **Tier 1: 3 Doctors** ($1.8\text{K}/300$) | 39.95 / 49.81 / 63.67 | 43.06 / 55.26 / 71.80 | 43.80 / 54.77 / 71.47 | **43.47 / 56.53 / 74.93** | `+0.40 / +1.26 / +3.13` ($p=.0496/.0276$) |
| **Tier 2: Gancao 10 Doctors** ($18\text{K}/500$) | 41.04 / 43.42 / 57.24 | 40.71 / 43.92 / 57.60 | 42.35 / 45.51 / 58.40 | **42.82 / 46.57 / 63.68** | **`+2.12 / +2.65 / +6.08`** ($p \le .0008$) |
| **Tier 2: PTM-Unique** ($15\text{K}/500$) | 26.78 / 27.62 / 31.04 | 24.95 / 25.70 / 30.28 | — | **26.70 / 27.73 / 32.96** | **`+1.75 / +2.03 / +2.68`** ($p \le .0136$) |

---

## 5. Archived Code, Paper Artifacts & Verification

### Code & Tests
- `src/rskill/methods/archskill_v4.py`, `src/rskill/s4/archskill_v4_llm.py`
- `src/rskill/s4/general_rsme.py`, `src/rskill/s4/general_baselines.py` (domain-agnostic RSME & faithful ACE/ExpeL/ReasoningBank)
- `scripts/run_scaling_v4_zero_api.py`, `scripts/run_scaling_v4_llm.py`, `scripts/run_v4_judge_and_transfer.py`, `scripts/run_v4_puretext_transfer.py`, `scripts/run_v4_final_blind_test.py`, `scripts/run_v4_generalization.py`, `scripts/generate_v4_paper_artifacts.py`
- `tests/test_archskill_v4.py`, `tests/test_general_rsme.py`

### Camera-Ready Figures & LaTeX Tables (`reports/archskill_v4_sota_20261224/paper_artifacts/`)
- `fig1_scaling_monotonicity.{pdf,png}`
- `fig2_blind_test_main.{pdf,png}`
- `fig3_cross_family_teachability.{pdf,png}`
- `fig4_generalization.{pdf,png}`
- `tables_v4_paper.tex`

### Offline Verification Command
```bash
python -B -m pytest -q -p no:cacheprovider tests/test_v4_diagnostics.py tests/test_general_rsme.py tests/test_archskill_v4.py tests/test_archskill_v3.py tests/test_s3_1_controls.py
```

---

## 6. High-ROI Reviewer Diagnostic Suite (`v4_5_reviewer_diagnostics`)

1. **Direct Supervised TF-IDF Ridge vs. RSME Offline Routing (`1.1`)**:
   - Beats `Direct Ridge (X→Z)` on TCM `F1@15` & `P@5` across all 3 evaluations (`Gancao val +3.04pp P@5`, `Gancao test +2.76pp P@5`, `PTM +2.05pp P@5`, $p_{\text{holm}}=0.0006$); matches `Direct Ridge (X→Z/Y)` on `FiNER-139` (`64.90 vs 65.40%`, `p_holm=0.254`); beats `Direct Ridge (X→Y)` on long-tail `Tail-F1` in `EUR-LEX` (`+1.08pp`) and `DDXPlus` (`+4.62pp`, $p_{\text{holm}}=0.0006$).
2. **Direct Shared-Prior Collapse Geometry & Decoupled $\alpha$ Sweep (`1.2`)**:
   - Centering collapses raw inter-card cosine floors (`+0.112–0.204` $\to$ `-0.001–+0.006`) across all 4 multi-label benchmarks (`||z_bar||/||delta_c|| = 0.37–0.56`), while single-label `FiNER-139` acts as a natural negative control (`0.12`, `0.001 → 0.000`).
   - Decoupled sweep (`alpha=0 naive` vs `alpha=0 NNLS` vs `alpha=0.8/1.0 NNLS`; `test 5K` strictly locked at $\alpha=0.8$) shows an inverted-U peak at locked $\alpha=0.8$ for `Orphan Tail Rescue by c2` (`Gancao 16.7%→22.1%→21.5%`, `EUR-LEX 26.4%→34.1%→33.3%`, `DDXPlus 25.5%→34.5%→33.8%`), cutting 50/50 weight collapse (`96.2%→33.0%`) and pair Jaccard redundancy (`0.470→0.280`).
3. **Multi-Seed Continuous Scaling Without Intermediate Flush (`1.3`)**:
   - Pure continuous streaming (`manual_flushes=0`, 3 symmetric seeds `42, 43, 44`): **15/15 trajectories strictly monotone**, 100% member conservation, tight cross-seed std (`0.08–0.57pp`): `Gancao 44.87±0.22%`, `PTM 27.20±0.08%`, `FiNER 64.70±0.28%`, `EUR-LEX 58.97±0.57%`, `DDXPlus 67.31±0.16%`.
4. **Lifecycle Cost, Byte Ledger & 4-Stage End-to-End Latency (`1.4`)**:
   - Separates object compression (`33.8–85.7×`, 0 raw cases) from exact serialized bytes: portable Markdown cards are `0.24–1.40 MB` (`0.08–0.37 MB` gz); full RSME f16+gz is smaller than `Case-RAG` on `DDXPlus` (`0.45 vs 6.37 MB`) and `EUR-LEX` (`44.95 vs 117.27 MB` raw) and `2.65×` smaller than `Direct Ridge` on `Gancao` (`93.3 vs 246.7 MB` f32).
   - 4-stage latency on `Gancao-EMR`: TF-IDF `0.367 ms` + Router `0.217 ms` + Prompt `0.382 ms` = **`0.996 ms` p50 CPU (`0.026%`)** vs strictly uncached live Stage-4 LLM **`3,829.8 ms` p50** (`mean 5,041.9 ms`, `n=20`, `0` cache hits).
5. **7-Arm Same-451-Card Frozen-LLM Factorial Ablation + Cross-Family OLS Judge (`2`)**:
   - On `Gancao-EMR val n=500` (identical 451 PolicyV2 cards across `A0/A2–A6`): `A6 Full RSME` achieves **#1 `P@5 = 64.64%`** (`+2.80pp` vs `A0 Uncentered 451`, $p=0.0036$; `+4.04pp` vs `A2 Top-1`, $p=0.0006$; `+3.04pp` vs `A3 Top-2 α=0`, $p=0.0012$; `+4.20pp` vs `A4 OSP 50/50`, $p=0.0006$; `+2.56pp` vs `A5 OSP NNLS flat`, $p=0.0012$; `+1.48pp` vs `A1 Direct Ridge 247 MB`), revealing clear synergy between OSP, NNLS calibration, and Grounded Tiered Synthesis (+Ledger).
6. **Stratified 50-Case Reference-Guided Double-Blind Clinical Audit Packet (`3`)**:
   - 50 cases stratified across 10 doctors (5/doc) & 5 judge-agreement strata (`10/15/10/10/5`), randomized A/B blinding (`27/23`), zero leakage verified by unit test, paired with Horvitz-Thompson IPW + multi-physician IAA scoring script (`scripts/score_v4_clinical_audit.py`).
- **Artifacts**: `reviewer_diagnostics/{cpu_diagnostics,multiseed_noflush,report_factorial_ablation}.md`, `paper_artifacts/fig5_reviewer_diagnostics.{pdf,png}`, `paper_artifacts/tables_v4_reviewer_diagnostics.tex`.
