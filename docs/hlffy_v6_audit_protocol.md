# H-LFFY v6 Audit Fixes, Upgraded Decision Experiments (E1–E3), and Pivot to Pure-LLM Symbolic Memory (E4–E5)

> **Branch**: `research/hlffy-v6-opt`  
> **Scope**: Methodological hardening, fair baseline stress-testing (E1–E3), and roadmap for clean zero-memory drafts + Pure-LLM memory evaluation (E4–E5). No legacy hash-locked files modified.

---

## 1. Summary of Verified Bugs Fixed

| Issue | Root Cause Found in Code | Fix Applied in `research/hlffy-v6-opt` |
|---|---|---|
| **Gancao & GPU-server Stage-2 (`法`) empty (`fa_principle_nodes = 0`, all cards labeled `发汗解表`)** | `TCMKnowledgeBase.load()` only read `ptm_dir/herb_category/*/*.txt`; `data/gancao_emr/` and remote GPU hosts lacked `herb_category/`, leaving `kb.categories = {}`. `np.argmax(zeros)` returned index `0` (`发汗解表`). Affected Gancao-EMR **and** Qwen-7B PTM-FULL/KECHUAN runs. | Added read-only Chinese Pharmacopoeia reference [kb/herb_pharmacopoeia.json](../kb/herb_pharmacopoeia.json) (1,042 herbs, 97%+ Gancao active coverage), automatic `hydrate_kb_pharmacopoeia()` in [io_utils.py](../src/tcm_evo/dual_skill/io_utils.py), `_build_herb_fa_matrix()` KG fallback, and `_dominant_label()` (zero vectors map to `"未定治法"`). Verified `fa_principle_nodes = 20` and 18 distinct `fa` principles across 195 PTM-FULL cards. |
| **Card mislabeling (`经典方证·杏仁`, mismatched `经典方证·一贯煎`) & Stage-0 fragments** | `parse_formula_names()` did not strip `加/去...` tails or exclude canonical herbs; unverified clusters received `经典方证·`; overlapping substrings survived Stage-0. | Updated `parse_formula_names()`, added textbook formula verification [kb/classic_formulas.json](../kb/classic_formulas.json) (`verified_classic` vs `empirical_variant` vs `unverified_llm_label`), and added C-value maximal-substring pruning in `induce_autonomous_sign_lexicon()`. |
| **Gancao physician alignment Recall mislabeled as F1 + Dual-Consult length inflation** | `eval_gancao_lffy_alignment.py` computed unpenalized bigram Recall under an `F1` header and concatenated `d1 + d2` outputs. | Rewrote [eval_gancao_lffy_alignment.py](../scripts/eval_gancao_lffy_alignment.py) with true Precision/Recall/F1, strict 1-to-1 `single_final` primary parity, `text_key` clustered bootstrap, and Holm-Bonferroni correction. |
| **Asymmetric safety post-filtering & misleading `raw_safety = 100%` on `H-LFFY`** | Only `H-LFFY`/`DP-ASE`/`LoRA` applied safety filtering; `H-LFFY` filtered in-loop before returning, causing post-filter `100%` to be misreported as `raw_safety`. | Applied unified `apply_safety_filter()` across all baselines (shared constraint, **never** a claimed method advantage). Fixed [hlffy.py](../src/tcm_evo/dual_skill/hlffy.py) and [run_hlffy.py](../scripts/run_hlffy.py) to measure true pre-filter `raw_safety` from `trace.safety_blocked` (actual `H-LFFY` pre-filter safety: `97.37%–97.93%`, comparable to Ridge `97.10%`). |
| **Weak GNNs, truncated verbal memory baselines, & hidden RRF in symbolic transfer** | `KDHR` collapsed under sparse symptoms/unweighted pooling; verbal baselines truncated at 160–200 cases; v5 `evaluate_symbolic_card_transfer()` injected external `card.jun_chen`/`empirical_jiajian` RRF voting outside the LLM. | Fixed `KDHR`/`SMGCN`/`SDPR` (lifting `KDHR` on KECHUAN `val` from `29.52%` to `36.91%`), removed `160/200` truncation (`--max_memory_train 0`), added `--val_select` to [train_eval_lora_sft.py](../scripts/train_eval_lora_sft.py), and separated pure-LLM symbolic transfer from auxiliary card-assisted RRF. |
| **Hardcoded constants & overclaimed "Zero-Rule" framing** | Hardcoded `eff_ep_w` and magic constants; "Zero-Rule" wording despite pharmacopoeia/facet priors. | Replaced `eff_ep_w` with train-only twin-isolated OOF calibration, upgraded `W_jj` to IDF weights, added Holm-Bonferroni correction, and reframed accurately as *pharmacopoeia-grounded*. |

---

## 2. Crucible Findings: Hybrid System-1 Ranker vs. Expressive Flat Baselines

> **Data provenance note**:
> - `PTM-FULL test[1000:5001]` (`n=4,001`) was evaluated once at commit `6ca172e` (`runs/v6_blind_ptm_full_test1000_5001/benchmark_report.md`) and must **not** be iterated on further.
> - Upgraded E1–E3 diagnostics below (`runs/v6_decision_e1_e2_e3_v2/decision_report.md`) used **provisional cached v4 rollouts** (whose prompts included accumulated `syndrome_skills` and `playbook` memory) strictly on `KECHUAN val[100:747]` (legacy `blind647` dev slice) and `PTM-FULL dev1000` (`train[2000:3000]`, `text_key`-isolated). Even BEFORE removing that prompt-memory confound, **strong expressive flat baselines completely eliminated every numerical advantage of the hybrid System-1 ranker**:

### Summary of Upgraded E1–E3 Stress Test (`runs/v6_decision_e1_e2_e3_v2/decision_report.md`)
1. **Large-`N` In-Domain Peak `P@5` (`PTM-FULL test[1000:5001]`, `n=4,001`)**:
   - `H-LFFY_1Call` (`36.38%`, true pre-filter safety `97.93%`) is **statistically tied** with `TFIDF_Ridge_Plus_LLMDraft` (`36.47%`, `Δ=-0.09pp, p_holm=1.0000`).
2. **E1 (Head/Tail & Macro-Recall Pareto Frontier with Standard RecSys Popularity Debiasing `s − β·log p_train(h)`)**:
   - Applying 1-line popularity debiasing (`β = 0.01–0.02`) on top of `Residual_Ridge_Stack` **completely matches `H-LFFY`'s operating point** on `P@5`, `Tail P@5`, `Macro_R@5`, `IPS_P@5`, and `Cov@5`:
     - `KECHUAN val[100:747]`: `H-LFFY` (`43.68% P@5`, `9.12% Tail`, `6.94% MacroR@5`, `23.75% IPS_P@5`) vs `PopDebias(ResidRidge_Stack, β=0.02)` (`43.55% P@5`, `9.52% Tail`, `6.87% MacroR@5`, `24.12% IPS_P@5`, `p_holm=1.0000` across all metrics; gap to flat hull `+0.15pp`).
     - `PTM-FULL dev1000`: `H-LFFY` (`33.16% P@5`, `11.10% Tail`, `5.31% MacroR@5`, `19.68% IPS_P@5`) vs `PopDebias(ResidRidge_Stack, β=0.02)` (`32.52% P@5`, `11.48% Tail`, `5.95% MacroR@5`, `19.98% IPS_P@5`, `p_holm=1.0000`; gap to flat hull `+0.29–0.41pp`).
   - **Conclusion**: **Drop the Head/Tail Pareto dominance claim.**
3. **E2 (Small-Sample Learning Curve `N = 100..2000` with `ScoreInterp` & `Residual_Ridge`)**:
   - Earlier `+3.2–4.0pp` gains at `N=100` were an artifact of feature-concatenation Ridge lacking an identity prior for the LLM draft. Once `ScoreInterp_Ridge_LLMDraft` (`(1−λ)·Ridge + λ·LLM`) and `Residual_Ridge` (`β₀·LLM + Ridge(Y − β₀·LLM)`) are included (CV strictly on train):
     - `KECHUAN val[100:747]`, `N=100` (3 windows): `H-LFFY = 35.72%` vs `ScoreInterp = 36.96%` (`-1.24pp`) / `ResidStack = 36.54%`. All `N ∈ [100, 3556]` are statistically tied (`p_holm=1.0000`).
     - `PTM-FULL dev1000`, `N=100` (3 windows): `H-LFFY = 28.93%` vs `ResidStack = 30.02%` (`-1.09pp`) / `ResidText = 29.61%`. All `N ∈ [100, 2000]` are statistically tied (`p_holm >= 0.1465`).
   - **Conclusion**: **Drop the small-sample / cold-start advantage claim.**
4. **E3 (Local Leave-One-Specialty-Out OOD with `ScoreInterp` & `Residual_Ridge`, `n=1,536`)**:
   - Pooled LOSO across `咳喘`, `脾胃`, `头面五官`: `ScoreInterp_Ridge_LLMDraft = 36.11% P@5`, `Residual_Ridge_Stack = 35.95% P@5`, `H-LFFY_1Call = 35.81% P@5` (`Δ = -0.30pp` / `-0.14pp`, `p_holm=0.8551`).
   - **Conclusion**: **Drop the supervised OOD advantage claim** (still verify cleanly on zero-memory Track-1 drafts for completeness).

---

## 3. Definitive Paper Thesis & Next Execution Plan (Steps 2 & 3)

Because expressive flat linear models (`Residual_Ridge_Stack` + `PopDebias`) match the hybrid System-1 ranker on every supervised accuracy axis, the paper's core scientific contribution **must** center on what flat weight matrices fundamentally cannot do:

> **Core Thesis**: *OOF-validated, gated symbolic skill cards as auditable, editable, zero-weight-transferable external memory for frozen LLMs.*
> 1. **Anchor-Hijacking Diagnosis & Orthogonal Dual-Track Consultation** (pure frozen LLM).
> 2. **E4 — Pure-LLM Memory Track (Matched Call Budgets)**: Pure-LLM card consultation (`Zero System-1 ranker`, plus card-distilled weighted candidate lists for LLM reranking) vs `Self_Consistency_2Call`, `Case_RAG`, `MemRL`, and full-stream `ACE` / `Dynamic_Cheatsheet` / `ExpeL`.
> 3. **Zero-Weight Cross-Backbone Symbolic Transfer**: Clean v6 pure-LLM transfer (no external RRF) across LLM families (`DeepSeek → Qwen2.5-7B / HuatuoGPT-o1-8B`).
> 4. **E5 — Causal Faithfulness & Zero-Retraining Editability** + **Clinician Blind Evaluation**: Card deletion/perturbation faithfulness and simulated physician contraindication edits fixing errors without retraining.
> 5. **Hybrid System-1 Upper Bound (Transparent Auxiliary Comparison)**: Honestly report that hybrid System-1+2 matches strong `Residual_Ridge_Stack + PopDebias` on supervised accuracy while providing explicit `理—法—方—药` attribution.

### Step 2: Generate Clean Zero-Memory Track-1 Drafts (Serves Both Clean E1–E3 & E4 Track-1)
Use [generate_zero_memory_drafts.py](../scripts/generate_zero_memory_drafts.py) (zero playbook, zero syndrome skills, zero cards, resumable, transport-safe):
```bash
# PTM-FULL train[0:3000] + val[0:1000] (for clean E1-E3 & E4 val pilot)
python scripts/generate_zero_memory_drafts.py --config configs/hlffy.yaml \
  --split train --start 0 --count 3000 --out runs/v6_zero_mem_d1_ptm_train3000
python scripts/generate_zero_memory_drafts.py --config configs/hlffy.yaml \
  --split val --start 0 --count 1000 --out runs/v6_zero_mem_d1_ptm_val1000

# KECHUAN train[0:3556] + val[100:747]
python scripts/generate_zero_memory_drafts.py --config configs/hlffy_kechuan.yaml \
  --split train --start 0 --count 3556 --out runs/v6_zero_mem_d1_kechuan_train3556
python scripts/generate_zero_memory_drafts.py --config configs/hlffy_kechuan.yaml \
  --split val --start 100 --count 647 --out runs/v6_zero_mem_d1_kechuan_val647

# Re-run clean zero-memory E1-E3 once drafts are ready:
python scripts/run_decision_experiments.py --out runs/v6_decision_e1_e2_e3_clean \
  --kechuan_train_delibs runs/v6_zero_mem_d1_kechuan_train3556 \
  --kechuan_val_delibs runs/v6_zero_mem_d1_kechuan_val647 \
  --full_pool_delibs runs/v6_zero_mem_d1_ptm_train3000 \
  --draft_provenance zero_memory_track1
```

### Step 3: E4 Pure-LLM Pilot on `val` & GPU Blind-Test Reruns (Fresh Untouched Slices Only)
1. **E4 Pilot on `PTM-FULL val[0:300..500]`**: Compare `S0_clean`, `Self_Consistency_2Call`, `Case_RAG`, `MemRL`, `ACE_Playbook`, `Dynamic_Cheatsheet`, `ExpeL`, `Pure-Symbolic 1-Call`, `Pure-Symbolic 2-Call Orthogonal`, and `Card-Distilled Candidate Reranking (2-Call)` at matched call budgets.
2. **E5 Editability & Faithfulness**: Automated card-deletion/perturbation and physician-edit counterfactual test on `val`.
3. **Final One-Shot Blind Tests on GPU Server** (fresh untouched slices only, e.g., `Gancao-EMR test[1000:]` + val-selected `LoRA SFT` + clean pure-LLM cross-backbone transfer).
