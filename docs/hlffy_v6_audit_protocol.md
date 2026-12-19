# H-LFFY v6 Audit Fixes, Fair Baselines, and Frozen Evaluation Protocol

> **Branch**: `research/hlffy-v6-opt`  
> **Scope**: Engineering and methodological hardening prior to frozen one-shot blind-test reruns (no legacy hash-locked files modified).

---

## 1. Summary of Verified Bugs Fixed

| Issue | Root Cause Found in Code | Fix Applied in `research/hlffy-v6-opt` |
|---|---|---|
| **Gancao & GPU-server Stage-2 (`法`) empty (`fa_principle_nodes = 0`, all cards labeled `发汗解表`)** | `TCMKnowledgeBase.load()` only read `ptm_dir/herb_category/*/*.txt`; `data/gancao_emr/` and remote GPU hosts lacked `herb_category/`, leaving `kb.categories = {}`. `y_fa` became all zeros and `np.argmax(zeros)` returned index `0` (`发汗解表`). Affected Gancao-EMR **and** Qwen-7B PTM-FULL/KECHUAN runs. | Added read-only Chinese Pharmacopoeia reference [kb/herb_pharmacopoeia.json](../kb/herb_pharmacopoeia.json) (case-independent, 1,042 herbs, 97%+ Gancao active coverage via safe prefix normalization), automatic `hydrate_kb_pharmacopoeia()` in [io_utils.py](../src/tcm_evo/dual_skill/io_utils.py), `_build_herb_fa_matrix()` KG fallback, and `_dominant_label()` (never defaults all-zero vectors to index `0`). Verified `fa_principle_nodes = 20` even from an empty `kb.categories`. |
| **Card mislabeling (`经典方证·杏仁`, `经典方证·半夏`, herb-mismatched `经典方证·一贯煎`)** | `parse_formula_names()` split on `、` without stripping `加...` tails or excluding canonical herbs; `fm_buckets` unconditionally prepended `经典方证·` to unverified pre-reveal LLM formula guesses. | Updated `parse_formula_names()` to strip modification clauses, require valid TCM dosage-form suffixes, and exclude canonical herbs. Added read-only textbook reference [kb/classic_formulas.json](../kb/classic_formulas.json) (~145 formulas) to audit empirical cluster overlap (`verified_classic` $\rightarrow$ `经典方证·*`; mismatched $\rightarrow$ `经验类方·*化裁(...)`; unknown $\rightarrow$ `经验方簇·*`). |
| **Stage-0 truncated n-gram fragments (`惊风抽`, `乳房轻`, `晕轻度着`)** | Overlapping 2..3-char substrings of 4-char clinical phrases had identical document frequency and were all retained. | Added boundary function-character filtering and C-value / maximal-substring subsumption pruning (`max_super_df >= 0.65 * df`) in `induce_autonomous_sign_lexicon()`. |
| **Gancao physician alignment Recall mislabeled as F1 + Dual-Consult length inflation** | `eval_gancao_lffy_alignment.py` computed unpenalized character bigram Recall (`_set_coverage`) under an `F1` header and concatenated `d1 + d2` outputs for Dual-Consult. | Rewrote [eval_gancao_lffy_alignment.py](../scripts/eval_gancao_lffy_alignment.py) to compute true Precision, Recall, and F1 with strict 1-to-1 single final output parity (`single_final` primary table), separate Precision-penalized multi-node trace F1 (`trace_nodes`), `text_key` clustered bootstrap, and Holm-Bonferroni correction. |
| **Asymmetric safety post-filtering & `KDHR` collapse to `Global_Freq`** | Only `H-LFFY`, `Self_Consistency_2Call`, and `LoRA SFT` applied `kb.safety.violations()`. `KDHR` passed `frozenset`/empty categories and collapsed under unweighted mean pooling + saturated cosine logits. Verbal memory baselines (`ACE/DC/ExpeL/Reflexion`) were truncated to 160–200 train cases. | Added unified `apply_safety_filter()` across all supervised, GNN, stacking, and LLM baselines while reporting `raw_safety` transparently. Fixed `KDHR`/`SMGCN`/`SDPR` with enriched train-only KG ontology symptoms, IDF-weighted pooling, calibrated initial scale, and dense graph matmul (lifting `KDHR` on KECHUAN `val` from `29.52%` to `36.91%`). Removed silent `160/200` truncation (`--max_memory_train 0` uses full stream). Added `--val_select` epoch selection to [train_eval_lora_sft.py](../scripts/train_eval_lora_sft.py). |
| **Missing flat LLM-stacking baseline & external herb injection in pure symbolic transfer** | No `TFIDF_Ridge/LR + LLM Draft` baseline existed; `evaluate_symbolic_card_transfer()` mixed direct `card.jun_chen` / `empirical_jiajian` RRF voting outside the target LLM. | Added `run_llm_stacking_baselines()` (`TFIDF_Ridge_Plus_LLMDraft`, `TFIDF_LR_Plus_LLMDraft`, `TFIDF_Ridge_Plus_LLMFull`, `TFIDF_Ridge_Plus_LLMDual`) with strictly train-only Group-KFold CV. Cleaned `evaluate_symbolic_card_transfer()` so primary 1-Call and 2-Call Orthogonal transfer fuse **only** frozen LLM outputs (separating card-assisted fusion into an auxiliary metric). |
| **Hardcoded magic constants & overclaimed "Zero-Rule" framing** | Fussy decimal constants (`3.2`, `0.45`, `0.82/0.18`, hardcoded `eff_ep_w`) and "100% Zero-Rule" wording despite pharmacopoeia/facet priors. | Replaced hardcoded `eff_ep_w` with train-only twin-isolated OOF calibration (`self.ep_weight`), upgraded `W_jj` to Stage-0 IDF-normalized weights, simplified defaults to clean round values, added Holm-Bonferroni FWER adjustment to `run_hlffy.py`, and reframed ontology induction accurately as *pharmacopoeia-grounded*. |

---

## 2. Validation-Set Crucible Results (`KECHUAN val[100:747]`, `n=647`, `542` text groups, `n_train=3,556`)

All methods share unified 十八反/十九畏 safety post-filtering (`Safety = 100%`; raw pre-filter safety shown in parentheses) and zero test-set exposure (`runs/v6_val_final_kechuan_val647/benchmark_report.md`):

| Method | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Head P@5 | Tail P@5 | Safety (Raw) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Global_Freq` | 30.36% | 17.96% | 21.33% | 25.38% | 21.56% | 30.36% | 0.00% | 100.0% (100.0%) |
| `SMGCN` (enriched ontology) | 31.50% | 19.18% | 22.44% | 26.05% | 23.24% | 30.32% | 1.17% | 100.0% (100.0%) |
| `SDPR` (enriched ontology) | 34.03% | 20.96% | 24.26% | 27.76% | 25.22% | 30.29% | 3.74% | 100.0% (95.4%) |
| `KDHR` (fixed KG-GNN) | 36.91% | 22.75% | 26.41% | 29.81% | 27.34% | 31.75% | 5.16% | 100.0% (96.9%) |
| `CharTFIDF_kNN25` | 40.03% | 24.73% | 28.74% | 32.74% | 30.27% | 33.69% | 6.34% | 100.0% (98.0%) |
| `Text_NeuralMLP` | 42.38% | 26.86% | 30.75% | 33.59% | 32.60% | 33.17% | 9.21% | 100.0% (96.9%) |
| `TFIDF_Ridge` | 42.44% | 26.31% | 30.46% | 34.80% | 32.12% | 36.07% | 6.37% | 100.0% (98.2%) |
| `TFIDF_LR` | 42.63% | 26.32% | 30.56% | 34.89% | 32.36% | 36.66% | 5.97% | 100.0% (98.9%) |
| `TFIDF_LR_Plus_LLMDraft` | 42.78% | 26.65% | 30.78% | 35.44% | 33.15% | 34.93% | 7.85% | 100.0% (98.2%) |
| `TFIDF_Ridge_Plus_LLMFull` | 43.00% | 26.98% | 31.05% | 35.29% | 33.65% | 35.24% | 7.76% | 100.0% (97.4%) |
| `TFIDF_Ridge_Plus_LLMDraft` | 43.12% | 27.01% | 31.15% | 35.19% | 33.54% | 35.49% | 7.64% | 100.0% (97.5%) |
| **`H-LFFY_1Call` (v6 clean, OOF `ep_w=0.5`)** | **43.62%** | **27.59%** | **31.70%** | **35.90%** | **34.02%** | 34.50% | **9.12%** | 100.0% (100.0%) |

**Objective Interpretation**:
1. Adding LLM draft herbs to flat `TFIDF_Ridge` closes roughly half of the `P@5` margin over text-only Ridge (`42.44% → 43.12%`). On `P@5` alone at `n=647`, `H-LFFY_1Call` leads all three flat stacking baselines by `+0.49pp` to `+0.83pp` (directional, not Holm-Bonferroni significant at `n=647`).
2. On **non-top-20 long-tail herbs (`Tail P@5`)**, `H-LFFY_1Call` (`9.12%`) significantly outperforms all three flat stacking baselines even after Holm-Bonferroni FWER adjustment across 12 contrasts:
   - vs `TFIDF_Ridge_Plus_LLMDraft`: `+1.48pp [+0.63, +2.36]pp` (`p=0.0010, p_holm=0.0050`)
   - vs `TFIDF_Ridge_Plus_LLMFull`: `+1.36pp [+0.52, +2.24]pp` (`p=0.0019, p_holm=0.0076`)
   - vs `TFIDF_LR_Plus_LLMDraft`: `+1.27pp [+0.28, +2.27]pp` (`p=0.0109, p_holm=0.0218`)
3. **Recommended Paper Framing**: Position **Tier 1 (Pure Frozen-LLM Symbolic Skill Induction, Anchor-Hijacking Diagnosis, Orthogonal Dual-Track Consultation, and Zero-Weight Cross-Family Transfer)** as the primary LLM-centric contribution (fairly compared against `S0_clean`, `Self_Consistency_2Call`, `Case_RAG`, `MemRL`, `ACE/DC/Reflexion/ExpeL` at matched stream budgets, and val-selected `LoRA SFT`), and position **Tier 2 (Neuro-Symbolic Hierarchical Calibration)** separately as an interpretable structured alternative to flat stacking (`TFIDF_Ridge/LR + LLM Draft`) with significant long-tail herb preservation and auditable `理—法—方—药` attribution.

---

## 3. Frozen Blind-Test Rerun Checklist (GPU Server & API)

After freezing code and configs on `research/hlffy-v6-opt`, run each target split **once**:

1. **Gancao-EMR & Qwen2.5-7B Skill Re-consolidation / Benchmark (Fixes Empty Stage-2 & Unverified Cards)**:
   ```bash
   # Re-run benchmark & export on untouched blind slices (e.g. Gancao test[1000:], PTM-FULL test[1000:5001])
   python scripts/run_hlffy.py benchmark --config configs/hlffy_gancao_emr.yaml \
     --hlffy_memory runs/qwen7b_hlffy_gancao_3000/state.json --run_dual_consult \
     --split test --eval_start 1000 --n_eval 0 --n_train 3000 \
     --out runs/v6_blind_qwen7b_gancao_rest
   ```
2. **Gancao Physician Alignment (True F1, Strict 1-to-1 Output Parity)**:
   ```bash
   python scripts/eval_gancao_lffy_alignment.py \
     --s0_rollouts runs/v6_blind_qwen7b_gancao_rest/llm_baselines/S0_clean \
     --hlffy_1call_rollouts runs/v6_blind_qwen7b_gancao_rest/hlffy_1call_eval \
     --hlffy_dual_rollouts runs/v6_blind_qwen7b_gancao_rest/hlffy_dual_eval \
     --out runs/v6_blind_qwen7b_gancao_alignment_true_f1
   ```
3. **Pure-LLM Zero-Weight Cross-Family Symbolic Transfer (`HuatuoGPT-o1-8B` & `Qwen2.5-7B`)**:
   ```bash
   python scripts/run_hlffy.py transfer --config configs/hlffy.yaml \
     --skills_json runs/v6_blind_deepseek_full/skills_lffy_readable.json \
     --split test --eval_start 1000 --n_eval 1000 --out runs/v6_blind_huatuo8b_transfer_full
   ```
4. **Val-Selected LoRA SFT (Multi-Epoch Selection Strictly on `val`)**:
   ```bash
   python scripts/train_eval_lora_sft.py --config configs/hlffy_gancao_emr.yaml \
     --epochs 5 --val_select --n_val_select 250 --split test --eval_start 1000 --n_eval 0 \
     --out_dir runs/v6_blind_lora_gancao
   ```
