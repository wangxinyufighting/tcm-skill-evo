# Clean Ablations, Scope-Boundary Law, Complete Audit Changelog (v6.1 → v6.3) & Verified Citations (`2026-12-27`)

---

## 1. Development-Set (`validate`-Only) Ablations That Locked Our Zero-Float Design

All architectural decisions were made strictly on `validate` (`val`) prior to one-shot blind testing:

### 1.1 Removing Hidden NB Weights & Clean `NoRuleOut` Audit (`DDXPlus validate[0:100]`)
Raw report: [`val_audit_ddxplus_litmus_deepseek/litmus_report.md`](results/val_audit_ddxplus_litmus_deepseek/litmus_report.md)
- **Root-Cause Audit**: Early `v6.1` DDXPlus cards (`2.93 MB`, `1.41×` byte compression) serialized ~380 Bernoulli NB log-odds floats per card; removing the LLM gave `98.0% Top-1 / 73.3% DDF1` vs `95.0% / 70.9%` with LLM (negative LLM marginal value).
- **Zero-Float `v1` Cards (`40.1 KB`, `122.8×`)**: Stripping all floats gave `73.0% Top-1 / 50.43% DDF1` (`DeepSeek`), still beating `S0` (`41.10%`), `DC_Expanded` (`44.92%`, 5,500 chars), and `ACE_Expanded` (`45.64%`, 49 rules) at `0` build calls (`p_holm <= 0.0012`), while trailing `Case_RAG_k5` (`90.0% / 56.02%`).
- **Frozen-Retriever Clean `NoRuleOut` Ablation**: Holding retrieved cards fixed and removing ONLY `mandatory + contraindications` confirmed that unseparated rule-outs raised `DDP` (`+2.8–3.2pp`) while lowering `DDR` (`-3.5–4.8pp`).

### 1.2 Role-Separated Card Design (`DDXPlus validate[0:100]`)
Raw report: [`val_design_ddxplus_rolesep_kimi/routeA_report.md`](results/val_design_ddxplus_rolesep_kimi/routeA_report.md)
- Separating **`primary_anchors` + `primary_prerequisites` + `primary_exclusions`** from **`co_differentials`** (`31.2 KB` = **`157.8×`** true byte compression, `0` floats, `0` build calls) lifted `kimi-k3.2-flash` `val[0:100]` structured performance from `69.0% / 49.62%` → **`92.0% Top-1 / 57.93% DDF1` (`+23.0pp / +8.31pp, p_holm=0.0009`)**.
- **Frozen-Retriever Clean `NoCoDDX` Ablation**: Removing ONLY `co_differentials` from identical retrieved Top-15 cards dropped DDF1 by `-12.76pp` (Structured) and `-12.79pp` (Free-Text) on `val` (`p_holm=0.0009`), replicated identically on blind `test_head[0:200]` across both backbones (`-7.31pp` to `-14.34pp` raw DDF1; `-4.51pp` to `-13.28pp` size-matched `DDF1@5/@8`, `ALL p_holm <= 0.0009`).
- **Stage-2 Contrastive Rule Padding Ablation**: Force-attaching 3 contrastive rules to all 49 cards (`146` train calls, `63.7 KB`) diluted DDF1 (`57.93% -> 55.03%`), so we locked the simpler `31.2 KB`, `0`-build-call `Stage-1` card prior to blind testing.

### 1.3 TCM Standalone Jiajian Removal (`KECHUAN validate[0:100]`)
Raw report: [`val_design_tcm_kechuan_kimi/tcm_rolesep_report.md`](results/val_design_tcm_kechuan_kimi/tcm_rolesep_report.md)
- Dropping noisy standalone substring `jiajian_rules` and keeping ONLY the `31` gated role-separated syndrome cards (`8.9 KB`, `78.3×` byte compression, `0` floats, `0` build calls) improved `KECHUAN val[0:100]` from `27.40% P@5 / 23.22% IPS` → `29.60% P@5 / 24.93% IPS`, locking `--cards_only` prior to blind `test[0:200]`.

---

## 2. Empirical Scope-Boundary Law (Honest Regime Demarcation)

| Task Regime | Benchmark | Footprint (`Ours` vs `Case_RAG`) | Honest Empirical Outcome |
|---|---|---|---|
| **1. Static Bounded Multi-Label Ontology** | `DDXPlus test_head[0:200]` | **`31.2 KB`** vs `4,926.5 KB` (**`157.8×`**) | Supervised `Oracle_LogReg` (`99.5%/88.5%`) & structured `NoLLM` (`97.0%/67.3%`) remain the static ceiling. Among frozen-LLM memories, our `31.2 KB` cards crush `S0`, `49`-rule `ACE_Expanded`, and `NoCoDDX` across both raw & size-matched `DDF1@5/@8` (`p_holm<=0.0009`), beat `Case_RAG` on Kimi Structured `DDF1` & `DDF1@8` (`p_holm=0.0007`), and deliver `+14–36.5pp` Top-1 over fair content-overlap `NoLLM/NB` on Free-Text ED notes. |
| **2. Bounded Clinical Specialty Block** | `KECHUAN test[0:200]` | **`8.9 KB`** vs `694.4 KB` (**`78.3×`**) | Statistically ties `S0` & compute-matched `Self_Consistency_2Call` (`p>=0.42`), preserves `+8.0–8.7pp Tail P@5` over `Oracle_Ridge_PopDebias`, beats/matches `ACE_Expanded` at `0` build calls; raw-case `Case_RAG` wins on near-duplicate classical recipes. |
| **3. Open-Tail 10-Specialty Ancient Recipes** | `PTM-FULL test[0:200]` | **`16.5 KB`** vs `516.9 KB` (**`31.4×`**) | Relevance gate (`53%` coverage) prevents poisoning `S0/SC2` (`p>=0.53`), preserving `+7.3–8.4pp Tail P@5` over Ridge; raw-case `Case_RAG` retains an instance-lookup edge on DeepSeek (`p_holm=0.0156`). |
| **4. Dynamic Clinical Guideline Hot-Patching** | **`E5 v2` Blind `test` (`n=50+50`)** | **1-line JSON card edit (`0` retrain)** | **Decisive capability differentiator**: With reasoning-enabled `Kimi`, delivers **`74.0%` PTM Joint Efficacy** (beating `Case_RAG_CorpusMutation` `12.0%`, `GlobalPromptPatch` `20.0%`, `Ridge_1Ex` `0.0%`, and `Ridge_FullCorpus` `44.0%` at `p<=0.0022`) and **`94.0%` DDXPlus Flip** (`95.9%` intra-class specificity, beating `LogReg_1Ex` `0.0%`, `NB_FullCorpus` `20.0%`, and edging `LogReg_FullCorpus` `82.0%` with `0` vs `75.3` raw records mutated). Non-reasoning `DeepSeek` shows `48.0%` PTM efficacy but `16.0%` DDXPlus flip (parametric inertia). |

---

## 3. Complete Forensic Audit Changelog (v6.1 → v6.2 → v6.3)

Raw legacy `E1–E3` audit preserved for transparency: [`audit_legacy_hlffy_e1_e2_e3/decision_report.md`](results/audit_legacy_hlffy_e1_e2_e3/decision_report.md)
1. **v6.1 → v6.2**: Retired hidden-NB DDXPlus cards (`2.93 MB` → `31.2 KB` `assert_zero_floats`), retired contradicted `H-LFFY` SOTA tables (tied `Residual_Ridge_Stack + PopDebias` at `p_holm=1.0000`), replaced `100%` post-filtered Safety with true pre-filter `RawSafe`, removed `best_ours = max(...)`, locked design on `val` and tested one-shot on blind `test` across dual backbones.
2. **v6.2 → v6.3 (Current Release)**:
   - **Replaced empty-input Suite B substring matcher**: Dropped the empty-input verbatim-substring marginal-gain claim and reported fair `content_overlap_0.6 / 0.8 / 1.0` sensitivity alongside verbatim substring.
   - **Added size-matched `DDF1@5`, `DDF1@8`, and `Mean |DDX|`** across all DDXPlus tables and accurately disclosed `test_head[0:200]` (`44` pathologies in prefix; full test = `134,529` rows).
   - **Rebuilt `E5` → `E5 v2` with ZERO hardcoded cells**: Exact `16.5 KB` / `31.2 KB` main-table cards, blind `test` (`n=50+50`), true single-field 1-line edit, real CPU re-fits (`Ridge`, `LogReg`, `NB`), fair `Case_RAG_CorpusMutation`, empirical hard-negative co-retrieved & intra-class controls, 95% CIs, and paired p-values.
   - **Added compute-matched `Self_Consistency_2Call` (`2.00` calls/case)** to all 4 TCM blind `test[0:200]` grids.
   - **Removed misattributed retired-system EMR alignment section** (which belonged to retired `H-LFFY_Dual_Consult`) and removed sklearn pickle byte-comparison rhetoric.
   - **Confronted `Oracle_LogReg_TFIDF` & structured `NoLLM_RuleScore` upfront** and retired the obsolete `paper-materials-sota-20261225` branch.
   - **Test Count Accounting**: `11/11` Windows-native offline regression tests pass (`tests/tcm_evo/test_hlffy.py` `7/7` + `tests/tcm_evo/test_pure_symbolic_cards.py` `4/4`).

---

## 4. Verified Citation Corrections (BibTeX-Ready)

- **`MemRL`**: Shengtao Zhang et al., *MemRL: Self-Evolving Agents via Runtime Reinforcement Learning on Episodic Memory*, **arXiv:2601.03192** (Jan 2026).
- **`SDPR`**: **Wenjing Yue**, Wendi Ji, Xinyu Wang, Xin Ma, Pengfei Wang, Xiaoling Wang, *Prescription Recommendation with Syndrome Differentiation (SDPR)*, **IEEE Journal of Biomedical and Health Informatics (JBHI)** (2025). *(First author corrected from `Wang et al.` to `Yue et al.`)*
- **`KDHR`**: Yang et al., *A KG-Enhanced Multi-Graph Neural Network for Attentive Herb Recommendation*, **IEEE/ACM TCBB** (2022). *(Title corrected from "Dual-layer" to "KG-Enhanced Multi-Graph")*
- **`DDXPlus`**: Arsene Fansi Tchango, Rishab Goel, Zhi Wen, Julien Martel, Joumana Ghosn, *DDXPlus: A New Dataset For Automatic Medical Diagnosis*, **NeurIPS** (2022).
