# `[SOTA][2026-12-25]` Paper Materials — OOF-Verified Structured Skill Cards & Hierarchical Clinical Skill Evolution (`H-LFFY` v6.1)

> **Branch**: `paper-materials-sota-20261225` (Dedicated Paper-Writing Materials & Verified SOTA Results Archive — **no source code or repository clutter**)  
> **Snapshot Date**: `2026-12-25`  
> **Corresponding Code Branch**: [`research/hlffy-v6-opt`](https://github.com/wangxinyufighting/tcm-skill-evo/tree/research/hlffy-v6-opt) (commit `dc8b5a6`, `7/7` offline regression tests passing)

---

## Quick Navigation for Paper Writing

| File / Folder | Purpose |
|---|---|
| [`paper_materials/01_cross_domain_sota_summary.md`](paper_materials/01_cross_domain_sota_summary.md) | **Start Here** — Consolidated v6.1 SOTA Main Tables (`DDXPlus` NeurIPS'22, `PTM-FULL` Pure-LLM `E4 v5`, `MTCMB`, `RareBench`), Holm-Bonferroni p-values, Rule-Out Ablation, & Scope-Boundary Law |
| [`paper_materials/02_hlffy_multi_backbone_report.md`](paper_materials/02_hlffy_multi_backbone_report.md) | Full Multi-Backbone `H-LFFY` SOTA Report (`DeepSeek-v4.1-Flash`, `Qwen2.5-7B-Instruct`, `HuatuoGPT-o1-8B`, `LoRA SFT`, `Gancao-EMR`, Physician `理—法—方` Alignment, & `0→N` Evolution Curves) |
| [`paper_materials/03_v6_audit_and_methodology_notes.md`](paper_materials/03_v6_audit_and_methodology_notes.md) | Methodological Audit Log, v6.1 Bug Fixes, `E1–E3` Fair Flat-Baseline Crucible Findings, & Recommended Top-Venue Paper Framing |
| [`paper_materials/04_qualitative_skill_card_examples.md`](paper_materials/04_qualitative_skill_card_examples.md) | Ready-to-Use Qualitative JSON Examples of Evolved Skill Cards (`DDXPlus`, `PTM` Stage-3 + Stage-4 `±`, `Gancao-EMR`, `RareBench`) for Paper Figures & Case Studies |
| [`paper_materials/results/README.md`](paper_materials/results/README.md) | Complete Index of All 25 Verified Experiment Reports (`.md` + `.json`) & Evolved Pure-JSON Skill Libraries |

---

## Headline SOTA Numbers at a Glance (`2026-12-25`)

### 1. Western Clinical Multi-Label Differential Diagnosis — `DDXPlus` (NeurIPS 2022, Official `test`, `n=300`, Pure Frozen LLM)
- **48 OOF-verified pure-JSON Skill Cards** (`83.3×` compression vs `4,000` raw patients, zero System-1 classifier, zero `release_conditions.json`, strict **`1.00 Call/Case`**):
  - **`Primary Top-1 = 95.00%`**, **`DDP = 73.32%`**, **`DDR = 78.40%`**, **`DDF1 = 70.92%`**.
  - **Crushes ALL 8 baselines with `p_holm = 0.0010`** (`10,000`-resample clustered bootstrap):
    - vs `Case_RAG_1Call` (`87.67% / 53.68%`): **`+7.33pp Top-1 / +17.24pp DDF1`**
    - vs `MemRL_1Call` (`87.00% / 53.19%`): **`+8.00pp Top-1 / +17.73pp DDF1`**
    - vs `ExpeL_1Call` (`85.00% / 50.98%`): **`+10.00pp Top-1 / +19.94pp DDF1`**
    - vs `Case_RAG_2Call` (`81.67% / 43.30%`): **`+13.33pp Top-1 / +27.62pp DDF1`**
    - vs `Dynamic_Cheatsheet_1Call` (`71.33% / 41.70%`): **`+23.67pp Top-1 / +29.22pp DDF1`**
    - vs `Self_Consistency_2Call` (`64.00% / 40.93%`): **`+31.00pp Top-1 / +29.99pp DDF1`**
    - vs `S0_ZeroShot_1Call` (`64.33% / 40.85%`): **`+30.67pp Top-1 / +30.07pp DDF1`**
    - vs `ACE_Playbook_1Call` (`58.33% / 39.19%`): **`+36.67pp Top-1 / +31.73pp DDF1`**
  - **Rule-Out Mechanism Ablation (`SkillCard_NoRuleOut_1Call`)**: Removing missing-mandatory & contraindication fields drops Top-1 by **`-12.33pp`** (`95.00% → 82.67%`) and DDF1 by **`-10.26pp`** (`70.92% → 60.66%`, `p_holm = 0.0010`).

### 2. Classical TCM Prescribing — `PTM-FULL` Pure-LLM External Memory (`E4 v5`, `val[0:300]`, Zero System-1, Zero Raw Cases)
- **162 pure-JSON Formula Cards (`18.5×` compression) + Stage-4 `±` `随症加减` Residual Skills**:
  - **`Distilled_Card_2Call_Critique`**: **`P@5 = 29.80%`**, **`F1@5 = 22.83%`**, **`Tail P@5 = 15.27%`**, **`Macro_R@5 = 12.16%`**, **`IPS_P@5 = 23.82%` (#1 overall)**.
  - Simultaneously beats 3,000-case `Case_RAG_1Call` (`28.47% / 21.94% / 15.20% Tail / 23.60% IPS`) and `MemRL_1Call` (`28.33% / 22.12% / 14.93% Tail / 23.21% IPS`) on **both Head and Tail**, and beats `S0`, `Self_Consistency_2Call`, `ACE_Playbook`, `ExpeL`, and `Dynamic_Cheatsheet` with Holm-Bonferroni significance (`p_holm <= 0.014`).
  - Beats non-LLM card heuristic (`Distilled_Card_NoLLM_Heur_v2`) by **`+4.67pp IPS_P@5 (p_holm = 0.0014)`**.

### 3. Modern Hospital Outpatient EMRs & Multi-Backbone `H-LFFY` Upper Bound
- **`Gancao-EMR` (`7,999` real hospital visits, `822` herbs, `Qwen2.5-7B-Instruct`, `test[0:1000]`)**:
  - `H-LFFY_Dual_Consult`: **`64.68% P@5`** — beats `Case_RAG` (`+17.42pp`), `MemRL` (`+16.32pp`), `Qwen2.5-7B LoRA SFT` (`+12.50pp`), `SDPR` (`+9.00pp`), and `ACE/DC` (`+22.9–25.4pp`, all `p = 0.0001`).
  - Real Attending Physician `理—法—方` Alignment (zero intermediate supervision): **`31.87%`** (`+5.67pp` vs `S0`, `+4.65pp` vs `Case_RAG`, `p = 0.0001`).
- **`PTM-FULL` (`test[0:1000]` & `test[0:5001]`) & `KECHUAN` (`blind647`)**:
  - `DeepSeek`: `36.12%` (`PTM-FULL`, `36.27%` on all `5,001` blind test), `39.54%` (`KECHUAN`).
  - `Qwen2.5-7B-Instruct`: `34.92%` (`PTM-FULL`, beating 40.4M-param `LoRA SFT` by **`+4.98pp, p = 0.0001`** and surpassing `N=3,000` `LoRA SFT` with `6×` less data at `N=500`).
  - Zero-Weight Cross-Family Symbolic Card Transfer (`DeepSeek → HuatuoGPT-o1-8B [Llama-3.1]`): **`+6.58pp` (`+41.9%` relative gain, `p = 0.0001`)** on `PTM-FULL`, eliminating 1-call Anchor Hijacking (`15.12% → 20.40%, p = 0.0002`) on `KECHUAN`.
- **`MTCMB TCM-PR` (`n=100` real 1,300-char hospital EMRs, online stream)**: **`Task2_Score = 46.72%` (#1, `p_holm = 0.0003`)**, **`Set-F1 = 34.68%` (`p_holm = 0.0003`)**.
- **`RareBench` (`n=337`, 4 cohorts, Scope-Boundary Control)**: `CLS_Card_Anchor_2Call` **`Hit@5 = 73.59%`** (`+17.8–24.0pp` vs `S0/SC2/ACE/DC`, `p_holm = 0.0009`), `in_68 Hit@1 = 86.3%` > `Case_RAG` (`84.5%`), clearly demarcating multi-label compositional vs single-label 1-NN regimes.
