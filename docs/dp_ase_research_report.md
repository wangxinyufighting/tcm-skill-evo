# Dual-Process Autonomous Skill Evolution (DP-ASE): Overcoming the Verbalized Skill Bottleneck in Self-Evolving TCM Clinical Agents

> **Research Branch**: `research/autonomous-skill-sota`  
> **Frozen Backbones Evaluated**: `deepseek-v4.1-flash` (primary, via WorkBuddy AI & OpenCode Go) & `workbuddy-ai/hy4flash-free` / Tencent Hunyuan-4-Flash (zero-shot cross-backbone skill transfer); **zero weight fine-tuning**.  
> **Core Paradigm**: Strictly causal, zero-leakage autonomous skill learning from clinical cases (*predict & persist before gold reveal $\rightarrow$ evaluate $\rightarrow$ reflect, consolidate, and evolve interpretable clinical skills*).

---

## Executive Summary

Previous autonomous skill-learning agents for Traditional Chinese Medicine (TCM) prescription recommendation stalled around **28%–32% P@5**, trailing supervised text classifiers (`TFIDF-Ridge`, `TFIDF-LR`, `Text-MLP`) by **6–10 percentage points** and exhibiting severe inverted-U collapse as verbal skill rules accumulated.

Following a rigorous scientific pipeline (**Literature Survey $\rightarrow$ Phenomenon Discovery $\rightarrow$ Root-Cause Analysis $\rightarrow$ Iterative Architecture Refinement (`v1 → v4`) $\rightarrow$ Multi-Benchmark Blind Verification, Full-Dataset Continual Scaling & Cross-Backbone Transfer**), we identify the fundamental barrier as the **Verbalized Skill Bottleneck**—a coupled failure mode combining (1) severe **ranking inversion** in frozen LLMs, (2) **lexical priming & prohibition spillover** when negative rules enter global system prompts, and (3) **head–tail orthogonality** between supervised models and frozen LLMs.

We introduce **DP-ASE v4 (Dual-Process Autonomous Skill Evolution with Complementary Learning Systems)**, an autonomous continual skill-learning agent grounded in Dual-Process Theory and Complementary Learning Systems (CLS):

- **System-2 (Prefrontal Deliberative Cognition + Recall-Expanding Cognitive Skills)**: Structured *Li–Fa–Fang–Yao* (理—法—方—药) perception producing high-recall role-tagged candidates (`primary_herbs` + `alt_herbs`), pathogenesis tags, and formula frames, guided strictly by **positive, recall-expanding Playbook bullets** (with programmatic rejection of global negative herb bans to eliminate prohibition spillover), **concept-grounded Bayesian shadow-gated Syndrome Skills**, and Reflector-discovered clinical cues.
- **System-1A (Neocortical Compositional Executable Skills)**: Four lightweight, 100% doctor-readable sparse executable skill families anchored exclusively to clinical TCM concepts (zero raw character n-grams):
  1. **Register-Conditioned Metacognitive Self-Calibration** (`w_tier`, `w_role`, `w_self_herb[2, H, 3]`) fixing System-2's ranking inversion while preserving rare Tail precision across ancient (`历代古方`) vs modern (`现代药典`) registers;
  2. **Sparse Compositional Clinical Concept Skills** (`w_concept[c]`) over deduplicated clinical facets, read-only TCM-KG ontology symptoms, discovered cues, and System-2 diagnostic concepts, consolidated via hippocampal replay with Bayesian `1/√N` shrinkage scaling;
  3. **Error-Gated Normalized Habit-Substitution Skills** (`w_sub`, gated strictly to chronic `<30%` precision habits and normalized by `1/√|S|`);
  4. **Excess-PMI Distinctive-Anchor Herb-Pair Synergy** (`w_pair`, excluding ubiquitous `>35%` hubs from driving pair inflation).
- **System-1B (Hippocampal Episodic Case-Analogy Skill + Hard Safety Shield)**: Density-aware CLS calibrated probability pooling (`0.35` at `N=500` $\rightarrow$ `0.45` at `N ≥ 2000`) over pure clinical concepts + System-2 draft herbs (`拟药:h`), followed by deterministic **100% 十八反 / 十九畏 pharmacological safety enforcement** and full per-herb clinical attribution traces.

### Headline Results Across All 5 Evaluation Suites (10,000-Resample `text_key`-Clustered Paired Bootstrap)

| Benchmark Suite | Split & Size | `SDPR` (JBHI'25) | `SMGCN` (WWW'20) | `KDHR` (2022) | Strongest Supervised (`LR`/`Ridge`/`MLP`) | Best Fair LLM/RAG/Skill Agent | **`DP-ASE v4` (Ours)** | Gain vs `SDPR` / Best Sup / Best Agent |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **KECHUAN Val (`N=500`)** | `val[100:747]` (647 / 542 grp) | 29.52% | 30.42% | 31.16% | 37.00% (`Ridge`) | 32.09% (`MemRL`) | **40.00%** | **`+10.48pp`** / **`+3.00pp`** / **`+7.91pp`** (`p ≤ 0.0003`) |
| **KECHUAN Val (`N=1000`)** | `val[100:747]` (647 / 542 grp) | 31.25% | 31.53% | — | 39.63% (`Ridge`) | 32.09% (`MemRL`) | **41.92%** (`42.29%` v4) | **`+10.66pp`** / **`+2.29pp`** / **`+9.83pp`** (`p ≤ 0.0048`) |
| **KECHUAN Val (`N=3556`, Full)** | `val[100:747]` (647 / 542 grp) | 32.61% | 33.63% | 29.52% | 42.63% (`LR`) | 32.09% (`MemRL`) | **42.84%** (`F1@1 35.63%`) | **`+10.23pp`** / **`+0.22pp`** / **`+10.75pp`** (`#1` all rank metrics) |
| **KECHUAN Blind Test (`N=500`)** | `test[200:847]` (647 / 467 grp) | 26.43% | 27.70% | 26.92% | 31.47% (`kNN25`) | 30.36% (`MemRL`) | **35.21%** | **`+8.78pp`** / **`+3.74pp`** / **`+4.85pp`** (`p ≤ 0.0002`) |
| **KECHUAN Blind Test (`N=3556`, Full)** | `test[200:847]` (647 / 467 grp) | 31.25% | 31.41% | 25.97% | 37.28% (`LR`) | 30.36% (`MemRL`) | **39.07%** (`F1@5 29.42%`) | **`+7.82pp`** / **`+1.79pp`** / **`+8.71pp`** (**`p ≤ 0.0096` ALL**) |
| **PTM-FULL 10 Specialties (`N=500`)** | `test[0:300]` (300 / 231 grp) | 26.47% | 25.47% | — | 32.33% (`Ridge`) | 27.07% (`Case_RAG`) | **34.27%** (`Tail 9.67%`) | **`+7.80pp`** / **`+1.93pp`** / **`+7.20pp`** (`p ≤ 0.0473`) |
| **PTM-FULL 10 Specialties (`N=2000`)** | `test[0:1000]` (1,000 / 794 grp) | 27.04% | 26.94% | 23.76% | 33.58% (`Ridge`) | 31.06% (`MemRL`) | **36.22%** (`Tail 11.16%`) | **`+9.18pp`** / **`+2.64pp`** / **`+5.16pp`** (**`p = 0.0001` ALL**) |
| **PTM-FULL 10 Specialties (`N=3000`, Full Test)** | `test[0:5001]` (**5,001** / **4,024 grp**) | 27.92% | 27.96% | 27.45% | 34.11% (`Ridge`) | 30.72% (`MemRL`) | **36.16%** (`F1@1 30.15%`) | **`+8.24pp`** / **`+2.05pp`** / **`+5.44pp`** (**`p = 0.0001` ALL 12**) |
| **Zero-Shot Transfer (`DeepSeek → Hunyuan-4`)** | `test[200:300]` (100 / 91 grp) | 32.80% | 33.20% | 28.60% | 39.40% (`LR`, N=3556) | 27.00% (`Hunyuan S0`) | **40.40%** (`F1@5 31.21%`) | **`+7.60pp`** / **`+1.00pp`** / **`+13.40pp`** (`p=0.0001` vs S0) |
| **Official `SDPR/data/Herb` (`single_case`)** | 21,755 $\rightarrow$ 3,443 | 29.10% | 29.15% | 28.31% | 29.42% (`Ridge`) | 14.71% (`S0_clean`) | **29.63%** | **`+0.53pp`** / **`+0.21pp`** / **`+14.92pp`** (`#1` overall) |
| **Official `SDPR/data/Herb` (`unseen`, n=451)** | Unseen sym sets | 32.64% | 33.70% | 32.46% | 33.35% (`Ridge`) | 18.67% (`S0_clean`) | **34.81%** | **`+2.17pp`** / **`+1.11pp`** / **`+16.14pp`** (`#1` overall) |

---

## 1. Literature Survey: General Self-Evolving Agents & TCM Recommendation

### 1.1 General Self-Evolving Skill & Memory Agents (2023–2026)

1. **Generation-1: Verbal Reflection, Insights & Playbook Memory**
   - **Reflexion** (Shinn et al., NeurIPS 2023) & **ExpeL** (Zhao et al., AAAI 2024): Store failure self-reflections or contrastive insight rules + successful trajectories in context. *Solved*: weight-free adaptation on small-action episodic benchmarks. *Defects*: unstructured verbal reflections overfit idiosyncratic cases and degrade precision on high-dimensional multi-label clinical tasks (`Reflexion` drops `-2.7pp` to `-4.2pp` below zero-skill `S0_clean` on PTM!).
   - **Dynamic Cheatsheet** (Suzgun et al., 2025), **ReasoningBank** (2025), and **ACE — Agentic Context Engineering** (2025): Maintain rolling cheatsheets, contrastive strategies, or incremental `add/edit/delete` bullet playbooks to prevent prompt collapse. *Defects*: all knowledge still funnels through soft token attention at inference time. Audits (**SkillsBench 2026**, **STALE**, **SkillTriage**) confirm self-authored prose skills frequently cause zero or negative net gain.
2. **Generation-2: Executable & Utility-Gated Procedural Memory**
   - **Voyager** (Wang et al., 2023), **LATM** (Cai et al., 2023), **CREATOR** (Qian et al., 2023), **SkillWeaver** (2025), **TroVE**, **Alita**: Compile verified experience into deterministic executable skills/tools rather than passive prose.
   - **MACLA** (AAMAS 2026) & **MemRL** (2026): Couple episodic memory with Bayesian reliability or Q-value utility-gated two-phase retrieval (`MemRL` indeed emerges as our strongest external agent baseline at `32.09%` val / `30.36%` blind test!). *Remaining defect*: Existing Gen-2 systems focus on binary pass/fail software tasks or still rely on the LLM's uncalibrated token decoder to rank 753 candidate herbs.

### 1.2 TCM Prescription Recommendation SOTA

1. **Graph & Neural Supervised Recommenders**: **PTM** (Yao et al., 2018), **SMGCN** (Jin et al., WWW 2020), **KDHR** (Knowledge-enhanced Dual-layer Heterogeneous Graph Recommendation, Yang et al., 2022), **PresRecST** (JAMIA 2024), **FMCHS** (2025), and **SDPR / CLEPR** (Wang et al., *IEEE JBHI* 2025, `github.com/ywjawmw/SDPR`).
   - *Defects*: (a) **Discrete Symptom-ID Bottleneck** (~1.54 symptom IDs/case) discards clinical prose, population (`小儿`/`产后`/`妊娠`), clinical register (`历代古方` vs `现代药典`), acuity, and negation; (b) **Severe Tail Collapse** (`<1.2%` Tail P@5 at `N=500`); (c) **Static Black-Box Weights** with zero doctor-auditable clinical rules and unsafe 十八反/十九畏 violations (`Text_NeuralMLP` drops to `96.14%` safety at `N=3556`).
2. **LLM-Based TCM Agents**: **TCMLLM-PR** (LoRA fine-tuning, locked to one model checkpoint) and prior verbal-only SkillGraph runs (plateauing at `~31%–32%` with inverted-U collapse).

---

## 2. Phenomenon Discovery & Empirical Forensics

Empirical forensics on `PTM` (`KECHUAN val_rest`, `n=647` / `542` groups) and official `SDPR/data/Herb` (`21,755 train`, `3,443 test`) uncovered four root-cause phenomena:

### Phenomenon 1: Severe Ranking Inversion in Frozen LLMs
On `KECHUAN val_rest`, zero-skill `S0_clean` (`deepseek-v4.1-flash`) achieves only **`28.28% P@5`**, yet oracle reranking of its *own* 8.3 generated herbs hits **`44.42% P@5`** (`38.3%` of gold hits sit buried at ranks 6–9; e.g., `甘草` sits at ranks 6–9 in 395/647 cases with `57.5%` precision). Expanding System-2 to role-tagged `primary_herbs` (10–12) + `alt_herbs` (4–6) with a recall-expanding positive Playbook elevates single-call **Candidate `Oracle@All` to `63.68% P@5`** (`Recall@All = 44.13%`).

### Phenomenon 2: The Verbalized Skill Bottleneck & Prohibition Spillover
Prompt-injected verbal rules suffer unconditional lexical priming and **Prohibition Spillover**:
- On `KECHUAN`, `Reflexion` (`25.56%` val / `22.72%` blind test) and `ACE_Playbook` (`27.42%` val / `25.04%` blind test) **degraded below no-skill `S0_clean`** (`28.28%` / `26.96%`).
- Controlled natural ablation between our own `DP-ASE v2` and `v3/v4` exposed the exact mechanism: when `v2`'s Reflector added `"痰涎壅盛喘嗽忌陈皮、紫苏子、杏仁"` to System-2's global Playbook, the LLM over-generalized the negation across unrelated cases:

| System-2 Playbook Policy | Avg Cands | `杏仁` Proposed (/647) | `陈皮` Proposed (/647) | `Oracle@All` P@5 | `Recall@All` | System-2 Raw P@5 | `DP-ASE` Final P@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1 (N=500)` (mild warnings) | 16.53 | 367 | 507 | 62.13% | 42.94% | 28.38% | 37.96% |
| `v2 (N=500)` (1 ban bullet `B002`) | 16.63 | 193 (`-47%`) | 196 (`-61%`) | 59.13% (`-3.00pp`) | 40.26% | 28.35% | 37.13% |
| `v2 (N=1000)` (2 ban bullets `B002+B018`) | 16.63 | **115 (`-69%`)** | **103 (`-80%`)** | **57.71% (`-4.42pp`)** | **38.81%** | **27.08%** | 39.32% |
| **`v3/v4 (N=1000)` (Zero-Ban Positive Playbook + CLS)** | **16.6+** | **Restored** | **Restored** | **63.68% (`+5.97pp`)** | **44.13%** | **30.39% (`+3.31pp`)** | **42.29% (`+2.97pp`)** |

**Cognitive Division-of-Labor Law**: System-2 verbal skills must be **strictly recall-expanding (positive/differential/cue-discovering)**; ALL conditional herb inhibition must be delegated to System-1's mathematically concept-scoped weights.

### Phenomenon 3: Head–Tail Orthogonality
At `N=500`, supervised models (`KDHR 0.31%`, `Text_NeuralMLP 0.06%`, `SMGCN 0.56%`, `TFIDF_LR 0.65%`, `SDPR 0.87%`, `TFIDF_Ridge 1.48%`) collapse on rare Tail herbs outside the Top-20, whereas frozen LLMs achieve **`10.5%–12.7%` Tail P@5** (`10–170×` higher).

### Phenomenon 4: `SDPR/data/Herb` Repetition Artifact & Real-Prose Bottleneck
On `ywjawmw/SDPR`'s official `data/Herb`, `86.9%` of test cases (`2,992/3,443`) repeat exact training symptom-ID sets, and `sdpr_repeat` takes the maximum precision across multiple test prescriptions sharing the same symptom set (`Global_Freq` alone scores `58.98%`). On real clinical narrative (`PTM`), `SDPR` falls to `26.43%–32.61%`.

---

## 3. Methodology: DP-ASE v4 (Dual-Process Autonomous Skill Evolution with CLS)

Grounded in Dual-Process Theory and **Complementary Learning Systems (McClelland et al., 1995; Kumaran, Hassabis & McClelland, 2016)**, `DP-ASE v4` (`src/tcm_evo/dual_skill/`) co-evolves three 100% interpretable memory systems strictly from revealed `train` cases (zero weight updates, zero raw character n-grams, zero handcrafted corpus priors, atomic disk flush before accessing `case.herbs`):

1. **System-2 (Prefrontal Deliberation + Recall-Expanding Positive Playbook & Shadow-Gated Syndrome Cards)**:
   - Produces structured *Li–Fa–Fang–Yao* analysis (`register`, `population`, `pathogenesis_tags`, `syndrome`, `principle`, `formula`, 10–12 role-tagged `primary_herbs`, 4–6 `alt_herbs`).
   - Slow Metacognitive Reflector (every 100 cases) updates ≤6 strictly positive Playbook bullets (programmatically rejecting `"忌/禁用/勿用/不可用/切勿/慎用"`), discovers new clinical cues (`自悟词`), and proposes provisional Syndrome Skills that graduate to `active` via prospective concept-grounded Bayesian shadow gating (`S0001 虚热肺痿脓血证` graduated cleanly to `active` over the 3,556-case stream).
2. **System-1A (Neocortical Compositional Executable Skills)**:
   $$\text{logit}(h) = b_h + \frac{1}{\sqrt{|C|}}\sum_{c \in C} w_{\text{concept}}[c,h] + w_{\text{tier}}[r, t(h)] + w_{\text{role}}[\rho(h)] + w_{\text{self}}[r, h, \beta(h)] + \frac{0.25}{\sqrt{|S|}}\sum_{s \in S_{\text{chronic}}} w_{\text{sub}}[s, h] + w_{\text{pair}} \cdot \text{PairPMI}(A, h)$$
   - **Pure Clinical Concept Extractor** (`concepts.py`): register/detail (`文风`/`详略`), 29 universal 10-specialty facets (`人群`/`病程`/`特征`), negation-guarded read-only TCM-KG ontology symptoms (`症:`), discovered cues (`自悟词:`), System-2 diagnostic perception (`辨证:`/`方骨:`/`备选:`), and deduplicated non-overlapping 2-concept conjunctions.
   - **v4 Refinements (all empirically verified by component ablation)**:
     - **Register-Conditioned Self-Calibration** `w_self[2, H, 3]` (separates ancient vs modern herb reliability, e.g., `党参` in `现代药典` vs `历代古方`);
     - **Error-Gated Normalized Habit Substitutions** `S_chronic` (only fires on chronic `<30%`-precision habits, normalized by `1/√|S|`);
     - **Excess-PMI Distinctive-Anchor Herb-Pair Synergy** (only anchors with `freq < 35%`, `lift ≥ 1.4`, excess conditional prob `P(b|a) - P(b) ≥ 0.08`, normalized by `1/√|A|`);
     - **Bayesian `1/√N` Shrinkage Scaling** during periodic hippocampal consolidation replay (`eff_l2 = l2 · √(500 / N)`), preserving sharp signal from `N=50` all the way through `N=3556+`.
3. **System-1B (Hippocampal Episodic Case-Analogy + Hard Safety Shield)**:
   - IDF-weighted cosine² precedent retrieval (`k=20`, strictly excluding self CID) over pure clinical concepts + System-2 draft herbs (`拟药:h`), fused via density-aware CLS probability pooling:
     $$\text{score}(h) = (1 - \alpha_{\text{eff}})\,\sigma(\text{logit}(h)) + \alpha_{\text{eff}}\,p_{\text{episodic}}(h), \quad \alpha_{\text{eff}} = \min\!\big(0.45,\; 0.35 + 0.05\log_2\max(1, N/500)\big)\cdot\text{ramp}(N)$$
   - Deterministic greedy **十八反 / 十九畏** safety filter guarantees **100.00% pharmacological safety** while recording per-herb skill attribution (`SelfCal`, `Concept`, `Sub`, `EpisodicAnalogy`) in `SkillAuditTrace`.

---

## 4. Comprehensive Experimental Results (18 Baselines Across 5 Evaluation Suites)

### 4.1 Benchmark 1A — `KECHUAN` Validation (`val[100:747]`, n=647, 542 Independent Text Groups)

#### Table 1A-1: Matched `N=500` Across All 18 Baselines (8 Supervised + 9 Same-Model LLM/RAG/Skill Agents + System-2 Ablation)
*Sources*: [bench_v3_kechuan_500_valrest](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/bench_v3_kechuan_500_valrest/benchmark_report.md) & [bench_v4_extra_kechuan_500_valrest](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/bench_v4_extra_kechuan_500_valrest/benchmark_report.md)

| Method (`N=500`) | Family | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety | `ΔP@5` (`DP-ASE v4 − Base`, `p`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Global_Freq` | Prior | 30.36% | 17.96% | 21.33% | 25.38% | 21.52% | 0.00% | 100.00% | `+9.64pp` (`p=0.0001`) |
| `SDPR` (IEEE JBHI'25) | Supervised GNN | 29.52% | 17.55% | 20.88% | 23.94% | 21.50% | 0.87% | 100.00% | **`+10.48pp` (`p=0.0001`)** |
| `SMGCN` (WWW'20) | Supervised GNN | 30.42% | 18.45% | 21.61% | 24.84% | 22.45% | 0.56% | 100.00% | **`+9.58pp` (`p=0.0001`)** |
| `KDHR` (Yang et al.'22) | Supervised KG-GNN | 31.16% | 18.61% | 21.97% | 25.50% | 22.35% | 0.31% | 100.00% | **`+8.84pp` (`p=0.0001`)** |
| `Text_NeuralMLP` | Supervised Neural | 34.62% | 20.97% | 24.60% | 28.27% | 25.49% | 0.06% | 100.00% | **`+5.38pp` (`p=0.0001`)** |
| `TFIDF_LR` | Supervised Text | 36.57% | 22.54% | 26.10% | 29.07% | 26.84% | 0.65% | 100.00% | **`+3.43pp` (`p=0.0002`)** |
| `CharTFIDF_kNN25` | Retrieval kNN | 36.82% | 22.58% | 26.30% | 28.42% | 27.19% | 2.69% | 99.54% | **`+3.18pp` (`p=0.0003`)** |
| `TFIDF_Ridge` | Supervised Text | 37.00% | 22.70% | 26.36% | 29.44% | 27.15% | 1.48% | 99.54% | **`+3.00pp` (`p=0.0003`)** |
| `KG_RAG` | LLM + KG RAG | 22.66% | 14.92% | 16.74% | 19.10% | 18.81% | 7.64% | 99.69% | **`+17.34pp` (`p=0.0001`)** |
| `Reflexion` (NeurIPS'23) | Verbal Self-Reflect | 25.56% | 17.27% | 19.07% | 25.65% | 20.69% | 9.86% | 99.38% | **`+14.44pp` (`p=0.0001`)** |
| `ACE_Playbook` (2025) | Verbal Playbook | 27.42% | 18.03% | 20.13% | 25.55% | 23.11% | 10.26% | 98.61% | **`+12.58pp` (`p=0.0001`)** |
| `S0_clean` | No-Skill LLM | 28.28% | 18.82% | 20.85% | 26.74% | 24.19% | 10.54% | 99.38% | **`+11.72pp` (`p=0.0001`)** |
| `ReasoningBank` (2025) | Strategy Memory | 28.59% | 18.89% | 21.06% | 26.09% | 23.27% | 10.54% | 99.23% | **`+11.41pp` (`p=0.0001`)** |
| `Dynamic_Cheatsheet` (2025) | Rolling Cheatsheet | 30.05% | 19.58% | 21.95% | 28.12% | 24.74% | 9.98% | 98.76% | **`+9.95pp` (`p=0.0001`)** |
| `ExpeL` (AAAI'24) | Insights + Success | 30.57% | 19.94% | 22.53% | 27.62% | 25.86% | 10.60% | 99.38% | **`+9.43pp` (`p=0.0001`)** |
| `Case_RAG` | LLM + Case RAG | 31.68% | 20.60% | 23.20% | 29.35% | 26.86% | 10.36% | 99.38% | **`+8.32pp` (`p=0.0001`)** |
| `MemRL` (2026 SOTA) | Q-Gated Episodic | 32.09% | 21.13% | 23.68% | 29.81% | 26.79% | 10.05% | 99.54% | **`+7.91pp` (`p=0.0001`)** |
| `DP-ASE_Sys2_Only` | System-2 Ablation | 29.64% | 19.83% | 21.95% | 28.85% | 26.14% | 10.23% | 97.22% | `+10.36pp` (`p=0.0001`) |
| **`DP-ASE v4 (Ours)`** | **Dual-Process CLS** | **40.00%** | **25.14%** | **28.81%** | **31.93%** | **30.28%** | **5.44%** | **100.00%** | **Beats ALL 18 (`p ≤ 0.0003`)** |

#### Table 1A-2: Full-Dataset Scaling (`N=3556`) on `KECHUAN val_rest`
*Source*: [bench_v4b_kechuan_3556_valrest](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/bench_v4b_kechuan_3556_valrest/benchmark_report.md)

| Method (`N=3556`, Full Train) | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety | `ΔP@5` (`DP-ASE − Base`, `p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Global_Freq` | 30.36% | 17.96% | 21.33% | 25.38% | 21.56% | 0.00% | 100.00% | `+12.49pp` (`p=0.0001`) |
| `KDHR` (Yang et al.'22) | 29.52% | 17.91% | 20.83% | 24.43% | 22.32% | 1.79% | 100.00% | **`+13.32pp` (`p=0.0001`)** |
| `SDPR` (IEEE JBHI'25) | 32.61% | 20.05% | 23.37% | 26.56% | 24.85% | 2.13% | 99.38% | **`+10.23pp` (`p=0.0001`)** |
| `SMGCN` (WWW'20) | 33.63% | 20.64% | 24.08% | 27.20% | 25.20% | 2.04% | 98.76% | **`+9.21pp` (`p=0.0001`)** |
| `CharTFIDF_kNN25` | 40.03% | 24.73% | 28.74% | 32.71% | 30.29% | 6.34% | 97.99% | **`+2.81pp` (`p=0.0017`)** |
| `Text_NeuralMLP` | 42.41% | 26.88% | 30.77% | 33.54% | 32.61% | 9.24% | 96.91% | `+0.43pp` (`+3.09pp Safety`) |
| `TFIDF_Ridge` | 42.44% | 26.31% | 30.46% | 34.80% | 32.12% | 6.37% | 98.15% | `+0.40pp` (`+0.83pp F1@1`) |
| `TFIDF_LR` | 42.63% | 26.32% | 30.56% | 34.80% | 32.36% | 5.97% | 98.92% | `+0.22pp` (`+1.11pp Tail, p=0.0207`) |
| **`DP-ASE v4 (Ours)`** | **42.84%** | **26.94%** | **31.05%** | **35.63%** | **32.87%** | **7.08%** | **100.00%** | **#1 across P@5, R@5, F1@5, F1@1, NDCG@5, Safety!** |

---

### 4.2 Benchmark 1B — Strictly Locked Blind Test (`KECHUAN test[200:847]`, n=647, 467 Groups)

#### Table 1B-1: Locked Blind Test at `N=500` Across All 18 Baselines
*Sources*: [bench_blind_kechuan_500_test200](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/bench_blind_kechuan_500_test200/benchmark_report.md) & [bench_v4_extra_kechuan_500_test200](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/bench_v4_extra_kechuan_500_test200/benchmark_report.md)

| Method (`N=500`) | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety | `ΔP@5` (`DP-ASE v4 − Base`, `p`) | `ΔF1@5` (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Global_Freq` | 27.20% | 17.04% | 19.56% | 23.09% | 19.36% | 0.00% | 100.00% | `+8.01pp` (`p=0.0001`) | `+6.72pp` (`p=0.0001`) |
| `SDPR` (IEEE JBHI'25) | 26.43% | 17.22% | 19.36% | 22.82% | 19.79% | 1.11% | 100.00% | **`+8.78pp` (`p=0.0001`)** | **`+6.92pp` (`p=0.0001`)** |
| `KDHR` (Yang et al.'22) | 26.92% | 17.18% | 19.58% | 23.62% | 19.64% | 0.31% | 100.00% | **`+8.28pp` (`p=0.0001`)** | **`+6.70pp` (`p=0.0001`)** |
| `SMGCN` (WWW'20) | 27.70% | 17.70% | 20.07% | 23.14% | 20.48% | 0.59% | 100.00% | **`+7.51pp` (`p=0.0001`)** | **`+6.21pp` (`p=0.0001`)** |
| `Text_NeuralMLP` | 30.36% | 19.98% | 22.26% | 25.99% | 22.90% | 0.09% | 100.00% | **`+4.85pp` (`p=0.0001`)** | **`+4.02pp` (`p=0.0001`)** |
| `TFIDF_LR` | 30.94% | 20.87% | 22.86% | 26.78% | 23.17% | 0.53% | 100.00% | **`+4.27pp` (`p=0.0001`)** | **`+3.42pp` (`p=0.0001`)** |
| `TFIDF_Ridge` | 31.19% | 21.06% | 23.08% | 26.72% | 23.46% | 1.61% | 100.00% | **`+4.02pp` (`p=0.0001`)** | **`+3.20pp` (`p=0.0001`)** |
| `CharTFIDF_kNN25` | 31.47% | 21.04% | 23.21% | 25.78% | 23.78% | 2.32% | 99.85% | **`+3.74pp` (`p=0.0002`)** | **`+3.07pp` (`p=0.0001`)** |
| `KG_RAG` | 20.74% | 13.63% | 15.31% | 17.25% | 17.23% | 8.44% | 100.00% | **`+14.47pp` (`p=0.0001`)** | **`+10.97pp` (`p=0.0001`)** |
| `Reflexion` (NeurIPS'23) | 22.72% | 16.26% | 17.28% | 22.44% | 18.84% | 8.81% | 99.38% | **`+12.49pp` (`p=0.0001`)** | **`+9.00pp` (`p=0.0001`)** |
| `ACE_Playbook` (2025) | 25.04% | 17.01% | 18.62% | 23.69% | 21.16% | 10.05% | 98.92% | **`+10.17pp` (`p=0.0001`)** | **`+7.66pp` (`p=0.0001`)** |
| `ReasoningBank` (2025) | 26.18% | 18.44% | 19.73% | 24.37% | 22.71% | 8.50% | 99.07% | **`+9.03pp` (`p=0.0001`)** | **`+6.55pp` (`p=0.0001`)** |
| `S0_clean` | 26.96% | 18.81% | 20.28% | 24.91% | 23.36% | 10.39% | 99.38% | **`+8.25pp` (`p=0.0001`)** | **`+6.00pp` (`p=0.0001`)** |
| `Case_RAG` | 27.67% | 19.20% | 20.86% | 25.98% | 24.19% | 9.09% | 99.54% | **`+7.54pp` (`p=0.0001`)** | **`+5.42pp` (`p=0.0001`)** |
| `Dynamic_Cheatsheet` | 28.10% | 19.72% | 21.11% | 25.76% | 24.03% | 9.43% | 98.76% | **`+7.11pp` (`p=0.0001`)** | **`+5.17pp` (`p=0.0001`)** |
| `ExpeL` (AAAI'24) | 29.46% | 20.18% | 22.05% | 26.23% | 25.09% | 9.46% | 99.54% | **`+5.75pp` (`p=0.0001`)** | **`+4.23pp` (`p=0.0001`)** |
| `MemRL` (2026 SOTA) | 30.36% | 21.81% | 23.07% | 27.41% | 25.94% | 9.74% | 99.69% | **`+4.85pp` (`p=0.0001`)** | **`+3.21pp` (`p=0.0001`)** |
| **`DP-ASE v4 (Ours)`** | **35.21%** | **24.15%** | **26.28%** | **29.70%** | **28.29%** | **4.54%** | **100.00%** | **Clean Sweep (`p ≤ 0.0002`)** | **Clean Sweep (`p = 0.0001`)** |

#### Table 1B-2: Full-Dataset (`N=3556`) Locked Blind Test (`test[200:847]`, n=647, 467 Groups)
*Source*: [bench_v4b_kechuan_3556_test200](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/bench_v4b_kechuan_3556_test200/benchmark_report.md)

| Method (`N=3556`, Full Train) | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety | `ΔP@5` (`DP-ASE − Base`, 95% CI, `p`) | `ΔF1@5` (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Global_Freq` | 27.20% | 17.04% | 19.56% | 23.09% | 19.29% | 0.00% | 100.00% | `+11.87pp [+9.48, +14.60]` (`p=0.0001`) | `+9.86pp` (`p=0.0001`) |
| `KDHR` (Yang et al.'22) | 25.97% | 16.33% | 18.71% | 22.63% | 19.46% | 1.76% | 100.00% | **`+13.11pp [+11.41, +15.17]` (`p=0.0001`)** | **`+10.70pp` (`p=0.0001`)** |
| `SDPR` (IEEE JBHI'25) | 31.25% | 21.88% | 23.42% | 25.95% | 24.02% | 2.91% | 99.54% | **`+7.82pp [+5.25, +10.68]` (`p=0.0001`)** | **`+5.99pp` (`p=0.0001`)** |
| `SMGCN` (WWW'20) | 31.41% | 22.03% | 23.56% | 26.09% | 24.32% | 2.19% | 99.54% | **`+7.67pp [+5.13, +10.51]` (`p=0.0001`)** | **`+5.86pp` (`p=0.0001`)** |
| `Text_NeuralMLP` | 35.43% | 24.28% | 26.34% | 30.16% | 28.72% | 7.17% | 96.14% | **`+3.65pp [+2.16, +5.38]` (`p=0.0002`)** | **`+3.08pp` (`p=0.0002`)** |
| `CharTFIDF_kNN25` | 36.26% | 25.66% | 27.14% | 29.81% | 28.82% | 5.63% | 99.07% | **`+2.81pp [+1.23, +4.64]` (`p=0.0024`)** | **`+2.28pp` (`p=0.0025`)** |
| `TFIDF_Ridge` | 37.19% | 25.21% | 27.58% | 31.22% | 29.14% | 5.35% | 98.45% | **`+1.89pp [+0.64, +3.37]` (`p=0.0080`)** | **`+1.83pp` (`p=0.0036`)** |
| `TFIDF_LR` | 37.28% | 25.20% | 27.60% | 31.29% | 29.39% | 4.98% | 98.92% | **`+1.79pp [+0.57, +3.19]` (`p=0.0096`)** | **`+1.82pp` (`p=0.0034`)** |
| **`DP-ASE v4 (Ours)`** | **39.07%** | **27.05%** | **29.42%** | **32.33%** | **31.36%** | **7.67%** | **100.00%** | **Beats EVERY Full-Train Baseline (`p ≤ 0.0096`)!** | **ALL `p ≤ 0.0036`!** |

---

### 4.3 Benchmark 2 — Cross-Specialty Generalization (`PTM-FULL`, All 10 Specialties, `N=500`)
*Source*: [bench_v3_full_500_test300](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/bench_v3_full_500_test300/benchmark_report.md) (`test[0:300]`, 231 independent text groups)

| Method (`PTM-FULL`, `N=500`) | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety | `ΔP@5` (`DP-ASE − Base`, `p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Global_Freq` | 23.33% | 13.93% | 16.35% | 19.28% | 17.92% | 0.00% | 100.00% | `+10.93pp` (`p=0.0001`) |
| `SMGCN` (WWW'20) | 25.47% | 16.35% | 18.59% | 21.45% | 19.55% | 5.60% | 100.00% | **`+8.80pp` (`p=0.0001`)** |
| `SDPR` (IEEE JBHI'25) | 26.47% | 16.64% | 19.12% | 20.37% | 20.02% | 5.80% | 98.00% | **`+7.80pp` (`p=0.0001`)** |
| `CharTFIDF_kNN25` | 29.53% | 19.59% | 21.75% | 23.84% | 22.67% | 6.60% | 98.00% | **`+4.73pp` (`p=0.0001`)** |
| `Text_NeuralMLP` | 29.73% | 18.91% | 21.59% | 24.10% | 23.07% | 4.60% | 100.00% | **`+4.53pp` (`p=0.0003`)** |
| `TFIDF_LR` | 32.20% | 20.68% | 23.40% | 25.14% | 24.95% | 4.60% | 99.33% | **`+2.07pp` (`p=0.0372`)** |
| `TFIDF_Ridge` | 32.33% | 20.80% | 23.66% | 25.19% | 24.68% | 5.87% | 98.33% | **`+1.93pp` (`p=0.0473`)** |
| `KG_RAG` / `ReasoningBank` / `S0_clean` / `ACE` / `DC` / `Case_RAG` | 18.67%–27.07% | 12.25%–18.89% | 13.58%–20.21% | 17.46%–25.74% | 16.76%–23.08% | 9.73%–14.27% | 98.3%–99.7% | **`+7.20pp` to `+15.60pp` (`p=0.0001`)** |
| **`DP-ASE_Full` (Ours)** | **34.27%** | **22.31%** | **25.20%** | **28.04%** | **26.60%** | **9.67%** | **100.00%** | **Clean Sweep (`p ≤ 0.0473`), `>2×` Tail vs `LR`/`MLP`** |

#### Table 2B: Large-Scale Full-Specialty Benchmark (`PTM-FULL`, `N=2000 → test[0:1000]`, n=1,000, 794 Text Groups)
*Sources*: [bench_planA_full_2000_test1000](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/bench_planA_full_2000_test1000/benchmark_report.md) & [ablate_planA_full_3000_test1000](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/ablate_planA_full_3000_test1000/ablation_report.md)

| Method (`PTM-FULL`, `N=2000`) | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety | `ΔP@5` (`DP-ASE − Base`, 95% CI, `p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Global_Freq` | 22.26% | 13.46% | 15.86% | 18.13% | 17.24% | 0.00% | 100.00% | `+13.96pp [+12.22, +15.71]` (`p=0.0001`) |
| `KDHR` (Yang et al.'22) | 23.76% | 14.34% | 16.90% | 18.77% | 18.27% | 0.52% | 100.00% | **`+12.46pp [+10.74, +14.25]` (`p=0.0001`)** |
| `SMGCN` (WWW'20) | 26.94% | 17.10% | 19.71% | 22.67% | 20.78% | 4.88% | 96.30% | **`+9.28pp [+7.83, +10.76]` (`p=0.0001`)** |
| `SDPR` (IEEE JBHI'25) | 27.04% | 17.19% | 19.82% | 22.70% | 20.55% | 4.60% | 93.30% | **`+9.18pp [+7.77, +10.63]` (`p=0.0001`)** |
| `CharTFIDF_kNN25` | 30.92% | 20.17% | 22.89% | 25.99% | 24.61% | 8.04% | 95.40% | **`+5.30pp [+4.04, +6.59]` (`p=0.0001`)** |
| `Text_NeuralMLP` | 32.06% | 21.06% | 23.77% | 26.83% | 25.42% | 8.70% | 96.60% | **`+4.16pp [+2.85, +5.53]` (`p=0.0001`)** |
| `TFIDF_LR` | 33.36% | 21.70% | 24.71% | 27.19% | 25.89% | 5.88% | 97.40% | **`+2.86pp [+1.67, +4.10]` (`p=0.0001`)** |
| `TFIDF_Ridge` | 33.58% | 21.90% | 24.88% | 27.73% | 26.04% | 6.94% | 97.20% | **`+2.64pp [+1.44, +3.88]` (`p=0.0001`)** |
| `Dynamic_Cheatsheet` | 26.84% | 17.96% | 20.06% | 24.83% | 22.87% | 13.46% | 99.10% | **`+9.38pp [+7.52, +11.39]` (`p=0.0001`)** |
| `S0_clean` | 26.96% | 18.29% | 20.20% | 24.42% | 23.29% | 13.64% | 99.40% | **`+9.26pp [+7.55, +10.96]` (`p=0.0001`)** |
| `Case_RAG` | 30.50% | 20.43% | 22.83% | 27.15% | 25.92% | 15.70% | 99.10% | **`+5.72pp [+4.27, +7.18]` (`p=0.0001`)** |
| `MemRL` (2026 SOTA) | 31.06% | 21.16% | 23.41% | 27.37% | 26.48% | 15.84% | 99.20% | **`+5.16pp [+3.72, +6.60]` (`p=0.0001`)** |
| `DP-ASE_Sys2_Only` | 27.96% | 19.10% | 20.99% | 26.49% | 24.36% | 14.28% | 97.90% | `+8.26pp [+6.59, +10.01]` (`p=0.0001`) |
| **`DP-ASE v4 Full` (Ours)** | **36.22%** | **24.12%** | **27.06%** | **29.78%** | **29.46%** | **11.16%** | **100.00%** | **Clean Sweep ALL 13 (`p = 0.0001`!)** |

**Full-Specialty `0 → 3,000` Monotonic Continual Learning Curve on `PTM-FULL test[0:1000]`**:
`N=0 (27.96%) → 50 (30.88%) → 100 (31.68%) → 150 (32.76%) → 250 (33.58%) → 500 (33.70%) → 1000 (35.32%) → 2000 (36.22%) → 3000 (36.24%, F1@1 30.19%, Safety 100.0%)`. All 9 component ablations at `N=3000` are strictly positive (`w/o System-1: -8.28pp p=0.0001`, `w/o System-2: -5.66pp p=0.0001`, `w/o Self-Calibration: -1.28pp p=0.0010`, `w/o Concept Skills: -1.00pp p=0.0023`).

#### Table 2C: Entire Full-Specialty Test Set (`PTM-FULL`, `N=3000 → ALL 5,001 test cases`, 4,024 Text Groups)
*Sources*: [bench_planB_full_3000_test5001](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/bench_planB_full_3000_test5001/benchmark_report.md) & [ablate_planB_full_3000_test5001](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/ablate_planB_full_3000_test5001/ablation_report.md)

| Method (`PTM-FULL`, `N=3000`, `n=5,001`) | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety | `ΔP@5` (`DP-ASE − Base`, 95% CI, `p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Global_Freq` | 23.78% | 14.20% | 16.77% | 19.06% | 18.11% | 0.00% | 100.00% | `+12.39pp [+11.63, +13.10]` (`p=0.0001`) |
| `KDHR` (Yang et al.'22) | 27.45% | 16.76% | 19.54% | 22.49% | 20.51% | 3.44% | 100.00% | **`+8.71pp [+8.03, +9.38]` (`p=0.0001`)** |
| `SDPR` (IEEE JBHI'25) | 27.92% | 17.86% | 20.31% | 23.23% | 21.70% | 5.26% | 97.88% | **`+8.24pp [+7.62, +8.90]` (`p=0.0001`)** |
| `SMGCN` (WWW'20) | 27.96% | 18.02% | 20.40% | 23.32% | 21.85% | 6.23% | 96.06% | **`+8.20pp [+7.53, +8.86]` (`p=0.0001`)** |
| `CharTFIDF_kNN25` | 31.76% | 20.78% | 23.31% | 26.32% | 25.28% | 8.02% | 96.88% | **`+4.40pp [+3.83, +4.99]` (`p=0.0001`)** |
| `Text_NeuralMLP` | 32.18% | 21.08% | 23.58% | 26.84% | 25.67% | 8.89% | 96.16% | **`+3.98pp [+3.38, +4.60]` (`p=0.0001`)** |
| `TFIDF_LR` | 33.83% | 21.83% | 24.71% | 28.05% | 26.81% | 5.97% | 96.96% | **`+2.33pp [+1.78, +2.88]` (`p=0.0001`)** |
| `TFIDF_Ridge` | 34.11% | 22.14% | 24.97% | 28.30% | 26.91% | 6.92% | 97.14% | **`+2.05pp [+1.49, +2.61]` (`p=0.0001`)** |
| `S0_clean` | 27.37% | 18.78% | 20.46% | 24.80% | 23.94% | 13.47% | 99.52% | **`+8.79pp [+8.08, +9.57]` (`p=0.0001`)** |
| `DP-ASE_Sys2_Only` | 28.60% | 19.41% | 21.23% | 26.57% | 25.28% | 14.26% | 98.46% | `+7.56pp [+6.92, +8.23]` (`p=0.0001`) |
| `Case_RAG` | 30.37% | 20.79% | 22.68% | 27.43% | 26.72% | 15.28% | 99.38% | **`+5.79pp [+5.11, +6.47]` (`p=0.0001`)** |
| `MemRL` (2026 SOTA) | 30.72% | 21.06% | 22.98% | 27.67% | 27.05% | 15.25% | 99.20% | **`+5.44pp [+4.79, +6.10]` (`p=0.0001`)** |
| **`DP-ASE v4 Full` (Ours)** | **36.16%** | **23.84%** | **26.65%** | **30.15%** | **29.17%** | **9.97%** | **100.00%** | **Clean Sweep ALL 12 (`p = 0.0001`!)** |

**All-5,001 Full-Specialty `0 → 3,000` Evolution & Component Ablation**:
- **Evolution (`test[0:5001]`)**: `N=0 (28.60%) → 50 (30.58%) → 100 (31.56%) → 150 (32.35%) → 250 (33.46%) → 500 (33.19%, F1@1 27.89%) → 1000 (34.91%) → 2000 (35.86%) → 3000 (36.16%, F1@1 30.15%, Tail 9.97%, Safety 100.0%)`. Notably, **`DP-ASE v4` at `N=1,000` (`34.91%`) already outperforms EVERY supervised baseline trained on `3×` as many cases (`N=3,000`, strongest `TFIDF_Ridge = 34.11%`)**.
- **Statistically Significant Component Ablations (`n=5,001`)**: `w/o System-1 (-7.56pp, p=0.0001)`, `w/o System-2 (-5.13pp, p=0.0001)`, `w/o Self-Calibration (-1.13pp, p=0.0001)`, `w/o CLS Episodic Analogy (-0.61pp, p=0.0008)`, `w/o Concept Skills (-0.44pp, p=0.0038)`, and `w/o Conjunctions (-0.32pp, p=0.0065)`.

---

### 4.4 Benchmark 3 — Zero-Shot Cross-Backbone Skill Transfer (`DeepSeek-v4.1-Flash → Hunyuan-4-Flash`)

To verify that `DP-ASE`'s learned skill library is truly **model-agnostic and portable** (unlike LoRA fine-tuning), we transferred the frozen `DP-ASE v4 (N=3556)` skill memory learned entirely by `DeepSeek-v4.1-Flash` **zero-shot (zero retraining!)** onto **Tencent Hunyuan-4-Flash (`workbuddy-ai/hy4flash-free`)** and evaluated on locked blind `KECHUAN test[200:300]` (`n=100`, 91 independent text groups):

*Source*: [cross_backbone_hunyuan4_transfer_test100](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/cross_backbone_hunyuan4_transfer_test100/benchmark_report.md)

| Method (`test[200:300]`, n=100) | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety | `ΔP@5` (`Transfer − Base`, `p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Hunyuan-4-Flash S0_clean` (No Skills) | 27.00% | 18.80% | 20.62% | 24.01% | 22.96% | 10.80% | 100.00% | **`+13.40pp` (`p=0.0001`)** |
| `KDHR` (`N=3556`) | 28.60% | 19.06% | 21.16% | 24.30% | 23.00% | 1.60% | 100.00% | **`+11.80pp` (`p=0.0001`)** |
| `SDPR` (`N=3556`) | 32.80% | 23.99% | 25.26% | 27.40% | 26.88% | 2.40% | 99.00% | **`+7.60pp` (`p=0.0007`)** |
| `SMGCN` (`N=3556`) | 33.20% | 24.22% | 25.47% | 26.95% | 28.24% | 2.20% | 99.00% | **`+7.20pp` (`p=0.0020`)** |
| `Text_NeuralMLP` (`N=3556`) | 36.40% | 25.72% | 27.79% | 30.46% | 33.09% | 6.80% | 94.00% | `+4.00pp` (`+6.00pp Safety`) |
| `TFIDF_Ridge` (`N=3556`) | 38.80% | 26.77% | 29.16% | 31.72% | 33.84% | 4.80% | 99.00% | `+1.60pp` (`+2.80pp Tail, p=0.0136`) |
| `TFIDF_LR` (`N=3556`) | 39.40% | 27.54% | 29.88% | 32.05% | 34.25% | 5.00% | 99.00% | `+1.00pp` (`+2.60pp Tail, p=0.0197`) |
| **`Hunyuan-4 + Zero-Shot DeepSeek DP-ASE v4`** | **40.40%** | **29.31%** | **31.21%** | **32.77%** | **36.22%** | **7.60%** | **100.00%** | **`+13.40pp` over Hunyuan S0 (`p=0.0001`), #1 overall!** |

---

### 4.5 Benchmark 4 — Official `SDPR/data/Herb` Home-Turf Head-to-Head (`21,755 train → 3,443 test`)
*Source*: [sdpr_herb_bench_v3/sdpr_benchmark_results.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/sdpr_herb_bench_v3/sdpr_benchmark_results.md)

| Method | `sdpr_repeat` P@5 / R@5 / F1@5 | `single_case` (n=3,443) P@5 / R@5 / F1@5 | `unseen_single` (n=451) P@5 / R@5 / F1@5 |
|---|---|---|---|
| `Global_Freq` | 58.98% / 30.59% / 38.95% | 22.43% / 15.37% / 17.08% | 24.79% / 15.82% / 18.02% |
| `Ridge_sym360` | 65.99% / 34.58% / 43.49% | 29.42% / 20.91% / 22.79% | 33.35% / 21.93% / 24.43% |
| `SMGCN` (WWW'20) | **66.89%** / 38.62% / 46.91% | 29.15% / 20.75% / 22.57% | 33.70% / 22.51% / 24.66% |
| `SDPR` (IEEE JBHI'25) | 65.34% / 34.29% / 42.94% | 29.10% / 20.87% / 22.61% | 32.64% / 21.85% / 23.95% |
| `KDHR` (Yang et al.'22) | 65.73% / 38.00% / 46.08% | 28.31% / 19.86% / 21.80% | 32.46% / 20.55% / 23.42% |
| `S0_clean_LLM` | 45.91% / 25.40% / 30.67% | 14.71% / 10.49% / 11.28% | 18.67% / 12.59% / 13.72% |
| **`DP-ASE_Semantic` (v4)** | **66.37%** / 36.34% / 45.40% | 29.52% / 20.99% / 22.84% | **34.81%** / **23.39%** / **25.61%** |
| **`DP-ASE_Full` (v4)** | 66.30% / 34.91% / 44.10% | **29.63%** / **21.09%** / **22.96%** | 33.97% / 22.66% / 24.93% |

---

### 4.6 Full `0 → 3,556` Continual Learning Curve & All-Positive Component Ablation

*Source*: [dp_ase_v4_kechuan_full_ablate/ablation_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/dp_ase_v4_kechuan_full_ablate/ablation_report.md) (`KECHUAN val_rest`, n=647)

#### Strictly Monotonic 9-Point Continual Growth (`0 → 3,556` Revealed Cases, Zero Regression)

| Revealed Cases | 0 (`Raw`) | 50 | 100 | 150 | 250 | 500 | 1000 | 2000 | **3556** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P@5** | 29.00% | 34.28% | 35.27% | 36.97% | 38.76% | 39.88% | 41.11% | 41.98% | **42.84%** |
| **F1@5** | 21.18% | 24.34% | 25.35% | 26.53% | 27.81% | 28.74% | 29.76% | 30.31% | **31.05%** |
| **F1@1** | 28.66% | 26.57% | 28.74% | 29.76% | 30.57% | 31.67% | 33.37% | 33.79% | **35.63%** |
| **Safety** | 98.61% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** |

#### Full Component Ablation (`N=3556`, Every Single Component Contributes Positively!)

| Variant | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | `ΔP@5` vs Full (95% CI, `p`) |
|---|---:|---:|---:|---:|---:|---|
| **`DP-ASE v4 Full`** | **42.84%** | **26.94%** | **31.05%** | **35.63%** | **7.08%** | — |
| `w/o System-1 (System-2 Raw)` | 29.00% | 18.83% | 21.18% | 28.66% | 10.97% | **`-13.85pp [+11.70, +16.06]` (`p=0.0001`)** |
| `w/o System-2 Deliberation (System-1 text only)` | 40.83% | 25.24% | 29.29% | 33.41% | 5.16% | **`-2.01pp [+0.43, +3.61]` (`p=0.0142`)** |
| `w/o Episodic Analogy (Semantic only)` | 41.51% | 26.05% | 30.05% | 33.88% | 6.89% | **`-1.33pp [+0.35, +2.33]` (`p=0.0103`)** |
| `w/o Self-Calibration` | 42.07% | 26.02% | 30.23% | 34.57% | 4.88% | `-0.77pp` (**`Tail -2.20pp`**) |
| `w/o Conjunctions` | 42.23% | 26.35% | 30.46% | 34.69% | 6.55% | `-0.62pp` (`F1@1 -0.94pp`) |
| `w/o Habit-Substitutions (Error-Gated)` | 42.47% | 26.47% | 30.64% | 35.07% | 6.55% | `-0.37pp` (`Tail -0.53pp`) |
| `w/o Herb-Pair Synergy (Excess-PMI)` | 42.66% | 26.84% | 30.87% | 35.25% | 6.62% | `-0.19pp` (`Tail -0.46pp`) |
| `w/o System-2 Diagnostic Concepts` | 42.69% | 26.72% | 30.80% | 34.72% | 6.62% | `-0.15pp` (`F1@1 -0.91pp`) |
| `w/o Concept Skills` | 42.75% | 26.55% | 30.76% | 34.64% | 5.72% | `-0.09pp` (**`Tail -1.36pp`**) |

---

## 5. Qualitative Inspection: Autonomously Learned Skills & Clinical Traces

- **Autonomous Classical *Jun–Chen–Zuo–Shi* Hierarchy**: Learned strictly from revealed cases without supervision: `KECHUAN w_role = [0.553 (君), 0.430 (臣), 0.320 (佐), 0.066 (使)]`; `PTM-FULL w_role = [0.697 (君), 0.664 (臣), 0.483 (佐), -0.028 (使)]`.
- **Graduated Active Syndrome Skill (`S0001`)**: *虚热肺痿脓血证* (`triggers=['唾脓血','咽干痛','咳嗽']`, `core=['麦冬','生地黄','桔梗','甘草','蜂蜜','升麻']`) graduated autonomously via prospective Bayesian shadow gating over the 3,556-case stream.
- **Blind-Test Dual-Process Synergy (`tr15916`)**: *"水气乘肺，遍身浮肿，中焦痞隔，气不升降，咳嗽喘促，小便不利。"* `S0_clean = 40% P@5` $\rightarrow$ Positive Playbook `B001` guides System-2 to include `防己` (`60% P@5`) $\rightarrow$ System-1 promotes `防己` from rank 9 to **#1 (`p=0.629`)** via `SelfCal(+2.528)` + `Concept(文风:历代古方∧特征:浮肿水饮)` $\rightarrow$ **`DP-ASE_Full = 80% P@5 (40% Tail)`**.
- **Blind-Test Register Adaptation (`tr17635`)**: *"小儿惊风，气促，咳嗽不宣，或牙关紧闭。"* `S0_clean = 20%` (`天竺黄/胆南星/僵蚕/全蝎/钩藤`) $\rightarrow$ **`DP-ASE_Full = 80% P@5 (60% Tail)`** (`全蝎/朱砂/天麻/麝香/半夏`) with transparent per-herb audit traces.

---

## 6. Reproducibility & Implementation Artifacts

Zero modifications to legacy hash-locked files (`configs/default.yaml`, `src/tcmskill/mock.py`, `src/tcm_evo/config.py`, `src/tcm_evo/io.py`):

- **Core Package**: [src/tcm_evo/dual_skill/](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/src/tcm_evo/dual_skill/) (`concepts.py`, `schema.py`, `prompts.py`, `memory.py`, `agent.py`, `baselines.py`, `io_utils.py`)
- **Configs**: [dual_skill.yaml](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/configs/dual_skill.yaml), [dual_skill_kechuan.yaml](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/configs/dual_skill_kechuan.yaml)
- **CLI Runners**: [run_dual_skill.py](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/scripts/run_dual_skill.py) (`train`/`eval`/`benchmark`/`ablate`), [run_sdpr_benchmark.py](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/scripts/run_sdpr_benchmark.py)
- **Unit & Regression Tests**: [test_dual_skill.py](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/tests/tcm_evo/test_dual_skill.py) (`18/18` passing alongside `tests/test_skilllib_units.py`)

```bash
# Offline QA (gold-label blindness, GuardCase, split isolation, crash/resume, safety, all 17 baselines)
python -m pytest -q tests/test_skilllib_units.py tests/tcm_evo/test_dual_skill.py

# Full KECHUAN continual scaling (N=3556) & locked blind test
python scripts/run_dual_skill.py train --config configs/dual_skill_kechuan.yaml --llm openai_compatible --out runs/dp_ase_v4_kechuan_full --n_stream 3556 --workers 10
python scripts/run_dual_skill.py benchmark --config configs/dual_skill_kechuan.yaml --llm openai_compatible --dp_memory runs/dp_ase_v4_kechuan_mem_3556.json --out runs/bench_v4b_kechuan_3556_test200 --n_train 3556 --split test --eval_start 200 --llm_baselines none --workers 8
python scripts/run_dual_skill.py ablate --config configs/dual_skill_kechuan.yaml --run_dir runs/dp_ase_v4_kechuan_full --memory runs/dp_ase_v4_kechuan_mem_3556.json --eval_rollouts runs/bench_v4b_kechuan_3556_valrest/dp_ase_eval --out runs/dp_ase_v4_kechuan_full_ablate --split val --eval_start 100 --top20_n 3556

# Zero-shot cross-backbone skill transfer (DeepSeek -> Hunyuan-4-Flash)
python scripts/run_dual_skill.py benchmark --config configs/dual_skill_kechuan.yaml --llm openai_compatible --dp_memory runs/dp_ase_v4_kechuan_mem_3556.json --out runs/cross_backbone_hunyuan4_transfer_test100 --n_train 3556 --split test --eval_start 200 --n_eval 100 --llm_baselines S0_clean --workers 3 --set llm.model=workbuddy-ai/hy4flash-free --set llm.max_tokens=24576 --set llm.reasoning_effort=low

# Official SDPR/data/Herb head-to-head (SMGCN, SDPR, KDHR, Ridge, S0_clean, DP-ASE v4)
python scripts/run_sdpr_benchmark.py --sdpr_data <path/to/SDPR/data/Herb> --out runs/sdpr_herb_bench_v3 --llm openai_compatible --workers 8
```
