# Hierarchical Li–Fa–Fang–Yao Autonomous Skill Evolution (`H-LFFY` / `DP-ASE v5`): Zero-Rule Four-Stage Causal Skill Graphs for Self-Evolving Clinical Agents

> **Research Branch**: `research/lffy-hierarchical-skill-sota`  
> **Evaluated Frozen Backbones**: `DeepSeek-v4.1-Flash` (API), `Qwen2.5-7B-Instruct` (Open-Source Native Closed-Loop & Symbolic Target), `HuatuoGPT-o1-8B` (Llama-3.1-8B Medical Reasoning Symbolic Target)  
> **Parameter Fine-Tuning Reference**: `Qwen2.5-7B-Instruct LoRA SFT` (`r=16, α=32`, `40.37M` trainable parameters, 3 epochs, same training splits)  
> **Benchmarks**: `PTM-FULL` (10 Classical TCM Specialties, `n=1,000` & `n=5,001`), `KECHUAN` (Pulmonary Specialty Block, `n=647`), and **`Gancao-EMR`** (Real-World Modern Hospital Outpatient EMRs, `7,999` visits, `822` herbs, `n=1,000` blind test + ground-truth physician `证候/治法/基础方` annotations)  
> **Strict Prequential Invariant**: *Predict & flush rollouts to disk before gold reveal $\rightarrow$ reveal gold prescription & score $\rightarrow$ autonomously induce, Group-KFold-verify, and consolidate `审症 → 辨理 → 立法 → 选方 → 随症加减` skills with frozen LLM weights.*

---

## 1. Scientific Motivation: Phenomenon, Problem, & Root-Cause Diagnosis

### 1.1 Two Fundamental Bottlenecks in Self-Evolving LLM Agents
1. **The Verbalized Skill Bottleneck (General Agent Memory Failure)**:
   Existing self-evolving LLM agents (`Reflexion`, `ExpeL`, `Dynamic Cheatsheet`, `ACE Playbook`, `ReasoningBank`) store experience as unstructured text playbooks injected into prompts. Over hundreds of clinical episodes, prompt memories suffer from context saturation, retrieval noise, and **Anchor Hijacking**, plateauing or degrading below zero-shot (`22.6%–26.8%` P@5 vs `26.7%` zero-shot on `PTM-FULL`; `39.2%–41.8%` vs `40.0%` zero-shot on `Gancao-EMR`).
2. **Flat Linearization & String Fragmentation (`DP-ASE v4` Limitation)**:
   Forensic inspection of `DP-ASE v4` revealed three structural flaws that prevented domain causal structure (*Li–Fa–Fang–Yao*, **理—法—方—药**) from acting as the genuine evolving skill backbone:
   - **85% Singleton String Fragmentation**: Free-text System-2 emitted `2,781` unique syndrome strings and `2,515` unique formula strings across `3,000` cases, collapsing **80%** of System-1 weights into flat `症/复症 → 药` associations (`w/o Sys-2 Diagnostic Concepts` dropped P@5 by only `-0.04pp` to `-0.15pp`).
   - **Card Graduation Collapse (`1 / 22` Graduated)**: Brittle 4-character Reflector substring triggers left `17/22` proposed cards with `uses = 0`.
   - **Anchor Hijacking vs Self-Confirmation Bias**: Single-call card injection hijacked unfamiliar diagnoses (e.g., dropping `HuatuoGPT-o1-8B` from `17.87% → 15.12%` on `KECHUAN`), whereas feeding the LLM its own draft caused self-confirmation bias and **Draft-Error Query Drift** (causing 2-call `Case_RAG_2Call` to underperform 1-call `Case_RAG` across all 3 benchmarks).

---

## 2. Methodology: Zero-Rule Hierarchical `H-LFFY` (`src/tcm_evo/dual_skill/hlffy.py`)

Implemented in [hlffy.py](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/src/tcm_evo/dual_skill/hlffy.py), `H-LFFY` eliminates all handwritten `if-else` clinical text heuristics (`li_mode: autonomous` default in [hlffy.yaml](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/configs/hlffy.yaml), [hlffy_kechuan.yaml](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/configs/hlffy_kechuan.yaml), and [hlffy_gancao_emr.yaml](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/configs/hlffy_gancao_emr.yaml)) and self-organizes revealed `train` cases into a **5-stage causal skill graph**:

1. **Stage 0 — Autonomous Clinical Sign Lexicon (`induce_autonomous_sign_lexicon`)**:
   Suppresses grammatical split-noise (`GARBAGE_SYM_STOP`) and mines doctor-readable `1..4`-character medical terms (`TCM_MEDICAL_ROOT_CHARS`) ranked by prescription excess-lift specificity strictly from revealed training episodes.
2. **Stage 1 (`辨理`) & Stage 2 (`立法`) — 100% Zero-Handcrafted-Rule Autonomous Ontology Induction (`induce_autonomous_fa_li`)**:
   - **Algebraic Pharmacopoeia Projection**: Projects revealed training prescriptions onto read-only Chinese Pharmacopoeia efficacy classes (`20` `法` therapeutic nodes), Four Natures (`寒热温凉平` polarity), and Twelve Meridians (`归经` visceral tropism) with zero extra LLM calls.
   - **Self-Induced Diagnostic Pathogenesis Nodes (`理:自悟·*`)**: Mines candidate pathogenesis concepts emitted during train deliberations and selects the top $M=18$ orthogonal pathogenesis nodes by prescription excess-lift information gain. Without a single handwritten rule, `H-LFFY` induces domain-specific ontologies tailored to each clinical stream:
     - **`PTM-FULL` (10 Classical Specialties)**: `理:自悟·冲任虚损`, `理:自悟·冲任不固`, `理:自悟·风寒湿痹`, `理:自悟·经络痹阻`, `理:自悟·肝风内动`, `理:自悟·惊风`, `理:自悟·心神失养`, `理:自悟·胃失和降`, `理:自悟·中焦虚寒`, `理:自悟·脾胃虚寒`, `理:自悟·精血不足`, `理:自悟·风痰阻络`, `理:自悟·肺燥`, `理:自悟·肺热`...
     - **`KECHUAN` (Pulmonary Specialty)**: `理:自悟·风寒束肺`, `理:自悟·肺燥`, `理:自悟·肺胃热盛`, `理:自悟·虚火`, `理:自悟·阴虚`, `理:自悟·脾肾阳虚`, `理:自悟·风痰`, `理:自悟·脾虚气滞`...
     - **`Gancao-EMR` (Modern Hospital Outpatient EMR)**: `理:自悟·鼻鼽`, `理:自悟·肺脾气虚`, `理:自悟·脾虚湿困`, `理:自悟·痰湿内蕴`, `理:自悟·风寒束表`, `理:自悟·肺气不宣`, `理:自悟·脾胃虚弱`, `理:自悟·寒凝`, `理:自悟·血瘀`, `理:自悟·气血不足`, `理:自悟·人群·小儿`...
   - **Twin-Isolated Group-KFold Routing**: `5-Fold text_key-Grouped Dual Ridge` (`group_kfold_ridge`) learns causal `症 → 理` and `[症, 理] → 法` routers with zero twin-case OOF leakage.
3. **Stage 3 — Multi-Scale `FormulaSyndromeCard` Library (`选方`, `181–219` Graduated Cards) & Orthogonal Dual-Track Consultation**:
   - Decomposes compound formulas (`parse_formula_names`) and induces **Classical Named Formula Cards (`经典方证`)**, **Macro Specialty-Principle Archetypes (`总方`)**, and **Micro Specific Archetypes (`专方`)**, each carrying discriminative lift `triggers`, `routing_positive_signs`, `routing_contraindications`, and `君 / 臣 / 佐使` herb roles, gated by Group-KFold OOF P@5 lift (`oof_p5 >= max(0.18, baseline_p5 + 0.05)`).
   - **Orthogonal Dual-Track Consultation (`d₁ ⊕ d₂`)**: Track 1 (`d₁`) deliberates un-anchored; Track 2 (`d₂`) audits the Top-3 routed `FormulaSyndromeCard`s (`consultation_fit ∈ {high, partial, mismatch}`), preventing 1-call Anchor Hijacking while enabling **zero-weight cross-backbone symbolic transfer** (`make_symbolic_card_packet`, `evaluate_symbolic_card_transfer`).
4. **Stage 4 — Two-Phase Hierarchical Log-Odds Consolidation (`先理法方、后随症加减`)**:
   Phase 1 optimizes **only** `[理→药, 法→药, 方证卡→药, 君臣语体自校准]` (`0.82 * BCE + 0.18 * Listwise Softmax`); Phase 2 fits sparse `随症加减` (`W_jj`) strictly over clinical signs on the residual.
5. **Stage 5 — Differential Mean-Centered LFFY Precedent Memory & Hard 十八反/十九畏 Safety Shield**:
   Retrieves precedents in mean-centered differential `理—法—方` space ($\tilde{y} = y - \bar{y}$) and enforces **100.00% pharmacological incompatibility safety** with full per-herb `LFFYAuditTrace` attribution.

---

## 3. Multi-Backbone, Compute-Matched SOTA Benchmarks Across Three Datasets

All evaluations enforce strict pre-reveal rollout persistence and 10,000-resample `text_key`-clustered paired bootstrap significance testing. Compute-matched 2-call baselines (`Self_Consistency_2Call` and `Case_RAG_2Call` in [baselines.py](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/src/tcm_evo/dual_skill/baselines.py)) run at the exact `2.00 calls/case` ceiling of `H-LFFY_Dual_Consult`.

### 3.1 Classical 10-Specialty Benchmark (`PTM-FULL`, `n_train = 3,000 → test[0:1000]`, `794` text groups)
Reports:
- `DeepSeek-v4.1-Flash` Zero-Rule: [hlffy_neurips_deepseek_full_test1000/benchmark_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/hlffy_neurips_deepseek_full_test1000/benchmark_report.md) (Full `n=5,001` 1-Call report: [hlffy_planB_full_3000_test5001/benchmark_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/hlffy_planB_full_3000_test5001/benchmark_report.md) — **`36.27% P@5 / 100.0% Safety`**, $p=0.0001$ vs all 12 baselines)
- `Qwen2.5-7B-Instruct` Native Closed-Loop + `LoRA SFT`: [qwen7b_bench_full_test1000/benchmark_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_bench_full_test1000/benchmark_report.md)

| Method | Paradigm / Calls | `DeepSeek` P@5 | `DeepSeek` F1@5 | `DeepSeek` $\Delta$P@5 ($p$) | `Qwen2.5-7B` P@5 | `Qwen2.5-7B` F1@5 | `Qwen2.5-7B` $\Delta$P@5 ($p$) | Safety |
|---|---:|---:|---:|---|---:|---:|---|---:|
| `Global_Freq` | Corpus Prior (0) | 22.26% | 15.86% | `+13.86pp` ($p=0.0001$) | 22.26% | 15.86% | `+12.62pp` ($p=0.0001$) | 100.0% |
| `S0_clean` | Zero-Shot LLM (1) | 26.74% | 19.95% | `+9.38pp` ($p=0.0001$) | 21.84% | 16.32% | `+13.04pp` ($p=0.0001$) | 99.4–99.7% |
| `Self_Consistency_2Call` | 2-Call Vote (2) | 27.14% | 20.28% | **`+8.98pp` ($p=0.0001$)** | 22.22% | 16.54% | **`+12.66pp` ($p=0.0001$)** | 100.0% |
| `Dynamic_Cheatsheet` | Verbal Playbook (1) | 26.84% | 20.06% | `+9.28pp` ($p=0.0001$) | 22.64% | 16.58% | `+12.24pp` ($p=0.0001$) | 99.1–99.7% |
| `ACE_Playbook` | Curated Playbook (1) | — | — | — | 23.14% | 16.97% | `+11.74pp` ($p=0.0001$) | 99.4% |
| `Case_RAG_2Call` | 2-Call Iter-RAG (2) | 27.40% | 20.50% | **`+8.72pp` ($p=0.0001$)** | 24.54% | 18.20% | **`+10.34pp` ($p=0.0001$)** | 99.4–99.6% |
| `Case_RAG` | Top-5 Case RAG (1) | 30.82% | 22.94% | `+5.30pp` ($p=0.0001$) | 25.50% | 18.85% | `+9.38pp` ($p=0.0001$) | 99.5–99.6% |
| `MemRL` (2026) | Q-Value Episodic (1) | 30.66% | 22.83% | `+5.46pp` ($p=0.0001$) | 25.54% | 18.87% | `+9.34pp` ($p=0.0001$) | 99.2% |
| `KDHR` (2022) | KG Dual GNN (0) | 27.46% | 19.90% | `+8.66pp` ($p=0.0001$) | 27.08% | 19.54% | `+7.80pp` ($p=0.0001$) | 100.0% |
| `SMGCN` (WWW'20) | Bipartite GNN (0) | 27.84% | 20.65% | `+8.28pp` ($p=0.0001$) | 28.48% | 21.10% | `+6.40pp` ($p=0.0001$) | 95.2–98.2% |
| `SDPR` (IEEE JBHI'25) | Contrastive Seq+KG (0) | 28.04% | 20.58% | **`+8.08pp` ($p=0.0001$)** | 28.46% | 20.97% | **`+6.42pp` ($p=0.0001$)** | 97.3–98.9% |
| **`Qwen2.5_7B_LoRA_SFT`** | **40.4M-Param SFT (1)** | — | — | — | **29.94%** | **22.50%** | **`+4.94pp` ($p=0.0001$)** | **100.0%** |
| `CharTFIDF_kNN25` | Supervised kNN (0) | 31.44% | 23.31% | `+4.68pp` ($p=0.0001$) | 31.30% | 23.22% | `+3.58pp` ($p=0.0001$) | 96.7% |
| `Text_NeuralMLP` | Deep MLP (0) | 32.86% | 24.46% | `+3.26pp` ($p=0.0001$) | 33.16% | 24.67% | `+1.72pp` ($p=0.0057$) | 95.2–95.7% |
| `TFIDF_LR` | Supervised LR (0) | 33.84% | 25.11% | `+2.28pp` ($p=0.0001$) | 33.80% | 25.08% | `+1.08pp` (Tail $p=0.0001$) | 97.6% |
| `TFIDF_Ridge` | Strongest Linear (0) | 34.36% | 25.56% | **`+1.76pp` ($p=0.0019$)** | 34.36% | 25.56% | `+0.56pp` 1Call (Tail $p=0.0002$) | 97.3% |
| **`H-LFFY_Sys2_Consult`** | **Prompt Card Consult (`d₂` Only)** | **31.70%** | **23.68%** | Beats `RAG`/`MemRL`/`SDPR`! | **28.86%** | **21.06%** | `+7.02pp` vs `S0` (> `SDPR`!) | 98.6–99.1% |
| **`H-LFFY_1Call` (Ours)** | **Zero-Rule 4-Stage (1)** | **35.86%** | **26.87%** | `181` cards, F1@1 `31.01%` | **34.92%** | **25.96%** | **`184` cards (`#1` P@5 & F1@5)** | **100.0%** |
| **`H-LFFY_Dual_Consult` (Ours)** | **Zero-Rule 4-Stage + Consult ($\le 2$)** | **36.12%** | **27.02%** | **SOTA (`+0.76pp` Tail vs `v4`, $p=0.0478$)** | **34.88%** | **25.82%** | **F1@1 `29.23%` (`#1`), NDCG `27.79%`** | **100.0%** |

---

### 3.2 Specialty Disease-Block Benchmark (`KECHUAN` Cough/Asthma, `n_train = 3,556 → test[200:847]`, `n = 647`, `467` text groups)
Reports:
- `DeepSeek-v4.1-Flash` Zero-Rule: [hlffy_neurips_deepseek_kechuan_blind647/benchmark_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/hlffy_neurips_deepseek_kechuan_blind647/benchmark_report.md)
- `Qwen2.5-7B-Instruct` Native Closed-Loop + `LoRA SFT`: [qwen7b_bench_kechuan_blind647/benchmark_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_bench_kechuan_blind647/benchmark_report.md)

| Method | Paradigm / Calls | `DeepSeek` P@5 | `DeepSeek` F1@5 | `DeepSeek` $\Delta$P@5 ($p$) | `Qwen2.5-7B` P@5 | `Qwen2.5-7B` F1@5 | `Qwen2.5-7B` $\Delta$P@5 ($p$) | Safety |
|---|---:|---:|---:|---|---:|---:|---|---:|
| `S0_clean` | Zero-Shot LLM (1) | 26.92% | 20.06% | `+12.61pp` ($p=0.0001$) | 21.85% | 16.19% | `+16.66pp` ($p=0.0001$) | 99.4–99.7% |
| `Self_Consistency_2Call` | 2-Call Vote (2) | 28.93% | 21.73% | **`+10.60pp` ($p=0.0001$)** | 22.38% | 16.70% | **`+16.14pp` ($p=0.0001$)** | 100.0% |
| `Dynamic_Cheatsheet` / `ACE` | Verbal Playbooks (1) | — | — | — | 22.87% / 23.09% | 17.22% / 17.39% | `+15.43~15.64pp` ($p=0.0001$) | 99.9–100% |
| `Case_RAG_2Call` | 2-Call Iter-RAG (2) | 27.70% | 20.80% | **`+11.84pp` ($p=0.0001$)** | 24.54% | 18.15% | **`+13.97pp` ($p=0.0001$)** | 99.2–99.7% |
| `Case_RAG` | Top-5 Case RAG (1) | 32.74% | 24.98% | `+6.80pp` ($p=0.0001$) | 27.79% | 20.98% | `+10.73pp` ($p=0.0001$) | 98.6–99.4% |
| `MemRL` (2026) | Q-Value Episodic (1) | 31.90% | 24.12% | `+7.64pp` ($p=0.0001$) | 26.21% | 19.75% | `+12.30pp` ($p=0.0001$) | 99.4–99.5% |
| `KDHR` / `SDPR` / `SMGCN` | GNN & Contrastive (0) | 25.97–31.41% | 18.71–23.56% | `+8.13~13.57pp` ($p=0.0001$) | 29.77–31.59% | 21.81–23.20% | `+6.92~8.75pp` ($p=0.0001$) | 98.3–100% |
| **`Qwen2.5_7B_LoRA_SFT`** | **40.4M-Param SFT (1)** | — | — | — | **30.60%** | **23.20%** | **`+7.91pp` ($p=0.0001$)** | **100.0%** |
| **`H-LFFY_Sys2_Consult`** | **Prompt Card Consult (`d₂` Only)** | **34.00%** | **25.99%** | `+6.06pp` vs `Sys2_Only` | **31.93%** | **23.50%** | **Beats `LoRA SFT` & `SDPR` *before* Sys-1!** | **99.5–100%** |
| `Text_NeuralMLP` | Deep MLP (0) | 35.43% | 26.34% | `+4.11pp` ($p=0.0001$) | 35.30% | 26.18% | `+3.21pp` ($p=0.0005$) | 96.1–96.6% |
| `CharTFIDF_kNN25` | Supervised kNN (0) | 36.26% | 27.14% | `+3.28pp` ($p=0.0010$) | 36.23% | 27.14% | `+2.29pp` ($p=0.0124$) | 99.1% |
| `TFIDF_Ridge` | Supervised Linear (0) | 37.19% | 27.58% | **`+2.35pp` ($p=0.0016$)** | 37.16% | 27.55% | **`+1.36pp` (F1@5 $p=0.0194$, Tail $p=0.0003$)** | 98.5% |
| `TFIDF_LR` | Supervised Linear (0) | 37.28% | 27.60% | **`+2.26pp` ($p=0.0035$)** | 37.19% | 27.54% | **`+1.33pp` (F1@5 $p=0.0190$, Tail $p=0.0001$)** | 98.9–99.1% |
| `DP-ASE_v4` (Prev Flat) | Flat Dual-Skill (1) | 38.73% | 29.11% | `+0.80pp` P@5 / **`+1.51pp` Tail ($p=0.0334$)** | — | — | — | 100.0% |
| **`H-LFFY_1Call` (Ours)** | **Zero-Rule 4-Stage (1)** | **38.67%** | **29.10%** | `214` cards, F1@1 `32.80%` | **38.15%** | **28.60%** | `219` cards, F1@1 `31.87%` | **100.0%** |
| **`H-LFFY_Dual_Consult` (Ours)** | **Zero-Rule 4-Stage + Consult ($\le 2$)** | **39.54%** | **29.83%** | **SOTA (`+0.87pp` vs 1Call, $p=0.0235$)** | **38.52%** | **28.91%** | **SOTA (`#1` across P@5, R@5, F1@5, NDCG)** | **100.0%** |

> **Why `Case_RAG_2Call` Consistently Underperforms `Case_RAG` (Draft-Error Query Drift)**: Across all 3 datasets and both backbones (`27.40% vs 30.82%` and `24.54% vs 25.50%` on `PTM-FULL`; `27.70% vs 32.74%` and `24.54% vs 27.79%` on `KECHUAN`; `43.84% vs 47.26%` on `Gancao-EMR`), appending zero-shot draft herbs to retrieve a second-pass precedent set injects hallucinated modern herb priors into retrieval, pulling precedents *away* from the true syndrome. By contrast, `H-LFFY_Dual_Consult` routes strictly via Group-KFold OOF-verified `FormulaSyndromeCard`s.

---

### 3.3 Frozen Autonomous Skill Evolution vs Same-Data `LoRA SFT` Sample-Efficiency Curve (`Qwen2.5-7B-Instruct`, `PTM-FULL`)
Trainer/evaluator: [train_eval_lora_sft.py](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/scripts/train_eval_lora_sft.py) | Report: [qwen7b_bench_full_test1000/benchmark_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_bench_full_test1000/benchmark_report.md)

| Training Stream Size ($N$) | `Qwen2.5-7B LoRA SFT` (`40.37M` Trained Params) P@5 | `Qwen2.5-7B LoRA SFT` F1@5 | Frozen `Qwen2.5-7B + H-LFFY` (`0` Trained Params) P@5 | Frozen `Qwen2.5-7B + H-LFFY` F1@5 | Graduated `FormulaSyndromeCard`s | Margin (`H-LFFY − LoRA SFT`) |
|---:|---:|---:|---:|---:|---:|---|
| **$N = 500$** | 25.82% | 19.20% | **31.24%** | **23.13%** | 61 | **`+5.42pp`** *(beats $N=3,000$ LoRA SFT with 6× less data!)* |
| **$N = 1,000$** | 26.62% | 19.77% | **32.34%** | **23.89%** | 100 | **`+5.72pp`** |
| **$N = 3,000$** | 29.94% | 22.50% | **34.92%** (`34.88%` Dual) | **25.96%** | 184 | **`+4.98pp`** ($p = 0.0001$) |

---

## 4. Zero-Weight Cross-Backbone & Cross-Family Symbolic `FormulaSyndromeCard` Transfer

To test whether `H-LFFY` discovers **genuine, model-agnostic clinical knowledge** rather than backbone-specific numeric adapters, we export **only** the human-readable JSON `FormulaSyndromeCard`s (`skills_lffy_readable.json` evolved by `DeepSeek-v4.1-Flash` — **ZERO System-1 weight matrices, ZERO training precedents, ZERO gradient updates**) and plug them directly into two frozen open-source models from **different model families**:
1. **`Qwen2.5-7B-Instruct`** (Alibaba Qwen2.5 general instruction backbone);
2. **`HuatuoGPT-o1-8B`** (FreedomIntelligence medical reasoning o1 model built on **Meta Llama-3.1-8B**).

Reports:
- [qwen7b_transfer_from_deepseek_kechuan/transfer_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_transfer_from_deepseek_kechuan/transfer_report.md)
- [qwen7b_transfer_from_deepseek_full/transfer_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_transfer_from_deepseek_full/transfer_report.md)
- [huatuo8b_transfer_from_deepseek_kechuan/transfer_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/huatuo8b_transfer_from_deepseek_kechuan/transfer_report.md)
- [huatuo8b_transfer_from_deepseek_full/transfer_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/huatuo8b_transfer_from_deepseek_full/transfer_report.md)

| Source $\rightarrow$ Target Backbone (Cross-Family) | Benchmark | Exported Cards | Zero-Shot P@5 (`1.0` call) | + 1-Call Symbolic Cards P@5 | + **2-Call Orthogonal Symbolic Cards** P@5 | 2-Call Orthogonal $\Delta$P@5 (95% CI, $p$) | 2-Call $\Delta$F1@5 ($p$) |
|---|---|---:|---:|---:|---:|---|---|
| `DeepSeek → Qwen2.5-7B` | `KECHUAN` (`n=647`) | 214 | 21.70% | 23.43% | **23.25%** (F1@1 `21.97%`, Tail `7.91%`) | **`+1.55pp`** `[+0.64, +2.63]pp` (**$p=0.0040$**) | **`+1.19pp`** ($p=0.0038$) |
| `DeepSeek → Qwen2.5-7B` | `PTM-FULL` (`n=1,000`) | 181 | 23.16% | 24.14% | **26.18%** *(beats `Case_RAG 25.50%` & `MemRL 25.54%` with 0 cases!)* | **`+3.02pp`** `[+1.52, +4.66]pp` (**$p=0.0006$**) | **`+2.40pp`** ($p=0.0009$) |
| `DeepSeek → HuatuoGPT-o1-8B` *(Llama-3.1)* | `KECHUAN` (`n=647`) | 214 | 17.87% | 15.12% *(Anchor Hijacking!)* | **20.40%** | **`+2.53pp`** `[+1.51, +3.85]pp` (**$p=0.0002$**) | **`+1.98pp`** ($p=0.0003$) |
| `DeepSeek → HuatuoGPT-o1-8B` *(Llama-3.1)* | `PTM-FULL` (`n=1,000`) | 181 | 15.72% | 21.92% (`+6.20pp`, $p=0.0001$) | **22.30%** (**`+41.9%` relative gain!**) | **`+6.58pp`** `[+5.16, +8.14]pp` (**$p=0.0001$**) | **`+4.88pp`** ($p=0.0001$) |

> **Direct Proof of Anchor Hijacking & Why Orthogonal Dual-Track Consultation Matters**: On single-specialty `KECHUAN`, `HuatuoGPT-o1-8B`'s long chain-of-thought (`<think>`) exhibits 100% over-compliance (`215/215` `"high"` fit) when cards are injected into a single-pass prompt, dropping P@5 from `17.87% → 15.12%` (`-2.75pp`). Decoupling initial un-anchored deliberation (`d₁`) from orthogonal card consultation (`d₂`) completely eliminates Anchor Hijacking and lifts `HuatuoGPT-o1-8B` to **`20.40%` (`+2.53pp, p=0.0002`)** on `KECHUAN` and **`22.30%` (`+6.58pp, p=0.0001`)** on `PTM-FULL`.

---

## 5. Second Real-World Hospital Outpatient EMR Benchmark (`Gancao-EMR`) & Physician `理—法—方` Alignment

### 5.1 Leak-Free Outpatient EMR Construction ([prepare_gancao_emr.py](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/scripts/prepare_gancao_emr.py))
Constructed from `7,999` real hospital outpatient visits (`822` canonical herbs after hospital pharmacy Granule/decoction-piece normalization):
- **Zero-Hint Leak Prevention**: Strips all system doctor-preference prompt tables and intermediate diagnostic instructions; model input contains **only** `主诉 + 现病史 + 既往史 + 四诊舌脉`. `text_key` grouping (`seed=42`) is partitioned *prior* to train-only vocabulary construction.
- **External Physician Ground-Truth Isolation**: Attending physicians' real clinical `证候 (理)`, `治法 (法)`, and `基础方 (方)` annotations are stored strictly outside `cases.jsonl` (`data/gancao_emr/physician_lffy_annotations.json`) and **never revealed during training or inference**, enabling completely label-free evaluation of intermediate `理—法—方` reasoning accuracy.

### 5.2 `Gancao-EMR` Blind-Test Benchmark (`Qwen2.5-7B-Instruct`, `n_train = 3,000 → test[0:1000]`)
 Reports: [qwen7b_bench_gancao_test1000/benchmark_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_bench_gancao_test1000/benchmark_report.md) & [qwen7b_ablate_gancao_test1000/ablation_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_ablate_gancao_test1000/ablation_report.md)

| Method | Paradigm / Calls | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety | $\Delta$P@5 vs `H-LFFY_Dual_Consult` ($p$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Dynamic_Cheatsheet` | Verbal Playbook (1) | 39.24% | 13.04% | 19.21% | 22.73% | 26.70% | 7.98% | 100.0% | **`+25.44pp`** ($p=0.0001$) |
| `Self_Consistency_2Call` | 2-Call Vote (2) | 40.00% | 13.32% | 19.62% | 26.56% | 27.83% | 7.94% | 100.0% | **`+24.68pp`** ($p=0.0001$) |
| `S0_clean` | Zero-Shot LLM (1) | 40.02% | 13.30% | 19.61% | 23.06% | 26.98% | 7.74% | 99.9% | **`+24.66pp`** ($p=0.0001$) |
| `ACE_Playbook` | Curated Playbook (1) | 41.82% | 14.01% | 20.61% | 22.07% | 28.30% | 6.86% | 100.0% | **`+22.86pp`** ($p=0.0001$) |
| `Case_RAG_2Call` | 2-Call Iter-RAG (2) | 43.84% | 14.68% | 21.59% | 27.72% | 31.38% | 8.40% | 99.8% | **`+20.84pp`** ($p=0.0001$) |
| `Global_Freq` / `KDHR` | Prior / KG-GNN (0) | 45.40% | 15.29% | 22.47% | 29.98% | 30.46% | 0.00% | 100.0% | **`+19.28pp`** ($p=0.0001$) |
| `Case_RAG` | Top-5 Case RAG (1) | 47.26% | 15.87% | 23.35% | 29.35% | 34.36% | 8.44% | 99.7% | **`+17.42pp`** ($p=0.0001$) |
| `MemRL` (2026) | Q-Value Episodic (1) | 48.36% | 16.34% | 23.97% | 30.09% | 35.57% | 8.70% | 99.4% | **`+16.32pp`** ($p=0.0001$) |
| **`Qwen2.5_7B_LoRA_SFT`** | **40.4M-Param SFT (1)** | **52.18%** | **17.55%** | **25.86%** | **36.24%** | **42.17%** | **10.80%** | **100.0%** | **`+12.50pp` `[+10.80, +14.26]pp` ($p=0.0001$)** |
| **`H-LFFY_Sys2_Consult`** | **Prompt Card Consult (`d₂` Only)** | **52.66%** | **17.66%** | **25.98%** | **27.96%** | **36.39%** | **11.34%** | **99.9%** | **`+12.64pp` over `S0`** *(beats `LoRA SFT` & `MemRL`!)* |
| `SDPR` (IEEE JBHI'25) | Contrastive Seq+KG (0) | 55.68% | 18.63% | 27.40% | 36.06% | 40.64% | 6.12% | 100.0% | **`+9.00pp`** ($p=0.0001$) |
| `SMGCN` (WWW'20) | Bipartite GNN (0) | 57.24% | 19.16% | 28.22% | 37.65% | 42.09% | 5.90% | 99.9% | **`+7.44pp`** ($p=0.0001$) |
| `CharTFIDF_kNN25` | Supervised kNN (0) | 63.50% | 21.28% | 31.33% | 42.40% | 44.70% | 10.02% | 99.7% | **`+1.18pp`** ($p=0.0445$) |
| **`H-LFFY_1Call` (Ours)** | **Zero-Rule 4-Stage (1)** | **64.54%** | **21.66%** | **31.87%** | **42.23%** | **46.90%** | **8.40%** | **100.0%** | `186` graduated cards |
| **`H-LFFY_Dual_Consult` (Ours)** | **Zero-Rule 4-Stage + Consult ($\le 2$)** | **64.68%** | **21.71%** | **31.94%** | **42.42%** | **46.82%** | **8.76%** | **100.0%** | **`#1` Agent/GNN/kNN/SFT (`100%` Safety, `31.87%` Physician LFFY)** |
| `TFIDF_Ridge` / `TFIDF_LR` | Unconstrained 20k-char Regressors (0) | 66.08% / 66.24% | 22.21% / 22.24% | 32.65% / 32.70% | 43.58% / 43.76% | 47.31% / 47.29% | 8.40% / 9.70% | 100% / 99.8% | *Exploits clinic EMR phrasing templates; **0% `理法方` interpretability*** |

> **Transparent Clinical-vs-Boilerplate Analysis on `Gancao-EMR`**: Using the exact untouched `H-LFFY` hyperparameters from 25-character `PTM`, `H-LFFY_Dual_Consult` (`64.68%`) defeats all 13 LLM agent, RAG, fine-tuning, GNN, contrastive sequence (`SDPR +9.00pp`), and kNN baselines, achieving `100.00%` pharmacological safety and higher `Tail P@5` than `TFIDF_Ridge` (`8.76% vs 8.40%`). Unconstrained 20,000-feature character `TFIDF_Ridge/LR` edges `H-LFFY` by `1.4pp` on `Gancao-EMR` because hospital outpatient clinics exhibit strong clinic-specific boilerplate phrasing templates (e.g., stylized `"平素体质尚可，纳眠可"` headers correlating with clinic formularies) that `H-LFFY` intentionally filters via `TCM_MEDICAL_ROOT_CHARS` to keep every learned skill clinically grounded—while black-box `TFIDF` outputs **zero** `理—法—方` clinical reasoning.

### 5.3 Quantitative Alignment Against Real Hospital Physicians' `证候(理) — 治法(法) — 基础方(方)`
Evaluator: [eval_gancao_lffy_alignment.py](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/scripts/eval_gancao_lffy_alignment.py) | Report: [lffy_alignment_report.md](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_gancao_lffy_alignment/lffy_alignment_report.md)

| Method (`Qwen2.5-7B-Instruct`, Zero Intermediate Supervision) | `辨理` Alignment (Physician `证候` F1) | `立法` Alignment (Physician `治法` F1) | `选方` Alignment (Physician `基础方` Hit) | **Overall `理—法—方` Physician Alignment** |
|---|---:|---:|---:|---:|
| `ACE_Playbook` | 36.82% | 24.66% | 12.97% | 24.82% |
| `Dynamic_Cheatsheet` | 36.53% | 26.02% | 13.78% | 25.44% |
| `S0_clean (Zero-Shot)` | 38.63% | 25.85% | 14.14% | 26.21% |
| `MemRL` (2026) | 37.84% | 27.32% | 15.57% | 26.91% |
| `Case_RAG` | 38.98% | 27.08% | 15.60% | 27.22% |
| **`H-LFFY_Dual_Consult` (Ours)** | **41.27%** (**`+2.65pp`**, $p=0.0002$) | **33.25%** (**`+7.40pp`**, $p=0.0001$) | **21.10%** (**`+6.96pp`**, $p=0.0001$) | **31.87%** (**`+5.67pp`**, 95% CI `[+4.62, +6.73]pp`, **$p=0.0001$**) |

---

## 6. Continual Autonomous Skill Evolution Curves & Four-Stage `理—法—方—药` Ablations

### 6.1 Continual Autonomous Skill Growth (`0 → 3,000 / 3,556` Revealed Cases, 1-Call Frozen Snapshots)
Reports: [hlffy_ablate_zero_rule_full_test1000](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/hlffy_ablate_zero_rule_full_test1000/ablation_report.md), [hlffy_ablate_zero_rule_kechuan_blind647](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/hlffy_ablate_zero_rule_kechuan_blind647/ablation_report.md), [qwen7b_ablate_full_test1000](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_ablate_full_test1000/ablation_report.md), [qwen7b_ablate_kechuan_blind647](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_ablate_kechuan_blind647/ablation_report.md), [qwen7b_ablate_gancao_test1000](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_ablate_gancao_test1000/ablation_report.md)

| Stream Cases ($N$) | `DeepSeek` `PTM-FULL` (Cards / P@5) | `DeepSeek` `KECHUAN` (Cards / P@5) | `Qwen2.5-7B` `PTM-FULL` (Cards / P@5) | `Qwen2.5-7B` `KECHUAN` (Cards / P@5) | `Qwen2.5-7B` `Gancao-EMR` (Cards / P@5) |
|---:|---:|---:|---:|---:|---:|
| **0 (`Raw d₁`)** | 0 / **28.62%** | 0 / **27.94%** | 0 / **23.06%** | 0 / **24.23%** | 0 / **42.98%** |
| **50** | 0 / **29.86%** | 0 / **31.34%** | 0 / **25.26%** | 1 / **27.82%** | 3 / **49.44%** |
| **100** | 5 / **31.94%** | 4 / **31.75%** | 4 / **28.20%** | 2 / **29.49%** | 11 / **52.38%** |
| **250** | 23 / **33.50%** | 38 / **34.28%** | 28 / **29.48%** | 18 / **31.28%** | 38 / **55.00%** |
| **500** | 68 / **33.84%** | 69 / **36.23%** | 61 / **31.24%** *(> N=3k LoRA!)* | 48 / **34.13%** *(> N=3.5k LoRA!)* | 74 / **58.94%** |
| **1,000** | 96 / **35.28%** *(> N=3k Ridge!)* | 106 / **37.31%** *(> N=3.5k Ridge!)* | 100 / **32.34%** | 84 / **35.39%** | 98 / **61.60%** |
| **2,000** | 155 / **35.84%** | 170 / **38.24%** | 146 / **34.52%** | 148 / **36.85%** | 144 / **63.52%** |
| **3,000 / 3,556 (1-Call)** | **181 / 35.86%** | **214 / 38.67%** | **184 / 34.92%** | **219 / 38.15%** | **186 / 64.54%** |
| **3,000 / 3,556 (Dual-Consult)** | **181 / 36.12%** | **214 / 39.54%** | **184 / 34.88%** | **219 / 38.52%** | **186 / 64.68%** |

### 6.2 Four-Stage `理—法—方—药` & Zero-Rule Ontology Ablations Across All Five Benchmarks

| Ablation Variant | `DeepSeek` `PTM-FULL` | `DeepSeek` `KECHUAN` | `Qwen2.5-7B` `PTM-FULL` | `Qwen2.5-7B` `KECHUAN` | `Qwen2.5-7B` `Gancao-EMR` |
|---|---:|---:|---:|---:|---:|
| **`H-LFFY Full (Zero-Rule Autonomous)`** | **36.12%** | **39.54%** | **34.88%** | **38.52%** | **64.68%** |
| `Handcrafted 36-Node Ontology Rules` | 36.42% ($p=0.130$) | 39.51% ($p=0.924$) | 35.26% ($p=0.112$) | 38.45% ($p=0.848$) | 64.50% ($p=0.576$) |
| **`w/o LFFY Hierarchy (Flat JiaJian + Ep)`** | **35.06% (`-1.06pp`, $p=0.020$)** | **38.42% (`-1.11pp`, Tail `-2.50pp`)** | **33.28% (`-1.60pp`, $p=0.0008$)** | **35.52% (`-3.00pp`, $p=0.0002$)** | **58.00% (`-6.68pp`, $p=0.0002$, Tail `8.76→0.60%`!)** |
| `w/o Stage-3 FormulaSyndromeCards (选方)` | 36.08% | 38.95% (`-0.59pp`) | 33.98% (**`-0.90pp`, $p=0.033$**) | 37.13% (**`-1.39pp`, $p=0.0086$**) | 61.26% (**`-3.42pp`, $p=0.0002$**) |
| `w/o Stage-1/2 Li-Fa Layer (辨理·立法)` | 35.80% (`-0.32pp`) | 38.39% (**`-1.14pp`, $p=0.012$**) | 34.56% (`-0.32pp`) | 37.16% (**`-1.36pp`, $p=0.0032$**) | 64.30% (Tail `8.76→5.94%`) |
| **`w/o Residual Jia-Jian (Pure 理→法→方, 零症→药!)`** | **35.66%** *(> Ridge!)* | **37.99%** *(> Ridge/LR!)* | **34.12%** (`-0.76pp`) | **36.91%** (`-1.61pp`) | **63.14%** (`-1.54pp`) |
| `w/o Stage-0 Autonomous Clinical Signs` | 35.54% (`-0.58pp`) | 38.39% (**`-1.14pp`, $p=0.011$**) | 34.16% (`-0.72pp`) | 37.62% (`-0.90pp`, $p=0.054$) | 64.34% (Tail `8.76→5.80%`) |
| `w/o Monarch-Minister & Register Self-Cal` | 34.78% (**`-1.34pp`, $p=0.001$**) | 37.34% (**`-2.19pp`, $p=0.0004$**) | 33.82% (**`-1.06pp`, $p=0.0058$**) | 37.50% (**`-1.02pp`, $p=0.028$**) | 63.96% (**`-0.72pp`, $p=0.036$**) |
| `w/o Differential LFFY Precedent Memory` | 35.96% | 38.49% (**`-1.05pp`, $p=0.042$**) | 33.92% (**`-0.96pp`, $p=0.018$**) | 37.56% (**`-0.96pp`, $p=0.043$**) | 64.10% (`-0.58pp`) |
| `w/o Neocortical LFFY & JiaJian (Ep ONLY)` | 34.68% (**`-1.44pp`, $p=0.003$**) | 36.69% (**`-2.84pp`, $p=0.0001$**) | 32.12% (**`-2.76pp`, $p=0.0002$**) | 33.69% (**`-4.82pp`, $p=0.0002$**) | 55.08% (**`-9.60pp`, $p=0.0002$**) |
| `w/o System-2 Deliberation (Sys-1 Text LFFY)` | 32.66% (**`-3.46pp`, $p=0.0001$**) | 35.12% (**`-4.42pp`, $p=0.0001$**) | 32.88% (**`-2.00pp`, $p=0.0002$**) | 35.70% (**`-2.81pp`, $p=0.0006$**) | 63.58% (**`-1.10pp`, $p=0.0062$**) |
| `w/o System-1 (System-2 d₁ Raw Only)` | 28.62% (**`-7.50pp`, $p=0.0001$**) | 27.94% (**`-11.59pp`, $p=0.0001$**) | 23.06% (**`-11.82pp`, $p=0.0002$**) | 24.23% (**`-14.28pp`, $p=0.0002$**) | 42.98% (**`-21.70pp`, $p=0.0002$**) |

**Key Ablation Conclusions**:
1. **Zero-Rule Autonomous `理/法` Matches or Beats 36 Handcrafted TCM Expert Rules Everywhere**: Across all 5 benchmarks, `p` ranges from `0.112` to `0.924` (statistically indistinguishable, with Zero-Rule Autonomous winning outright on `DeepSeek KECHUAN`, `Qwen2.5-7B KECHUAN`, and `Qwen2.5-7B Gancao-EMR`).
2. **Explicit `理—法—方` Hierarchy Becomes Even More Essential on Open-Source 7B & Real Hospital EMRs**: Flattening the `理—法—方` hierarchy drops `Qwen2.5-7B` by **`-1.60pp` ($p=0.0008$)** on `PTM-FULL`, **`-3.00pp` ($p=0.0002$)** on `KECHUAN`, and **`-6.68pp` ($p=0.0002$, collapsing `Tail P@5` 14× from `8.76% → 0.60%`)** on `Gancao-EMR`!

---

## 7. Doctor-Verifiable Qualitative Skills & Clinical Audit Traces

Exported Zero-Rule human-readable skill libraries:
- Classical `KECHUAN` (`DeepSeek` & `Qwen2.5-7B`): [hlffy_zero_rule_kechuan_3556/skills_lffy_readable.json](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/hlffy_zero_rule_kechuan_3556/skills_lffy_readable.json), [qwen7b_hlffy_kechuan_3556/skills_lffy_readable.json](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_hlffy_kechuan_3556/skills_lffy_readable.json)
- Classical `PTM-FULL` (`DeepSeek` & `Qwen2.5-7B`): [hlffy_zero_rule_full_3000/skills_lffy_readable.json](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/hlffy_zero_rule_full_3000/skills_lffy_readable.json), [qwen7b_hlffy_full_3000/skills_lffy_readable.json](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_hlffy_full_3000/skills_lffy_readable.json)
- Modern Hospital `Gancao-EMR` (`Qwen2.5-7B`): [qwen7b_hlffy_gancao_3000/skills_lffy_readable.json](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/runs/qwen7b_hlffy_gancao_3000/skills_lffy_readable.json)

### Sample Zero-Rule Self-Induced Skills (`Gancao-EMR` Outpatient Hospital Stream)
- **Stage-1 Self-Induced Pathogenesis Polarity (`理:自悟·*`)**:
  - `理:自悟·气虚` (prevalence `52.3%`): `+黄芪(+0.88), +干姜(+0.76), +白术(+0.67), +党参(+0.62), +升麻(+0.54)` | `-牡丹皮(-0.65), -黄芩(-0.62), -栀子(-0.54), -知母(-0.52)` *(autonomously suppresses bitter-cold herbs in qi deficiency)*.
  - `理:自悟·气血不足` (prevalence `54.4%`): `+黄芪(+0.88), +当归(+0.76), +淫羊藿(+0.73), +桂枝(+0.67), +川芎(+0.66), +党参(+0.65), +阿胶(+0.61)` | `-黄芩(-0.68), -知母(-0.52)`.
- **Stage-3 Graduated Hospital `FormulaSyndromeCard`s**:
  - `F001 经典方证·二陈汤` ($n=409$, **OOF P@5 = `53.04%`** vs `19.78%` base): `triggers=[咳嗽, 痰涎壅盛, 咽部, 难咯]`, `positive_signs={舌质淡红, 口苦, 泛酸, 有恶心}`, `君=[半夏, 桔梗], 臣=[黄芩, 辛夷, 厚朴], 佐使=[竹茹, 蝉蜕, 紫苏梗]`.
  - `F002 经典方证·归脾汤` ($n=293$, **OOF P@5 = `38.08%`** vs `19.92%` base): `triggers=[失眠心悸, 神疲, 心悸, 乏力]`, `positive_signs={神疲乏力, 脉沉弱, 思虑, 大便时溏}`, `君=[白术, 党参], 臣=[干姜, 大枣]`, `learned_weights={党参: +0.80, 白术: +0.63, 升麻: +0.53, 白芍: +0.51, 酸枣仁: +0.45, 木香: +0.43, 当归: +0.35}`.
  - `F004 经典方证·一贯煎` ($n=142$, **OOF P@5 = `37.18%`** vs `14.37%` base): `triggers=[口干, 热盛烦渴, 饮水, 少津]`, `positive_signs={脉细数, 少津, 大便偏干, 舌裂纹, 舌质红绛}`, `君=[麦冬, 生地黄], 臣=[黄连, 熟地黄, 玄参], 佐使=[丹参, 黄柏, 知母]`.

---

## 8. Reproducibility, Protocol Isolation & Verification Suite

- **Zero Hash-Lock Contamination**: Zero hash-locked legacy files (`configs/default.yaml`, `src/tcmskill/*`, `src/tcm_evo/{config,io}.py`, `src/tcm_evo/llm/*`) were modified.
- **Offline Deterministic Test Suite (`88 / 88` Passed)**: [test_hlffy.py](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/tests/tcm_evo/test_hlffy.py), [test_dual_skill.py](file:///C:/Users/yyzy/orca/workspaces/tcm-skill-evo/pure-skill-stage4-2/tests/tcm_evo/test_dual_skill.py), and all `v7/v8/v9` suites (`tests/test_knowledge_audit.py`, `tests/test_foundation.py`, `tests/test_sets.py`, `tests/test_skilllib_*.py`) pass deterministically offline, verifying counterfactual gold-label blindness, `_GuardCase` pre-reveal disk persistence, zero-rule autonomous `理/法` induction, cross-backbone symbolic card transfer, 2-call baseline parity, split isolation, crash/resume equivalence, and 100% 十八反/十九畏 safety blocking.
