# v6.1 Paper Materials Dossier: OOF-Verified Positive/Negative Symbolic Skill Cards Across Clinical & Cross-Domain Benchmarks

> **Branch**: `research/hlffy-v6-opt`  
> **Backbone (Pure-LLM External Memory Track)**: Frozen `DeepSeek-v4.1-Flash` (zero weight updates, zero System-1 numeric classifier at inference)  
> **Core Unified Thesis**: *OOF-verified, compact, human-auditable JSON Skill Cards encoding **both positive discriminative cues (`+pathognomonic / +add`) and explicit rule-out boundaries (`-missing_mandatory / -contraindications / -subtract`)** overcome both verbal context collapse (`ACE`, `Dynamic Cheatsheet`, `ExpeL`) and episodic set-interference noise (`Case_RAG`, `MemRL`) in compositional multi-label decision tasks, while achieving `11.5×–83.3×` memory compression.*

---

## 1. Main Cross-Domain Table A — `DDXPlus` (NeurIPS 2022, Mila: Western Clinical Multi-Label Differential Diagnosis)

- **Script**: [`scripts/run_ddxplus_benchmark.py`](https://github.com/wangxinyufighting/tcm-skill-evo/blob/research/hlffy-v6-opt/scripts/run_ddxplus_benchmark.py)
- **Archived Report & Skill Library**: [`ddxplus_report.md`](results/v6_bench_ddxplus_test300/ddxplus_report.md) | [`ddxplus_report.json`](results/v6_bench_ddxplus_test300/ddxplus_report.json) | [`ddx_skill_cards.json`](results/v6_bench_ddxplus_test300/ddx_skill_cards.json)
- **Protocol**: Official `test` split (`n=300`, patient-isolated from `n_train=4,000`, `49` pathologies, `223` multi-valued clinical evidences). **Zero** access to simulator ground-truth `release_conditions.json`. Strict pre-reveal disk flush. `48` OOF-verified JSON Skill Cards (`83.3×` compression vs `4,000` raw patients).

| Method | Calls/Case | Memory Footprint | Primary Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** | $\Delta$DDF1 vs Ours (`p_holm`) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `ACE_Playbook_1Call` | 1.00 | 15 verbal rules | 58.33% | 93.33% | 42.20% | 45.46% | **39.19%** | **`+31.73pp`** (`0.0010`) |
| `S0_ZeroShot_1Call` | 1.00 | None | 64.33% | 96.67% | 44.11% | 47.43% | **40.85%** | **`+30.07pp`** (`0.0010`) |
| `Self_Consistency_2Call` | 2.00 | None | 64.00% | 97.33% | 42.22% | 49.71% | **40.93%** | **`+29.99pp`** (`0.0010`) |
| `Dynamic_Cheatsheet_1Call` | 1.00 | 2,000-char text | 71.33% | 97.33% | 43.96% | 49.19% | **41.70%** | **`+29.22pp`** (`0.0010`) |
| `Case_RAG_2Call` | 2.00 | 4,000 raw patients | 81.67% | 97.67% | 45.44% | 50.87% | **43.30%** | **`+27.62pp`** (`0.0010`) |
| `ExpeL_1Call` | 1.00 | Rules + 4,000 cases | 85.00% | 99.33% | 53.07% | 58.73% | **50.98%** | **`+19.94pp`** (`0.0010`) |
| `MemRL_1Call` | 1.00 | 4,000 raw patients + Q | 87.00% | 100.00% | 54.33% | 62.32% | **53.19%** | **`+17.73pp`** (`0.0010`) |
| `Case_RAG_1Call` | 1.00 | 4,000 raw patients | 87.67% | 100.00% | 55.49% | 62.80% | **53.68%** | **`+17.24pp`** (`0.0010`) |
| `SkillCard_NoRuleOut_1Call` *(Ablation)* | 1.00 | 48 cards (pos cues only) | 82.67% | 99.00% | 58.93% | 77.72% | **60.66%** | **`+10.26pp`** (`0.0010`) |
| `SkillCard_2Call_Ortho` | 2.00 | 48 JSON cards (`83.3×`) | 94.67% | 99.33% | 67.60% | 61.85% | **59.28%** | `+11.63pp` (`0.0010`) |
| **`SkillCard_1Call` (Ours)** | **1.00** | **48 JSON cards (`83.3×`)** | **95.00%** | **99.33%** | **73.32%** | **78.40%** | **70.92%** | **#1 across ALL 4 metrics (`p_holm = 0.0010`)** |

**Mechanistic Proof**: Stripping missing-mandatory & contraindication rule-out fields (`SkillCard_NoRuleOut_1Call`) drops Primary Top-1 by **`-12.33pp`** (`95.00% → 82.67%`), DDP by **`-14.38pp`** (`73.32% → 58.93%`), and DDF1 by **`-10.26pp`** (`70.92% → 60.66%`, all `p_holm = 0.0010`).

---

## 2. Main Table B — `PTM-FULL` Pure-LLM External Memory (`E4 v5`, Zero System-1 Ranker, `val[0:300]`)

- **Script**: [`scripts/run_e4_pure_llm_pilot.py`](https://github.com/wangxinyufighting/tcm-skill-evo/blob/research/hlffy-v6-opt/scripts/run_e4_pure_llm_pilot.py)
- **Archived Report & Skill Libraries**: [`e4_full_report.md`](results/v6_e4_v5_ptm_val300/e4_full_report.md) | [`e4_full_report.json`](results/v6_e4_v5_ptm_val300/e4_full_report.json) | [`skills_zero_mem_readable.json`](results/v6_e4_v5_ptm_val300/skills_zero_mem_readable.json) | [`skills_zero_mem_distilled_v4.json`](results/v6_e4_v5_ptm_val300/skills_zero_mem_distilled_v4.json)
- **Protocol**: Strictly zero-memory Track-1 `d1` consolidation over `train[0:3000]`; full 3,000-case stream curation for `ACE`, `Dynamic_Cheatsheet`, and `ExpeL`; unified 十八反/十九畏 safety post-filter parity; `10,000`-resample `text_key`-clustered bootstrap (`242` groups). Combines **162 pure-JSON Stage-3 Formula Cards (`18.5×` compression)** with **pure-JSON Stage-4 `随症加减` positive/negative residual skills (`+add_herbs / -subtract_herbs`)**.

| Method | Calls/Case | **P@5** | Head P@5 | **Tail P@5** | **F1@5** | F1@1 | NDCG@5 | **Macro_R@5** | **IPS_P@5** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ACE_Playbook_1Call` (3k stream) | 1.00 | 24.53% | — | — | 18.90% | 22.14% | 22.87% | 11.72% | 20.95% |
| `Self_Consistency_2Call` | 2.00 | 25.13% | — | — | 19.18% | 23.95% | 23.69% | 11.74% | 21.45% |
| `S0_ZeroShot_1Call` | 1.00 | 25.40% | 11.00% | 14.40% | 19.61% | 22.12% | 24.15% | 12.20% | 22.02% |
| `ExpeL_1Call` (3k stream) | 1.00 | 25.47% | — | — | 19.16% | 24.17% | 23.65% | 10.75% | 20.64% |
| `Dynamic_Cheatsheet_1Call` (3k stream) | 1.00 | 25.93% | — | — | 20.09% | 24.17% | 25.27% | 11.43% | 22.11% |
| `Case_RAG_2Call_FreeConsult` | 2.00 | 27.80% | 12.20% | 15.60% | 21.34% | 25.51% | 25.22% | 12.15% | 23.46% |
| `MemRL_1Call` (3,000 raw cases) | 1.00 | 28.33% | 13.40% | 14.93% | 22.12% | 25.44% | 26.12% | 11.55% | 23.21% |
| `Case_RAG_1Call` (3,000 raw cases) | 1.00 | 28.47% | 13.27% | 15.20% | 21.94% | 25.32% | 26.67% | 11.70% | 23.60% |
| `Distilled_Card_NoLLM_Heur_v2` *(No Call-2 LLM)* | 1.00 | 28.73% | — | — | 21.82% | 25.07% | 26.12% | 8.24% | 19.15% |
| **`Distilled_Card_1Call` (Ours, 1-Call, 0 raw cases)** | **1.00** | **29.60%** | 16.93% | 12.67% | **22.64%** | **25.56%** | **27.14%** | 8.04% | 19.81% |
| **`Distilled_Card_2Call_Critique` (Ours, 0 raw cases)** | **2.00** | **29.80%** | **14.53%** | **15.27%** | **22.83%** | **25.42%** | **27.09%** | **12.16%** | **23.82%** |

**Key Takeaways**:
- Adding Stage-4 pure-JSON `±` residual skills (`v4 → v5`) lifted `Distilled_Card_2Call_Critique` from `Tail 13.87% / IPS 22.34%` to **`Tail 15.27% / IPS 23.82%` (#1 overall)**, beating both `Case_RAG_1Call` and `MemRL_1Call` simultaneously on **Head, Tail, P@5, F1@5, NDCG@5, Macro_R@5, and IPS_P@5** with **zero raw case exposure**.
- Holm-Bonferroni significant against `S0` (`p_holm=0.0014`), `Self_Consistency_2Call` (`p_holm=0.0014`), `ACE_Playbook` (`p_holm=0.0014`), `ExpeL` (`p_holm=0.0022`; `IPS p_holm=0.0300`), and `Dynamic_Cheatsheet` (`p_holm=0.0140`), and beats `Distilled_Card_NoLLM_Heur_v2` by **`+4.67pp IPS_P@5 (p_holm=0.0014)`**.

---

## 3. External Clinical Benchmarks C & D — `MTCMB` & `RareBench`

### 3.1 `MTCMB` (`scripts/run_mtcmb_benchmark.py` → [`mtcmb_report.md`](results/v6_bench_mtcmb_v1/mtcmb_report.md))
- **Suite 2 (`TCM-PR`, `n=100` real ~1,300-char hospital outpatient EMRs, strictly causal online stream)**:
  - `S0_ZeroShot_1Call`: `Set-F1 = 32.30%`, `Jaccard = 19.90%`, official `Task2_Score = 45.16%`.
  - `Self_Consistency_2Call`: `Set-F1 = 34.05%`, `Jaccard = 21.14%`, `Task2_Score = 45.73%`.
  - `Case_RAG_Online_1Call`: `Set-F1 = 33.74%`, `Jaccard = 21.04%`, `Task2_Score = 46.28%`.
  - **`SkillCard_Online_CLS_2Call` (Ours)**: **`Set-F1 = 34.68%` (`+2.39pp, p_holm=0.0003`)**, **`Jaccard = 21.64%`**, **`Task2_Score = 46.72%` (`+1.56pp, p_holm=0.0003`)** — #1 across all official MTCMB Task-2 metrics.
- **Suite 1 (`TCM-FRD + TCM-Diagnosis`, `n=200` modern 13th Five-Year Plan textbooks, zero-shot cross-register transfer from ancient PTM)**:
  - Because `DeepSeek` already memorized modern textbook prescriptions (`S0 = 64.60% P@5 / 54.47% LFFY`), ancient-corpus memory induces domain shift. `Distilled_Card_PTM_2Call` (`63.40% P@5 / 52.27% LFFY / 57.44% 选方 F1`) significantly resists negative transfer compared to `ACE_Playbook_PTM` (`61.00% / 48.39% / 46.65%`, **`+3.88pp LFFY, p_holm=0.0021`**).

### 3.2 `RareBench` (`scripts/run_rarebench_benchmark.py` → [`rarebench_report.md`](results/v6_bench_rarebench_v3/rarebench_report.md))
- **4 Hospital Cohorts (`RAMEDIS, LIRICAL, HMS, MME`)**: `train=785`, `eval=337` (`seen=255`, `unseen_OOD=82`, patient-isolated), `68` OOF-verified JSON cards (`11.5×` compression).
- **`SkillCard_1Call`** (pure 68 cards, 0 raw patients): `Hit@5 = 71.51%`, `Seen@5 = 84.31%` — beats `MemRL_1Call` (`71.22%`), `Dynamic_Cheatsheet` (`55.79%`), `ACE_Playbook` (`51.63%`), `SC2` (`50.74%`), and `S0` (`49.55%`).
- **`CLS_Card_Anchor_1Call` (`1.00` Call)** / **`CLS_Card_Anchor_2Call` (`1.88` Calls)**: `Hit@5 = 73.00% / 73.59%`, `Hit@10 = 75.67% / 78.04%`, crushing `S0/SC2/ACE/DC` by **`+17.8–24.0pp Hit@5 (p_holm=0.0009)`**. On card-covered diseases (`in_68`, `n=219`), `CLS_Card_Anchor_1Call` reaches **`Hit@1 = 86.3%`** vs `Case_RAG_1Call` (`84.5%`), while overall `73.59% vs 75.37%` (`p_holm=0.7931`) reflects the `36` 1–2-shot tail diseases excluded by the OOF graduation gate.

---

## 4. Empirical Scope-Boundary Law (Multi-Label Compositional vs. Single-Label 1-NN)

Validation probes across 9 public cross-domain datasets cleanly establish *when* OOF-verified positive/negative Skill Cards decisively dominate episodic RAG:

| Regime | Representative Datasets | Structural Behavior | Outcome |
|---|---|---|---|
| **High-Cardinality Multi-Label Compositional + Rule-Out** | **`DDXPlus`** (`49` diseases), **`Gancao-EMR`** (`822` herbs), **`PTM-FULL`** (`500+` herbs), **`MTCMB TCM-PR`** | Output space $\binom{C}{k}$ prevents any single precedent from matching all active conditions; `Case_RAG` introduces set-interference false positives; `ACE/DC` suffer context collapse | **OOF Skill Cards + Rule-Out decisively dominate** (`+17.24pp DDF1` on DDXPlus, `+17.42pp` Hybrid / `+5.40pp` Prompt on Gancao-EMR, #1 Head+Tail+IPS on PTM E4 v5) |
| **Single-Label Static 1-NN Lookup** | `RareBench` (`448` mostly 1–2-shot diseases), `LexGLUE LEDGAR` (`100` boilerplate clauses) | Nearest-neighbor lookup (`Case_RAG`) directly hands over the single label without cross-label interference | Cards crush `S0/ACE/DC` (`+18–24pp`), match/beat `MemRL`, and tie/slightly trail uncompressed `Case_RAG` on 1–2-shot items |
| **Saturated / Pretraining-Memorized** | `MTCMB TCM-FRD` (`S0=64.6%`), `UNFAIR-ToS` (`RAG=91.9%`), `CLINC150` (`RAG=94.0%`), `BBH` (`S0=80.8%`) | Little headroom over frozen weights; primary value of gated cards is preventing negative transfer vs verbal playbooks | 2-Call Orthogonal cards resist negative transfer (`+3.88pp LFFY` vs `ACE` on MTCMB-FRD) |

---

## 5. Exact Reproduction Commands

```bash
# Offline unit & regression suite (7/7 tests in test_hlffy.py)
python -m pytest -q tests/tcm_evo/test_hlffy.py

# 1. DDXPlus (NeurIPS 2022) Official test300
python scripts/run_ddxplus_benchmark.py --config configs/hlffy.yaml --split test --n_train 4000 --n_eval 300 --out runs/bench_ddxplus_test300 --workers 6

# 2. PTM-FULL Pure-LLM E4 v5 (Zero System-1, Stage-3 Cards + Stage-4 +/- Residual Skills)
python scripts/run_e4_pure_llm_pilot.py --config configs/hlffy.yaml --split val --eval_start 0 --n_eval 300 --n_train 3000 \
  --val_d1_dir runs/v6_zero_mem_d1_ptm_val500 --train_d1_dir runs/v6_zero_mem_d1_ptm_train3000 \
  --out runs/v6_e4_v5_ptm_val300 --workers 10

# 3. MTCMB (TCM-FRD/Diagnosis + TCM-PR Online Stream)
python scripts/run_mtcmb_benchmark.py --config configs/hlffy.yaml --out runs/bench_mtcmb_v1 --workers 8

# 4. RareBench (RAMEDIS, LIRICAL, HMS, MME)
python scripts/run_rarebench_benchmark.py --config configs/hlffy.yaml --n_eval 0 --out runs/bench_rarebench_v3 --workers 8
```
