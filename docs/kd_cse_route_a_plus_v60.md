# KD-CSE Route A+ (`kd-cse-v6.0`): Pure Interpretable TCM Skill Evolution + Audited External Open-Source TCM Knowledge Bases

Route A+ (`PROTOCOL_VERSION = "kd-cse-v6.0"`) builds directly on Pure Route A (`route-a-v5.1`, commit `a7befeb`) by integrating **large-scale, strictly zero-leakage-audited external open-source TCM knowledge bases**, **jointly-calibrated debiased sparse symbolic TCM skill rules**, and **lean traceable clinical evidence prompting**, while keeping **zero neural networks, zero fine-tuning, zero black-box embeddings, and zero raw PTM case storage**.

---

## 1. Architecture Overview (`kd-cse-v6.0`)

1. **Zero-Leakage External TCM Knowledge Base (`src/tcm_evo/kb/external.py`, `ExternalTCMKB`)**:
   - Built via [`scripts/build_external_kb.py`](../scripts/build_external_kb.py) into `data/external_kb/clean_ext_kb.json` from 12 authoritative open-source TCM standards and databases:
     - **National Standards**: `GB/T 16751.1` (1,298 TCM diseases with clinical definitions) and `GB/T 16751.2` (2,036 TCM syndromes with clinical definitions);
     - **Zenodo `TCM-MKG` (Record 15395588)**: 4,367 standardized TCM terminology concepts (`D1`), 6,926 formulas linked to herbs (`D2/D4/D6`), TCM terms (`D3`), and ICD-11 modern diseases (`D5/D18`);
     - **Official Pharmacopoeia & National Textbooks (`ZJUFanLab/TCMChat-dataset-600k`)**: 2015 《中国药典临床用药须知·中药成方制剂》 (1,823 formulas with `【方解】`), 2022 《中国药典》 + 《中药学》 + `TCMChat` herb monographs (573 herbs, enriched with 《本草纲目》 & 《神农本草经》 classical indications), 《方剂学》 textbook (150 classical formulas), `TCMChat` Jun-Chen-Zuo-Shi (`【君臣佐使】`) structured formulas (5,836 raw), and 2,052 classical "对药配伍" herb-pair monographs;
     - **Classical & Famous-Doctor Clinical Sources**: `TCMLLM/LingLan` (2,000 famous-doctor clinical cases), `Jane-o-O-o-O/zhongyi-graph` (725 classical formulas), `famous_doctor_cases.csv` (462 cases).
   - **Strict Anti-Leakage Audit against ALL 15,549 Union PTM `val+test` Cases** (union of uncapped `tcm_evo` `FULL` + `KECHUAN` + `data/processed/splits.json`):
     - Default `external_clean_mode: ultra` enforces **zero exact `text_key` matches, char 2–3gram TF-IDF cosine `< 0.45`, AND herb-set Jaccard `< 0.80`** against all 15,549 eval cases, retaining **12,238 UltraClean** formulas (vs **14,659 StrictClean** at `cos < 0.55`).
     - Runtime `ExternalTCMKB.assert_disjoint(eval_cases)` is automatically enforced inside `evaluate_frozen()`.
   - **Style-Gated Formula Grounding**: For classical ancient cases (`历代古方`), prompt formula grounding restricts to classical/doctor sources (`textbook_fangjixue`, `zhongyi_graph`, `linglan_doctors`, `famous_doctor_cases`), preventing modern patent-medicine clichés from polluting ancient prescriptions; for modern pharmacopoeia entries (`现代药典`), official pharmacopoeia & TCM-MKG formulas are prioritized.

2. **Debiased Sparse Symbolic Skill RuleBook (`src/tcm_evo/skill/rulebook.py`, `TCMRuleBook v3`)**:
   - Expands external TCM ontology from `11,090` terms (`v5.1`) to `17,757+` multi-char + `65` classical 1-char TCM clinical concepts (`TCM-KG` + `GB/T 16751.1/2` + `TCM-MKG D1`).
   - Replaces independent naive-Bayes additive weighting with **closed-form L2-regularized Sparse Ridge (`alpha=3.0`)** targeting the Bayes-optimal `P@5 + R@5` utility `Y[i, h] = 0.45 * 0.20 + 0.55 / |gold_i|`, losslessly pruned to Top-60 positive / Top-20 negative herbs per named TCM rule (`~6%` non-zero density, plain doctor-readable UTF-8 `rulebook.json`, zero neural networks, zero raw cases stored).
   - Integrates second-order herb-pair compatibility propagation (`0.10`, enriched with 2,052 external classical 对药 pairs), UltraClean External Formulas (`0.16`, Jun-Chen weighted), and External Monographs (`0.06`), and outputs a **Top-12 Per-Herb Traceable Clinical Proof Table (`traceable_evidence`)**.

3. **Lean 4-Slot Traceable Multi-Skill Exploration & Online Contrastive Evolution (`src/tcm_evo/engine/explorer.py`, `prompts.py`)**:
   - Online prequential evolution (`150` cases) evolves authentic **“理—法—方—药”** `SkillGraph` cards (`doctrine`, `syndrome`, `herb_rule`) with Good-vs-Bad contrastive pitfall tracking (`chronic_avoid`) and multi-syndrome branching (`alt_syndromes`) on short/ambiguous cases.
   - Frozen evaluation runs 4 lean, orthogonal perspectives (`eval_n_paths: 4`, `~5.8k` chars/prompt, down from `12.2k`):
     - `S0`: Zero-skill, zero-KB baseline;
     - `S_ext_formula`: Pure External Open-Source TCM KB specialist (zero PTM RuleBook);
     - `S_rule`: Anchor-First Traceable-Skill Clinical Auditor (`TRACE_AUDITOR`);
     - `S_archetype`: Classic-Syndrome & BM25 Formula-Archetype Traceable Specialist (`TRACE_SPECIALIST`).
   - Consensus synthesis (`SYN`) combines primary LLM traceable consensus (`S_rule: 1.00`, `S_archetype: 0.85`, RRF `k=2.0`, normalized to `[0, 1]`) with secondary transparent symbolic `RuleBook v3 + ExtKB` evidence (`w_rulebook = 0.60 < 1.0`), evolved `SkillGraph` tie-breaks, and strict 十八反/十九畏 safety enforcement.

---

## 2. Frozen Benchmark Results (`workbuddy-ai/deepseek-v4.1-flash`, 0% invalid, 100% safety)

### 2.1 Disease-Block Benchmark: Frozen `KECHUAN test(200)` (`150`-case stream, exact CID parity with `v5.1`)

`KECHUAN test(200)` statistics: `avg_gold_len = 8.39`, `short(<=4) = 42/200`, `Oracle R@5 = 66.91%`.

| Method | `P@5` | `R@5` | `F1@1` | `Set-F1@3` | Safety | Notes / Paired Bootstrap (`5,000` resamples) |
|---|---:|---:|---:|---:|---:|---|
| `Pure LLM S0` (`v6.0` exact run) | `29.10%` | `18.27%` | `27.47%` | — | `100.0%` | Zero-skill baseline |
| `Reflexion(150)` | `29.20%` | `19.35%` | `26.90%` | — | `100.0%` | Peer LLM-memory baseline |
| `ExpeL(150)` | `31.10%` | `20.58%` | `27.29%` | — | `98.0%` | Peer LLM-memory baseline |
| `Case-RAG(150)` | `32.60%` | `21.02%` | `29.09%` | — | `99.5%` | Raw-case retrieval baseline |
| `ExtKB_Ultra(12.2k) ALONE` (0 LLM) | `24.20%` | `14.86%` | `21.06%` | — | — | Zero PTM train |
| `S_ext_formula` (Pure ExtKB + LLM, 0 train) | `34.40%` | `21.72%` | `30.38%` | — | `100.0%` | Beats all peer LLM-memory baselines with **0 PTM train** |
| `Char-TFIDF KNN` (all 23,741 raw cases) | `38.50%` | `25.36%` | — | — | — | Non-neural raw-case memorization baseline |
| `Route A v5.1 Full` (`route-a-v5.1`) | `39.70%` | `25.94%` | `32.25%` | `36.01%` | `100.0%` | Prior Pure Route A (`runs/kd_cse_v51_kechuan_test200`) |
| `RuleBook v6+Ext ALONE` (0 LLM) | `41.70%` | `25.79%` | `32.98%` | — | — | Pure sparse debiased rules + UltraClean ExtKB |
| `S_rule` (1 text-only LLM call, 0 numeric) | `40.30%` | `25.64%` | `31.24%` | — | `100.0%` | `+11.20% P@5 / +7.37% R@5` vs `S0` (`p < 0.0001`) |
| `Pure-LLM Traceable Consensus (w_rb=0.00)` | `40.20%` | `25.65%` | `31.53%` | — | `100.0%` | `+11.10% P@5 / +7.39% R@5 / +4.06% F1@1` vs `S0` (`p < 0.0005`) |
| **`Route A+ v6.0 Full (SYN, w_rb=0.60)`** | **`41.60%`** | **`26.69%`** | **`32.82%`** | **`37.38%`** | **`100.0%`** | **`+12.50% P@5 / +8.42% R@5 / +5.35% F1@1` vs `S0` (`p < 0.0001`); `+1.90% P@5` (`p=0.0508`) & `+0.75% R@5` vs `v5.1`; `+0.90% R@5` vs `RuleBook ALONE`; `Best-of-N R@5 = 33.76%`, `R@10 = 34.50%`** |
| *External Reference Ceiling (`v4.2` supervised 5-neural black-box)* | *`46.20%`* | *`30.42%`* | *—* | *—* | *`100.0%`* | *Rejected for paper story (RoBERTa+BERT+Qwen3 + 28k data)* |

Strata breakdown (`Route A+ v6.0 Full`):
- `test_rich (n=84)`: `44.76% P@5 / 26.95% R@5 / 36.30% F1@1` (`+5.95% / +4.01% / +2.59%` vs `S0`)
- `test_ambiguous (n=116)`: `39.31% P@5 / 26.50% R@5 / 30.30% F1@1` (`+17.24% / +11.62% / +7.35%` vs `S0`)

### 2.2 Full-Dataset Benchmark: Frozen `FULL test(500)` (All 10 Specialties, `150`-case stream, exact CID parity with `v5.1`)

`FULL test(500)` statistics: `avg_gold_len = 7.67`, `short(<=4) = 146/500`, `Oracle R@5 = 71.50%`.

| Method | `P@5` | `R@5` | `F1@1` | `Set-F1@3` | Safety | Notes / Paired Bootstrap (`5,000` resamples) |
|---|---:|---:|---:|---:|---:|---|
| `Pure LLM S0` (`v6.0` exact run) | `30.64%` | `20.60%` | `27.04%` | — | `100.0%` | Zero-skill baseline |
| `ExtKB_Ultra(12.2k) ALONE` (0 LLM) | `22.16%` | `14.74%` | `18.38%` | — | — | Zero PTM train |
| `S_ext_formula` (Pure ExtKB + LLM, 0 train) | `31.08%` | `21.45%` | `27.62%` | — | `100.0%` | Zero-train external KB lift over `S0` |
| `Char-TFIDF KNN` (all 23,741 raw cases) | `32.90%` | `25.76%` | — | — | — | Non-neural raw-case memorization baseline |
| `Route A v5.1 Full` (`route-a-v5.1`) | `36.80%` | `25.14%` | `30.88%` | `34.66%` | `100.0%` | Prior Pure Route A (`runs/kd_cse_v51_full_test500`) |
| `RuleBook v6+Ext ALONE` (0 LLM) | `37.64%` | `25.55%` | `31.57%` | — | — | Pure sparse debiased rules + UltraClean ExtKB |
| `S_rule` (1 text-only LLM call, 0 numeric) | `36.60%` | `25.18%` | `31.10%` | — | `100.0%` | Beats `v5.1 Full` on `R@5`/`F1@1` in 1 LLM call |
| `Pure-LLM Traceable Consensus (w_rb=0.00)` | `36.60%` | `25.21%` | `31.09%` | — | `100.0%` | `+5.96% P@5 / +4.61% R@5 / +4.05% F1@1` vs `S0` (`p < 0.0001`) |
| **`Route A+ v6.0 Full (SYN, w_rb=0.60)`** | **`38.20%`** | **`26.31%`** | **`32.03%`** | **`35.86%`** | **`100.0%`** | **`+7.56% P@5 / +5.72% R@5 / +4.99% F1@1` vs `S0` (`p < 0.0001`); `+1.40% P@5` (`p=0.0244`), `+1.17% R@5` (`p=0.0216`), `+1.15% F1@1` (`p=0.0146`) vs `v5.1`; beats `RuleBook ALONE` on all 3 metrics; `Best-of-N R@5 = 35.12%`, `R@10 = 35.60%`** |

### 2.3 Cross-Model Zero-Shot Skill Transfer (`deepseek-v4.1-flash` v6.0 skills → `workbuddy-ai/minimax-m4`, `KECHUAN test(50)`)

| Method (`target = workbuddy-ai/minimax-m4`) | `P@5` | `R@5` | `F1@1` | Safety | Paired Bootstrap vs `S0` |
|---|---:|---:|---:|---:|---|
| `minimax-m4 S0` (zero skills, zero KB) | `29.20%` | `17.40%` | `24.66%` | `100.0%` | — |
| `minimax-m4 S_ext_formula` (Pure ExtKB, 0 train) | `38.00%` | `22.72%` | `32.65%` | `100.0%` | `+8.80% P@5 / +5.32% R@5 / +7.99% F1@1` |
| `minimax-m4 S_archetype` (1 text-only LLM, 0 num) | `38.00%` | `24.54%` | `27.17%` | `100.0%` | `+8.80% P@5 / +7.14% R@5` |
| `minimax-m4 Pure-LLM Consensus (w_rb=0.00)` | `35.20%` | `22.44%` | `28.12%` | `100.0%` | `p(P5)=0.0248, p(R5)=0.0240` |
| **`minimax-m4 + Route A+ v6.0 Full (SYN)`** | **`39.20%`** | **`24.22%`** | **`32.34%`** | **`100.0%`** | **`+10.00% P@5 (p=0.0040) / +6.82% R@5 (p=0.0034) / +7.68% F1@1 (p<0.0001)`** |

---

## 3. Reproducibility Commands

```bash
# 1. Verify offline test suite & linter (runs without external_kb downloads)
ruff check src/tcm_evo tests/tcm_evo scripts/build_external_kb.py
python -m pytest -q tests

# 2. Build & zero-leakage-audit data/external_kb/clean_ext_kb.json (after placing open-source KBs in data/external_kb/)
python scripts/build_external_kb.py --ext_dir data/external_kb --out data/external_kb/clean_ext_kb.json

# 3. Train & evaluate Route A+ v6.0 on KECHUAN (disease block)
python scripts/run_evo.py --run_name kd_cse_v60_kechuan --llm openai_compatible --n_stream 150 \
  --set 'data.block_terms=["咳嗽","咳逆","咳血","喘","哮","肺痿","肺痈"]' \
  --set data.n_train=300 --set data.n_val=100 --set data.n_test=200 \
  --set llm.workers=2 --set llm.retries=10
python scripts/eval_evo.py --run_dir runs/kd_cse_v60_kechuan --out runs/kd_cse_v60_kechuan_test200 \
  --split test --n 200 --llm openai_compatible --set llm.workers=2 --set llm.retries=10

# 4. Train & evaluate Route A+ v6.0 on FULL PTM (all 10 specialties)
python scripts/run_evo.py --run_name kd_cse_v60_full --llm openai_compatible --n_stream 150 \
  --set data.n_train=300 --set data.n_val=100 --set data.n_test=500 \
  --set llm.workers=2 --set llm.retries=10
python scripts/eval_evo.py --run_dir runs/kd_cse_v60_full --out runs/kd_cse_v60_full_test500 \
  --split test --n 500 --llm openai_compatible --set llm.workers=2 --set llm.retries=10

# 5. Cross-model zero-shot skill transfer (deepseek-v4.1-flash -> minimax-m4)
python scripts/eval_evo.py --run_dir runs/kd_cse_v60_kechuan \
  --out runs/kd_cse_v60_kechuan_transfer_minimax_test50 \
  --split test --n 50 --llm openai_compatible \
  --set llm.model=workbuddy-ai/minimax-m4 --set llm.workers=2 --set llm.retries=10
```
