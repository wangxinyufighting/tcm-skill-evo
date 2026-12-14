# KD-CSE Route A (v5.1 / v5.2): Pure Auto-Learned Interpretable TCM Skills

## Overview

`KD-CSE` Route A implements a **pure frozen-LLM, zero-neural-network, zero-SGD, zero-raw-case-copying** self-evolving prescribing skill framework on the PTM dataset (33,765 aligned prescriptions). Every learned artifact is a human-readable, doctor-auditable, doctor-editable Chinese TCM skill (`library.json` + `rulebook.json`) following authentic TCM **“理—法—方—药”** (*Symptom → Pathogenesis/Syndrome → Treatment Principle → Formula Backbone → Ordered Monarch–Minister Herbs*) with multi-syndrome branching (`alt_syndromes`) on short/ambiguous cases.

> Legacy supervised neural prior (`src/tcm_evo/skill/prior.py`) is **disabled by default** (`use_corpus_prior: false`, `use_neural_prior: false`, `w_prior: 0.0`) and retained strictly as an optional external supervised black-box baseline comparator.

## Architecture Components

1. **External Read-Only TCM Knowledge Integration** (`src/tcm_evo/kb/store.py`):
   - Strictly whitelisted external knowledge: `kb/tcm_kg_clean/{entitymapping.txt,relationmapping.txt,kg_final_two_hop.txt}` (38,208 triples, 12,247 clinical entities), PTM `herb_category/` (30 efficacy categories, 970 monographs), `symptoms.csv` (2,407 profiles), `symptom_category.txt`, `symptom_herb_tcm_mesh_long.txt` (346 clinical symptom mappings), `kb/herb_aliases.json`, and `kb/incompatibility.json` (十八反/十九畏).
   - Provides 2-hop KG diagnostic context (`症 → 证候 → 治法 → 推荐中药` indexed via `rank_bm25.BM25Plus`), herb property tags (`药性|归经|功效类别`), and pregnancy/pediatric contraindication cautions from KG `注意`.
2. **Zero-SGD Interpretable Skill RuleBook & Classical Formula Archetypes** (`src/tcm_evo/skill/rulebook.py`):
   - Strictly `train`-only (`assert_disjoint` verifies zero `cid` and `text_key` overlap with evaluation splits).
   - Distills KG-verified symptom/pair rules, classical "对药" herb pairs, and `networkx.community.louvain_communities` + high-lift 3-herb/2-herb Classical Formula Archetype Skill Cards ("经典方骨原型卡"), retrieved by `BM25Plus` and persisted as editable UTF-8 JSON (`rulebook.json`).
   - Merges chronic Good-vs-Bad false positives from online contrastive evolution (`SkillGraph.ledger`) into `avoid_herbs`.
3. **Online Contrastive "理—法—方—药" Evolution & Multi-Path Synthesis** (`src/tcm_evo/engine/{explorer,evaluator,evolver,prompts,runner}.py`):
   - Evolves 3-tier readable skills (`doctrine`, `syndrome`, `herb_rule`) with multi-case consolidation, differential/parallel links, and automatic rollback.
   - Frozen inference combines `S_rule` (KG-verified rules), `S_archetype` (BM25 Formula Archetypes + multi-case syndrome cards), `S_classic` (pure prose skills + external KG, zero RuleBook), and `S0` (exact zero-skill comparator), with optional Stage-2 Master Physician Clinical Panel consultation (`explorer.use_panel=true`).

---

## Verified Benchmark Results (Frozen Held-Out Test Splits, Zero Leakage)

### 1. Disease-Block `KECHUAN test(200)` (Unified 150-Case Online Stream Budget)

| Method (`deepseek-v4.1-flash`, Frozen `KECHUAN test(200)`) | P@5 | ΔP@5 vs S0 | R@5 | ΔR@5 vs S0 | F1@5 | F1@1 | Set-F1@3 | Safety |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-SGD RuleBook(150) ALONE (0 LLM) | 27.80% | -2.70% | 16.81% | -3.55% | 19.76% | 21.51% | — | — |
| Zero-SGD v5.1 RuleBook+Arch ALONE (0 LLM) | 35.70% | +5.20% | 22.15% | +1.78% | 25.46% | 27.59% | — | — |
| Pure LLM `S0` (0 skill, 0 KB) | 30.50% | +0.00% | 20.36% | +0.00% | 22.74% | 27.90% | 27.90% | 100.0% |
| `Reflexion` (150-case verbal reflection) | 29.20% | -1.30% | 19.35% | -1.01% | 21.46% | 26.90% | 26.90% | 100.0% |
| `ExpeL` (150-case insight extraction) | 31.10% | +0.60% | 20.58% | +0.22% | 22.75% | 27.29% | 27.29% | 98.0% |
| `Case-RAG` (150-case raw case retrieval) | 32.60% | +2.10% | 21.02% | +0.66% | 23.60% | 29.09% | 29.09% | 99.5% |
| `S_classic` (Pure LLM-prose skills + Ext KG, 0 RB) | 33.70% | +3.20% | 22.08% | +1.72% | 24.75% | 29.53% | — | 100.0% |
| `S_archetype` (Single LLM + BM25 Archetypes + KG) | 34.50% | +4.00% | 21.85% | +1.49% | 25.06% | 31.20% | — | 100.0% |
| `S_rule` (Single LLM + KG-Rules + KG, 0 numeric) | **36.40%** | **+5.90%** (`p<0.0001`) | 23.71% | **+3.35%** (`p=0.002`) | 26.57% | 31.34% | — | 100.0% |
| **Pure-LLM Skill Consensus (`w_rb=0.0`, 0 numeric)** | **37.60%** | **+7.10%** (`p<0.0001`) | **24.20%** | **+3.84%** (`p<0.0001`) | 27.41% | **32.26%** | — | 100.0% |
| **KD-CSE v5.1 [Strict Online-150 RuleBook]** | **37.80%** | **+7.30%** | **24.55%** | **+4.19%** | 27.55% | 30.71% | — | 100.0% |
| **KD-CSE v5.1 Full (`SYN`, `w_rb=0.55`)** | **39.70%** | **+9.20%** (`p<0.0001`) | **25.94%** | **+5.58%** (`p<0.0001`) | **28.98%** | **32.25%** | **36.01%** | **100.0%** |
| *External Reference: v4.2 Supervised 5-View Neural Prior* | *46.20%* | *+16.20%* | *30.42%* | *+10.66%* | *33.89%* | *36.11%* | *39.32%* | *100.0%* |

- Beats `Zero-SGD RuleBook+Arch ALONE` by `+4.00% P@5 (p=0.0045)` and `+3.80% R@5 (p=0.0005)`.
- Beats `Case-RAG`, `ExpeL`, and `Reflexion` by `+7.10%` to `+10.50% P@5` (all `p < 0.0001`).
- Multi-syndrome candidate set `Best-of-N P@5 = 51.50%`, `Best-of-N R@5 = 33.79%`, `R@10 = 34.99%`.

### 2. Full 10-Specialty PTM `FULL test(500)`

| Method (`deepseek-v4.1-flash`, Frozen `FULL test(500)`) | P@5 | ΔP@5 vs S0 | R@5 | ΔR@5 vs S0 | F1@5 | F1@1 |
|---|---:|---:|---:|---:|---:|---:|
| Zero-SGD RuleBook(150) ALONE (0 LLM) | 19.88% | -9.88% | 12.97% | -7.24% | 14.66% | 16.30% |
| Zero-SGD v5.1 RuleBook+Arch ALONE (0 LLM) | 33.04% | +3.28% | 22.76% | +2.56% | 24.96% | 27.25% |
| Pure LLM `S0` (0 skill, 0 KB) | 29.76% | +0.00% | 20.21% | +0.00% | 22.26% | 26.21% |
| `S_classic` (150-case Prose Skills + Ext KG, 0 RB) | 30.04% | +0.28% | 20.08% | -0.12% | 22.30% | 26.39% |
| `S_rule` (Single LLM + KG-Rules + KG, 0 numeric) | **34.08%** | **+4.32%** (`p<0.0001`) | **24.07%** | **+3.86%** (`p<0.0001`) | 26.13% | 30.05% |
| `S_archetype` (Single LLM + BM25 405 Arch + KG) | **34.52%** | **+4.76%** | **23.92%** | **+3.72%** | 26.11% | **30.33%** |
| **Pure-LLM Skill Consensus (`w_rb=0.0`, 0 numeric)** | **35.44%** | **+5.68%** (`p<0.0001`) | **24.59%** | **+4.38%** (`p<0.0001`) | 26.82% | **30.52%** |
| **KD-CSE v5.1 Full (`SYN`, `w_rb=0.55`)** | **36.80%** | **+7.04%** (`p<0.0001`) | **25.14%** | **+4.93%** (`p<0.0001`) | **27.72%** | **30.88%** |

- Beats `Zero-SGD RuleBook+Arch ALONE` by `+3.76% P@5 (p<0.0001)` and `+2.38% R@5 (p<0.0001)`.
- `Set-F1@3 = 34.66%`, `Best-of-N R@5 = 33.86%`, `R@10 = 34.58%`, `Safety = 100.0%`.

### 3. Cross-Model Zero-Shot Skill Transfer (`deepseek-v4.1-flash` → `workbuddy-ai/hy4flash`, `KECHUAN test(50)`)

| Target Model (`workbuddy-ai/hy4flash`, Zero Retraining) | P@5 | ΔP@5 vs `hy4 S0` | R@5 | ΔR@5 | F1@1 |
|---|---:|---:|---:|---:|---:|
| `hy4flash` Zero-Skill `S0` | 28.40% | +0.00% | 17.65% | +0.00% | 24.02% |
| `hy4flash + S_classic` (Prose Skills + Ext KG) | 34.00% | +5.60% | 18.33% | +0.67% | 28.68% |
| `hy4flash + S_rule` (Single LLM + KG-Rules, 0 num) | 37.20% | +8.80% (`p=0.0015`) | 22.91% | +5.26% (`p=0.0025`) | 33.26% |
| **`hy4flash` + Pure-LLM Consensus (`w_rb=0.0`)** | **40.40%** | **+12.00%** (`p<0.0001`) | **24.73%** | **+7.08%** (`p<0.0001`) | **33.82%** |
| **`hy4flash` + `KD-CSE v5.1 Full` (Zero-Shot)** | **42.40%** | **+14.00%** (`p<0.0001`) | **25.46%** | **+7.81%** (`p<0.0001`) | **32.87%** |

---

## Reproducible Commands

```bash
# 1. Install dependencies & prepare PTM data
python -m pip install -r requirements.txt
bash scripts/download_ptm.sh
python scripts/prepare_data.py

# 2. Offline test suite & lint (275 tests, strictly offline)
python -m pytest -q tests
ruff check src/tcm_evo tests/tcm_evo

# 3. Disease-block KECHUAN (150-case online evolution -> frozen test 200)
python scripts/run_evo.py --run_name kd_cse_kechuan --llm openai_compatible --n_stream 150 --log_every 25 \
  --set 'data.block_terms=[咳嗽,咳逆,咳血,喘,哮,肺痿,肺痈]' --set data.n_train=300 --set data.n_val=100 --set data.n_test=200
python scripts/eval_evo.py --run_dir runs/kd_cse_kechuan --out runs/kd_cse_kechuan_test200 --split test --n 200 --llm openai_compatible

# 4. Full 10-specialty PTM (150-case online evolution -> frozen test 500)
python scripts/run_evo.py --run_name kd_cse_full --llm openai_compatible --n_stream 150 --log_every 25 \
  --set 'data.block_terms=[]' --set data.n_train=300 --set data.n_val=100 --set data.n_test=500
python scripts/eval_evo.py --run_dir runs/kd_cse_full --out runs/kd_cse_full_test500 --split test --n 500 --llm openai_compatible

# 5. Peer LLM-memory baselines (case_rag / reflexion / expel)
for M in case_rag reflexion expel; do
  python scripts/run_evo.py --run_name "base_${M}_kechuan" --method "$M" --llm openai_compatible --n_stream 150 \
    --set 'data.block_terms=[咳嗽,咳逆,咳血,喘,哮,肺痿,肺痈]' --set data.n_train=300 --set data.n_val=100 --set data.n_test=200
  python scripts/eval_evo.py --run_dir "runs/base_${M}_kechuan" --out "runs/base_${M}_kechuan_test200" --split test --n 200 --llm openai_compatible
done

# 6. Cross-model zero-shot skill transfer
python scripts/eval_evo.py --run_dir runs/kd_cse_kechuan --out runs/kd_cse_kechuan_transfer_hy4 \
  --split test --n 50 --llm openai_compatible --set llm.model=workbuddy-ai/hy4flash
```
