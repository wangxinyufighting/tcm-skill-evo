# H-LFFY (`DP-ASE v5`) Experiment Result Reports & Evolved Skill Libraries

Full NeurIPS / ICLR synthesis dossier: [`../hlffy_research_report.md`](../hlffy_research_report.md).

## 1. Main Multi-Backbone Benchmarks (with 10,000-Resample Clustered Paired Bootstrap)

| Benchmark | Backbone | Protocol / Split | Report (Markdown) | Raw Metrics (JSON) | Evolved Readable Skills |
|---|---|---|---|---|---|
| `PTM-FULL` (10 Specialties) | `DeepSeek-v4.1-Flash` | Zero-Rule + 2-Call Parity (`test[0:1000]`) | [`benchmark_report.md`](hlffy_neurips_deepseek_full_test1000/benchmark_report.md) | [`benchmark_report.json`](hlffy_neurips_deepseek_full_test1000/benchmark_report.json) | [`skills_lffy_readable.json`](hlffy_neurips_deepseek_full_test1000/skills_lffy_readable.json) |
| `PTM-FULL` (All 5,001 Blind Test) | `DeepSeek-v4.1-Flash` | 1-Call Full Split (`test[0:5001]`) | [`benchmark_report.md`](hlffy_planB_full_3000_test5001/benchmark_report.md) | [`benchmark_report.json`](hlffy_planB_full_3000_test5001/benchmark_report.json) | — |
| `KECHUAN` (Pulmonary Block) | `DeepSeek-v4.1-Flash` | Zero-Rule + 2-Call Parity (`test[200:847]`, `n=647`) | [`benchmark_report.md`](hlffy_neurips_deepseek_kechuan_blind647/benchmark_report.md) | [`benchmark_report.json`](hlffy_neurips_deepseek_kechuan_blind647/benchmark_report.json) | [`skills_lffy_readable.json`](hlffy_neurips_deepseek_kechuan_blind647/skills_lffy_readable.json) |
| `KECHUAN` (Low-Data 19-Method) | `DeepSeek-v4.1-Flash` | `N=500 -> test[200:847]` | [`benchmark_report.md`](hlffy_kechuan_500_blind647/benchmark_report.md) | [`benchmark_report.json`](hlffy_kechuan_500_blind647/benchmark_report.json) | — |
| `PTM-FULL` (10 Specialties) | `Qwen2.5-7B-Instruct` | Native Closed-Loop + `LoRA SFT (N=500/1k/3k)` | [`benchmark_report.md`](qwen7b_bench_full_test1000/benchmark_report.md) | [`benchmark_report.json`](qwen7b_bench_full_test1000/benchmark_report.json) | [`skills_lffy_readable.json`](qwen7b_bench_full_test1000/skills_lffy_readable.json) |
| `KECHUAN` (Pulmonary Block) | `Qwen2.5-7B-Instruct` | Native Closed-Loop + `LoRA SFT` | [`benchmark_report.md`](qwen7b_bench_kechuan_blind647/benchmark_report.md) | [`benchmark_report.json`](qwen7b_bench_kechuan_blind647/benchmark_report.json) | [`skills_lffy_readable.json`](qwen7b_bench_kechuan_blind647/skills_lffy_readable.json) |
| `Gancao-EMR` (Modern Hospital EMR) | `Qwen2.5-7B-Instruct` | Native Closed-Loop + `LoRA SFT` (`test[0:1000]`) | [`benchmark_report.md`](qwen7b_bench_gancao_test1000/benchmark_report.md) | [`benchmark_report.json`](qwen7b_bench_gancao_test1000/benchmark_report.json) | [`skills_lffy_readable.json`](qwen7b_bench_gancao_test1000/skills_lffy_readable.json) |

## 2. Continual Evolution Curves (`0 -> N`) & Four-Stage `理—法—方—药` Ablations

- `DeepSeek` Zero-Rule `PTM-FULL`: [`ablation_report.md`](hlffy_ablate_zero_rule_full_test1000/ablation_report.md) / [`ablation_report.json`](hlffy_ablate_zero_rule_full_test1000/ablation_report.json)
- `DeepSeek` Zero-Rule `KECHUAN`: [`ablation_report.md`](hlffy_ablate_zero_rule_kechuan_blind647/ablation_report.md) / [`ablation_report.json`](hlffy_ablate_zero_rule_kechuan_blind647/ablation_report.json)
- `DeepSeek` All-5,001 `PTM-FULL`: [`ablation_report.md`](hlffy_ablate_full_3000_test5001/ablation_report.md) / [`ablation_report.json`](hlffy_ablate_full_3000_test5001/ablation_report.json)
- `Qwen2.5-7B` `PTM-FULL`: [`ablation_report.md`](qwen7b_ablate_full_test1000/ablation_report.md) / [`ablation_report.json`](qwen7b_ablate_full_test1000/ablation_report.json)
- `Qwen2.5-7B` `KECHUAN`: [`ablation_report.md`](qwen7b_ablate_kechuan_blind647/ablation_report.md) / [`ablation_report.json`](qwen7b_ablate_kechuan_blind647/ablation_report.json)
- `Qwen2.5-7B` `Gancao-EMR`: [`ablation_report.md`](qwen7b_ablate_gancao_test1000/ablation_report.md) / [`ablation_report.json`](qwen7b_ablate_gancao_test1000/ablation_report.json)

## 3. Zero-Weight Cross-Backbone & Cross-Family Symbolic `FormulaSyndromeCard` Transfer

- `DeepSeek -> Qwen2.5-7B` (`KECHUAN`): [`transfer_report.md`](qwen7b_transfer_from_deepseek_kechuan/transfer_report.md) / [`transfer_report.json`](qwen7b_transfer_from_deepseek_kechuan/transfer_report.json)
- `DeepSeek -> Qwen2.5-7B` (`PTM-FULL`): [`transfer_report.md`](qwen7b_transfer_from_deepseek_full/transfer_report.md) / [`transfer_report.json`](qwen7b_transfer_from_deepseek_full/transfer_report.json)
- `DeepSeek -> HuatuoGPT-o1-8B` (`KECHUAN`): [`transfer_report.md`](huatuo8b_transfer_from_deepseek_kechuan/transfer_report.md) / [`transfer_report.json`](huatuo8b_transfer_from_deepseek_kechuan/transfer_report.json)
- `DeepSeek -> HuatuoGPT-o1-8B` (`PTM-FULL`): [`transfer_report.md`](huatuo8b_transfer_from_deepseek_full/transfer_report.md) / [`transfer_report.json`](huatuo8b_transfer_from_deepseek_full/transfer_report.json)

## 4. Real Hospital Physician Ground-Truth `理—法—方` Clinical Alignment

- `Gancao-EMR` (`n=1,000`): [`lffy_alignment_report.md`](qwen7b_gancao_lffy_alignment/lffy_alignment_report.md) / [`lffy_alignment_report.json`](qwen7b_gancao_lffy_alignment/lffy_alignment_report.json)

## 5. v6 Pure-LLM External Memory (`E4`) & Cross-Domain External Benchmarks (`Zero System-1 Ranker`)

Comprehensive paper-ready synthesis dossier: [`../v6_cross_domain_paper_summary.md`](../v6_cross_domain_paper_summary.md) and audit log [`../hlffy_v6_audit_protocol.md`](../hlffy_v6_audit_protocol.md).

| Benchmark | Domain / Task | Protocol / Split | Report (Markdown) | Raw Metrics (JSON) | Evolved Pure-JSON Skills |
|---|---|---|---|---|---|
| **`DDXPlus` (NeurIPS'22)** | Western Clinical Multi-Label Differential (49 diseases, 223 findings) | Official `test` (`n=300`, `48` cards vs `4k` patients = `83.3×` comp) | [`ddxplus_report.md`](v6_bench_ddxplus_test300/ddxplus_report.md) | [`ddxplus_report.json`](v6_bench_ddxplus_test300/ddxplus_report.json) | [`ddx_skill_cards.json`](v6_bench_ddxplus_test300/ddx_skill_cards.json) |
| **`PTM-FULL` (`E4 v5`)** | Classical TCM Multi-Label Prescribing (500+ herbs) | Pure-LLM Zero System-1 (`val[0:300]`, `162` cards + Stage-4 `±` residuals = `18.5×` comp) | [`e4_full_report.md`](v6_e4_v5_ptm_val300/e4_full_report.md) | [`e4_full_report.json`](v6_e4_v5_ptm_val300/e4_full_report.json) | [`skills_zero_mem_readable.json`](v6_e4_v5_ptm_val300/skills_zero_mem_readable.json), [`skills_zero_mem_distilled_v4.json`](v6_e4_v5_ptm_val300/skills_zero_mem_distilled_v4.json) |
| **`MTCMB` (`TCM-PR` + `TCM-FRD/Diag`)** | Real 1,300-Char Hospital EMRs (`n=100` online) & Textbook Cross-Register (`n=200`) | Strictly Causal Online Stream & Zero-Shot PTM Transfer | [`mtcmb_report.md`](v6_bench_mtcmb_v1/mtcmb_report.md) | [`mtcmb_report.json`](v6_bench_mtcmb_v1/mtcmb_report.json) | Uses PTM `162` JSON cards |
| **`RareBench`** | Western Rare-Disease Diagnosis (`RAMEDIS/LIRICAL/HMS/MME`, 448 diseases) | Patient-Isolated (`train=785`, `eval=337`, `68` cards = `11.5×` comp; Scope-Boundary Control) | [`rarebench_report.md`](v6_bench_rarebench_v3/rarebench_report.md) | [`rarebench_report.json`](v6_bench_rarebench_v3/rarebench_report.json) | [`rare_skill_cards.json`](v6_bench_rarebench_v3/rare_skill_cards.json) |
