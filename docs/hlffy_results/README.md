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
