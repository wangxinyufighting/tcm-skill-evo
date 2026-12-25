# H-LFFY Continual Evolution Curve & 4-Stage LFFY Ablation (test[0:1000], n=1000)

## Continual Skill Evolution Curve (Frozen Snapshots, 1-Call Mode)

| Revealed Cases | Graduated 方证技能卡 | Learned 审症词 | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | Safety |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | **42.98%** | 14.43% | 21.22% | 27.12% | 3.52% | 97.00% |
| 50 | 3 | 513 | **49.44%** | 16.67% | 24.48% | 30.80% | 0.76% | 100.00% |
| 100 | 11 | 1034 | **52.38%** | 17.67% | 25.96% | 33.30% | 0.60% | 100.00% |
| 150 | 11 | 1034 | **52.70%** | 17.75% | 26.08% | 33.36% | 0.48% | 100.00% |
| 250 | 38 | 2264 | **55.00%** | 18.57% | 27.28% | 36.03% | 2.04% | 100.00% |
| 500 | 74 | 3800 | **58.94%** | 19.72% | 29.05% | 38.71% | 3.70% | 100.00% |
| 1000 | 98 | 3800 | **61.60%** | 20.70% | 30.45% | 40.13% | 5.82% | 100.00% |
| 2000 | 144 | 3800 | **63.52%** | 21.30% | 31.34% | 41.60% | 7.86% | 100.00% |
| 3000 | 186 | 3800 | **64.54%** | 21.66% | 31.87% | 42.23% | 8.40% | 100.00% |

## Hierarchical Li–Fa–Fang–Yao Component Ablation (`H-LFFY Full (Dual-Consult) − Variant`)

| Variant | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | ΔP@5 vs Full (95% CI, p) |
|---|---:|---:|---:|---:|---:|---|
| `H-LFFY Full (Dual-Consult)` | **64.68%** | 21.71% | 31.94% | 42.42% | 8.76% | — |
| `w/o Orthogonal Card Consultation (1-Call Mode)` | **64.54%** | 21.66% | 31.87% | 42.23% | 8.40% | -0.14pp [-0.34, +0.64]pp (p=0.6135) |
| `w/o LFFY Hierarchy (Flat JiaJian + SelfCal + Flat Episodic)` | **58.00%** | 19.40% | 28.59% | 38.32% | 0.60% | -6.68pp [+5.48, +7.90]pp (p=0.0002) |
| `w/o Multi-Scale FormulaSyndromeCards (Stage-3 Fang)` | **61.26%** | 20.44% | 30.13% | 40.19% | 2.26% | -3.42pp [+2.44, +4.42]pp (p=0.0002) |
| `w/o Pathogenesis & Principle Layer (Stage-1/2 Li-Fa)` | **64.30%** | 21.58% | 31.75% | 42.01% | 5.94% | -0.38pp [-0.28, +1.04]pp (p=0.2773) |
| `w/o Residual Jia-Jian (Pure Li->Fa->Fang + SelfCal ONLY)` | **63.14%** | 21.18% | 31.17% | 41.44% | 4.68% | -1.54pp [+0.88, +2.22]pp (p=0.0002) |
| `w/o Autonomous Clinical Sign Lexicon (Stage-0 Signs)` | **64.34%** | 21.59% | 31.77% | 42.06% | 5.80% | -0.34pp [-0.46, +1.16]pp (p=0.4239) |
| `w/o Monarch-Minister & Register Self-Calibration` | **63.96%** | 21.44% | 31.57% | 41.98% | 8.24% | -0.72pp [+0.06, +1.38]pp (p=0.0356) |
| `w/o Differential LFFY Precedent Memory (Neocortex ONLY)` | **64.10%** | 21.51% | 31.65% | 41.87% | 8.12% | -0.58pp [-0.08, +1.24]pp (p=0.0962) |
| `w/o Neocortical LFFY & JiaJian (SelfCal + Episodic ONLY)` | **55.08%** | 18.39% | 27.12% | 36.09% | 0.32% | -9.60pp [+8.30, +10.96]pp (p=0.0002) |
| `w/o System-1 (System-2 d1 Raw Only)` | **42.98%** | 14.43% | 21.22% | 27.12% | 3.52% | -21.70pp [+19.96, +23.48]pp (p=0.0002) |
| `w/o System-2 Deliberation (System-1 Text LFFY Only)` | **63.58%** | 21.45% | 31.51% | 42.02% | 9.44% | -1.10pp [+0.32, +1.88]pp (p=0.0062) |
| `Handcrafted 36-Node Ontology Rules Li-Fa (vs Default Zero-Rule Autonomous)` | **64.50%** | 21.66% | 31.87% | 42.28% | 8.46% | -0.18pp [-0.40, +0.76]pp (p=0.5755) |
