# H-LFFY Continual Evolution Curve & 4-Stage LFFY Ablation (test[0:1000], n=1000)

## Continual Skill Evolution Curve (Frozen Snapshots, 1-Call Mode)

| Revealed Cases | Graduated 方证技能卡 | Learned 审症词 | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | Safety |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | **23.06%** | 14.99% | 16.96% | 21.27% | 8.24% | 98.60% |
| 50 | 0 | 92 | **25.26%** | 15.99% | 18.28% | 20.25% | 3.58% | 100.00% |
| 100 | 4 | 153 | **28.20%** | 17.96% | 20.59% | 22.68% | 4.90% | 100.00% |
| 150 | 4 | 153 | **28.04%** | 17.92% | 20.50% | 23.04% | 5.24% | 100.00% |
| 250 | 28 | 310 | **29.48%** | 18.91% | 21.60% | 24.34% | 6.42% | 100.00% |
| 500 | 61 | 711 | **31.24%** | 20.41% | 23.13% | 25.75% | 7.34% | 100.00% |
| 1000 | 100 | 1528 | **32.34%** | 21.07% | 23.89% | 27.05% | 7.70% | 100.00% |
| 2000 | 146 | 3090 | **34.52%** | 22.73% | 25.62% | 28.33% | 9.02% | 100.00% |
| 3000 | 184 | 3800 | **34.92%** | 23.10% | 25.96% | 28.87% | 9.94% | 100.00% |

## Hierarchical Li–Fa–Fang–Yao Component Ablation (`H-LFFY Full (Dual-Consult) − Variant`)

| Variant | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | ΔP@5 vs Full (95% CI, p) |
|---|---:|---:|---:|---:|---:|---|
| `H-LFFY Full (Dual-Consult)` | **34.88%** | 22.87% | 25.82% | 29.23% | 9.60% | — |
| `w/o Orthogonal Card Consultation (1-Call Mode)` | **34.92%** | 23.10% | 25.96% | 28.87% | 9.94% | +0.04pp [-0.63, +0.58]pp (p=0.9136) |
| `w/o LFFY Hierarchy (Flat JiaJian + SelfCal + Flat Episodic)` | **33.28%** | 22.04% | 24.74% | 27.39% | 8.42% | -1.60pp [+0.69, +2.57]pp (p=0.0008) |
| `w/o Multi-Scale FormulaSyndromeCards (Stage-3 Fang)` | **33.98%** | 22.46% | 25.25% | 28.23% | 8.52% | -0.90pp [+0.12, +1.74]pp (p=0.0330) |
| `w/o Pathogenesis & Principle Layer (Stage-1/2 Li-Fa)` | **34.56%** | 22.72% | 25.65% | 28.83% | 9.42% | -0.32pp [-0.31, +0.95]pp (p=0.3175) |
| `w/o Residual Jia-Jian (Pure Li->Fa->Fang + SelfCal ONLY)` | **34.12%** | 22.57% | 25.32% | 28.68% | 8.94% | -0.76pp [+0.06, +1.48]pp (p=0.0368) |
| `w/o Autonomous Clinical Sign Lexicon (Stage-0 Signs)` | **34.16%** | 22.56% | 25.36% | 28.35% | 9.80% | -0.72pp [-0.06, +1.53]pp (p=0.0752) |
| `w/o Monarch-Minister & Register Self-Calibration` | **33.82%** | 22.27% | 25.12% | 28.35% | 9.28% | -1.06pp [+0.37, +1.81]pp (p=0.0058) |
| `w/o Differential LFFY Precedent Memory (Neocortex ONLY)` | **33.92%** | 22.14% | 25.11% | 28.01% | 8.84% | -0.96pp [+0.18, +1.76]pp (p=0.0184) |
| `w/o Neocortical LFFY & JiaJian (SelfCal + Episodic ONLY)` | **32.12%** | 21.01% | 23.77% | 26.74% | 7.16% | -2.76pp [+1.78, +3.80]pp (p=0.0002) |
| `w/o System-1 (System-2 d1 Raw Only)` | **23.06%** | 14.99% | 16.96% | 21.27% | 8.24% | -11.82pp [+9.79, +13.91]pp (p=0.0002) |
| `w/o System-2 Deliberation (System-1 Text LFFY Only)` | **32.88%** | 22.04% | 24.55% | 27.57% | 9.28% | -2.00pp [+1.03, +2.97]pp (p=0.0002) |
| `Handcrafted 36-Node Ontology Rules Li-Fa (vs Default Zero-Rule Autonomous)` | **35.26%** | 23.27% | 26.19% | 29.39% | 9.88% | +0.38pp [-0.84, +0.08]pp (p=0.1122) |
