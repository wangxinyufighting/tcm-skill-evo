# H-LFFY Continual Evolution Curve & 4-Stage LFFY Ablation (test[0:5001], n=5001)

## Continual Skill Evolution Curve (Frozen Snapshots, 1-Call Mode)

| Revealed Cases | Graduated 方证技能卡 | Learned 审症词 | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | Safety |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | **28.60%** | 19.41% | 21.23% | 26.57% | 14.26% | 98.46% |
| 50 | 0 | 92 | **30.08%** | 19.52% | 22.01% | 23.72% | 6.41% | 100.00% |
| 100 | 5 | 153 | **31.78%** | 20.55% | 23.21% | 25.92% | 7.00% | 100.00% |
| 150 | 12 | 224 | **32.60%** | 21.27% | 23.92% | 26.92% | 8.28% | 100.00% |
| 250 | 28 | 370 | **33.31%** | 21.91% | 24.55% | 27.54% | 9.11% | 100.00% |
| 500 | 69 | 711 | **33.77%** | 22.01% | 24.79% | 28.17% | 9.38% | 100.00% |
| 1000 | 108 | 1528 | **35.14%** | 23.11% | 25.88% | 29.22% | 9.81% | 100.00% |
| 2000 | 153 | 3090 | **36.24%** | 24.07% | 26.79% | 30.26% | 10.59% | 100.00% |
| 3000 | 175 | 3800 | **36.27%** | 24.08% | 26.82% | 30.86% | 11.13% | 100.00% |

## Hierarchical Li–Fa–Fang–Yao Component Ablation (`H-LFFY Full (1-Call) − Variant`)

| Variant | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | ΔP@5 vs Full (95% CI, p) |
|---|---:|---:|---:|---:|---:|---|
| `H-LFFY Full (1-Call)` | **36.27%** | 24.08% | 26.82% | 30.86% | 11.13% | — |
| `w/o LFFY Hierarchy (Flat JiaJian + SelfCal + Flat Episodic)` | **35.62%** | 23.68% | 26.37% | 29.81% | 9.57% | -0.64pp [+0.24, +1.07]pp (p=0.0027) |
| `w/o Multi-Scale FormulaSyndromeCards (Stage-3 Fang)` | **36.63%** | 24.49% | 27.17% | 30.61% | 10.56% | +0.36pp [-0.67, -0.06]pp (p=0.0219) |
| `w/o Pathogenesis & Principle Layer (Stage-1/2 Li-Fa)` | **36.49%** | 24.27% | 26.99% | 30.63% | 10.61% | +0.22pp [-0.43, +0.00]pp (p=0.0471) |
| `w/o Residual Jia-Jian (Pure Li->Fa->Fang + SelfCal ONLY)` | **36.46%** | 24.21% | 26.95% | 30.65% | 10.59% | +0.19pp [-0.41, +0.03]pp (p=0.0978) |
| `w/o Autonomous Clinical Sign Lexicon (Stage-0 Signs)` | **35.69%** | 23.79% | 26.43% | 30.38% | 11.42% | -0.58pp [+0.29, +0.86]pp (p=0.0003) |
| `w/o Monarch-Minister & Register Self-Calibration` | **34.83%** | 22.88% | 25.63% | 29.30% | 9.29% | -1.44pp [+1.03, +1.85]pp (p=0.0001) |
| `w/o Differential LFFY Precedent Memory (Neocortex ONLY)` | **35.82%** | 23.70% | 26.41% | 30.03% | 10.80% | -0.45pp [+0.11, +0.79]pp (p=0.0120) |
| `w/o Neocortical LFFY & JiaJian (SelfCal + Episodic ONLY)` | **35.16%** | 23.24% | 25.97% | 29.53% | 8.83% | -1.10pp [+0.64, +1.57]pp (p=0.0001) |
| `w/o System-1 (System-2 d1 Raw Only)` | **28.60%** | 19.41% | 21.23% | 26.57% | 14.26% | -7.67pp [+7.00, +8.34]pp (p=0.0001) |
| `w/o System-2 Deliberation (System-1 Text LFFY Only)` | **32.39%** | 21.20% | 23.78% | 27.37% | 8.52% | -3.88pp [+3.34, +4.42]pp (p=0.0001) |
