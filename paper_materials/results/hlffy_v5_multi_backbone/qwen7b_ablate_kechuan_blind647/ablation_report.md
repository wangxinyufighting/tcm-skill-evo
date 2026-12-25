# H-LFFY Continual Evolution Curve & 4-Stage LFFY Ablation (test[200:847], n=647)

## Continual Skill Evolution Curve (Frozen Snapshots, 1-Call Mode)

| Revealed Cases | Graduated 方证技能卡 | Learned 审症词 | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | Safety |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | **24.23%** | 16.17% | 18.01% | 21.41% | 5.10% | 98.92% |
| 50 | 1 | 90 | **27.82%** | 18.43% | 20.37% | 23.27% | 1.17% | 100.00% |
| 100 | 2 | 199 | **29.49%** | 19.50% | 21.64% | 24.67% | 1.27% | 100.00% |
| 150 | 2 | 199 | **29.43%** | 19.38% | 21.54% | 24.45% | 1.08% | 100.00% |
| 250 | 18 | 373 | **31.28%** | 20.51% | 22.98% | 25.99% | 1.70% | 100.00% |
| 500 | 48 | 905 | **34.13%** | 23.16% | 25.33% | 28.31% | 3.06% | 100.00% |
| 1000 | 84 | 1805 | **35.39%** | 23.32% | 26.09% | 29.21% | 4.08% | 100.00% |
| 2000 | 148 | 3515 | **36.85%** | 24.99% | 27.49% | 31.03% | 5.32% | 100.00% |
| 3000 | 200 | 3800 | **37.22%** | 25.57% | 27.90% | 31.70% | 6.15% | 100.00% |
| 3556 | 219 | 3800 | **38.15%** | 26.31% | 28.60% | 31.87% | 6.80% | 100.00% |

## Hierarchical Li–Fa–Fang–Yao Component Ablation (`H-LFFY Full (Dual-Consult) − Variant`)

| Variant | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | ΔP@5 vs Full (95% CI, p) |
|---|---:|---:|---:|---:|---:|---|
| `H-LFFY Full (Dual-Consult)` | **38.52%** | 26.58% | 28.91% | 31.74% | 7.39% | — |
| `w/o Orthogonal Card Consultation (1-Call Mode)` | **38.15%** | 26.31% | 28.60% | 31.87% | 6.80% | -0.37pp [-0.30, +1.08]pp (p=0.2843) |
| `w/o LFFY Hierarchy (Flat JiaJian + SelfCal + Flat Episodic)` | **35.52%** | 24.71% | 26.67% | 29.95% | 3.52% | -3.00pp [+1.69, +4.59]pp (p=0.0002) |
| `w/o Multi-Scale FormulaSyndromeCards (Stage-3 Fang)` | **37.13%** | 25.47% | 27.75% | 30.76% | 4.27% | -1.39pp [+0.43, +2.42]pp (p=0.0086) |
| `w/o Pathogenesis & Principle Layer (Stage-1/2 Li-Fa)` | **37.16%** | 25.22% | 27.68% | 31.46% | 5.47% | -1.36pp [+0.59, +2.20]pp (p=0.0032) |
| `w/o Residual Jia-Jian (Pure Li->Fa->Fang + SelfCal ONLY)` | **36.91%** | 24.70% | 27.38% | 31.21% | 4.73% | -1.61pp [+0.79, +2.49]pp (p=0.0010) |
| `w/o Autonomous Clinical Sign Lexicon (Stage-0 Signs)` | **37.62%** | 26.05% | 28.24% | 31.67% | 6.12% | -0.90pp [+0.05, +1.85]pp (p=0.0536) |
| `w/o Monarch-Minister & Register Self-Calibration` | **37.50%** | 25.82% | 28.06% | 31.37% | 6.49% | -1.02pp [+0.19, +1.98]pp (p=0.0280) |
| `w/o Differential LFFY Precedent Memory (Neocortex ONLY)` | **37.56%** | 25.46% | 27.98% | 30.90% | 6.12% | -0.96pp [+0.12, +1.94]pp (p=0.0430) |
| `w/o Neocortical LFFY & JiaJian (SelfCal + Episodic ONLY)` | **33.69%** | 23.02% | 25.06% | 28.83% | 2.23% | -4.82pp [+3.41, +6.51]pp (p=0.0002) |
| `w/o System-1 (System-2 d1 Raw Only)` | **24.23%** | 16.17% | 18.01% | 21.41% | 5.10% | -14.28pp [+12.09, +16.87]pp (p=0.0002) |
| `w/o System-2 Deliberation (System-1 Text LFFY Only)` | **35.70%** | 24.74% | 26.77% | 30.94% | 7.02% | -2.81pp [+1.54, +4.28]pp (p=0.0006) |
| `Handcrafted 36-Node Ontology Rules Li-Fa (vs Default Zero-Rule Autonomous)` | **38.45%** | 26.61% | 28.92% | 31.75% | 7.26% | -0.06pp [-0.50, +0.63]pp (p=0.8480) |
