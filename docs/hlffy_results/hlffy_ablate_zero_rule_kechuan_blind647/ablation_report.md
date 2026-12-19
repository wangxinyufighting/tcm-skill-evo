# H-LFFY Continual Evolution Curve & 4-Stage LFFY Ablation (test[200:847], n=647)

## Continual Skill Evolution Curve (Frozen Snapshots, 1-Call Mode)

| Revealed Cases | Graduated 方证技能卡 | Learned 审症词 | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | Safety |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | **27.94%** | 20.16% | 21.19% | 26.22% | 10.36% | 98.61% |
| 50 | 0 | 90 | **31.34%** | 21.20% | 23.20% | 24.54% | 1.95% | 100.00% |
| 100 | 4 | 199 | **31.75%** | 21.27% | 23.54% | 26.47% | 1.95% | 100.00% |
| 150 | 22 | 276 | **32.70%** | 21.86% | 24.22% | 26.69% | 2.16% | 100.00% |
| 250 | 38 | 487 | **34.28%** | 22.80% | 25.32% | 28.22% | 4.30% | 100.00% |
| 500 | 69 | 905 | **36.23%** | 24.83% | 27.02% | 29.99% | 5.97% | 100.00% |
| 1000 | 106 | 1805 | **37.31%** | 25.31% | 27.87% | 31.57% | 6.71% | 100.00% |
| 2000 | 170 | 3515 | **38.24%** | 26.20% | 28.68% | 31.97% | 7.36% | 100.00% |
| 3556 | 214 | 3800 | **38.67%** | 27.09% | 29.10% | 32.80% | 8.32% | 100.00% |

## Hierarchical Li–Fa–Fang–Yao Component Ablation (`H-LFFY Full (Dual-Consult) − Variant`)

| Variant | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | ΔP@5 vs Full (95% CI, p) |
|---|---:|---:|---:|---:|---:|---|
| `H-LFFY Full (Dual-Consult)` | **39.54%** | 27.69% | 29.83% | 32.86% | 8.59% | — |
| `w/o Orthogonal Card Consultation (1-Call Mode)` | **38.67%** | 27.09% | 29.10% | 32.80% | 8.32% | -0.87pp [+0.09, +1.55]pp (p=0.0235) |
| `w/o LFFY Hierarchy (Flat JiaJian + SelfCal + Flat Episodic)` | **38.42%** | 26.83% | 28.83% | 31.94% | 6.09% | -1.11pp [-0.19, +2.48]pp (p=0.1006) |
| `w/o Multi-Scale FormulaSyndromeCards (Stage-3 Fang)` | **38.95%** | 27.58% | 29.35% | 32.68% | 7.20% | -0.59pp [-0.50, +1.55]pp (p=0.2634) |
| `w/o Pathogenesis & Principle Layer (Stage-1/2 Li-Fa)` | **38.39%** | 26.68% | 28.79% | 32.68% | 7.39% | -1.14pp [+0.25, +1.96]pp (p=0.0118) |
| `w/o Residual Jia-Jian (Pure Li->Fa->Fang + SelfCal ONLY)` | **37.99%** | 26.18% | 28.38% | 32.55% | 7.23% | -1.55pp [+0.70, +2.36]pp (p=0.0006) |
| `w/o Autonomous Clinical Sign Lexicon (Stage-0 Signs)` | **38.39%** | 26.51% | 28.70% | 32.53% | 7.85% | -1.14pp [+0.26, +1.95]pp (p=0.0113) |
| `w/o Monarch-Minister & Register Self-Calibration` | **37.34%** | 25.90% | 27.99% | 32.00% | 6.74% | -2.19pp [+1.13, +3.46]pp (p=0.0004) |
| `w/o Differential LFFY Precedent Memory (Neocortex ONLY)` | **38.49%** | 26.46% | 28.75% | 31.96% | 7.60% | -1.05pp [+0.03, +2.04]pp (p=0.0424) |
| `w/o Neocortical LFFY & JiaJian (SelfCal + Episodic ONLY)` | **36.69%** | 25.17% | 27.33% | 31.50% | 4.79% | -2.84pp [+1.50, +4.43]pp (p=0.0001) |
| `w/o System-1 (System-2 d1 Raw Only)` | **27.94%** | 20.16% | 21.19% | 26.22% | 10.36% | -11.59pp [+9.69, +13.55]pp (p=0.0001) |
| `w/o System-2 Deliberation (System-1 Text LFFY Only)` | **35.12%** | 25.15% | 26.58% | 30.76% | 7.57% | -4.42pp [+2.87, +6.28]pp (p=0.0001) |
| `Handcrafted 36-Node Ontology Rules Li-Fa (vs Default Zero-Rule Autonomous)` | **39.51%** | 27.88% | 29.81% | 33.00% | 8.78% | -0.03pp [-0.46, +0.52]pp (p=0.9236) |
