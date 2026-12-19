# H-LFFY Continual Evolution Curve & 4-Stage LFFY Ablation (test[0:1000], n=1000)

## Continual Skill Evolution Curve (Frozen Snapshots, 1-Call Mode)

| Revealed Cases | Graduated 方证技能卡 | Learned 审症词 | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | Safety |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | **28.62%** | 19.16% | 21.30% | 26.39% | 15.24% | 97.90% |
| 50 | 0 | 92 | **29.86%** | 19.49% | 21.99% | 23.94% | 7.42% | 100.00% |
| 100 | 5 | 153 | **31.94%** | 20.52% | 23.43% | 26.34% | 8.34% | 100.00% |
| 150 | 13 | 224 | **32.40%** | 21.34% | 24.01% | 27.37% | 9.34% | 100.00% |
| 250 | 23 | 370 | **33.50%** | 22.19% | 24.96% | 27.90% | 10.34% | 100.00% |
| 500 | 68 | 711 | **33.84%** | 22.36% | 25.19% | 28.39% | 10.18% | 100.00% |
| 1000 | 96 | 1528 | **35.28%** | 23.44% | 26.36% | 29.08% | 11.02% | 100.00% |
| 2000 | 155 | 3090 | **35.84%** | 24.23% | 26.94% | 30.30% | 11.76% | 100.00% |
| 3000 | 181 | 3800 | **35.86%** | 24.04% | 26.87% | 31.01% | 12.32% | 100.00% |

## Hierarchical Li–Fa–Fang–Yao Component Ablation (`H-LFFY Full (Dual-Consult) − Variant`)

| Variant | P@5 | R@5 | F1@5 | F1@1 | Tail P@5 | ΔP@5 vs Full (95% CI, p) |
|---|---:|---:|---:|---:|---:|---|
| `H-LFFY Full (Dual-Consult)` | **36.12%** | 24.12% | 27.02% | 30.96% | 12.10% | — |
| `w/o Orthogonal Card Consultation (1-Call Mode)` | **35.86%** | 24.04% | 26.87% | 31.01% | 12.32% | -0.26pp [-0.24, +0.77]pp (p=0.3220) |
| `w/o LFFY Hierarchy (Flat JiaJian + SelfCal + Flat Episodic)` | **35.06%** | 23.57% | 26.31% | 29.66% | 11.12% | -1.06pp [+0.16, +1.97]pp (p=0.0202) |
| `w/o Multi-Scale FormulaSyndromeCards (Stage-3 Fang)` | **36.08%** | 24.30% | 27.10% | 30.45% | 12.02% | -0.04pp [-0.69, +0.79]pp (p=0.9246) |
| `w/o Pathogenesis & Principle Layer (Stage-1/2 Li-Fa)` | **35.80%** | 23.95% | 26.80% | 30.37% | 11.94% | -0.32pp [-0.32, +0.95]pp (p=0.3412) |
| `w/o Residual Jia-Jian (Pure Li->Fa->Fang + SelfCal ONLY)` | **35.66%** | 23.83% | 26.65% | 30.63% | 11.54% | -0.46pp [-0.14, +1.08]pp (p=0.1465) |
| `w/o Autonomous Clinical Sign Lexicon (Stage-0 Signs)` | **35.54%** | 23.95% | 26.67% | 30.31% | 12.80% | -0.58pp [-0.18, +1.34]pp (p=0.1379) |
| `w/o Monarch-Minister & Register Self-Calibration` | **34.78%** | 23.24% | 25.98% | 29.22% | 11.14% | -1.34pp [+0.51, +2.15]pp (p=0.0011) |
| `w/o Differential LFFY Precedent Memory (Neocortex ONLY)` | **35.96%** | 23.99% | 26.85% | 30.27% | 12.10% | -0.16pp [-0.64, +0.99]pp (p=0.7141) |
| `w/o Neocortical LFFY & JiaJian (SelfCal + Episodic ONLY)` | **34.68%** | 23.21% | 25.91% | 29.37% | 10.34% | -1.44pp [+0.50, +2.41]pp (p=0.0032) |
| `w/o System-1 (System-2 d1 Raw Only)` | **28.62%** | 19.16% | 21.30% | 26.39% | 15.24% | -7.50pp [+5.92, +9.07]pp (p=0.0001) |
| `w/o System-2 Deliberation (System-1 Text LFFY Only)` | **32.66%** | 21.74% | 24.35% | 27.46% | 9.86% | -3.46pp [+2.35, +4.59]pp (p=0.0001) |
| `Handcrafted 36-Node Ontology Rules Li-Fa (vs Default Zero-Rule Autonomous)` | **36.42%** | 24.33% | 27.26% | 31.03% | 12.32% | +0.30pp [-0.68, +0.08]pp (p=0.1300) |
