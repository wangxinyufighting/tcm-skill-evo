# Zero-Weight Cross-Backbone Symbolic LFFY Skill-Card Transfer (`Qwen2.5-7B-Instruct`, test[0:1000], n=1000)

- **Source Symbolic Skill Library**: `runs/hlffy_zero_rule_full_3000/skills_lffy_readable.json` (`181` `FormulaSyndromeCard`s, ZERO System-1 weights, ZERO training precedents, ZERO gradient updates)
- **Target Backbone**: `Qwen2.5-7B-Instruct`
- **Symbolic Packets Fired**: `761 / 1000` (fit counts: `{'high': 607, 'mismatch': 239, 'partial': 154}`)

| Target Arm (Zero System-1 Weights) | Calls/Case | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B-Instruct (Zero-Shot Deliberate)` | 1.00 | **23.16%** | 15.18% | 17.13% | 20.99% | 18.34% | 8.78% | 100.00% |
| `Qwen2.5-7B-Instruct + Symbolic LFFY Cards (1-Call)` | 1.00 | **24.14%** | 15.96% | 17.87% | 20.70% | 20.46% | 10.36% | 100.00% |
| `Qwen2.5-7B-Instruct + Orthogonal Symbolic LFFY Cards (2-Call)` | 2.00 | **26.18%** | **17.47%** | **19.53%** | 22.78% | 21.92% | 11.12% | 100.00% |

- **1-Call Symbolic ΔP@5 vs Zero-Shot**: +0.98pp [-0.99, +2.93]pp (p=0.3385)
- **2-Call Orthogonal Symbolic ΔP@5 vs Zero-Shot**: +3.02pp [+1.52, +4.66]pp (p=0.0006)
- **2-Call Orthogonal Symbolic ΔF1@5 vs Zero-Shot**: +2.40pp [+1.19, +3.73]pp (p=0.0009)
