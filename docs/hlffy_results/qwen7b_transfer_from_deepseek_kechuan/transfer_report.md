# Zero-Weight Cross-Backbone Symbolic LFFY Skill-Card Transfer (`Qwen2.5-7B-Instruct`, test[200:847], n=647)

- **Source Symbolic Skill Library**: `runs/hlffy_zero_rule_kechuan_3556/skills_lffy_readable.json` (`214` `FormulaSyndromeCard`s, ZERO System-1 weights, ZERO training precedents, ZERO gradient updates)
- **Target Backbone**: `Qwen2.5-7B-Instruct`
- **Symbolic Packets Fired**: `215 / 647` (fit counts: `{'mismatch': 432, 'high': 178, 'partial': 37}`)

| Target Arm (Zero System-1 Weights) | Calls/Case | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B-Instruct (Zero-Shot Deliberate)` | 1.00 | **21.70%** | 14.72% | 15.93% | 20.69% | 17.04% | 6.28% | 100.00% |
| `Qwen2.5-7B-Instruct + Symbolic LFFY Cards (1-Call)` | 1.00 | **23.43%** | 16.17% | 17.48% | 20.91% | 19.75% | 7.39% | 100.00% |
| `Qwen2.5-7B-Instruct + Orthogonal Symbolic LFFY Cards (2-Call)` | 2.00 | **23.25%** | **15.77%** | **17.12%** | 21.97% | 18.68% | 7.91% | 100.00% |

- **1-Call Symbolic ΔP@5 vs Zero-Shot**: +1.73pp [-0.82, +3.84]pp (p=0.1442)
- **2-Call Orthogonal Symbolic ΔP@5 vs Zero-Shot**: +1.55pp [+0.64, +2.63]pp (p=0.0040)
- **2-Call Orthogonal Symbolic ΔF1@5 vs Zero-Shot**: +1.19pp [+0.48, +2.02]pp (p=0.0038)
