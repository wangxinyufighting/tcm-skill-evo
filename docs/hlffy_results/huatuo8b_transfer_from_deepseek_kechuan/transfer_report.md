# Zero-Weight Cross-Backbone Symbolic LFFY Skill-Card Transfer (`HuatuoGPT-o1-8B`, test[200:847], n=647)

- **Source Symbolic Skill Library**: `runs/hlffy_zero_rule_kechuan_3556/skills_lffy_readable.json` (`214` `FormulaSyndromeCard`s, ZERO System-1 weights, ZERO training precedents, ZERO gradient updates)
- **Target Backbone**: `HuatuoGPT-o1-8B`
- **Symbolic Packets Fired**: `215 / 647` (fit counts: `{'mismatch': 432, 'high': 215}`)

| Target Arm (Zero System-1 Weights) | Calls/Case | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `HuatuoGPT-o1-8B (Zero-Shot Deliberate)` | 1.00 | **17.87%** | 11.93% | 13.29% | 14.31% | 14.84% | 2.19% | 100.00% |
| `HuatuoGPT-o1-8B + Symbolic LFFY Cards (1-Call)` | 1.00 | **15.12%** | 10.87% | 11.35% | 12.68% | 12.25% | 6.28% | 100.00% |
| `HuatuoGPT-o1-8B + Orthogonal Symbolic LFFY Cards (2-Call)` | 2.00 | **20.40%** | **13.72%** | **15.27%** | 16.85% | 16.78% | 4.64% | 100.00% |

- **1-Call Symbolic ΔP@5 vs Zero-Shot**: -2.75pp [-4.64, -0.55]pp (p=0.0091)
- **2-Call Orthogonal Symbolic ΔP@5 vs Zero-Shot**: +2.53pp [+1.51, +3.85]pp (p=0.0002)
- **2-Call Orthogonal Symbolic ΔF1@5 vs Zero-Shot**: +1.98pp [+1.19, +3.00]pp (p=0.0003)
