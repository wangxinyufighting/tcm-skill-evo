# Zero-Weight Cross-Backbone Symbolic LFFY Skill-Card Transfer (`HuatuoGPT-o1-8B`, test[0:1000], n=1000)

- **Source Symbolic Skill Library**: `runs/hlffy_zero_rule_full_3000/skills_lffy_readable.json` (`181` `FormulaSyndromeCard`s, ZERO System-1 weights, ZERO training precedents, ZERO gradient updates)
- **Target Backbone**: `HuatuoGPT-o1-8B`
- **Symbolic Packets Fired**: `761 / 1000` (fit counts: `{'high': 755, 'mismatch': 242, 'partial': 3}`)

| Target Arm (Zero System-1 Weights) | Calls/Case | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Tail P@5 | Safety |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `HuatuoGPT-o1-8B (Zero-Shot Deliberate)` | 1.00 | **15.72%** | 10.28% | 11.56% | 12.48% | 13.17% | 4.08% | 100.00% |
| `HuatuoGPT-o1-8B + Symbolic LFFY Cards (1-Call)` | 1.00 | **21.92%** | 14.05% | 16.01% | 18.57% | 17.81% | 9.70% | 100.00% |
| `HuatuoGPT-o1-8B + Orthogonal Symbolic LFFY Cards (2-Call)` | 2.00 | **22.30%** | **14.61%** | **16.44%** | 19.59% | 18.29% | 8.14% | 100.00% |

- **1-Call Symbolic ΔP@5 vs Zero-Shot**: +6.20pp [+4.20, +8.26]pp (p=0.0001)
- **2-Call Orthogonal Symbolic ΔP@5 vs Zero-Shot**: +6.58pp [+5.16, +8.14]pp (p=0.0001)
- **2-Call Orthogonal Symbolic ΔF1@5 vs Zero-Shot**: +4.88pp [+3.76, +6.17]pp (p=0.0001)
