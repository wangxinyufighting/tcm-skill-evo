# Gancao-EMR Physician Ground-Truth `理—法—方` Clinical Alignment (n=1000)

| Method | 辨理 Alignment (Physician 证候 F1) | 立法 Alignment (Physician 治法 F1) | 选方 Alignment (Physician 基础方) | Overall 理法方 Alignment |
|---|---:|---:|---:|---:|
| `S0_clean (Zero-Shot)` | **38.63%** | **25.85%** | **14.14%** | **26.21%** |
| `Dynamic_Cheatsheet` | **36.53%** | **26.02%** | **13.78%** | **25.44%** |
| `ACE_Playbook` | **36.82%** | **24.66%** | **12.97%** | **24.82%** |
| `Case_RAG` | **38.98%** | **27.08%** | **15.60%** | **27.22%** |
| `MemRL` | **37.84%** | **27.32%** | **15.57%** | **26.91%** |
| `H-LFFY_Sys2_Playbook` | **32.56%** | **22.83%** | **13.92%** | **23.10%** |
| `H-LFFY_1Call (Full Hierarchy)` | **32.71%** | **22.83%** | **18.50%** | **24.68%** |
| `H-LFFY_Dual_Consult (Full Hierarchy)` | **41.27%** | **33.25%** | **21.10%** | **31.87%** |

- **辨理 (证候) Gain vs `S0_clean`**: `+2.65pp` (`p=0.0002`)
- **立法 (治法) Gain vs `S0_clean`**: `+7.40pp` (`p=0.0001`)
- **选方 (基础方) Gain vs `S0_clean`**: `+6.96pp` (`p=0.0001`)
- **Overall 理法方 Alignment Gain (`H-LFFY_Dual_Consult (Full Hierarchy) − S0_clean`)**: `+5.67pp` (`95% CI [+4.62, +6.73]pp`, `p=0.0001`)
