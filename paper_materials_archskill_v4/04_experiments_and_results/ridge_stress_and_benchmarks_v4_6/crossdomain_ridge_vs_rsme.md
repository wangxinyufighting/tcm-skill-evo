# Cross-Domain Head-to-Head: Direct Supervised TF-IDF Ridge (`A1`) vs. ArchSkill v4 (RSME)

> Frozen `DeepSeek-V4.1-Flash` (`n=300` official test per benchmark, identical `valid_vocab`, pre-reveal `seal()`, 5,000-resample paired bootstrap + Holm-Bonferroni).

| Benchmark | Offline `Direct Ridge (X→Y)` | Offline `Direct Ridge (X→Z)` | **`A1: Direct Ridge → LLM`** | **`ArchSkill v4 (RSME)`** | **`RSME − DirectRidge-LLM` (`p_holm`)** | **`RSME − DirectRidge-Off(Y)` (`p_holm`)** |
|---|---:|---:|---:|---:|---|---|
| **finer** | 70.33 Acc / 58.06 MF1 / 80.67 R@2 | 70.33 Acc / 58.06 MF1 / 80.67 R@2 | 87.00 Acc / 80.26 MF1 / 92.00 R@2 | **84.00 Acc / 74.91 MF1 / 88.33 R@2** | `-3.00` Acc / `-3.67` R@2 (p=0.0318) | `+13.67` Acc / `+7.67` R@2 (p=0.0004) |
| **ddxplus** | 67.16 SF1 / 55.64 Tail / 82.33 P@5 | 66.74 SF1 / 65.32 Tail / 80.93 P@5 | 59.25 SF1 / 57.33 Tail / 73.53 P@5 | **68.13 SF1 / 67.66 Tail / 72.73 P@5** | `+8.87` SF1 / `+10.33` Tail / `-0.80` P@5 (p=0.0006, Tail p=0.0006) | `+0.97` SF1 / `+12.01` Tail (Tail p=0.0006) |
| **eurlex** | 60.11 SF1 / 59.53 Tail / 60.33 P@5 | 61.70 SF1 / 61.56 Tail / 61.53 P@5 | 61.69 SF1 / 62.28 Tail / 61.07 P@5 | **62.22 SF1 / 60.61 Tail / 57.40 P@5** | `+0.53` SF1 / `-1.67` Tail / `-3.67` P@5 (p=0.5989, Tail p=0.1788) | `+2.11` SF1 / `+1.08` Tail (Tail p=0.3103) |
| **aegis2** | 56.94 SF1 / 31.18 Tail / 18.73 P@5 | 56.46 SF1 / 31.11 Tail / 18.40 P@5 | 68.68 SF1 / 61.60 Tail / 22.87 P@5 | **64.09 SF1 / 58.75 Tail / 19.80 P@5** | `-4.58` SF1 / `-2.85` Tail / `-3.07` P@5 (p=0.0276, Tail p=0.1288) | `+7.15` SF1 / `+27.57` Tail (Tail p=0.0006) |
| **chemprot** | 73.67 Acc / 68.06 MF1 / 94.00 R@2 | 64.67 Acc / 54.57 MF1 / 93.00 R@2 | 91.33 Acc / 88.78 MF1 / 98.33 R@2 | **91.33 Acc / 88.94 MF1 / 94.33 R@2** | `+0.00` Acc / `-4.00` R@2 (p=1.0000) | `+17.67` Acc / `+0.33` R@2 (p=0.0004) |
