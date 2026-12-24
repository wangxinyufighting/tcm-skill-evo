# Multi-Stream-Order Continuous Scaling Verification (Zero Intermediate Flush, 1.3)

> Pure continuous online streaming (`manual_flushes = 0` at every checkpoint), 3 random stream arrival orders & kMeans seeds (`seed = 42, 43, 44`), fixed evaluation slice per benchmark. Elapsed: 1538.4s.

## Summary Table (Mean ± Std Across 3 Random Stream Orders)

| Benchmark (Metric) | N | Cards $C$ (mean±std) | Pool $|\mathcal{P}|$ | `v2 EB-DAMR-4` (mean±std) | `RSME Top-2` (mean±std) | **`RSME (CDM-SP+OSP)` (mean±std)** | Conserved |
|---|---:|---:|---:|---:|---:|---:|---|
| **Gancao-EMR** (`nc_f1@15`) | 500 | 30.0 ± 0.0 | 0.0 | 33.43 ± 0.13 | 33.85 ± 0.21 | **34.03 ± 0.32** | 100% |
| **Gancao-EMR** (`nc_f1@15`) | 2000 | 69.0 ± 2.9 | 127.3 | 37.62 ± 0.21 | 38.46 ± 0.35 | **38.59 ± 0.30** | 100% |
| **Gancao-EMR** (`nc_f1@15`) | 6000 | 180.7 ± 3.1 | 139.3 | 40.42 ± 0.11 | 41.77 ± 0.38 | **41.80 ± 0.18** | 100% |
| **Gancao-EMR** (`nc_f1@15`) | 18000 | 459.0 ± 8.5 | 111.3 | 43.31 ± 0.10 | 44.99 ± 0.12 | **44.87 ± 0.22** | 100% |
| **PTM-Unique** (`nc_f1@15`) | 500 | 30.0 ± 0.0 | 0.0 | 18.81 ± 0.41 | 18.80 ± 0.18 | **18.81 ± 0.22** | 100% |
| **PTM-Unique** (`nc_f1@15`) | 2000 | 72.3 ± 3.3 | 125.0 | 22.72 ± 1.04 | 23.45 ± 0.53 | **23.67 ± 0.52** | 100% |
| **PTM-Unique** (`nc_f1@15`) | 5000 | 166.3 ± 6.9 | 149.0 | 23.55 ± 0.21 | 24.25 ± 0.46 | **25.08 ± 0.43** | 100% |
| **PTM-Unique** (`nc_f1@15`) | 15000 | 467.7 ± 17.2 | 186.3 | 25.97 ± 0.10 | 26.06 ± 0.32 | **27.20 ± 0.08** | 100% |
| **finer** (`acc@1`) | 500 | 30.0 ± 0.0 | 0.0 | 19.00 ± 1.61 | 19.97 ± 1.97 | **19.93 ± 1.94** | 100% |
| **finer** (`acc@1`) | 2000 | 107.7 ± 5.3 | 97.3 | 38.40 ± 0.78 | 46.93 ± 1.54 | **46.70 ± 1.31** | 100% |
| **finer** (`acc@1`) | 6000 | 139.0 ± 0.8 | 4.3 | 51.63 ± 1.76 | 60.73 ± 0.50 | **60.77 ± 0.54** | 100% |
| **finer** (`acc@1`) | 12000 | 139.7 ± 0.5 | 0.0 | 54.47 ± 0.94 | 64.70 ± 0.28 | **64.70 ± 0.28** | 100% |
| **eurlex** (`micro_f1`) | 500 | 30.0 ± 0.0 | 0.0 | 37.72 ± 2.08 | 40.03 ± 0.70 | **39.92 ± 0.63** | 100% |
| **eurlex** (`micro_f1`) | 2000 | 93.0 ± 1.6 | 43.7 | 45.31 ± 0.16 | 48.65 ± 1.50 | **49.13 ± 0.99** | 100% |
| **eurlex** (`micro_f1`) | 6000 | 215.3 ± 3.4 | 19.0 | 50.78 ± 0.84 | 54.50 ± 0.28 | **54.76 ± 0.31** | 100% |
| **eurlex** (`micro_f1`) | 12000 | 378.7 ± 10.7 | 13.3 | 53.88 ± 0.75 | 57.56 ± 1.46 | **58.97 ± 0.57** | 100% |
| **ddxplus** (`micro_f1`) | 500 | 30.0 ± 0.0 | 0.0 | 58.79 ± 0.56 | 61.15 ± 0.27 | **61.95 ± 0.20** | 100% |
| **ddxplus** (`micro_f1`) | 2000 | 75.3 ± 2.6 | 23.0 | 61.68 ± 0.52 | 64.68 ± 0.50 | **65.42 ± 0.42** | 100% |
| **ddxplus** (`micro_f1`) | 6000 | 138.3 ± 2.5 | 26.0 | 63.47 ± 0.26 | 66.23 ± 0.12 | **66.75 ± 0.15** | 100% |
| **ddxplus** (`micro_f1`) | 12000 | 191.7 ± 4.9 | 16.7 | 64.34 ± 0.08 | 66.75 ± 0.06 | **67.31 ± 0.16** | 100% |

## Monotonicity & Order-Sensitivity Audit

- **Strictly monotone individual seed trajectories (no intermediate flush)**: **15 / 15**
- **Per-benchmark breakdown**:
  - **Gancao-EMR** (`nc_f1@15`): 3/3 seeds strictly monotone (mean curve strictly monotone: `True`); final N=18000: RSME `44.87 ± 0.22%` vs v2 `43.31 ± 0.10%` (Δ = `+1.56pp`).
  - **PTM-Unique** (`nc_f1@15`): 3/3 seeds strictly monotone (mean curve strictly monotone: `True`); final N=15000: RSME `27.20 ± 0.08%` vs v2 `25.97 ± 0.10%` (Δ = `+1.23pp`).
  - **finer** (`acc@1`): 3/3 seeds strictly monotone (mean curve strictly monotone: `True`); final N=12000: RSME `64.70 ± 0.28%` vs v2 `54.47 ± 0.94%` (Δ = `+10.23pp`).
  - **eurlex** (`micro_f1`): 3/3 seeds strictly monotone (mean curve strictly monotone: `True`); final N=12000: RSME `58.97 ± 0.57%` vs v2 `53.88 ± 0.75%` (Δ = `+5.08pp`).
  - **ddxplus** (`micro_f1`): 3/3 seeds strictly monotone (mean curve strictly monotone: `True`); final N=12000: RSME `67.31 ± 0.16%` vs v2 `64.34 ± 0.08%` (Δ = `+2.98pp`).
