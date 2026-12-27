# Main Verified Blind-Test Results — Dual-Backbone Audit-Hardened Tables (v6.3, `2026-12-27`)

> **Evaluation Hygiene**: All card schemas, cutoffs, and relevance gates were locked strictly on `validate` (`val`). Every table below runs **one-shot on untouched blind test splits** with pre-registered primary arms (zero `best_ours = max(...)`), `assert_zero_floats`-verified card JSONs, true disk byte compression ratios, explicit build/inference cost accounting, **size-matched `DDF1@5` / `DDF1@8` & `Mean |DDX|`**, **fair content-word overlap Suite B matchers**, **compute-matched `Self_Consistency_2Call`**, and 10,000-resample clustered paired bootstrap with Holm-Bonferroni correction.

---

## 0. Upfront Framing: Why Static Supervised Classifiers (`Oracle_LogReg_TFIDF`) Remain the IID Accuracy Ceiling

On static IID splits, dedicated supervised classifiers trained on raw labeled corpora — notably `Oracle_LogReg_TFIDF` (`99.50% Top-1 / 88.50% DDF1` structured, `94.00% / 58.70%` free-text on `DDXPlus`) and `Oracle_TFIDF_Ridge` (`39.30% / 35.10% P@5` on TCM) — establish the accuracy ceiling, and on structured `DDXPlus` inputs `SymbolicCard_NoLLM_RuleScore` (`97.00% / 67.32%`) also outperforms LLM card reading (`94.50% / 57.72%` Kimi; `91.00% / 49.96%` DeepSeek). Pure-symbolic skill cards are **not** designed to replace supervised classifiers on static IID classification; rather, they solve the **frozen-LLM clinical memory problem** when systems must simultaneously provide:
1. **Instantaneous, zero-retraining 1-line clinical guideline hot-patching** (proved empirically against real CPU-retrained `Oracle_LogReg`, `Oracle_NB`, `Oracle_Ridge`, and fair `Case_RAG_CorpusMutation` in [`02_e5_surgical_editability_and_faithfulness.md`](02_e5_surgical_editability_and_faithfulness.md)),
2. **Zero raw patient retention & `31.4×–157.8×` true byte compression** (`8.9–31.2 KB` human-auditable JSON, `0` build calls),
3. **Strong frozen-LLM gains over verbal memory (`ACE_Expanded`)** across both structured & free-text inputs and **`+14–36.5pp` Top-1 gains over non-LLM rules/NB on free-text ED notes** (under fair content-word matching).

---

## 1. Western Clinical Multi-Label Differential Diagnosis — `DDXPlus test_head[0:200]` (`200` Unique Patients, `44` Pathologies in Prefix)

- **Evaluation Subset Disclosure**: Full official `DDXPlus` test contains `134,529` patients; our blind evaluation runs on the first `200` non-overlapping rows of the `1.5 MB` range-downloaded `test_head.csv` prefix (`44` of `49` pathologies represented; gold `Mean |DDX| = 9.60`).
- **Artifact**: `49` role-separated pure-symbolic JSON cards = **`31.2 KB`** vs `4.81 MB` (`4,926.5 KB`) raw 4,000 train JSON = **TRUE `157.8×` byte compression**, **`0` build LLM calls**, **`0` float weights**.
- **Suite B Free-Text Input**: Identical `200` label-blind paraphrased ED triage notes (`0/200` questionnaire phrasing leakage) shared byte-for-byte across both backbones; **zero retraining**.
- **Suite B Matcher Transparency (Audit Fix #1)**: Verbatim questionnaire substring matching (`e.lower() in note`) recovers `0.0` findings/patient (empty-input artifact: NB `1.00%`, NoLLM `4.50%`). Both tables below report **exact substring / fair content-word overlap (`overlap >= 0.6`, recovering `22.5` vs `21.6` true findings/patient)** side-by-side, plus full threshold sensitivity (`0.6 / 0.8 / 1.0`) in Table 1C.

### Table 1A — `workbuddy-ai/kimi-k3.2-flash` (`DDXPlus test_head[0:200]`, Gold `|DDX| = 9.60`)
Raw artifacts: [`ddx_blind_test_report.md`](results/ddxplus_blind_test200_kimi/ddx_blind_test_report.md) · [`audit_ddx_report.json`](results/ddxplus_v63_matcher_and_sizematch_audit/audit_ddx_report.json)

| Arm | Mem (KB) | Build | Prompt KB | A Top-1 | A DDF1 (`@5` / `@8`, `|DDX|`) | B Top-1 | B DDF1 (`@5` / `@8`, `|DDX|`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *(Supervised Oracle)* `Oracle_LogReg_TFIDF` | 2158.1 | 0 | 0.0 | 99.50% | 88.50% (`68.73%` / `79.64%`, `10.9`) | 94.00% | 58.70% (`51.88%` / `56.62%`, `5.4`) |
| *(Supervised Oracle)* `Oracle_BernoulliNB` (exact / `overlap>=0.6`) | 2885.8 | 0 | 0.0 | 99.00% | 74.53% (`59.51%` / `67.96%`, `13.0`) | 1.00% / **36.50%** | 27.71% / **58.51%** (`46.01%` / `52.31%`, `9.8`) |
| *(Remove-LLM Audit)* `SymbolicCard_NoLLM_RuleScore` (exact / `overlap>=0.6`) | 31.2 | 0 | 0.0 | 97.00% | 67.32% (`59.68%` / `66.62%`, `8.6`) | 4.50% / **58.00%** | 30.49% / **55.00%** (`46.88%` / `53.30%`, `8.5`) |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 2.6 / 2.1 | 61.00% | 39.66% (`37.69%` / `39.64%`, `5.1`) | 57.00% | 36.99% (`34.65%` / `36.99%`, `5.0`) |
| `ACE_Expanded_1Call` (49 rules) | 8.4 | 20 | 10.1 / 9.6 | 77.00% | 41.59% (`38.99%` / `41.56%`, `5.6`) | 68.50% | 42.04% (`39.11%` / `41.95%`, `5.6`) |
| `Case_RAG_k5_1Call` (4,000 raw patients) | 4926.5 | 0 | 6.2 / 5.7 | 93.50% | 52.43% (`48.12%` / `52.02%`, `6.2`) | 82.50% | 51.55% (`47.33%` / `51.18%`, `6.0`) |
| `SymbolicCard_RoleSep_NoCoDDX_1Call` *(clean ablation)* | 24.1 | 0 | 10.5 / 10.7 | 96.50% | 43.98% (`41.82%` / `43.97%`, `5.5`) | 74.50% | 39.13% (`36.92%` / `39.09%`, `5.2`) |
| **`SymbolicCard_RoleSep_Top15_1Call` (Ours)** | **31.2** | **0** | 13.0 / 13.1 | **94.50%** | **57.72%** (`49.87%` / `56.34%`, `7.9`) | **72.00%** | **53.47%** (`47.11%` / `52.36%`, `7.7`) |

**Holm-Bonferroni Paired Bootstrap (`Ours − Comparator`, `kimi-k3.2-flash`)**:
- **Suite A (Structured)**:
  - vs `Case_RAG_k5`: **`+5.29pp DDF1 (p_holm=0.0007)`**, **`+4.33pp DDF1@8 (p_holm=0.0007)`**, `+1.75pp DDF1@5 (p_holm=0.1012)`, `+1.00pp Top-1 (p_holm=0.7500)`.
  - vs `ACE_Expanded`: **`+17.50pp Top-1 / +16.13pp DDF1 / +10.89pp @5 / +14.79pp @8 (ALL p_holm=0.0007)`**.
  - vs `S0`: **`+33.50pp Top-1 / +18.06pp DDF1 / +12.18pp @5 / +16.70pp @8 (ALL p_holm=0.0007)`**.
  - vs frozen-retriever `NoCoDDX`: **`+13.74pp DDF1 / +8.06pp @5 / +12.37pp @8 (ALL p_holm=0.0007)`**.
  - vs `SymbolicCard_NoLLM_RuleScore` *(honest negative LLM marginal value on structured input)*: `-2.50pp Top-1 (p_holm=0.6491)`, **`-9.60pp DDF1 / -9.80pp @5 / -10.28pp @8 (p_holm=0.0007)`**.
- **Suite B (Free-Text Shift, Fair `overlap >= 0.6` Non-LLM Matchers)**:
  - vs `SymbolicCard_NoLLM_ContentOverlap06`: **`+14.00pp Top-1 (p_holm=0.0032)`**, statistically tied on DDF1 (`-1.53pp, p_holm=0.4676`), `@5` (`+0.23pp, p_holm=1.0000`), and `@8` (`-0.94pp, p_holm=1.0000`).
  - vs `Oracle_NB_ContentOverlap06`: **`+35.50pp Top-1 (p_holm=0.0009)`**, `-5.04pp` raw DDF1 (`p_holm=0.0456`), statistically tied at size-matched `@5` (`+1.10pp, p_holm=1.0000`) & `@8` (`+0.05pp, p_holm=1.0000`).
  - vs `ACE_Expanded`: **`+11.43pp DDF1 / +8.00pp @5 / +10.41pp @8 (ALL p_holm=0.0009)`**.
  - vs `NoCoDDX`: **`+14.34pp DDF1 / +10.19pp @5 / +13.28pp @8 (ALL p_holm=0.0009)`**.
  - vs `Case_RAG_k5`: `+1.93pp DDF1 (p_holm=0.2286)`, statistically tied at size-matched `@5` (`-0.22pp, p_holm=1.0000`) and `@8` (`+1.19pp, p_holm=0.9674`), while trailing on Top-1 (`-10.50pp, p_holm=0.0032`).

---

### Table 1B — `workbuddy-ai/deepseek-v4.1-flash` (`DDXPlus test_head[0:200]`, Gold `|DDX| = 9.60`)
Raw artifacts: [`ddx_blind_test_report.md`](results/ddxplus_blind_test200_deepseek/ddx_blind_test_report.md) · [`audit_ddx_report.json`](results/ddxplus_v63_matcher_and_sizematch_audit/audit_ddx_report.json)

| Arm | Mem (KB) | Build | Prompt KB | A Top-1 | A DDF1 (`@5` / `@8`, `|DDX|`) | B Top-1 | B DDF1 (`@5` / `@8`, `|DDX|`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *(Supervised Oracle)* `Oracle_LogReg_TFIDF` | 2158.1 | 0 | 0.0 | 99.50% | 88.50% (`68.73%` / `79.64%`, `10.9`) | 94.00% | 58.70% (`51.88%` / `56.62%`, `5.4`) |
| *(Supervised Oracle)* `Oracle_BernoulliNB` (exact / `overlap>=0.6`) | 2885.8 | 0 | 0.0 | 99.00% | 74.53% (`59.51%` / `67.96%`, `13.0`) | 1.00% / **36.50%** | 27.71% / **58.51%** (`46.01%` / `52.31%`, `9.8`) |
| *(Remove-LLM Audit)* `SymbolicCard_NoLLM_RuleScore` (exact / `overlap>=0.6`) | 31.2 | 0 | 0.0 | 97.00% | 67.32% (`59.60%` / `66.55%`, `8.6`) | 4.50% / **58.00%** | 30.49% / **55.00%** (`46.88%` / `53.30%`, `8.5`) |
| `S0_ZeroShot_1Call` | 0.0 | 0 | 2.6 / 2.1 | 64.00% | 40.22% (`35.33%` / `39.05%`, `8.7`) | 55.50% | 38.14% (`33.51%` / `36.68%`, `8.7`) |
| `ACE_Expanded_1Call` (49 rules) | 9.7 | 20 | 11.4 / 10.9 | 65.50% | 42.46% (`36.31%` / `41.02%`, `9.2`) | 62.00% | 40.87% (`35.35%` / `39.95%`, `9.2`) |
| `Case_RAG_k5_1Call` (4,000 raw patients) | 4926.5 | 0 | 6.2 / 5.7 | 89.50% | 52.72% (`44.12%` / `50.77%`, `8.9`) | 73.50% | 48.41% (`43.09%` / `47.03%`, `8.7`) |
| `SymbolicCard_RoleSep_NoCoDDX_1Call` *(clean ablation)* | 24.1 | 0 | 10.5 / 10.7 | 90.00% | 42.65% (`39.10%` / `41.54%`, `9.3`) | 68.50% | 36.78% (`35.98%` / `36.42%`, `9.3`) |
| **`SymbolicCard_RoleSep_Top15_1Call` (Ours)** | **31.2** | **0** | 13.0 / 13.1 | **91.00%** | **49.96%** (`43.60%` / `47.42%`, `10.1`) | **73.00%** | **46.00%** (`40.98%` / `44.13%`, `10.1`) |

**Holm-Bonferroni Paired Bootstrap (`Ours − Comparator`, `deepseek-v4.1-flash`)**:
- **Suite A (Structured)**:
  - vs `S0`: **`+27.00pp Top-1 / +9.74pp DDF1 / +5.56pp @5 / +7.50pp @8 (ALL p_holm=0.0007)`**.
  - vs `ACE_Expanded`: **`+25.50pp Top-1 / +7.50pp DDF1 / +7.29pp @5 / +6.40pp @8 (ALL p_holm=0.0007)`**.
  - vs `NoCoDDX`: **`+7.31pp DDF1 / +4.51pp @5 / +5.88pp @8 (ALL p_holm=0.0007)`**.
  - vs `Case_RAG_k5`: `+1.50pp Top-1 (p_holm=1.0000, tied)`, `-2.76pp DDF1 (p_holm=0.0117)`, `-0.52pp @5 (p_holm=0.6665)`, `-3.35pp @8 (p_holm=0.0009)` at `157.9×` smaller storage & zero raw patient retention.
  - vs `SymbolicCard_NoLLM_RuleScore`: `-6.00pp Top-1 (p_holm=0.0445)`, **`-17.36pp DDF1 (p_holm=0.0007)`**.
- **Suite B (Free-Text Shift, Fair `overlap >= 0.6` Non-LLM Matchers)**:
  - vs `SymbolicCard_NoLLM_ContentOverlap06`: **`+15.00pp Top-1 (p_holm=0.0009)`**, trailing on DDF1 (`-9.00pp / -5.90pp @5 / -9.17pp @8, p_holm=0.0009`).
  - vs `Oracle_NB_ContentOverlap06`: **`+36.50pp Top-1 (p_holm=0.0009)`**, trailing on DDF1 (`-12.51pp, p_holm=0.0009`).
  - vs `ACE_Expanded`: **`+11.00pp Top-1 (p_holm=0.0020) / +5.13pp DDF1 / +5.63pp @5 / +4.18pp @8 (p_holm <= 0.0009)`**.
  - vs `NoCoDDX`: **`+9.22pp DDF1 / +5.00pp @5 / +7.71pp @8 (ALL p_holm=0.0009)`**.
  - vs `Case_RAG_k5`: `-0.50pp Top-1 (p_holm=0.9307, tied)`, `-2.41pp DDF1 (p_holm=0.0475)`, `-2.11pp @5 (p_holm=0.0475)`, `-2.90pp @8 (p_holm=0.0105)`.

---

### Table 1C — Suite B Non-LLM Matcher Sensitivity Audit (`DDXPlus test_head[0:200]`, True Mean Findings = `21.6`)

| Matcher Mode | Recovered Findings / Patient | `Oracle_NB` Top-1 | `Oracle_NB` DDF1 (`@5` / `@8`) | `NoLLM_RuleScore` Top-1 | `NoLLM_RuleScore` DDF1 (`@5` / `@8`) |
|---|---:|---:|---:|---:|---:|
| `verbatim_substring` *(empty-input baseline)* | 0.0 | 1.00% | 27.71% (`19.63%` / `27.71%`) | 4.50% | 30.50% (`25.88%` / `28.45%`) |
| **`content_overlap_0.6` *(primary fair matcher)*** | **22.5** | **36.50%** | **58.51%** (`46.01%` / `52.31%`) | **58.00%** | **55.00%** (`46.88%` / `53.30%`) |
| `content_overlap_0.8` | 20.2 | 30.50% | 54.84% (`44.22%` / `49.95%`) | 43.00% | 50.26% (`42.73%` / `48.40%`) |
| `content_overlap_1.0` *(strictest)* | 19.8 | 26.50% | 52.56% (`43.13%` / `47.93%`) | 38.00% | 47.44% (`40.61%` / `45.63%`) |

---

## 2. TCM Prescribing — Gated Zero-Float Pure-Symbolic Blind `test[0:200]` (with Compute-Matched `Self_Consistency_2Call`)

All TCM cards are compiled directly from `train` (`0` build LLM calls, `assert_zero_floats` verified) with a strict symbolic relevance gate (`min_sim=0.16`, `anchor_hits>=1`; gate fires on `69.0%` of `KECHUAN` and `53.0%` of `PTM-FULL`, cleanly abstaining to `S0` on uncovered open-tail cases). `Self_Consistency_2Call` (`2.00` calls/case) balances the `1.53–1.69` calls of `SymbolicCard_Gated_2Call_Adaptive`. `Oracle_TFIDF_Ridge` uses `12,000 × 753 ≈ 9.0M` dense linear weights (we do not compare sklearn pickle size against JSON bytes). `RawSafe` measures compatibility **before** safety post-filtering.

### Table 2A — Bounded Specialty: `KECHUAN` (咳喘) Blind `test[0:200]` (`162` Text Groups, `31` Cards = **`8.9 KB`** = **`78.3×`** vs `694.4 KB` `text+herbs`)
Raw artifacts: [`deepseek`](results/tcm_kechuan_blind_test200_deepseek/tcm_rolesep_report.md) · [`deepseek SC2`](results/tcm_kechuan_blind_test200_deepseek/sc2_audit_summary.json) · [`kimi`](results/tcm_kechuan_blind_test200_kimi/tcm_rolesep_report.md) · [`kimi SC2`](results/tcm_kechuan_blind_test200_kimi/sc2_audit_summary.json)

| Backbone | Arm | Mem (KB) | Build | Calls | P@5 | Head | Tail | F1@5 | **IPS_P@5** | Macro_R@5 | RawSafe |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Non-LLM* | `Oracle_TFIDF_Ridge` | N/A (9.0M wts) | 0 | 0.00 | 39.30% | 35.80% | 3.50% | 28.03% | 18.07% | 4.95% | 99.50% |
| *Non-LLM* | `Oracle_Ridge_PopDebias` | N/A (9.0M wts) | 0 | 0.00 | 39.20% | 34.00% | 5.20% | 27.91% | 18.90% | 5.64% | 97.00% |
| *No-LLM* | `SymbolicCard_NoLLM_RuleScore` | 8.9 | 0 | 0.00 | 22.30% | 16.60% | 5.70% | 16.22% | 12.47% | 3.95% | 99.00% |
| **DeepSeek** | `S0_ZeroShot_1Call` | 0.0 | 0 | 1.00 | 34.70% | 21.40% | 13.30% | 24.96% | 23.76% | 9.39% | 99.00% |
| **DeepSeek** | `Self_Consistency_2Call` | 0.0 | 0 | 2.00 | 34.60% | 21.80% | 12.80% | 24.79% | 23.13% | 8.97% | 99.00% |
| **DeepSeek** | `Case_RAG_k5_1Call` | 694.4 | 0 | 1.00 | 37.90% | 23.40% | 14.50% | 27.47% | 26.78% | 10.55% | 99.00% |
| **DeepSeek** | `ACE_Expanded_1Call` | 7.7 | 20 | 1.00 | 32.20% | 21.80% | 10.40% | 23.14% | 20.32% | 7.58% | 98.50% |
| **DeepSeek** | `SymbolicCard_Gated_1Call` | 8.9 | 0 | 1.00 | 31.50% | 20.70% | 10.80% | 22.67% | 20.51% | 7.57% | 99.00% |
| **DeepSeek** | **`SymbolicCard_Gated_2Call_Adaptive`** | **8.9** | 0 | 1.69 | **34.20%** | 21.00% | **13.20%** | **24.53%** | **23.54%** | 9.52% | 99.50% |
| **Kimi** | `S0_ZeroShot_1Call` | 0.0 | 0 | 1.00 | 31.10% | 17.70% | 13.40% | 22.55% | 23.44% | 10.37% | 99.50% |
| **Kimi** | `Self_Consistency_2Call` | 0.0 | 0 | 2.00 | 31.10% | 17.90% | 13.20% | 22.69% | 23.05% | 9.84% | 99.50% |
| **Kimi** | `Case_RAG_k5_1Call` | 694.4 | 0 | 1.00 | 39.20% | 22.40% | 16.80% | 28.90% | 29.44% | 12.76% | 98.00% |
| **Kimi** | `ACE_Expanded_1Call` | 7.5 | 20 | 1.00 | 33.20% | 20.00% | 13.20% | 24.35% | 23.60% | 9.71% | 98.50% |
| **Kimi** | `SymbolicCard_Gated_1Call` | 8.9 | 0 | 1.00 | 32.20% | 20.20% | 12.00% | 23.59% | 22.27% | 8.33% | 98.00% |
| **Kimi** | **`SymbolicCard_Gated_2Call_Adaptive`** | **8.9** | 0 | 1.69 | **31.90%** | 18.00% | **13.90%** | **23.03%** | **23.81%** | 10.40% | 99.50% |

### Table 2B — Open-Tail 10-Specialty Control: `PTM-FULL` Blind `test[0:200]` (`167` Text Groups, `57` Cards = **`16.5 KB`** = **`31.4×`** vs `516.9 KB` `text+herbs`, `53.0%` Gate Coverage)
Raw artifacts: [`deepseek`](results/tcm_ptmfull_blind_test200_deepseek/tcm_rolesep_report.md) · [`deepseek SC2`](results/tcm_ptmfull_blind_test200_deepseek/sc2_audit_summary.json) · [`kimi`](results/tcm_ptmfull_blind_test200_kimi/tcm_rolesep_report.md) · [`kimi SC2`](results/tcm_ptmfull_blind_test200_kimi/sc2_audit_summary.json)

| Backbone | Arm | Mem (KB) | Build | Calls | P@5 | Head | Tail | F1@5 | **IPS_P@5** | Macro_R@5 | RawSafe |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Non-LLM* | `Oracle_TFIDF_Ridge` | N/A (9.0M wts) | 0 | 0.00 | 35.10% | 31.00% | 4.10% | 24.91% | 16.38% | 4.73% | 98.50% |
| *Non-LLM* | `Oracle_Ridge_PopDebias` | N/A (9.0M wts) | 0 | 0.00 | 34.50% | 29.30% | 5.20% | 24.61% | 17.04% | 5.56% | 97.50% |
| *No-LLM* | `SymbolicCard_NoLLM_RuleScore` | 16.5 | 0 | 0.00 | 13.90% | 8.90% | 5.00% | 9.17% | 7.97% | 3.27% | 99.00% |
| **DeepSeek** | `S0_ZeroShot_1Call` | 0.0 | 0 | 1.00 | 27.40% | 14.70% | 12.70% | 19.91% | 21.00% | 10.72% | 99.50% |
| **DeepSeek** | `Self_Consistency_2Call` | 0.0 | 0 | 2.00 | 27.40% | 15.20% | 12.20% | 19.83% | 20.88% | 11.37% | 98.50% |
| **DeepSeek** | `Case_RAG_k5_1Call` | 516.9 | 0 | 1.00 | 31.70% | 16.60% | 15.10% | 23.08% | 25.12% | 13.97% | 99.00% |
| **DeepSeek** | `ACE_Expanded_1Call` | 7.4 | 20 | 1.00 | 30.30% | 16.90% | 13.40% | 21.86% | 22.92% | 12.78% | 97.00% |
| **DeepSeek** | `SymbolicCard_Gated_1Call` | 16.5 | 0 | 1.00 | 28.10% | 16.00% | 12.10% | 20.42% | 19.96% | 9.56% | 98.50% |
| **DeepSeek** | **`SymbolicCard_Gated_2Call_Adaptive`** | **16.5** | 0 | 1.53 | **27.00%** | 14.50% | **12.50%** | **19.63%** | **19.99%** | 9.58% | 99.50% |
| **Kimi** | `S0_ZeroShot_1Call` | 0.0 | 0 | 1.00 | 28.00% | 15.50% | 12.50% | 20.29% | 21.72% | 12.27% | 99.00% |
| **Kimi** | `Self_Consistency_2Call` | 0.0 | 0 | 2.00 | 28.00% | 15.40% | 12.60% | 20.04% | 22.34% | 13.77% | 98.50% |
| **Kimi** | `Case_RAG_k5_1Call` | 516.9 | 0 | 1.00 | 29.40% | 14.70% | 14.70% | 21.43% | 24.62% | 14.86% | 98.50% |
| **Kimi** | `ACE_Expanded_1Call` | 6.2 | 20 | 1.00 | 27.20% | 14.50% | 12.70% | 20.00% | 20.74% | 11.24% | 95.00% |
| **Kimi** | `SymbolicCard_Gated_1Call` | 16.5 | 0 | 1.00 | 28.60% | 15.00% | 13.60% | 20.69% | 21.79% | 11.68% | 99.00% |
| **Kimi** | **`SymbolicCard_Gated_2Call_Adaptive`** | **16.5** | 0 | 1.53 | **28.50%** | 15.50% | **13.00%** | **20.65%** | **22.27%** | 12.66% | 99.00% |

**Honest Statistical Interpretation (TCM `KECHUAN` & `PTM-FULL`)**:
- **Statistical Tie with `S0` & Compute-Matched `Self_Consistency_2Call` Across All 4 Cells**:
  - `KECHUAN / DeepSeek`: vs `S0` `-0.50pp P@5 (p_holm=0.5726)`, vs `SC2` `-0.40pp P@5 (p=0.7186)` / `+0.40pp IPS (p=0.6733)`.
  - `KECHUAN / Kimi`: vs `S0` `+0.80pp P@5 (n.s.)`, vs `SC2` `+0.80pp P@5 (p=0.4210)` / `+0.77pp IPS (p=0.3942)`.
  - `PTM-FULL / DeepSeek`: vs `S0` `-0.40pp P@5 (n.s.)`, vs `SC2` `-0.40pp P@5 (p=0.5925)` / `-0.89pp IPS (p=0.2475)`.
  - `PTM-FULL / Kimi`: vs `S0` `+0.50pp P@5 (p_holm=0.5787)`, vs `SC2` `+0.50pp P@5 (p=0.5392)` / `-0.07pp IPS (p=0.9284)`.
- **vs `Case_RAG_k5` & `Oracle_Ridge_PopDebias`**: Raw-case `Case_RAG_k5` (`517–694 KB`) outperforms zero-float cards on `KECHUAN / Kimi` (`p_holm=0.0007`) and `PTM-FULL / DeepSeek` (`p_holm=0.0156`), and ties on `PTM-FULL / Kimi` (`p_holm=1.0000`) & `KECHUAN / DeepSeek` (`p_holm=0.0940`). Meanwhile, frozen-LLM prescribing preserves a **`+7.30 to +8.70pp Tail P@5 (p_holm=0.0007)`** & **`+2.95 to +5.23pp IPS_P@5`** advantage over `Oracle_Ridge_PopDebias`. *(Note: `SymbolicCard_NoLLM_RuleScore` scores `13.9%–22.3% P@5`, well below `S0`, so beating `NoLLM` reflects LLM baseline competence rather than card accuracy superiority.)*
- **Role in the Paper**: On TCM, our gated `8.9–16.5 KB` cards demonstrate **zero-poisoning abstention** (preserving `S0/SC2` accuracy on open-tail ancient recipes) while unlocking **zero-retraining 1-line formulary hot-patching (`E5-A`, `74.0% / 48.0%` Joint Efficacy)** on the exact same `16.5 KB` main-table card library.
