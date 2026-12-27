# Index of Audited Blind-Test Reports, E5 v2 Logs & Zero-Float Skill Libraries (`[SOTA][2026-12-27]`, v6.3)

## 1. Pre-Registered Blind-Test Main Results & Audits (Dual Backbone: `Kimi` + `DeepSeek`)

| Benchmark / Audit | Backbone | Artifact Size (Compression) | Report (MD) | Raw JSON | Zero-Float Cards |
|---|---|---|---|---|---|
| **`DDXPlus` Blind `test_head[0:200]`** | `kimi-k3.2-flash` | `31.2 KB` (`157.8×`) | [`ddx_blind_test_report.md`](ddxplus_blind_test200_kimi/ddx_blind_test_report.md) | [`ddx_blind_test_report.json`](ddxplus_blind_test200_kimi/ddx_blind_test_report.json) | [`ddx_rolesep_pure_symbolic_cards.json`](ddxplus_blind_test200_kimi/ddx_rolesep_pure_symbolic_cards.json) |
| **`DDXPlus` Blind `test_head[0:200]`** | `deepseek-v4.1-flash` | `31.2 KB` (`157.9×`) | [`ddx_blind_test_report.md`](ddxplus_blind_test200_deepseek/ddx_blind_test_report.md) | [`ddx_blind_test_report.json`](ddxplus_blind_test200_deepseek/ddx_blind_test_report.json) | [`ddx_rolesep_pure_symbolic_cards.json`](ddxplus_blind_test200_deepseek/ddx_rolesep_pure_symbolic_cards.json) |
| **`DDXPlus` v6.3 Matcher & Size-Matched `DDF1@k` Audit** | Both (`0` LLM calls) | — | — | [`audit_ddx_report.json`](ddxplus_v63_matcher_and_sizematch_audit/audit_ddx_report.json) | — |
| **Audited `E5 v2` (`n=50+50`, Real CPU Refits)** | `kimi-k3.2-flash` | Main-table `16.5 / 31.2 KB` | [`e5_v2_report.md`](e5_v2_audited_kimi/e5_v2_report.md) | [`e5_v2_report.json`](e5_v2_audited_kimi/e5_v2_report.json) | — |
| **Audited `E5 v2` (`n=50+50`, Real CPU Refits)** | `deepseek-v4.1-flash` | Main-table `16.5 / 31.2 KB` | [`e5_v2_report.md`](e5_v2_audited_deepseek/e5_v2_report.md) | [`e5_v2_report.json`](e5_v2_audited_deepseek/e5_v2_report.json) | — |
| **`KECHUAN` Blind `test[0:200]` + `SC2`** | `deepseek-v4.1-flash` | `8.9 KB` (`78.3×`) | [`tcm_rolesep_report.md`](tcm_kechuan_blind_test200_deepseek/tcm_rolesep_report.md) | [`tcm_rolesep_report.json`](tcm_kechuan_blind_test200_deepseek/tcm_rolesep_report.json) · [`sc2`](tcm_kechuan_blind_test200_deepseek/sc2_audit_summary.json) | [`tcm_pure_symbolic_cards.json`](tcm_kechuan_blind_test200_deepseek/tcm_pure_symbolic_cards.json) |
| **`KECHUAN` Blind `test[0:200]` + `SC2`** | `kimi-k3.2-flash` | `8.9 KB` (`78.3×`) | [`tcm_rolesep_report.md`](tcm_kechuan_blind_test200_kimi/tcm_rolesep_report.md) | [`tcm_rolesep_report.json`](tcm_kechuan_blind_test200_kimi/tcm_rolesep_report.json) · [`sc2`](tcm_kechuan_blind_test200_kimi/sc2_audit_summary.json) | [`tcm_pure_symbolic_cards.json`](tcm_kechuan_blind_test200_kimi/tcm_pure_symbolic_cards.json) |
| **`PTM-FULL` Blind `test[0:200]` + `SC2`** | `deepseek-v4.1-flash` | `16.5 KB` (`31.4×`) | [`tcm_rolesep_report.md`](tcm_ptmfull_blind_test200_deepseek/tcm_rolesep_report.md) | [`tcm_rolesep_report.json`](tcm_ptmfull_blind_test200_deepseek/tcm_rolesep_report.json) · [`sc2`](tcm_ptmfull_blind_test200_deepseek/sc2_audit_summary.json) | [`tcm_pure_symbolic_cards.json`](tcm_ptmfull_blind_test200_deepseek/tcm_pure_symbolic_cards.json) |
| **`PTM-FULL` Blind `test[0:200]` + `SC2`** | `kimi-k3.2-flash` | `16.5 KB` (`31.4×`) | [`tcm_rolesep_report.md`](tcm_ptmfull_blind_test200_kimi/tcm_rolesep_report.md) | [`tcm_rolesep_report.json`](tcm_ptmfull_blind_test200_kimi/tcm_rolesep_report.json) · [`sc2`](tcm_ptmfull_blind_test200_kimi/sc2_audit_summary.json) | [`tcm_pure_symbolic_cards.json`](tcm_ptmfull_blind_test200_kimi/tcm_pure_symbolic_cards.json) |

## 2. Development (`validate`-Only) Ablations & Retired-System Audit Trail

| Artifact | Scope | Report (MD) | Raw JSON |
|---|---|---|---|
| DDXPlus Zero-NB Litmus & Clean `NoRuleOut` Audit | `validate[0:100]` (`DeepSeek`) | [`litmus_report.md`](val_audit_ddxplus_litmus_deepseek/litmus_report.md) | [`litmus_report.json`](val_audit_ddxplus_litmus_deepseek/litmus_report.json) |
| DDXPlus Role-Separated Design & Stage-2 Ablation | `validate[0:100]` (`Kimi`) | [`routeA_report.md`](val_design_ddxplus_rolesep_kimi/routeA_report.md) | [`routeA_report.json`](val_design_ddxplus_rolesep_kimi/routeA_report.json) |
| TCM `KECHUAN` Pure-Cards vs Standalone Jiajian Ablation | `validate[0:100]` (`Kimi`) | [`tcm_rolesep_report.md`](val_design_tcm_kechuan_kimi/tcm_rolesep_report.md) | [`tcm_rolesep_report.json`](val_design_tcm_kechuan_kimi/tcm_rolesep_report.json) |
| Legacy `H-LFFY` `E1–E3` Audit Record (Why Retired) | `val[0:500]` (`Qwen2.5-7B`) | [`decision_report.md`](audit_legacy_hlffy_e1_e2_e3/decision_report.md) | — |
