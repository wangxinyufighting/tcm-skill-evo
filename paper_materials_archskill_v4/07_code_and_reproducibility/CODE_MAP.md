# 核心算法代码、实验脚本与单元测试阅读地图（CODE_MAP）

> **说明**：本目录（`07_code_and_reproducibility/`）保存了 `research/archskill-v4-sota-20261224` 最新完整核心算法与实验脚本快照，方便你在写论文时集中翻阅源码与公式对应关系。**实际执行复现命令时，请从仓库根目录调用对应主路径脚本（`src/`、`scripts/`、`tests/`）**。

---

## 一、论文模块 $\leftrightarrow$ 源码精确映射表

| 论文模块 / 公式 | 本目录快照文件 | 仓库主路径 | 关键类 / 函数与行号 |
|---|---|---|---|
| **超参配置 `V4Config`** ($\lambda=1.0, \alpha=0.8$) | `core_algorithm/archskill_v4.py` | `src/rskill/methods/archskill_v4.py` | `V4Config` (L49–63) |
| **中心化岭回归求解器 (`CDM-SP`)**（对偶精确解 + Block-CG） | `core_algorithm/archskill_v4.py` | `src/rskill/methods/archskill_v4.py` | `_solve_centered_projection` (L66–112) |
| **闭式 2 卡非负最小二乘 (`Exact 2-Card NNLS`)** | `core_algorithm/archskill_v4.py` | `src/rskill/methods/archskill_v4.py` | `_exact_two_card_nnls` (L115–128) |
| **零原例编译算子 + `OSP` 正交残差追索 + 延迟计时** | `core_algorithm/archskill_v4.py` | `src/rskill/methods/archskill_v4.py` | `CompiledV4Router.route` (L150–232) |
| **白盒正负判别线索 $w_c = P\Delta m_{Y,c}$** | `core_algorithm/archskill_v4.py` | `src/rskill/methods/archskill_v4.py` | `CompiledV4Router.card_discriminative_cues` (L234–265) |
| **SVD 子空间投影与零原例路由器编译** | `core_algorithm/archskill_v4.py` | `src/rskill/methods/archskill_v4.py` | `compile_v4_router` (L268–355) |
| **在线流式成长 + 前序因果 Shapley 成长档案** | `core_algorithm/archskill_v4.py` | `src/rskill/methods/archskill_v4.py` | `ArchSkillV4Stream` (L358–596) |
| **在线无损技能发现 `LOO-OSL v2A` (`Assign/Add/Split/Refine`)** | `core_algorithm/archskill_scaling_v2.py` | `src/rskill/methods/archskill_scaling_v2.py` | `PolicyV2`, `CardV2`, `IncrementalV2` |
| **精确 2-Player Shapley 与 `SkillGrowthLedger` / `EB-DAMR-4`** | `core_algorithm/archskill_v3.py` | `src/rskill/methods/archskill_v3.py` | `exact_two_player_shapley`, `SkillGrowthLedger`, `_build_eb_damr_4_operator` |
| **中医分层锚定 Markdown 渲染 & 单次读卡合成 Prompt** | `core_algorithm/archskill_v4_llm.py` | `src/rskill/s4/archskill_v4_llm.py` | `render_card_markdown_v4`, `build_v4_reader_prompt` |
| **跨领域零修改通用 RSME 引擎（英文单/多标签）** | `core_algorithm/general_rsme.py` | `src/rskill/s4/general_rsme.py` | `GeneralIncrementalV2`, `GeneralV4Router`, `compile_general_v4_router`, `build_general_card_induction_prompt`, `build_general_v4_reader_prompt` |
| **跨领域 6 大基线忠实实现（ACE / ExpeL / ReasoningBank / Case-RAG）** | `core_algorithm/general_baselines.py` | `src/rskill/s4/general_baselines.py` | `GeneralFaithfulACE`, `GeneralExpeL`, `GeneralReasoningBank`, `build_case_rag_prompt`, `build_zero_shot_prompt` |

---

## 二、实验脚本与产出图表映射

| 论文实验 | 本目录快照文件 | 仓库主路径 | 对应结果 / 图表 |
|---|---|---|---|
| **五流 Zero-API 单调缩放曲线** | `experiment_scripts/run_scaling_v4_zero_api.py` | `scripts/run_scaling_v4_zero_api.py` | `Fig. 1`, `v4_0_zero_api_report_zh.md` |
| **中医真 LLM 验证与同卡因果消融** | `experiment_scripts/run_scaling_v4_llm.py` | `scripts/run_scaling_v4_llm.py` | `v4_1_llm_gancao_tier1_report_zh.md`, `v4_1_llm_ptm_report_zh.md` |
| **独立跨家族理法裁判 & 跨家族零权重迁移** | `experiment_scripts/run_v4_judge_and_transfer.py` | `scripts/run_v4_judge_and_transfer.py` | `Fig. 3`, `v4_2_judge_transfer_report_zh.md` |
| **纯卡文 0-Router 消融（跨家族）** | `experiment_scripts/run_v4_puretext_transfer.py` | `scripts/run_v4_puretext_transfer.py` | `Fig. 3`, `tab:transfer`, `v4_2_puretext_transfer.json` |
| **规范冻结盲测（5K 离线 + 1K 真 LLM + 1K 裁判）** | `experiment_scripts/run_v4_final_blind_test.py` | `scripts/run_v4_final_blind_test.py` | `Fig. 2`, `tab:blind_test`, `v4_3_canonical_blind_test_report_zh.md` |
| **五大英文外部基准 7 臂泛化对照（FiNER / EUR-LEX / DDXPlus / Aegis 2.0 / ChemProt）** | `experiment_scripts/run_v4_generalization.py` | `scripts/run_v4_generalization.py` | `Fig. 4`, `tab:generalization`, `finer/eurlex/ddxplus/aegis2/chemprot_report.md` |
| **一键绘制 4 张 300-DPI 主图 + LaTeX 表** | `../05_figures_and_latex_tables/generate_v4_paper_artifacts.py` | `scripts/generate_v4_paper_artifacts.py` | `fig1`–`fig4.{pdf,png}`, `tables_v4_paper.tex` |
| **纯 CPU 诊断（Direct Ridge + 几何 + 字节/延迟）** | `experiment_scripts/run_v4_cpu_diagnostics.py` | `scripts/run_v4_cpu_diagnostics.py` | `Fig. 5a,d`, `v4_5_cpu_diagnostics.{md,json}` |
| **无中间 Flush × 3 种子对称连续流缩放** | `experiment_scripts/run_v4_multiseed_noflush.py` | `scripts/run_v4_multiseed_noflush.py` | `Fig. 5b`, `v4_5_multiseed_noflush.{md,json}` |
| **7 臂同 451 卡冻结 LLM 因子化消融 + OLS 裁判 + 无缓存 Stage-4** | `experiment_scripts/run_v4_factorial_ablation.py` | `scripts/run_v4_factorial_ablation.py` | `Fig. 5c`, `v4_5_factorial_ablation.{md,json}` |
| **50 例参考引导双盲临床审评包导出 & IPW/IAA 评分** | `experiment_scripts/export_v4_clinical_audit_50.py`<br>`experiment_scripts/score_v4_clinical_audit.py` | `scripts/export_v4_clinical_audit_50.py`<br>`scripts/score_v4_clinical_audit.py` | `v4_5_clinical_audit_50_manifest.json` |
| **一键绘制 Fig. 5 诊断图 + 4 张诊断 LaTeX 表** | `experiment_scripts/generate_v4_diagnostic_artifacts.py` | `scripts/generate_v4_diagnostic_artifacts.py` | `fig5_reviewer_diagnostics.{pdf,png}`, `tables_v4_reviewer_diagnostics.tex` |
| **五外部基准 Direct Ridge (`A1`) vs RSME 头对头对比** | `experiment_scripts/run_v4_ridge_crossdomain.py` | `scripts/run_v4_ridge_crossdomain.py` | `crossdomain_ridge_vs_rsme.{json,md}` |
| **真实 OOD 偏移压测（口语改写 / 跨语料 / 留 3 医）** | `experiment_scripts/run_v4_ood_shift.py` | `scripts/run_v4_ood_shift.py` | `ood_shift_stress.{json,md}` |
| **Exp 2-i：零重训外科手术式卡级规则编辑 & 跨家族迁移** | `experiment_scripts/run_v4_rule_editability.py` | `scripts/run_v4_rule_editability.py` | `rule_editability.{json,md}` |
| **Exp 2-ii：诊室对称 & 两阶段分层语义口语改写压测（中+英）** | `experiment_scripts/run_v4_hier_semantic_paraphrase.py` | `scripts/run_v4_hier_semantic_paraphrase.py` | `hier_paraphrase.{json,md}` |
| **v4.7 Batch 1 纯 CPU 审稿补强（$2\times2\times2$ 网格 + MMR + 工程统计 + 非平稳流）** | `experiment_scripts/run_v4_cpu_rebuttal_suite.py` | `scripts/run_v4_cpu_rebuttal_suite.py` | `rebuttal_v4_7/cpu_rebuttal_suite.{json,md}` |
| **v4.7 Batch 2a 定向 LLM 补强（局部 A1 + `c2` 负例 & EUR-LEX 零训练标签描述）** | `experiment_scripts/run_v4_rebuttal_edit_and_eurlex.py` | `scripts/run_v4_rebuttal_edit_and_eurlex.py` | `rebuttal_v4_7/edit_and_eurlex_rebuttal.{json,md}` |
| **v4.7 Batch 2b 锁定盲测 1K 事后无原例基线（`A1` & `S_stats_only` + Kimi 裁判）** | `experiment_scripts/run_v4_blind_test_1k_rebuttal.py` | `scripts/run_v4_blind_test_1k_rebuttal.py` | `rebuttal_v4_7/blind_test_1k_rebuttal.{json,md}` |
| **v4.8 第一梯队纯 CPU 套件（Q1 配对 CI/McNemar + Q2 CG 严容差/新奇池 + Q3 DSR/穷举上界 + 平行缩放对照）** | `experiment_scripts/run_v4_tier1_rebuttal_cpu.py` | `scripts/run_v4_tier1_rebuttal_cpu.py` | `rebuttal_v4_8/tier1_cpu_rebuttal.{json,md}` |
| **v4.8 第二梯队 Q4（15 张随机卡扩容编辑安全性 + 精确 McNemar）** | `experiment_scripts/run_v4_tier2_q4_edit_scale.py` | `scripts/run_v4_tier2_q4_edit_scale.py` | `rebuttal_v4_8/q4_edit_scale.{json,md}` |
| **v4.8 第二梯队 Q5（Zero-Router 跨家族 `Stats-Only` / `Concise-Rule` 消融）** | `experiment_scripts/run_v4_tier2_q5_zerorouter_ablation.py` | `scripts/run_v4_tier2_q5_zerorouter_ablation.py` | `rebuttal_v4_8/q5_zerorouter_ablation.{json,md}` |
| **v4.8 可选加分项（`EUR-LEX` 监督式 Case-Free DEPL 风格基线）** | `experiment_scripts/run_v4_tier2_eurlex_depl.py` | `scripts/run_v4_tier2_eurlex_depl.py` | `rebuttal_v4_8/eurlex_depl_rebuttal.{json,md}` |
| **v4.9 P0 纯 CPU 抛光（等容量 Batch k-Means + Table 5 + NNLS $\rho_1$ 门控 + 4/5 任务宏均 CI）** | `experiment_scripts/run_v4_v49_p0_cpu.py` | `scripts/run_v4_v49_p0_cpu.py` | `rebuttal_v4_9/p0_cpu_polish.{json,md}` |
| **v4.9 P1 规则位置因果分离（`RSME Full Card + External Local Bulletin` + 15 卡聚类 CI / $2^{15}$ 符号检验）** | `experiment_scripts/run_v4_v49_p1_fullcard_external.py` | `scripts/run_v4_v49_p1_fullcard_external.py` | `rebuttal_v4_9/p1_fullcard_external.{json,md}` |
| **v4.9 P2 锁定 1K `Concise-Rule` 事后冗长税诊断 + Kimi 裁判** | `experiment_scripts/run_v4_v49_p2_concise_1k.py` | `scripts/run_v4_v49_p2_concise_1k.py` | `rebuttal_v4_9/p2_concise_1k.{json,md}` |

---

## 三、离线确定性单元测试（`67 passed`，零网络/零密钥）

| 测试文件 | 覆盖的关键不变量 |
|---|---|
| `tests/test_archskill_v4.py` | `CDM-SP` 闭式正确性、`OSP` 正交残差追索、精确 2 卡 `NNLS` KKT 条件、零原例驻留、金标盲性、前缀因果性 |
| `tests/test_general_rsme.py` | 跨领域通用 `LOO-OSL` 成员守恒、`CDM-SP+OSP` 单/多标签评测、确定性标签规范化、忠实 `ACE/ExpeL/ReasoningBank` 离线冒烟 |
| `tests/test_archskill_v3.py` | 精确 2-Player Shapley 效率公理与对称性、成长档案前序因果无泄露、EB 收缩统计 |
| `tests/test_s3_1_controls.py` | 同期交错配对重测控制与防泄露审计 |
| `tests/test_v4_diagnostics.py` | 分块 Direct Ridge 闭式精确性、Shared-Prior Collapse 合成几何与盲测禁扫频红线、无 Flush 成员守恒、7 臂 Prompt 严格解耦、真实字节压缩、盲审表零泄露、Horvitz-Thompson IPW 无偏恢复 |
