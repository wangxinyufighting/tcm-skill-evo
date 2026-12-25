# ArchSkill v4 (RSME) 顶会论文写作总资料包

> **目标会议**：NeurIPS / ICLR / ICML  
> **方法全称**：**ArchSkill v4 — Residual Skill-Manifold Evolution (RSME)**  
> **对应冻结代码基线**：分支 `research/archskill-v4-sota-20261224` · 里程碑标签 `sota-archskill-v4-v49-polish-20261225`  
> **合规状态**：67/67 离线单元测试通过 · 旧协议锁文件（`configs/default.yaml`, `src/tcmskill/mock.py`）0 字节变更 · 全实验预揭晓原子 `seal()` + SHA-256 防泄露 · 零密钥/零患者隐私信息泄露。

---

## 一、目录分类总览（按写作流程顺序编号）

```text
paper_materials_archskill_v4/
├── README.md                                        # 本文件：总索引 + 逐章写作对应地图
│
├── 01_story_and_positioning/                        # 【故事线、摘要、提纲、竞品查重与防撞车守则】
│   ├── 01_paper_story_and_outline_zh_en.md          # 论文完整 Story、中英标题/摘要草稿、逐节提纲、审稿人FAQ与方法边界
│   └── 02_novelty_audit_and_related_work_2026.md    # 2024–2026 顶会文献查重对照表（ACE/ExpeL/DG-Mem/SkillRL等）与防撞车守则
│
├── 02_method_and_math/                              # 【数学形式化、算法伪代码、复杂度分析、Prompt与卡模板】
│   ├── 01_method_formal_spec_and_equations.md       # 符号表、3阶段完整数学公式、Algorithm 1–2 伪代码、延迟/内存复杂度与在线刷新分析
│   └── 02_prompts_and_card_schema.md                # 中/英技能卡 Schema、对比归纳 Prompt、分层读卡合成 Prompt 及 6 基线 Prompt（附录直用）
│
├── 03_experimental_setup/                           # 【数据集、超参、基线实现、评测指标与统计/防泄露协议】
│   └── 01_experimental_protocol_and_configs.md      # 5大基准与划分隔离、冻结LLM配置、超参表、6基线公平对照细节、指标公式、统计检验与复现命令
│
├── 04_experiments_and_results/                      # 【全量实验数据、消融、诊断验证、原始报告与 JSON】
│   ├── 01_master_results_and_ablations.md           # 写实验章节的一站式全指标总编（含主表、95% CI、Holm p、逐医拆解、OLS审计、Direct Ridge、几何诊断、15/15无Flush多流序、7臂同卡消融、字节/4段延迟）
│   ├── reports_md/                                  # 各子实验原始完整报告（13份，含 v4_5 诊断报告）
│   └── raw_json/                                    # 全部结构化 JSON 原始汇总（14份，含 v4_5 诊断与 50 例临床盲审清单）
│
├── 05_figures_and_latex_tables/                     # 【5 张 300-DPI 矢量论文主图 + 全套 LaTeX 三线表】
│   ├── fig1_scaling_monotonicity.{pdf,png}          # Fig.1：5流单调无退化缩放曲线（Zero-API）
│   ├── fig2_blind_test_main.{pdf,png}               # Fig.2：Gancao-EMR 规范盲测主图（处方+理法裁判+10医一致率）
│   ├── fig3_cross_family_teachability.{pdf,png}     # Fig.3：跨家族零权重可教性（含纯卡文 0-Router 消融）
│   ├── fig4_generalization.{pdf,png}                # Fig.4：3大英文跨领域泛化6子图（FiNER-139 / EUR-LEX / DDXPlus）
│   ├── fig5_reviewer_diagnostics.{pdf,png}          # Fig.5：审稿人诊断4子图（α倒U峰值 / 3种子无Flush缩放 / 7臂同卡消融 / Direct Ridge对照）
│   ├── tables_v4_paper.tex                          # 正文 3 张核心 LaTeX 三线表（tab:blind_test, tab:transfer, tab:generalization）
│   ├── tables_v4_reviewer_diagnostics.tex           # 诊断 4 张 LaTeX 三线表（几何塌缩、3种子无Flush、7臂同卡消融、字节与4段延迟账本）
│   ├── tables_extra_appendix.tex                    # 补充 4 张正文/附录 LaTeX 三线表（5流缩放、同卡因果消融、10医稳健性、训练开销对比）
│   └── generate_v4_paper_artifacts.py               # 一键复现 Fig.1–4 与主表的 Python 脚本
│
├── 06_case_studies_and_skill_cards/                 # 【人类可读中/英 Markdown 技能卡样例与成长档案】
│   ├── tcm_gancao_sample_cards_and_ledgers_md.md    # 中文中医临床 Markdown 技能卡 + 配套前序因果 Shapley 成长档案与双流形正负线索
│   ├── finer_sample_cards_md.md                     # 英文 US-GAAP 会计 XBRL 技能卡样例
│   ├── eurlex_sample_cards_md.md                    # 英文欧盟法规 EuroVoc 技能卡样例
│   ├── ddxplus_sample_cards_md.md                   # 英文西医急诊临床鉴别诊断技能卡样例
│   ├── v4_sample_growth_ledgers_gancao.json         # Gancao-EMR 高频技能卡成长档案 JSON（12张）
│   └── v4_sample_growth_ledgers_108635.json         # 单医生 108635 成长档案 JSON
│
└── 07_code_and_reproducibility/                     # 【核心算法、评测/诊断脚本与 60/60 单元测试代码快照】
    ├── CODE_MAP.md                                  # 代码阅读地图（每个公式/模块对应哪个文件、哪几行）
    ├── core_algorithm/                              # 6个核心算法源码（RSME 引擎 + 基线 + LOO-OSL + Shapley Ledger）
    ├── experiment_scripts/                          # 12个全量实验与诊断/临床盲审脚本
    └── tests/                                       # 5个离线确定性单元测试文件（60 passed）
```

---

## 二、论文逐节写作快速导航（Writing Map）

| 你正在写的论文章节 | 首选阅读文件 | 配套引用的图表 / 表格 |
|---|---|---|
| **Title & Abstract** | `01_story_and_positioning/01_paper_story_and_outline_zh_en.md` | — |
| **Sec. 1 Introduction**（问题诊断 + 4大贡献） | `01_story_and_positioning/01_paper_story_and_outline_zh_en.md`<br>`01_story_and_positioning/02_novelty_audit_and_related_work_2026.md` | 可配概念图（3步闭环）+ 摘要数字 |
| **Sec. 2 Related Work**（防撞车精准定位） | `01_story_and_positioning/02_novelty_audit_and_related_work_2026.md` | 竞品对比矩阵（表1/附录表） |
| **Sec. 3 Method (RSME)**（公式 + 伪代码 + 复杂度） | `02_method_and_math/01_method_formal_spec_and_equations.md`<br>`07_code_and_reproducibility/CODE_MAP.md` | Algorithm 1 & 2 |
| **Sec. 4.1 Experimental Setup**（数据集、基线、统计） | `03_experimental_setup/01_experimental_protocol_and_configs.md` | 5基准统计表 + 超参表 |
| **Sec. 4.2 Main Results & Scaling**（盲测 + 单调缩放） | `04_experiments_and_results/01_master_results_and_ablations.md` | `fig1_scaling_monotonicity.pdf`<br>`fig2_blind_test_main.pdf`<br>`tab:blind_test` |
| **Sec. 4.3 Cross-Domain Generalization**（金融/法律/西医） | `04_experiments_and_results/01_master_results_and_ablations.md` | `fig4_generalization.pdf`<br>`tab:generalization` |
| **Sec. 4.4 Cross-Family Teachability & Ablations** | `04_experiments_and_results/01_master_results_and_ablations.md` (§四–§六) | `fig3_cross_family_teachability.pdf`<br>`fig5_reviewer_diagnostics.pdf`<br>`tab:transfer`, `tab:factorial_7arm`, `tab:geometry_collapse`, `tab:multiseed_noflush`, `tab:lifecycle_bytes_latency` |
| **Sec. 5 Analysis & Case Studies**（可解释性 + Shapley 证伪） | `04_experiments_and_results/01_master_results_and_ablations.md`<br>`06_case_studies_and_skill_cards/` | 中/英技能卡 + 成长档案 + 双流形线索 |
| **Sec. 6 Limitations & Broader Impact** | `01_story_and_positioning/01_paper_story_and_outline_zh_en.md` §六 | 诚实交代全参微调编码器上界与医疗合规 |
| **Appendix**（Prompt、完整表格、成长档案、代码索引） | `02_method_and_math/02_prompts_and_card_schema.md`<br>`05_figures_and_latex_tables/tables_extra_appendix.tex`<br>`06_case_studies_and_skill_cards/` | 全部附录表与4领域技能卡展示 |

---

## 三、全览一句话核心战绩（写 Abstract / Intro 直接取数）

- **统一无领域启发式架构**：仅 **2 个核心路由超参**（$\lambda=1.0,\ \alpha=0.8$），100% 黑盒冻结 LLM，推理期 **0 原始病例驻留**（**33.8×–85.7× 记忆对象压缩**，纯 Markdown 技能书仅 `0.24–1.40 MB` / gzip `0.08–0.37 MB`），前 3 阶段 CPU 总开销 **`0.28–1.12 ms` p50**（仅占实测无缓存 LLM 推理 `3,829.8 ms` 的 **`0.026%`**；路由器内核较 v3 快 **1,130×**），无人工 Flush × 3 种子对称连续流 **15/15 轨迹严格单调**。
- **5 基准 × 4 高壁垒领域 × 2 语言 × 2 决策范式全面验证**：
  1. **`Gancao-EMR` 规范冻结盲测（中文中医临床，18K $\to$ 451 卡 = 40×）**：1,000 例真实冻结 LLM 达 **`42.90% NC-F1@15 / 46.26% F1@15 / 61.48% P@5`**，显著击败 `Case-RAG-5`（`+2.23/+3.39/+4.32pp`, $p_{\text{holm}}=0.0006$）与 `ArchSkill v2`（`+0.77/+1.45/+3.64pp`，**10/10 医生 F1 全胜**, $p=0.0020$）；在**零证候/治法标签监督**下，独立跨家族裁判（`kimi-k3.2-flash`）未见理法对齐高出 `Case-RAG-5` **`+9.63 / +8.64pp`**（控长度 OLS 后仍显著 **`+5.20pp, p=0.030` / `+6.96pp, p=0.0013`**）。
  2. **`PTM-Unique`（中文中医文献，15K $\to$ 441 卡 = 34×）**：`26.70% NC-F1 / 27.73% F1 / 32.96% P@5`（`F1` 与 `P@5` 冻结 LLM 赛道第一，显著胜 `v2 +1.75/+2.03/+2.68pp`）。
  3. **`FiNER-139`（英文美国会计 US-GAAP XBRL，139 类——`ACE` ICLR 2026 主测基准，12K $\to$ 140 卡 = 85.7×）**：**7 臂全场第一 `84.00% Pass@1 Acc / 88.33% Recall@2`**，领先 `Zero-Shot +6.67pp` ($p=0.009$)、`ReasoningBank +7.67pp` ($p=0.0036$)、`Faithful ACE +3.67pp`（训练 LLM 调用少 33% 却消化 75× 数据）、`ArchSkill v2 +3.33pp`、`ExpeL +1.33pp` 与全库 12K `Case-RAG-5`。
  4. **`DDXPlus`（NeurIPS 2022 英文西医临床鉴别诊断，49 病种多标签，12K $\to$ 173 卡 = 69.4×）**：**7 臂全场第一 `68.13% DDF1 / 67.66% Tail-F1 / 72.73% P@5`**，大幅领先 `Zero-Shot +26.81pp`、`Faithful ACE +25.31pp`、`ReasoningBank +24.50pp`、`ArchSkill v2 +3.88pp`，并击败全库 12K `Case-RAG-5`（`+2.90pp, p=0.0368`）与全库 12K `ExpeL`（`+1.37pp DDF1 / +3.26pp Tail-F1 / +3.40pp P@5`）。
  5. **`LexGLUE: EUR-LEX`（ACL 2022 英文欧盟法规，100 类多标签，12K $\to$ 355 卡 = 33.8×）**：**无原例记忆赛道断层第一 `62.57% Micro-F1 / 62.22% Sample-F1 / 60.61% Tail-F1`**，领先 `Zero-Shot +24.64pp`、`ReasoningBank +16.63pp`、`Faithful ACE +14.73pp`、`v2 +5.17pp` 与全库 12K `Case-RAG-5`（`+2.20pp, p=0.046`），并与存 12,000 篇原法条的 `ExpeL (63.72%)` 统计持平（`p_holm=0.153`，且 Prompt 短 23%）。
  6. **`NVIDIA Aegis 2.0`（AI 内容安全多标签治理，18 类，12K $\to$ 253 卡 = 47.4×）**：17 类危害 **`Harm Macro-F1 = 54.78%` 全场 8 臂第一**，大幅领先离线 `Direct Ridge (33.36%)` 超 **21 个点**（`Tail-F1 +27.57pp, p=0.0006`），Micro-F1（`61.81%`）与 `P@5`（`19.80%`）超越 `Zero-Shot`/`ReasoningBank`/`Case-RAG-5`/`v2`/`ACE`。
  7. **`BioCreative VI ChemProt`（生物医药定向化学-蛋白关系抽取，5 类，6.6K $\to$ 30 卡 = 220.0×）**：**`91.33% Acc@1 / 88.94% Macro-F1`**，胜 `Zero-Shot +28.00pp` (`p=0.0012`)、胜全库 `Case-RAG-5 +5.67pp` (`p=0.0500`)、胜离线 `Direct Ridge (X→Y)` **`+17.67pp Acc / +20.88pp MF1`** (`p=0.0004`)，训练调用仅为 `ACE` 的 1/6。
- **Direct Ridge 能力边界、零重训外科手术式改卡、口语偏移与审稿补强包（v4.6 + v4.7）**：
  - 5/5 外部基准全胜离线 `Direct Ridge`；`DDXPlus` 胜 `A1: Direct Ridge → LLM` **`+8.87pp DDF1 / +10.33pp Tail-F1 (p=0.0006)`**；`EUR-LEX` 胜零训练标签描述检索 **`+26.99pp Sample-F1 (p=0.0006)`**；
  - 1 行卡级外科手术式安全编辑达到 **`79.2%` (DeepSeek) / `93.8%` (零重训跨家族 `Kimi`) 正触发全合规**，未改阴性保真 **`100.0%`（显著胜局部单规则 `A1_local +8.33pp, p=0.0332`）**，副卡（$c_2$）命中阴性队列误替换率 **`0.0%`**，其余 446 卡 `0.0 字符` 零膨胀；
  - 完整 $2\times2\times2$ 网格 + 固定同卡 `MMR` 验证近 50/50 塌缩从 `90.8–96.6%` 降至 `11.9–32.7%` 且全 3 基准 `Orphan Tail Rescue` 在 $\alpha=0.8$ 达峰；NNLS 零解/截断率 **`0.00%`**；含 TF-IDF Vectorizer + 检索索引的完整部署包在 3/3 基准上均比 `Case-RAG` 更小（raw：`53.0 vs 55.6`, `1.2 vs 30.8`, `45.0 vs 116.6 MB`）；非平稳 `Disease-Blocked`（8/8）与 `Doctor-Blocked`（10/10）全验证集严格单调（并诚实报告 Doc-1 跨诊室竞争 `-5.92pp`）；
  - 锁定 `Gancao-EMR` 1,000 例盲测事后无原例对照：同 2 张 RSME 卡纯频率（`S_stats_only_cards`：`43.24 NC / 46.76 F1 / 64.30 P@5`）与 247 MB 全词表 `A1_direct_ridge_llm`（`43.04 / 46.57 / 64.14`）**统计持平**（`Δ=+0.19/+0.19/+0.16pp, p≥0.57`），Prompt 短 57%、整包小 4.7×，并诚实切开同分布冗长税（`verbosity tax`）与跨领域/可编辑/零路由跨家族迁移的不可替代价值。
- **跨家族零权重可教性**：DeepSeek 归纳的纯文本 Markdown 技能卡原封不动迁移给异构冻结模型 `Kimi-K3.2-Flash` 和 `GLM-5.4`：
  - **就算彻底拿掉数值抽卡器（Pure-Text Card-Only）**，仍暴涨 **`+12.50–12.52pp NC-F1` / `+15.53–15.76pp F1` / `+18.20–21.87pp P@5`** ($p=0.0006$)；
  - 搭配 `CDM-SP + OSP` 完整版再多涨 `+6.2–9.7pp`，总增益高达 **`+20.3–21.0pp NC-F1` / `+21.8–22.5pp F1` / `+27.9–31.1pp P@5`**。
