# 知识去噪的对比技能进化（KD-CSE）：实验与全新代码设计文档

> **定位**：面向 AI/NLP 顶会（ACL / EMNLP / NeurIPS / AAAI）的从头架构设计（Clean-Slate Design），不依赖历史版本实现。  
> **核心科学问题**：在**多解弱监督（Multi-Valid Weak Supervision）**的复杂决策任务中（以中医开方 PTM 为高难度试金石），冻结 LLM 如何克服“同症异方噪声、知识库残缺、低熵采样同质化、在线反思退化”四大障碍，持续沉淀可泛化、可解释、可跨模型迁移的专家级开方技能。

---

## 1. 整体架构与数据流

系统按**流式先预测后揭晓（Prequential Online Evolution）**运行，分为三大正交模块 + 统一知识服务：

```text
[症状描述 x]
   │
   ▼  模块一：假设空间结构化探索 (Explorer)
      ├── 检索：SkillGraph（语义 + KG证候 + 鉴别/并列邻居）
      │        [Pure-Skill 模式屏蔽相似医案；Hybrid 模式可选开启]
      ├── 规划：输出适用技能 + 易混淆鉴别技能 + 正交临时辨证思路 (D1..D3)
      └── 并行开方：生成 N=6~8 个多样化候选处方 P_1..P_N ──► 揭晓前强制落盘
   │
   ▼  揭晓 Golden 原方 G + 查询历史同文原方集 G_seen(x)
   │
   ▼  模块二：知识去噪评估与三桶信用分配 (Evaluator & Bucketer)
      ├── S_gold(P, G)：F1 + NDCG@5(君臣序) + Soft-F1(同功效) + Cat-F1(治法)
      ├── S_kb(P, x, G)：多源知识(药症表 + herb_category + KG路径) 原方锚定归一化
      ├── P_pen(P, G)：十八反十九畏禁忌 + 异常长度惩罚
      └── 分桶：Good Pool / Bad Pool (含4类败因) / Noise Pool / Valid Alternative(同文保护)
   │
   ▼  模块三：双时间尺度对比技能演化 (Evolver)
      ├── 快循环（高信噪比单案）：
      │     跳过非对比病例；生成知识对比归因；新增/并入/修订技能卡；
      │     可区分失败 ──► 建「鉴别边」+ 防夺舍保护；同文异方 ──► 建「并列边」不罚旧卡
      └── 慢循环（每 B=32~50 例）：
            跨病例群组对比巩固（多案 Good vs 多案 Bad 洗噪）+ 版本级止损回滚
```

---

## 2. 数据切分与防泄漏协议

### 2.1 数据清洗与标准化
- **原方归一**：基于正向最长匹配（FMM）+ 别名/炮制品归一化词表，消除 PTM 原始子串匹配伪影（如“白附子”误抽“附子”），模型输出与 Golden 原方共享同一规范药名空间。
- **文本规范化**：去除古籍出处/引用标记，生成规范 `text_key` 用于检测同文病例。

### 2.2 数据集切分与分层测试集
支持**单病类块（如咳喘、脾胃，快速验证与深挖）**与**全量 PTM**两种规模。所有划分均按 `text_key` 严格隔离，防止同文病例泄漏：

| 集合 | 用途 | 约束规则 |
| :--- | :--- | :--- |
| `train_stream` | 流式进化训练（如单病块 500–1000 例；全量 2000+ 例） | 按顺序流式输入；仅已揭晓病例可进入历史同文集 $\mathcal{G}_{\text{seen}}$ |
| `val` | 超参选择、验证门控与中途学习曲线评测（200–500 例） | 冻结技能库评测，严禁写入记忆或更新战绩 |
| `test` | 最终论文主表评测（500–1000 例） | 冻结评测，与 `train_stream`/`val` 无 ID 重叠 |

**测试集显式分层汇报（解决 PTM 极短同文异方问题）**：
1. **`test_unseen`（严格未见子集）**：剔除与 `train_stream` 具有相同 `text_key` 的病例，堵死数据泄漏质疑。
2. **`test_rich`（明确可辨证子集）**：症状描述充分且无同文多原方冲突，主看 `F1@1`、`NDCG@5`、`Cat-F1@1`。
3. **`test_ambiguous`（极短/同文多方子集）**：描述极短或对应多个合理原方，同时汇报 `F1@1`、`Set-F1@3` 与 `Multi-Ref F1`。

---

## 3. 统一中医知识库设计（TCM-KB）

将 PTM 原始知识与外部图谱整合为只读的 `TCMKnowledgeBase` 服务（严禁加载任何共现统计或划分文件）：

| 知识源 | 数据来源 | 结构化表示 | 核心用途 |
| :--- | :--- | :--- | :--- |
| **功效与主治库** | `PTM/data/herb_category/` | 药 → 30类治法标签 + 功效主治原文 | `Soft-F1`、`Cat-F1`、自由文本症状对齐、复盘功效归因 |
| **药症关系库** | `PTM/data/{herb_symptom,symptom_herb}_*.txt`（5份） | 规范化双向倒排表 `herb ↔ symptoms`（支持否定词过滤） | 计算有据用药率与症状覆盖率 |
| **症状-证候词典** | `PTM/data/symptom_category.txt` | 症状 → 常见中医证型候选项 | 增强探索阶段的多证型分支提示 |
| **中医知识图谱** | `kb/tcm_kg/{entitymapping,relationmapping,kg_final_two_hop}.txt` | 有向异构图 `症→证→治法/药`、`药→功能/主治` | 读题候选证召回、KG 路径打分 $K_{\text{kg}}$ |
| **安全禁忌库** | `kb/incompatibility.json` | 十八反、十九畏冲突规则集 | 处方安全硬惩罚与坏方强制判定 |

---

## 4. 核心算法与公式设计

### 4.1 模块一：假设空间结构化探索（Explorer）
针对病例 $x$ 分配 $N$ 个开方槽位（默认 $N=6$，消融可设 $4/8$）：
- **槽位 1（固定基准）**：`S0`（`T=0`，零技能通用开方），提供单病例精确基线以计算相对收益 $\Delta\text{F1}_{s0}$。
- **槽位 2–3（技能竞争）**：从 `SkillGraph` 检索最相关技能卡，并**强制拉入其「鉴别/并列」相连的易混淆卡**同场开方，直接检验边界准确性。
- **槽位 4–6（正交假设探索）**：读题器结合 `TCM-KB` 候选证，强制沿**互异辨证轴**（寒热、虚实、脏腑、治法路线）提出 $1\sim 3$ 条临时思路 `D1..D3`，禁止“抄相似医案”类伪思路。
- **兜底补位**：仅当上述思路不足 $N$ 条时，用高温 `T=0.7` 补齐。
- **模式开关**：`use_case_rag=false`（**Pure-Skill 主模式**，零相似医案输入）与 `use_case_rag=true`（**Hybrid 模式**）。

### 4.2 模块二：知识去噪评估与三桶信用分配（Evaluator & Bucketer）

#### (1) 综合效用分 $U(P \mid x, G, \mathcal{K})$
$$U(P) = \text{clip}_{[0,1]}\Big((1 - \lambda) \cdot S_{\text{gold}}(P, G) + \lambda \cdot \widetilde{S}_{\text{kb}}(P, x, G; \mathcal{K}) - P_{\text{pen}}(P, G)\Big)$$

- **多粒度原方分**：
  $$S_{\text{gold}}(P, G) = 0.50\cdot\text{F1} + 0.15\cdot\text{NDCG@5} + 0.20\cdot\text{Soft-F1} + 0.15\cdot\text{Cat-F1}$$
- **多源知识原始分**：
  - 药症对齐 $K_{\text{sym}}(P, x)$：有据用药率（precision 侧）与症状覆盖率（recall 侧）的调和平均 $F_1^{\text{sym}}$，防止靠堆药刷覆盖率。
  - 图谱路径分 $K_{\text{kg}}(P, x)$：处方药物命中 `症状→证候→中药`（或同功效类）二跳路径的比例。
  - 合并：$K(P, x) = 0.5\cdot K_{\text{sym}} + 0.5\cdot K_{\text{kg}}$（单路无命中则自动退化至另一路；两路均空则本例置 $\lambda=0$）。
- **原方锚定相对归一化（防残缺知识表刷分）**：
  $$\widetilde{S}_{\text{kb}}(P, x, G) = \min\!\left(1.0,\; \frac{K(P, x)}{\max(K(G, x),\, \tau)}\right), \quad \tau = 0.15$$
- **安全与结构惩罚**：
  $$P_{\text{pen}}(P, G) = 0.15\cdot\max(0, \text{risk}(P)-\text{risk}(G)) + 0.05\cdot\max\!\left(0, \frac{||P|-|G||}{|G|} - 0.6\right)$$

#### (2) 同文多原方保护盾（Multi-Reference Shield）与分桶
揭晓 $G_t$ 后，查询训练流此前已揭晓的同文历史原方集合 $\mathcal{G}_{\text{seen}}(x)$：
- **Good Pool**：有效、无新增禁忌、$U(P) \ge U_{\max} - \epsilon_{\text{good}}$，且（$\text{F1}>0$ 或 `Cat-F1 >= 0.60 and S_kb_norm >= 0.80` 捞回合理替代方）。
- **Valid Alternative（同文保护桶）**：未进 Good Pool，但对某历史同文原方 $G' \in \mathcal{G}_{\text{seen}}(x)$ 满足 $U(P, G') \ge 0.60$ → **不判错、不罚旧卡、建「并列边」**。
- **Noise Pool**：与任意 Good 方案对称差 $\le 1$ 味药，或 $U_{\max} - U(P) < \epsilon_{\text{gap}}$ → 过滤采样微抖动。
- **Bad Pool**：其余方案，自动标注 4 类败因：`Type-A(辨证/治法偏离)`、`Type-B(君臣/主药失准)`、`Type-K(知识依据不足)`、`Type-S(禁忌/无效)`。

### 4.3 模块三：对比技能演化与图谱治理（Evolver）

#### (1) 专家级技能卡 Schema（`SkillCard`）
每张技能卡严格遵循中医“理—法—方—药—鉴别”结构，程序正则强制禁止任何“相似医案检索/照抄”表述：
- **触发条件（`trigger`）**：1–2 项核心主症 + 核心病机方向（通用可迁移，禁止堆砌兼症死锁）。
- **辨证思路与立法（`reasoning`, `syndrome`, `principle`）**：从主症切入的病机分析与治法主线。
- **核心药组骨架（`core_herbs`）**：2–6 味君臣主药及其配伍作用。
- **随证加减（`modifications`）**：兼症情形 → 加减药味 → 来源病例追踪。
- **易错警示（`pitfalls`）**：从 Good vs Bad 对比中沉淀的误治教训。
- **关系边（`links`）**：`鉴别`（明确症状可区分） / `并列`（极短文本同文异方并列分支） / `总纲-分支`。
- **版本与战绩（`version`, `history`, `stats`）**：按版本隔离记录使用次数、平均 `F1`、`diff_s0`。

#### (2) 双时间尺度演化机制
- **快循环（单案对比更新）**：
  - 若本例无显著好坏分化（`not contrastive`）直接跳过写卡，节省算力并防噪。
  - 若旧卡落入 Bad Pool 且与新证核心药重合 $<50\%$，程序自动把“修订”降级为“新建 + 建鉴别边”，**防止异常病例夺舍旧卡**。
  - 若命中同文异方，禁止改写旧卡，仅新建并列卡并连双向「并列边」。
- **慢循环（每 `consolidate_every=40` 例触发）**：
  - **跨案群组巩固**：收集窗口内同类/同卡病例的**多案 Good Pool vs 多案 Bad Pool**，只提炼跨病例稳定复现的共性药组与鉴别边界，合并碎片卡。
  - **版本级止损回滚**：若某张卡升级后在新病例上连续使用满 `min_uses=5` 次且当前版本 `mean_delta_s0 < -0.02`，自动回滚到 `history[-1]` 稳定版本或降权标为 `suspended`。

---

## 5. 从头设计的代码目录与模块职责

全新独立包 `src/tcm_evo/`，彻底解耦数据、知识库、LLM 客户端、探索/评估/演化引擎与评测脚本：

```text
src/tcm_evo/
├── config.py          # YAML 配置加载、点路径覆写、实验协议 SHA-256 签名
├── types.py           # 纯 dataclass 定义：Case, Prescription, EvalResult, BucketResult, SkillCard, GraphEdge
├── data/
│   ├── lexicon.py     # FMM 分词、药名别名/炮制品归一化、十八反十九畏检查
│   └── dataset.py     # PTM 加载、text_key 生成、防同文泄漏切分、分层测试子集标注
├── kb/
│   ├── store.py       # 统一只读 TCMKnowledgeBase（整合 herb_category + 5份药症表 + symptom_category + KG）
│   └── verifier.py    # K_sym、K_kg 计算与 Good/Bad 知识差异结构化归因诊断
├── llm/
│   ├── client.py      # OpenAI-compatible 异步/并发客户端、SQLite 缓存、Token/费用统计、严格 JSON 解析
│   └── mock.py        # 确定性离线 MockLLM（供全套单测与无网冒烟）
├── skill/
│   ├── graph.py       # SkillGraph 存取、版本/历史回滚、检索（语义+KG+鉴别邻居）、原子落盘
│   └── validator.py   # 技能卡程序校验（反抄医案校验、药名合法性、长度与覆盖检查、防夺舍守卫）
├── engine/
│   ├── explorer.py    # 模块一：读题规划、槽位分配（Pure-Skill / Hybrid）、并发多样化开方
│   ├── evaluator.py   # 模块二：U(P) 计算、原方锚定归一化、Multi-Reference Shield、三桶分桶
│   ├── evolver.py     # 模块三：快循环复盘写卡 + 慢循环跨案巩固与止损回滚
│   ├── prompts.py     # 探索、开方、对比复盘、跨案巩固的全部结构化中文 Prompt
│   └── runner.py      # 流式主循环（揭晓前落盘守卫、断点续跑、指标与多样性日志）
└── eval/
    ├── metrics.py     # F1/NDCG/Soft-F1/Cat-F1、Set-F1@K、Multi-Ref F1、多样性指标、配对 Bootstrap 检验
    ├── baselines.py   # 统一接口的论文基线：S0, Case-RAG, Resample-N, Reflexion, ExpeL, Naive-Contrastive
    └── evaluator.py   # 冻结技能库评测、分层子集统计、跨模型迁移评测、专家盲评导出

configs/tcm_evo.yaml   # 完整默认超参与消融开关配置
scripts/
├── run_evo.py         # 流式训练入口（支持 --set 覆写任意消融参数）
├── eval_evo.py        # 冻结评测入口（支持 Pure-Skill / Hybrid / Cross-Model）
└── export_paper.py    # 一键生成论文主表 LaTeX、消融表、学习曲线与多样性对比图
tests/tcm_evo/         # 离线确定性单测（防泄漏反事实测试、三桶边界测试、回滚等价测试、断点续跑测试）
```

---

## 6. 核心超参数总表

| 类别 | 参数名 | 默认值 | 含义与设计依据 | 消融/灵敏度范围 |
| :--- | :--- | :--- | :--- | :--- |
| **探索** | `n_paths` | `6` | 每例候选处方总数（1 基准 + 2 技能 + 3 正交思路） | `4, 6, 8` |
| **探索** | `use_case_rag` | `false` | 是否注入相似医案（`false` 为 Pure-Skill 主实验） | `false` vs `true` |
| **探索** | `max_drafts` | `3` | 每例最多提出的正交临时辨证思路数 | `0, 2, 3` |
| **探索** | `resample_temp` | `0.7` | 兜底重采样或 `Resample-N` 基线温度 | `0.5, 0.7, 0.9` |
| **探索** | `k_output` | `3` | 歧义病例最多交卷张数（决定 `Set-F1@K`） | `1, 3` |
| **评估** | `kb_weight` ($\lambda$) | `0.20` | 相对归一化知识分 $\widetilde{S}_{\text{kb}}$ 在 $U(P)$ 中的权重 | `0.0, 0.1, 0.2, 0.3` |
| **评估** | `gold_weights` | `(0.50, 0.15, 0.20, 0.15)` | `(F1, NDCG@5, Soft-F1, Cat-F1)` 权重 | 消融单保留 `(1,0,0,0)` |
| **评估** | `kb_tau` ($\tau$) | `0.15` | 原方锚定归一化分母下界，防除零与低分放大 | `0.10, 0.15, 0.20` |
| **评估** | `risk_penalty` | `0.15` | 新增十八反/十九畏禁忌扣分 | 固定硬约束 |
| **分桶** | `good_margin` ($\epsilon_{\text{good}}$) | `0.04` | 进入 Good Pool 允许距最高分的容差 | `0.03, 0.04, 0.06` |
| **分桶** | `bad_gap` ($\epsilon_{\text{gap}}$) | `0.06` | 判定显著落后进入 Bad Pool 的最小效用差 | `0.05, 0.06, 0.08` |
| **分桶** | `noise_max_diff` | `1` | 与 Good 方案对称差 $\le 1$ 味药归入 Noise Pool | `0`（关）vs `1` |
| **分桶** | `multiref_thr` | `0.60` | 命中历史同文原方的保护阈值（触发并列保护） | `0.55, 0.60, 0.65` |
| **演化** | `skip_non_contrastive` | `true` | 无显著好坏分化时跳过写卡，防噪省算力 | `true` vs `false` |
| **演化** | `consolidate_every` ($B$) | `40` | 慢循环跨案巩固与止损检查周期（病例数） | `20, 40, 100` |
| **演化** | `rollback_min_uses` | `5` | 触发版本止损回滚的最少新版本使用次数 | `3, 5, 8` |
| **演化** | `rollback_delta` | `-0.02` | 新版本相对 `S0` 平均分低于此值自动回滚 | `-0.01, -0.02` |
| **卡片** | `max_card_chars` | `800` | 单张技能卡正文字数上限，防止上下文膨胀 | `600, 800, 1000` |

---

## 7. 论文实验表与分析图规划

### 7.1 Table 1：主实验表（Pure-Skill & Hybrid 双轨对比）
在相同冻结主干模型与相同测试集上对比（均报告配对 Bootstrap 显著性 $p < 0.05$）：
- **列指标**：`F1@1`、`NDCG@5`、`Soft-F1`、`Cat-F1`、`Safety(1-禁忌率)`、`Set-F1@3`（以及 `test_unseen` / `test_rich` / `test_ambiguous` 分层列）。
- **对比方法**：
  1. `Zero-Shot CoT (S0)`（冻结基线）
  2. `Resample-3 / Self-Consistency`（推理时多采样投票）
  3. `Case-RAG (Top-5)` / `Copy-Top3`（纯病例检索记忆）
  4. `Reflexion`（单轨迹失败反思）
  5. `ExpeL`（扁平经验规则提炼）
  6. `Naive Contrastive (Verbal GRPO)`（高温采样 + 纯 F1 好坏对比，无知识库与图谱）
  7. **`KD-CSE (Ours, Pure-Skill)`**（零相似医案，纯靠演化技能库开方）
  8. **`KD-CSE (Ours, Hybrid)`**（技能库 + 相似医案协同）

### 7.2 Table 2：核心组件消融表（逐项验证设计必要性）

| 消融变体 | 关闭/替换的组件 | 验证的核心论点 |
| :--- | :--- | :--- |
| `KD-CSE (Full)` | 完整方法（Pure-Skill） | 对照基准 |
| `w/o Structured Exploration` | 正交思路探索全换为 `T=0.7` 高温重采样 | 结构化假设空间探索显著提升多样性与对比信噪比 |
| `Gold-F1 Only` | $\lambda=0$ 且 $S_{\text{gold}}$ 仅保留精确 F1 | 多粒度对齐 + 知识去噪的综合增益 |
| `w/o KB Scoring` | $\lambda=0$（保留多粒度原方分，去掉知识分） | PTM 多源知识库参与打分的净贡献 |
| `w/o Gold Calibration` | 用原始 $K(P,x)$ 替代原方锚定归一化 $\widetilde{S}_{\text{kb}}$ | 证明相对归一化可防止残缺知识表 Reward Hacking |
| `w/o Noise Bucket` | `noise_max_diff=0`，所有低分均入 Bad Pool | 过滤单味药采样微抖动可防止学到伪规律 |
| `w/o Multi-Ref Shield` | 关闭同文多原方保护与并列边 | 防止同文异方互相踩死导致技能震荡 |
| `w/o Differential Links` | 移除技能卡间鉴别/并列边及防夺舍 | 显式鉴别边界减少长周期误触发 |
| `w/o Cross-Case & Rollback` | 关闭慢循环跨案巩固与版本止损回滚 | 证明长周期演化稳态与抗漂移能力 |

### 7.3 Table 3 & Figures：顶会高含金量深度分析
- **Table 3（跨模型迁移实验）**：用强模型（如 DeepSeek / Qwen-72B）沉淀冻结技能库，零微调迁移至更小开源模型（7B/8B/14B），验证显式技能的模型无关性。
- **Figure 1（持续学习演化曲线）**：横轴为流式病例数 `0 → 1000`，双子图展示 `val F1@1` 曲线对比（`KD-CSE` vs `Reflexion` vs `ExpeL` vs `S0`）与技能库规模/触发准确率演化。
- **Figure 2（探索多样性与 Best-of-N 上界）**：对比结构化探索与高温重采样的组内处方 `1 - Jaccard`、治法熵与 `Best-of-N` 曲线。
- **Table 4（临床可读性与专家盲评 + Case Study）**：抽取 50 张沉淀技能卡，从**辨证合理性、配伍规范性、临床可操作性、非平庸度**四个维度做盲评打分，并附 1 个完整证型技能经由 Good/Bad 对比迭代的演化剖析案例。

---

## 8. 实施路线与工程防线

1. **阶段 1（底座与知识服务）**：搭建 `src/tcm_evo/{config,types,data,kb,llm}`，跑通 PTM 清洗、防同文泄漏切分、多源知识库加载及离线单测。
2. **阶段 2（评估与探索闭环）**：实现 `explorer.py` + `evaluator.py`，在单病类块上验证**探索多样性、知识分分布校准、三桶与同文保护逻辑**。
3. **阶段 3（演化引擎与评测套件）**：实现 `evolver.py` + `runner.py` + `eval/`，补齐 4 项强制 QA 测试：
   - **金标盲测（反事实测试）**：替换当前病例原方，揭晓前所有 Prompt 逐字不变；
   - **落盘顺序守卫**：断言原方只在候选处方全部写入磁盘后读取；
   - **严格切分隔离**：`val`/`test` 严禁进入技能库或同文历史集；
   - **断点续跑等价**：中途中断重跑与完整跑完的 `library.json` 逐字节一致。
4. **阶段 4（小规模冒烟 → 正式消融与主实验）**：先用 100–200 例单病类块冒烟调通信号，再扩展至全套顶会主表与消融实验。
