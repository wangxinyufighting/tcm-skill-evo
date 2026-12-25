# 论文完整 Story、标题/摘要草稿与逐节写作提纲

> **核心定位**：这是一篇面向 **NeurIPS / ICLR / ICML** 的通用 **Self-Evolving Frozen-LLM Skill Memory（冻结大模型自演化外部技能记忆）** 方法论论文，以高壁垒中医临床辨证开方为主纵深战场，并在金融会计、欧盟法规、西医急诊鉴别诊断三大英文外部基准上验证零修改跨领域泛化。

---

## 一、备选英文论文标题（推荐排序）

1. **首选（精准、有理论感且覆盖跨领域）**：  
   *Residual Skill-Manifold Evolution: Scalable, Case-Free, and Human-Auditable Skill Libraries for Frozen LLMs*
2. **备选 A（突出核心问题诊断 Shared-Prior Collapse）**：  
   *Decoupling Shared Priors from Differential Skills: Monotonic, Case-Free Skill-Library Evolution for Frozen LLMs*
3. **备选 B（短促易记，带方法名 ArchSkill）**：  
   *ArchSkill: Evolving Compact, Composable, and Cross-Family Transferable Skill Libraries for Frozen LLMs*

---

## 二、大白话核心 Story（4 步起承转合）

### 1. 背景与痛点（Why Existing Self-Evolving Memory Fails at Scale）
大模型参数冻结时，通过外部经验记忆不断学习（如 `ExpeL`、`ACE`、`ReasoningBank`、`Dynamic Cheatsheet`）是一条低成本、零遗忘、可解释的进化路线。但在真实高壁垒专家决策流（如上万份临床医案、法律条文、会计披露，规模 $N \sim 10^4$、高维长尾多标签）上，现有方法撞上两堵墙：
- **墙一：文本经验账本的上下文饱和（Verbal Playbook Saturation）**。每看错一题就往单一提示词里追加规则，到几百上千例后规则冗长冲突、高频老生常谈淹没细粒度区分，性能停滞甚至倒退；而且训练需要 $O(N)$ 次 LLM 反思调用，根本吃不下 $10^4$ 级数据流。
- **墙二：共享高频先验塌缩（Shared-Prior Collapse）与 50/50 权重退化**。哪怕先聚类成技能卡（或用 `Case-RAG` 存全量原例），真实领域总存在大量“高频大路货”（如中医里十方八见的甘草/茯苓/白术、欧盟法律里的通用程序条文）。未经去中心化的相似度匹配被高频先验 $\bar{z}_t$ 主导：
  1. 真正决定个性化的细分/长尾特征信号被底噪淹没；
  2. 检索 Top-2 卡片时容易抽出两张高度相似的“重影卡”，组合权重塌缩到毫无信息量的 `~51% / 49%`，无法区分“一主独大”还是“主副互补”。

### 2. 核心洞察（The Central Geometric Insight）
**将共享领域先验（Shared Prior, $\bar{z}_t$）与差分技能流形（Differential Skill Manifold, $\Delta \mathcal{Z}_t = \mathcal{Z}_t - \bar{z}_t$）彻底解耦！**
- 卡片应当只表达“相比普通平均案例，这张技能卡独特在哪”（归一化超额指纹 $\Delta m_{Y,c}$）；
- 抽卡路由器不直接做死板的“文本 $\to$ 卡片 ID 分类器”（否则每增删拆卡就要改网络重训），而是学习一个**去中心化的闭式线性映射** $P: X \to \Delta \mathcal{Z}_t$（岭回归解析解，0 神经网络、0 梯度、天然兼容动态增卡）；
- 抽完主卡 $c_1$ 后，在超额流形上把主卡已覆盖的需求正交扣除（**Orthogonal Residual Skill Pursuit, OSP**），拿着**剩余的未满足残差** $r_\perp$ 去抽**真正互补的副卡 $c_2$**，并用闭式 2 卡非负最小二乘（**Exact 2-Card NNLS**）算出准确配比 $(u_1^*, u_2^*)$。

### 3. 统一三阶段闭环（Residual Skill-Manifold Evolution, RSME）
整套系统干净到只有 **2 个核心路由超参（$\lambda=1.0, \alpha=0.8$）**、零领域正则、推理期 **0 原始病例驻留**：
1. **无损在线技能发现 + 专家可读成长档案（`LOO-OSL` + Prefix-Causal Shapley Ledger）**：纯连续流式 `Assign / Add / Split / Refine`（零人工中间 flush 下 3 种子 × 5 基准 **15/15 轨迹严格单调**、100% 成员守恒）将 $12\text{K}\text{–}18\text{K}$ 病例无损压缩为 $140\text{–}451$ 张人类可读 Markdown 技能卡（**33.8×–85.7× 记忆对象压缩**，纯文本技能书仅 `0.24–1.40 MB` / gzip `0.08–0.37 MB`），LLM 仅需按卡归纳 $O(\Delta C)$ 次（而非 $O(N)$ 次）；同步记录每张卡的谱系与前序因果 2-Player Shapley 成长档案（用于人类专家审计和风险警示，0 LLM 审计调用）。
2. **中心化双流形投影 + 正交残差追索（`CDM-SP + OSP + Exact NNLS`）**：编译为纯卡片级轻量算子（TF-IDF + 路由 + Prompt 构建前 3 阶段总 CPU 开销 `<1.12 ms` p50，仅占无缓存真实 LLM 推理 `3,829.8 ms` 的 **`0.026%`**，路由器内核较 v3 快 **1,130×**，不存原始病例），通过去中心化消除卡间先验余弦底噪，以阻尼 $\alpha=0.8$ 精准提升长尾救回，并由闭式 NNLS 消除 50/50 权重塌缩、输出清晰的主副模式信号（`dominant_primary` vs `complementary_dual`），且 $w_c = P\Delta m_{Y,c}$ 直接暴露可解释的正负判别线索。
3. **分层锚定 Markdown 单次读卡合成（Grounded Tiered Synthesis）**：冻结 LLM 一次性阅读 Top-2 人类可读 Markdown 技能卡（含分层实证概率骨干 $\ge 70\%$ / 佐药 / 随症条件、竞争鉴别边界、避坑条目与精简成长警戒），输出结构化决策及完整自然语言推理。7 臂同 451 卡析因消融表明，**OSP 残差选副卡必须与 NNLS 配比校准及分层主卡锚定协同工作**（纯 OSP 强给 `50/50` 会稀释主卡，配齐 NNLS 与分层锚定后 `P@5` 跃居全场第一 `64.64%`）。

### 4. 令人信服的科学闭环（包括诚实的“证伪消融”与强上界对照）
除了在 **5 基准 × 4 领域 × 2 语言** 拿到冻结 LLM 外部记忆赛道全面 SOTA，我们还做了三项极具说服力的**诚实科学检验**：
- **Shapley 重加权/全卡改写证伪（`S3.0/S3.1`）**：实证发现“用 Shapley 值在线给规则重加权/降权”（类似 2026 年的 `DG-Mem`）在 4/5–5/5 数据流上掉点，“Shapley 触发在线重写整张技能卡”独立净增益仅 `+0.008pp (p_holm=1.0)`；因此 `v4` 放弃启发式重排/频繁改写，而将 **Shapley 成长档案** 精准定位于**面向人类专家的透明审计与失效预警工具**，与 `DG-Mem` 彻底划清边界。
- **Direct Supervised TF-IDF Ridge 强对照（Offline + LLM Arm `A1`）**：诚实对比全维黑盒监督岭回归 $X_t \to Z_t/Y_t$：离线端 `RSME` 在中医 `P@5`（`+2.05–3.04pp`）与 `DDXPlus`/`EUR-LEX` 长尾 `Tail-F1`（`+4.62pp` / `+1.08pp`）上反超，同时保留全维 247 MB 黑盒 `Ridge(Y)` 97–98% 精度；真 LLM 端全维数值表 `A1` 在单模型中医 `F1@15` 与短句证候上极强，但 `RSME` 在 `P@5`（`+1.48pp`）、治法等价率（`+2.6pp`）和 JSON 稳定性（0 重试 vs 11 次）胜出，更重要的是 **RSME 提供 `0.24–1.40 MB` 人类可审计技能书与零路由器跨模型家族迁移能力**（`Kimi/GLM` 裸读纯文本暴涨 `+12.5–22pp`），这是 247 MB 黑盒线性矩阵物理上无法提供的。
- **Shared-Prior Collapse 直接几何验证 + 天然阴性对照**：4 个多标签基准去中心化后卡间余弦归零、`w0<0.55` 塌缩率由 `96.2% → 33.0%`、阻尼 $\alpha=0.8$ 在中医/法律/西医三大域的 `Orphan Tail Rescue` 全部精准形成倒 U 峰值；单标签 `FiNER-139` 天然呈低先验比（`0.12`）与零底噪余弦，反向印证理论适用条件。

---

## 三、英文 Abstract 草稿（可直接微调放入正文）

> Self-evolving external memory enables frozen large language models (LLMs) to acquire domain expertise from clinical, financial, or legal experience streams without weight updates. However, when scaling to high-cardinality expert streams ($N \sim 10^4$), existing verbal playbooks (`ACE`, `ExpeL`, `ReasoningBank`) suffer from context saturation and $O(N)$ reflection costs, while uncentered retrieval and prototype routers suffer from **Shared-Prior Collapse**: ubiquitous high-frequency labels dominate similarity matching, drowning out personalized tail cues and collapsing multi-skill composition weights to uninformative near-50/50 averages.
>
> We introduce **Residual Skill-Manifold Evolution (RSME / ArchSkill v4)**, a minimal, 100% black-box framework built on a single geometric principle: decoupling the shared domain prior $\bar{z}_t$ from the differential skill manifold $\Delta \mathcal{Z}_t$. RSME couples three clean stages with only two routing hyperparameters ($\lambda=1.0, \alpha=0.8$) and **zero raw training cases retained at inference**: (1) continuous lossless online skill discovery (`LOO-OSL`) that compresses $12\text{K}\text{–}18\text{K}$ cases into $140\text{–}451$ human-readable Markdown Skill Cards (`33.8x–85.7x` memory-object compression; portable skillbooks of only `0.24–1.40 MB`) in $O(\Delta C)$ LLM calls, paired with zero-API prefix-causal 2-player Shapley Growth Ledgers for expert auditing; (2) **Centered Dual-Manifold Skill Projection (`CDM-SP`)** and **Orthogonal Residual Skill Pursuit (`OSP`)** with closed-form 2-card NNLS composition, compiled into case-free linear operators whose full CPU pipeline (TF-IDF + routing + prompt build) adds `<1.12 ms` p50 (`0.026%` of live uncached LLM latency; router kernel `<0.22 ms`, `1,130x` faster than prior multi-module routers); and (3) single-call grounded tiered frozen-LLM synthesis.
>
> Without modifying any equation or hyperparameter across regimes, RSME achieves **15/15 strictly monotone multi-seed continuous scaling trajectories** (zero intermediate flushing, `seed=42..44`), empirically verifies shared-prior collapse (zeroing raw inter-card cosine floors, cutting 50/50 weight collapse from `96.2%` to `33.0%`, and peaking secondary-card orphan tail rescue at locked $\alpha=0.8$ across three multi-label domains), and achieves SOTA frozen-LLM external-memory performance across **5 benchmarks, 4 high-stakes domains, and 2 languages**: Chinese TCM clinical prescribing (`Gancao-EMR` locked one-shot blind test: `42.90% NC-F1@15 / 46.26% F1@15 / 61.48% P@5`, winning `10/10` doctors over v2 and recovering unseen clinical rationales `+9.63/+8.64pp` over 18K-case RAG under an independent cross-family judge; `PTM-Unique`), US-GAAP financial XBRL tagging (`FiNER-139`, `ACE`'s primary benchmark: `84.00% Pass@1`, `#1` of 7 arms with `33%` fewer training calls than `ACE` while digesting `75x` more data), Western clinical differential diagnosis (`DDXPlus`: `68.13% DDF1 / 67.66% Tail-F1 / 72.73% P@5`, `#1` of 7 arms beating full-12K `Case-RAG-5` and `ExpeL`), and EU statutory law (`LexGLUE: EUR-LEX`: `62.57% Micro-F1`, crushing all case-free baselines by `+14.7` to `+24.6pp`). Finally, Markdown cards induced by `DeepSeek` transfer zero-weight to heterogeneous frozen families (`Kimi`, `GLM`), boosting performance by `+12.5–21.9pp` even with **zero numerical router** and `+20.3–31.1pp` full, while a 7-arm same-card factorial ablation and Direct Supervised Ridge comparison clarify exact component synergies and interpretability-vs-oracle trade-offs.

---

## 四、四大不可替代贡献点（Introduction 末尾直接用）

1. **Structural Failure Diagnosis (`Shared-Prior Collapse`)**：首次从几何与实证两方面揭示大规模高维专家流中“文本账本饱和 + 高频先验淹没 + 双卡权重 50/50 塌缩”的根因。
2. **Residual Skill-Manifold Evolution (`RSME`)**：提出 2 超参（$\lambda=1.0, \alpha=0.8$）、100% 黑盒冻结、推理零原例的统一 3 步几何闭环（`LOO-OSL` + `CDM-SP` + `OSP` + 闭式 2 卡 `NNLS` + 分层锚定 Markdown 合成），单次查询 `<0.2 ms`，原生支持卡片动态分裂/新增而无需改写分类头。
3. **Cross-Family Zero-Weight Teachability, Unseen Rationale Recovery & Honest Shapley Falsification**：证明人类可读 Markdown 技能卡可零权重跨模型家族迁移（即使去掉抽卡器仅靠纯文本检索仍暴涨 `+12.5–21.9pp`），在零理法标签监督下显著提升独立异构裁判认可的证候/治法推理，并以严格对照证伪“启发式 Shapley 重加权与频繁全卡改写”，将 Shapley 成长档案清晰定位于专家审计与失效预警工具。
4. **Broad Cross-Domain, Cross-Lingual, Cross-Regime Validation (5 Benchmarks / 4 Domains / 2 Languages)**：同一套无修改代码与超参横跨中医临床、中医古籍、美国会计准则、西医急诊鉴别诊断与欧盟法规，覆盖单标签高基数与长尾多标签两大范式，全部经原子 `seal()` 防泄露验证。

---

## 五、NeurIPS / ICLR 正文逐节写作提纲（建议 9 页正文 + 无限附录）

- **Section 1: Introduction (1.25 pages)**
  - P1: Frozen-LLM self-evolving memory 的意义（无参数灾难性遗忘、可审计、跨模型共享）。
  - P2: 大规模真实专家流（$N \sim 10^4$, high-cardinality multi-label）暴露的两大痛点：verbal playbook saturation + shared-prior collapse（配迷你动机对比或概念图）。
  - P3: 我们的核心几何洞察与 RSME 三阶段总览。
  - P4: 核心实证亮点（5 基准、4 领域、跨家族 0 权重迁移）+ 4 点贡献列表。
- **Section 2: Related Work (0.75 page)**
  - 四大脉络精准区隔（详见 `02_novelty_audit_and_related_work_2026.md`）：
    1. *Verbal Playbooks & Episodic Memory for Frozen LLMs* (`ExpeL`, `AWM`, `Dynamic Cheatsheet`, `ReasoningBank`, `A-MEM`, `ACE`, `Training-Free GRPO`, `Evo-Memory`, `DG-Mem`)；
    2. *Editable Label-Description / Prototype Memories & Online Clustering*（如 DEPL 风格单标签可编辑描述/类中心原型检索、在线球形聚类 vs 离线 batch k-means，突出 RSME 多标签组合技能卡与跨检查点卡片 ID 稳定可编辑性）；
    3. *Diversity-Aware Routing & Submodular / DPP Selection*（明确界定本文实验 Q3 中的 `MMR` / `DSR-DPP` / `DSR-DeQueryCos` 为相同居中原型与一阶段分数上的 $k=2$ 选择器适配，并揭示 `OSP` 与查询自适应 MMR 的精确代数联系）；
    4. *RL-Trained / White-Box Skill Routers & Static Tool Composition* (`SkillRL`, `MemSkill`, `Skill-Pro`, `ERSkill`, `CompactSkills`, `The Router Within`, `SkillWeaver`, `SkillComposer`, `SkillFusion`)。
- **Section 3: Residual Skill-Manifold Evolution (RSME) (2.25 pages)**
  - Sec 3.1: Problem Formulation & Shared-Prior Collapse Analysis
  - Sec 3.2: Stage 1 — Online Lossless Skill Discovery (`LOO-OSL`) & $O(\Delta C)$ Contrastive Card Induction
  - Sec 3.3: Stage 2 — Centered Dual-Manifold Skill Projection (`CDM-SP`) & Orthogonal Residual Pursuit (`OSP`) + Exact 2-Card NNLS (配 Algorithm 1 伪代码与 `<0.2 ms` / 动态增卡解耦分析)
  - Sec 3.4: Stage 3 — Grounded Tiered Single-Call Synthesis & Prefix-Causal Shapley Growth Ledger
- **Section 4: Experiments (3.75 pages)**
  - Sec 4.1: Experimental Setup, Anti-Leakage Protocol (`seal()`), and Statistical Testing
  - Sec 4.2: Monotonic Scaling (5 Streams, `Fig. 1`) & One-Shot Canonical Blind Test (`Gancao-EMR` + `PTM-Unique`, `Table 1`, `Fig. 2`, 含独立跨家族理法裁判与 OLS 控长度)
  - Sec 4.3: Cross-Domain & Cross-Lingual Generalization (`FiNER-139`, `EUR-LEX`, `DDXPlus`, `Table 3`, `Fig. 4`, 含训练 LLM 开销对比)
  - Sec 4.4: Cross-Family Zero-Weight Teachability & Pure-Text Card-Only Ablation (`Table 2`, `Fig. 3`)
  - Sec 4.5: Diagnostic Verification — Direct Supervised Ridge Comparison, Shared-Prior Collapse Geometry & $\alpha$-Sweep (`Fig. 5a,d`, `tab:geometry_collapse`), Multi-Seed Zero-Flush Continuous Scaling (`Fig. 5b`, `tab:multiseed_noflush`), 7-Arm Same-Card Factorial Ablation (`Fig. 5c`, `tab:factorial_7arm`), Lifecycle Cost/Byte/4-Stage Latency Ledger (`tab:lifecycle_bytes_latency`), & Shapley Falsification (`S3.0/S3.1`)
- **Section 5: Interpretability, Case Studies & Discussion (0.5 page)**
  - 展示 1 组浓缩的中医/西医/金融技能卡与双流形正负线索 $w_c = P\Delta m_{Y,c}$ + Shapley 成长档案案例（完整样例放附录）。
- **Section 6: Limitations, Ethical Scope & Conclusion (0.5 page)**
  - 诚实边界与总结。
- **Appendix (A–G)**
  - A. 完整算法伪代码与复杂度/在线增量更新推导
  - B. 全部数据集统计、划分隔离证明与超参总表
  - C. 6 大基线忠实实现细节与公平性校验（对称合法词表、预算对照）
  - D. 扩展实验表（5 流 Zero-API 曲线、10 医生逐医拆解、S3.0/S3.1 消融全表、训练成本对比）
  - E. 中/英双语全套 Prompt 与技能卡 Schema
  - F. 4 领域人类可读 Markdown 技能卡与成长档案展示（中医、会计、欧盟法律、西医急诊）
  - G. 统计方法细节（Paired Bootstrap + Holm-Bonferroni + Exact Sign-Flip + OLS 控长度）

---

## 六、审稿人必问 FAQ 与必须诚实交代的方法学边界

1. **Q1：为什么和全参数梯度微调的有监督编码器比（如 `EUR-LEX` 上的 `Legal-BERT` `72.1%`）还有差距？**
   - **诚实回答**：论文明确定位为 **Frozen-LLM / Training-Free External Skill Memory SOTA**，而不是替代全参数微调专有小模型。在 `EUR-LEX` 上我们诚实引用全量 55K 微调 `Legal-BERT (72.1%)` 作为有监督参数上界；而我们的价值在于**零梯度更新、零灾难性遗忘、人类可直接审查编辑的 Markdown 技能卡、跨黑盒模型家族即插即用迁移、以及自然语言推理**。另外在 `FiNER-139` span 分类上，我们的零微调 `84.00%` 已远超 `ACE (ICLR 2026)` 原论文的无微调 SOTA（`~78.3%`）。
2. **Q2：为什么 `EUR-LEX` 上 `ExpeL (63.72%)` 比 `ArchSkill v4 (62.57%)` 略高 1.15pp？**
   - **诚实回答**：为了做最严苛的公平对照，我们把全部 **12,000 篇原始训练法条**（`12,025` 项记忆）都开放给 `ExpeL` 做近邻检索，且其平均 Prompt 长 `13,062` 字符；`ArchSkill v4` **不存任何一篇原始法条**（仅 355 张卡 = `33.8×` 压缩、Prompt 短 `23%`），就与全库 `ExpeL` **统计持平**（Sample-F1 差 `-1.27pp, p_holm=0.153`），同时显著超越全库 12K `Case-RAG-5`（`+2.20pp, p=0.046`）以及所有无原例方法（`+14.7` 至 `+24.6pp`）。在 **性能–压缩比–可解释性帕累托前沿** 上极具说服力。
3. **Q3：抽卡器 `CDM-SP` 用了稀疏词袋/TF-IDF + 岭回归，是不是“退化成传统机器学习”？LLM 到底贡献了什么？**
   - **直接用数据回击**：
     1. 跨家族消融（`Table 2` / `Fig. 3`）：**彻底拿掉数值抽卡器（Pure-Text Card-Only）**，仅靠纯文本检索读取我们归纳的 Markdown 技能卡，`Kimi` 和 `GLM` 就能比裸考暴涨 **`+12.5pp NC-F1 / +15.6pp F1 / +18.2–21.9pp P@5`**；
     2. 同样卡片给 LLM 读 vs 纯 Zero-API 离线投票：在 `FiNER-139` 上离线路由 `64.90%` $\to$ 冻结 LLM 读卡合成飙升至 **`84.00%`（`+19.10pp`）**；在 `EUR-LEX` 上 `60.77%` $\to$ `62.57%`；在 `DDXPlus` 上 `Sample-F1 66.03%` $\to$ **`68.13%`**；
     3. 在 `Gancao-EMR` 上，纯离线路由完全无法生成临床证候/治法推理，而冻结 LLM 读卡能输出经独立跨家族裁判认可的高质量辨证推理（高出 `Case-RAG-5 +9.63/+8.64pp`）。
     - **本质**：RSME 是**几何路由（负责大规模 $O(N)$ 去底噪压缩与正交互补检索）+ 符号技能卡（负责人类可读归纳与跨模型迁移）+ 冻结 LLM（负责复杂语境裁决、鉴别边界核验与生成式推理）**的有机协同。
4. **Q4：卡片不断增加时，抽卡器要重新训练吗？训练期要留原始病例吗？**
   - **清晰回答**：$P: X \to \Delta \mathcal{Z}_t$ 映射到标签流形而非卡片 ID，故新增/分裂卡片时无需改变维度、旧 $P$ 可直接给新卡打分；仅需随新样本流入按块刷新（Block-CG 几秒完成，且方程只依赖累计充分统计量 $X^\top X$ 和 $X^\top \Delta Z$，可纯增量更新）；推理部署期只保留 $(P, M)$ 与 Markdown 技能卡，**0 原始病例**。
5. **Q5：和 2026 年的 `DG-Mem`、`ACE`、`SkillRL`、`CompactSkills` 会撞车吗？**
   - **铁律**：绝不把“Shapley 给规则重加权”当主卖点（已在 `S3.0/S3.1` 证伪并主动引用 `DG-Mem` 对比）；主打 **Shared-Prior Collapse + 闭式 `CDM-SP + OSP + NNLS` + 无原例跨家族可迁移 Markdown 技能卡**（详见 `02_novelty_audit_and_related_work_2026.md`）。
6. **Q6：既然用了岭回归 $P$，直接用全维监督 TF-IDF Ridge ($X_t \to Z_t/Y_t$) 预测标签（或把数值表直接喂给 LLM）不行吗？为什么要绕道技能卡？**
   - **诚实、精准的数据回答**（见 `v4_5_cpu_diagnostics.md` & `v4_5_factorial_ablation.md`）：
     1. **离线端**：`RSME` 在 3 个中医评测上 `P@5` 显著反超 `Direct Ridge (X→Z)` **`+2.05–3.04pp`**（`p=.0006`），在 `FiNER-139` 上与 `Direct Ridge` 统计无差异（`p=0.254`），在 `EUR-LEX` / `DDXPlus` 的长尾 `Tail-F1` 上分别反超全维 `Direct Ridge (X→Y)` **`+1.08pp` / `+4.62pp`**（`p=.0006`）；在中医上保留全维 247 MB `Direct Ridge (X→Y)` 97–98% 精度且 $P^*$ 小 **2.65×**。
     2. **真 LLM 端（7 臂消融 `A6 vs A1`）**：诚实承认，在单模型中医验证集上，将 247 MB 全维 `Direct Ridge (X→Y)` 数值预测表喂给 LLM（`A1`）是一个极强上界（`F1@15 47.38 vs 46.60`, `p=0.415` 无显著差异；短句证候 `55.12 vs 50.30`，控长度 OLS 后收窄至 `-3.59, p_holm=0.055`，治法 OLS 则为 `A6 +0.97pp`）。但 `A6 (RSME)` 在 **`P@5`（`64.64 vs 63.16%, +1.48pp`）**、**治法等价率（`15.0 vs 12.4%`）** 和 **JSON 稳定性（0 重试 vs `A1` 失败重试 11 次）** 上更优。
     3. **不可替代的系统价值**：`A1` 是 247 MB 不可读黑盒矩阵，**没有人类可审阅/编辑的临床规则、鉴别边界或避坑条目，也物理上无法进行零路由器跨家族纯文本迁移**；而 RSME 仅 `0.24–1.40 MB` 的纯 Markdown 技能书就能在零数值路由器下让 `Kimi/GLM` 暴涨 `+12.5–21.9pp`。
7. **Q7：同 451 卡 7 臂消融里，为什么单开 OSP + 50/50（`A4`）反而比 `A3` 略降？各模块究竟怎么协同？**
   - **重要实证洞见**：在固定同一套 451 张卡的 7 臂消融中，我们精确解耦出两层作用：
     1. 相比无监督文本子原型 `S2 v2`，有监督双流形投影 + 细粒度 451 卡贡献了基础 `NC-F1 / F1` 跃升（`A0` 已达 `42.88 / 46.58 / 61.84`）；
     2. **OSP 残差选副卡、NNLS 权重校准与分层主卡锚定是强耦合协同机制**：当 OSP 选出 76% 不同于 Top-2 的高度正交副卡后，若强给 `50/50` 等权（`A4`），冻结 LLM 会混淆主副地位并稀释主方骨干（`60.44 P@5`）；一旦补齐 **NNLS+模式（`A5`, `+1.64pp P@5`、治法全场最高 `43.84/17.0%`）** 与 **分层主卡锚定（`A6`, 再涨 `+2.56pp P@5, p=.0012`）**，最终拿下全场第一 **`64.64% P@5`**（显著胜 `A0 +2.80pp`, `A2 单卡 +4.04pp`, `A3 +3.04pp`, `A4 +4.20pp`，全 $p_{\text{holm}} \le 0.0036$）。
8. **Q8：论文说“40× 压缩”，那路由矩阵 $P^*$ 序列化字节数是不是反而比短原病历大？**
   - **必须严格区分口径**：论文严格区分 **“记忆对象压缩（`33.8×–85.7×`，推理 0 原始病例留存，消除原病历 PHI 暴露）”** 与 **“序列化磁盘字节（MB）”**。纯 Markdown 技能书仅 `0.24–1.40 MB`（gzip `0.08–0.37 MB`）；含 $P^*$ 全套部署包（`f16+gz`）在 `DDXPlus`（`0.45 vs 6.37 MB`，小 **14.2×**）和 `EUR-LEX`（`44.95 vs 117.27 MB` raw）远小于 `Case-RAG`；在短文本高维 bigram 域（`Gancao` `32.0 vs 28.8 MB` gz）诚实报告 $P^*$ 体积，并指出其仍比全维 `Direct Ridge`（`246.7 MB` f32）小 **2.65×**。
9. **Q9：医疗/法律高风险领域的伦理边界、第三方 API 日志与执业医师盲审协议**
   - 论文明确声明：本系统是**面向领域专家的可审计决策辅助与知识沉淀原型**，实验全部基于公开脱敏科研数据集；推理期零原例消除历史训练集驻留风险，但在真实临床/律所部署中不可将实时患者 PHI 发送给第三方托管 API，而应依托 RSME 的**跨家族零权重可教性**将紧凑 Markdown 技能书部署至**本地/院内私有化冻结模型**实现零外部日志留存；所有输出须由执业医师或律师审核，不构成直接自动诊疗或法律执业建议。此外，已基于 `Gancao-EMR` 1,000 例盲测构建 50 例（10 医 × 5 例，5 层裁判一致/分歧分层）**参考引导双盲临床审评包**及 Horvitz-Thompson 分层逆概率加权（IPW）+ 双医师 IAA 自动评分管线，供执业中医师复核未见理法的临床正确性与忠实度。
