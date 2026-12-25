# ArchSkill v4 (RSME) 完整数学形式化、算法伪代码与复杂度分析

> 本文档严格对照核心源码（`archskill_v4.py`, `archskill_scaling_v2.py`, `archskill_v3.py`, `archskill_v4_llm.py`, `general_rsme.py`）编写，保证论文中的每个符号、公式与实际运行代码 100% 一致。

---

## 一、符号约定表（Notation Table）

| 符号 | 维度 / 类型 | 含义 |
|---|---|---|
| $\mathcal{D}_t = \{(x_i, y_i)\}_{i=1}^{t}$ | 前缀流 | 时刻 $t$ 已揭晓的训练样本流（严格满足预揭晓因果约束） |
| $q_i \in \mathbb{R}^{D}$ | 稀疏向量 ($\|q_i\|_2 = 1$) | 文本 $x_i$ 的 L2 归一化 TF-IDF 特征表示（词表大小 $D$） |
| $X_t \in \mathbb{R}^{t \times D}$ | 稀疏矩阵 | 前缀输入特征矩阵（第 $i$ 行为 $q_i^\top$） |
| $z_i \in \mathbb{R}^{V_Y}$ | 单位向量 ($\|z_i\|_2 = 1$) | 标签集合 $y_i$ 的 IDF 加权 L2 归一化向量（标签词表大小 $V_Y$） |
| $Z_t \in \mathbb{R}^{t \times V_Y}$ | 矩阵 | 前缀标签流形矩阵（第 $i$ 行为 $z_i^\top$） |
| $\bar{z}_t = \frac{1}{t}\sum_{i=1}^t z_i$ | $\mathbb{R}^{V_Y}$ | **共享领域先验（Shared Domain Prior）** |
| $\Delta Z_t = Z_t - \mathbf{1}_t \bar{z}_t^\top$ | $\mathbb{R}^{t \times V_Y}$ | **去中心化差分技能流形（Centered Differential Skill Manifold）** |
| $\mathcal{C}_t = \{C_1, \dots, C_{K_t}\}$ | 划分集合 | 时刻 $t$ 的 $K_t$ 张活跃技能卡（对应训练样本索引子集 $I_c \subseteq \{1,\dots,t\}$） |
| $\Delta m_{Y,c} \in \mathbb{R}^{r}$ | 单位向量 | 技能卡 $c$ 在 $r$ 维超额流形子空间中的归一化**超额指纹（Excess Signature）** |
| $P \in \mathbb{R}^{D \times r}$ | 稠密矩阵 | **中心化双流形投影算子（`CDM-SP`）**，将输入特征映射至差分技能流形 |
| $\lambda > 0$ | 标量（默认 `1.0`） | 岭回归正则化超参 |
| $\alpha \in [0, 1]$ | 标量（默认 `0.8`） | 正交残差追索（`OSP`）投影扣除系数 |
| $\hat{z}(q) = P^\top q \in \mathbb{R}^{r}$ | 向量 | 查询 $q$ 经投影后的预测超额需求向量 |
| $(c_1, c_2),\ (u_1^*, u_2^*)$ | 索引与非负权重 | `OSP` 选出的主卡与互补副卡，及精确 2 卡 `NNLS` 组合权重 |
| $\rho_1 = \frac{u_1^*}{u_1^* + u_2^*}$ | $[0,1]$ | 归一化主卡权重（阈值 $\tau_{\text{dom}} = 0.72$ 区分主卡主导 vs 双卡互补） |

---

## 二、问题诊断：为什么共享先验会导致塌缩（Shared-Prior Collapse）？

在真实专家决策任务中（如中医开方、西医鉴别诊断、欧盟法条分类），标签频次呈极度偏斜的长尾分布：少数高频通用核心标签形成巨大的共享先验分量 $\bar{z}_t$。若直接在未去中心化的流形 $Z_t$ 上定义技能卡原型 $m_c = \mathrm{unit}\!\left(\frac{1}{|I_c|}\sum_{i\in I_c} z_i\right)$，可分解为：
$$m_c \propto \bar{z}_t + \delta_c, \qquad \delta_c = \frac{1}{|I_c|}\sum_{i\in I_c}(z_i - \bar{z}_t)$$
当 $\|\bar{z}_t\|_2 \gg \|\delta_c\|_2$ 时，任意两张不同技能卡的余弦相似度都被一个大的公共偏置抬高：
$$\langle m_a, m_b \rangle \approx \frac{\|\bar{z}_t\|_2^2 + \langle \delta_a, \delta_b \rangle}{\sqrt{(\|\bar{z}_t\|_2^2 + \|\delta_a\|_2^2)(\|\bar{z}_t\|_2^2 + \|\delta_b\|_2^2)}} \gg 0$$
这带来两个直接后果：
1. **判别信号淹没**：查询向量与卡片原型的内积被共享先验主导，决定个体差异化决策的非核心/长尾特征难以区分相邻卡片；
2. **多卡组合权重 50/50 塌缩**：Top-2 卡片相似度 $s_1 \approx s_2$，朴素归一化权重 $s_1/(s_1+s_2) \approx 0.51$，且 Top-2 常常是两张高度重影的相似卡，无法针对剩余未覆盖需求选择互补副卡。

**RSME 的核心原则**：将全部流形建模、路由投影、卡片指纹与多卡组合建立在**去中心化差分流形** $\Delta Z_t = Z_t - \mathbf{1}_t \bar{z}_t^\top$ 之上。**严格对齐因子分解实验的主张边界**：去中心化并非在所有单指标上独立带来大幅跃升，其精确作用是**消除卡间共享先验余弦底噪（$0.636\text{–}0.787 \to \approx 0$）、拉大一阶段主副间隔，并与阻尼残差追索（OSP）及闭式 2 卡 NNLS 协同提升多标签长尾判别力**（在 `EUR-LEX` 上 `+0.89pp Sample-F1 / +1.49pp Tail-F1`、`DDXPlus` 上 `+0.84pp Tail-F1`、`Gancao test 5K` 上 `+0.23pp NC-F1`）。

---

## 三、阶段 1：在线无损技能发现（`LOO-OSL v2A`）与 $O(\Delta C)$ 对比归纳

### 3.1 留一余弦自适应阈值初始化（Bootstrap at $t = n_0$）
当冷启动累积满 $n_0$ 例（单医流 $n_0=100$，大规模流 $n_0=500$）后，在标签 IDF 单位向量矩阵 $Z_{n_0}$ 上执行固定种子 `kMeans`（初始簇数 $k_0 = 30$）得到初始卡集 $\mathcal{C}_{n_0}$。随后计算每个成员相对所在卡片其余成员质心的**留一余弦相似度（Leave-One-Out Cosine）**：
$$s_i^{\text{LOO}} = \left\langle z_i,\ \mathrm{unit}\!\left(\sum_{j \in I_c \setminus \{i\}} z_j\right) \right\rangle$$
并以此标定无量纲归属阈值：
$$\tau_{\text{assign}} = \max\!\left(\tau_{\text{floor}},\ \mathrm{Quantile}_{q_0}\!\left(\{s_i^{\text{LOO}}\}\right)\right)$$
默认 $\tau_{\text{floor}} = 0.18,\ q_0 = 0.20$（`PolicyV2` 固定参数，无需按领域手调）。

### 3.2 四种无损在线演化算子（成员守恒：$\sum_c |I_c| + |\mathcal{P}_t| = t$）
每来一个已揭晓训练样本 $(x_t, y_t)$，计算其与所有活跃卡标签质心的最大余弦 $c^* = \arg\max_c \cos(z_t, \mu_{Y,c})$：
1. **Assign（归属）**：若 $\cos(z_t, \mu_{Y,c^*}) \ge \tau_{\text{assign}}$，将样本并入卡 $c^*$ 并增量更新其词频/标签统计。
2. **Split（纯度增益门控分裂）**：当卡 $c^*$ 样本量达到检查点（初始 $\ge 24$，之后每增 $12$ 例检查一次）时，在 $Z[I_{c^*}]$ 上做 2-means 划分为 $(G_0, G_1)$。仅当同时满足三项条件才执行分裂（旧卡标记 `retired`，衍生两张子卡并记录父子谱系）：
   - 子簇最小规模 $\min(|G_0|, |G_1|) \ge 8$；
   - 子簇质心区分度 $\cos(\bar{z}_{G_0}, \bar{z}_{G_1}) < 0.85$；
   - 簇内平均成对余弦凝聚度净增益 $\Delta \mathrm{coh} = \frac{|G_0|\mathrm{coh}(G_0)+|G_1|\mathrm{coh}(G_1)}{|I_{c^*}|} - \mathrm{coh}(I_{c^*}) \ge 0.025$。
   *(注：平均成对余弦凝聚度有 $O(|G|V_Y)$ 线性公式 $\mathrm{coh}(G) = \frac{\|\sum_{i\in G} z_i\|_2^2 - |G|}{|G|(|G|-1)}$，无需 $O(|G|^2)$ 两两矩阵。)*
3. **Add（新奇池凝聚建卡）**：若 $\cos(z_t, \mu_{Y,c^*}) < \tau_{\text{assign}}$，绝不永久丢弃，而是放入新奇池 $\mathcal{P}_t$；每入池 `pool_batch = 24` 例触发一次球形凝聚检测：若存在种子点 $j \in \mathcal{P}_t$ 的邻域 $N_j = \{k \in \mathcal{P}_t : \langle z_j, z_k\rangle \ge 0.31\}$ 满足 $|N_j| \ge 5$ 且 $\mathrm{coh}(N_j) \ge 0.31$，则选 $|N_j|\cdot \mathrm{coh}(N_j)$ 最大者新建为正式技能卡，并回扫吸收新奇池中满足 $\ge \tau_{\text{assign}}$ 的案例。
4. **Refine（漂移触发修订）**：当某卡自上次刷新后增长超过 $\max(8,\ \lceil 0.35\cdot n_{\text{ref}}\rceil)$ 且 Top-8 核心标签 Jaccard 漂移 $1 - \mathrm{Jaccard}(\text{top8}_{\text{old}}, \text{top8}_{\text{now}}) > 0.35$ 时，标记该卡核心统计刷新。

### 3.3 $O(\Delta C)$ 难负例对比 Markdown 技能卡归纳
与 `ACE` / `ReasoningBank` 需要对每例做 $O(N)$ 次 LLM 反思不同，RSME 仅在卡片创建或触发修订时调用 **1 次**冻结 LLM（总计 $O(C) \ll O(N)$ 次，例如 12,000 例 `FiNER-139` 仅需 **140 次**调用）。诱导 Prompt 输入每张卡的：
- 经验标签概率分布（核心骨干 / 常配佐药）；
- `CDM-SP` 暴露出的正向纳入线索与负向排除线索（见 §4.4）；
- 在超额流形上最容易混淆的 Top-2 **竞争对手卡（Hard-Negative Rivals）**及其差异标签；
- 少量脱敏代表性训练片段。
输出结构化 JSON 并渲染为人类可读的 **Markdown 技能卡**（明确禁止在 `routing_summary` 中泄漏标签名）。

---

## 四、阶段 2：中心化双流形投影（`CDM-SP`）+ 正交残差追索（`OSP`）+ 闭式 2 卡 `NNLS`

### 4.1 卡片超额指纹与可选 SVD 主子空间
对每张活跃技能卡 $c \in \{1,\dots,K_t\}$，计算其在差分流形上的单位超额指纹：
$$\Delta m_{Y,c}^{\text{full}} = \mathrm{unit}\!\left(\frac{1}{|I_c|}\sum_{i \in I_c} (z_i - \bar{z}_t)\right) \in \mathbb{R}^{V_Y}$$
设 $M_{\text{full}} \in \mathbb{R}^{K_t \times V_Y}$ 的第 $c$ 行为 $(\Delta m_{Y,c}^{\text{full}})^\top$。
- 当 $t \le 2500$ 或 $r_{\max} \ge \min(K_t, V_Y)$ 时，直接在精确全维标签空间工作（$r = V_Y,\ Z_{\text{target}} = \Delta Z_t,\ M = M_{\text{full}}$）；
- 当大规模流 $t > 2500$ 且 $\min(K_t, V_Y) > r_{\max}$（默认 $r_{\max} = 256$）时，对 $M_{\text{full}}$ 做精简 SVD 取前 $r$ 个右奇异向量 $V_r \in \mathbb{R}^{r \times V_Y}$，将目标与卡片指纹投影至主技能子空间：
$$Z_{\text{target}} = \Delta Z_t V_r^\top \in \mathbb{R}^{t \times r}, \qquad \Delta m_{Y,c} = \mathrm{unit}(V_r \Delta m_{Y,c}^{\text{full}}) \in \mathbb{R}^{r}$$

### 4.2 中心化双流形投影算子（`CDM-SP`）
求解无偏岭回归问题（仅依赖训练前缀，**零验证/测试泄露**）：
$$P^* = \arg\min_{P \in \mathbb{R}^{D \times r}} \|X_t P - Z_{\text{target}}\|_F^2 + \lambda \|P\|_F^2 = (X_t^\top X_t + \lambda I_D)^{-1} X_t^\top Z_{\text{target}}$$
其中 $\lambda = 1.0$ 为唯一正则超参。工程上采用双分支精确高效求解：
- **对偶精确解（$t \le 2500$）**：利用 Woodbury 恒等式求解 $t \times t$ 核线性系统 $(X_t X_t^\top + \lambda I_t) A = Z_{\text{target}}$，再得 $P^* = X_t^\top A$（`< 1s`）。
- **稀疏块共轭梯度（Block-CG，$t > 2500$）**：直接在稀疏矩阵 $X_t$ 上执行向量化 Block-CG（最多 `35` 步，相对残差容差 `1e-3`，支持上一检查点 $P_{\text{prev}}$ 热启动），完全避免显式构造 $D \times D$ 或 $t \times t$ 稠密矩阵。

**关键解耦性质（动态增卡无需重训分类头）**：$P^*$ 映射到统一的差分技能子空间 $\mathbb{R}^r$，而非卡片 ID 集合 $\{1,\dots,K_t\}$。编译完成后，**原始训练矩阵 $X_t, Z_t$ 全部丢弃**，部署端仅保留 $(P^*, M, \text{card\_probs})$ 与 Markdown 文本卡片，实现 **0 原始病例推理**。

### 4.3 正交残差技能追索（`OSP`）与精确 2 卡闭式 `NNLS`
给定测试/推理查询 $q \in \mathbb{R}^D$：
1. **流形投影与初始打分**：
   $$\hat{z}(q) = (P^*)^\top q \in \mathbb{R}^r, \qquad s_c = \langle \hat{z}(q), \Delta m_{Y,c} \rangle \quad (c = 1,\dots,K_t)$$
2. **选择主技能卡 $c_1$**：
   $$c_1 = \arg\max_{c \in \{1,\dots,K_t\}} s_c, \qquad s_1^+ = \max(0, s_{c_1})$$
3. **形成正交临床/领域残差并选择互补副卡 $c_2$（`OSP`）**：
   $$r_\perp(q) = \hat{z}(q) - \alpha \cdot s_1^+ \cdot \Delta m_{Y, c_1} \qquad (\alpha = 0.8)$$
   $$c_2 = \arg\max_{c \ne c_1} \langle r_\perp(q), \Delta m_{Y,c} \rangle$$
   直观含义：将主卡 $c_1$ 已满足的超额需求按比例 $\alpha=0.8$ 扣除，迫使副卡 $c_2$ 专门对齐**主卡未覆盖的残差需求**（如兼症、副条款、易混细分维度），彻底消除“抽出两张重影卡”的冗余。
4. **精确 2 变量非负最小二乘（Closed-Form 2-Card `NNLS`）**：
   在两张单位指纹张成的子空间上求解最优非负组合权重：
   $$(u_1^*, u_2^*) = \arg\min_{u_1, u_2 \ge 0} \left\|\hat{z}(q) - u_1 \Delta m_{Y, c_1} - u_2 \Delta m_{Y, c_2}\right\|_2^2$$
   令 $b_1 = s_{c_1},\ b_2 = s_{c_2},\ g_{12} = \langle \Delta m_{Y, c_1}, \Delta m_{Y, c_2} \rangle,\ \det = \max(10^{-6}, 1 - g_{12}^2)$，其无约束解为：
   $$\tilde{u}_1 = \frac{b_1 - g_{12} b_2}{\det}, \qquad \tilde{u}_2 = \frac{b_2 - g_{12} b_1}{\det}$$
   按 KKT 条件投影至非负象限：若 $\tilde{u}_1 \ge 0, \tilde{u}_2 \ge 0$ 则取 $(\tilde{u}_1, \tilde{u}_2)$；若 $\tilde{u}_2 < 0$ 且 $b_1 \ge 0$ 则取 $(\max(10^{-4}, b_1), 0)$；若 $\tilde{u}_1 < 0$ 且 $b_2 \ge 0$ 则取 $(0, \max(10^{-4}, b_2))$。
   计算归一化配比 $\rho_1 = \frac{u_1^*}{u_1^* + u_2^*},\ \rho_2 = 1 - \rho_1$，并输出明确合成模式：
   $$\text{mode}(q) = \begin{cases} \texttt{dominant\_primary}, & \rho_1 \ge 0.72 \\ \texttt{complementary\_dual}, & \rho_1 < 0.72 \end{cases}$$

   > **代数注记（与 QA-MMR 及 NNLS 主副有序性的精确关系）**：
   > 1. **与查询自适应 MMR（QA-MMR）的代数等价与细微差异**：因卡片指纹 $\Delta m_{Y,c}$ 均已 L2 单位化，OSP 选副卡目标可精确展开为 $\langle r_\perp(q), \Delta m_{Y,c} \rangle = s_c - \alpha s_1^+ \langle \Delta m_{Y,c_1}, \Delta m_{Y,c} \rangle$——它本质上是从欧氏残差投影第一性原理自然推导出**以查询置信度 $s_1^+$ 缩放的查询自适应多样性惩罚**，与将相似度截断为非负的 `QA-MMR-PosCos`（$s_c - \alpha s_1^+ \max(0, \cos)$）相比仅在允许奖励负相关互补卡（$\cos < 0$）上存在细微差异（二者离线精度高度接近，见 Q3 实证）。
   > 2. **NNLS 主卡权重恒不小于副卡（代数恒等式，非实证发现）**：因为 $c_1 = \arg\max_c s_c$ 恒保证 $b_1 \ge b_2$ 且不同单位原型满足 $g_{12} < 1$，故内点解必有 $u_1^* - u_2^* = (b_1 - b_2)/(1 - g_{12}) \ge 0$（边界解亦同）。因此 $u_2^* > u_1^*$ 恒不发生属于算法构造的代数恒等式，论文不将其作为实证结果汇报。
   > 3. **DSR 对照口径界定**：实验 Q3 中的 `DSR-DPP`（2×2 Gram 行列式 / `exp-β`）与 `DSR-DeQueryCos`（去查询分量余弦）均明确界定为**在相同居中卡片原型与相同第一阶段分数 $s_c$ 上的 $k=2$ 多样性选择器适配**，用于隔离“双卡选择几何”而非复现外部完整端到端管道。

### 4.5 编译期滚动状态 vs 推理期部署包，以及原例清除（Purge）后的演化恢复机制
为保证隐私合规叙事 100% 严密，系统严格区分两种生命周期状态：
- **编译期 / 训练隔离区滚动状态（Compile-Time Rolling State）**：在线演化阶段，在受控训练隔离区内维护前缀词表/IDF、卡片成员映射、未晋升新奇池 $\mathcal{P}_t$（占流末 `0.10%–0.63%`）及用于更新岭回归 $P^*$ 的训练特征/目标矩阵（或等价正规方程充分统计量 $G_t = X_t^\top X_t,\ B_t = X_t^\top Z_{\text{target}}$）。
- **推理期零原例部署包（Inference-Time Deployment Bundle）**：编译完成后丢弃全部原始病例 $(x_i, y_i)$ 与 $(X_t, Z_t)$，生产端仅部署 $(P^*, M, \text{card\_probs}, \{S_c\}, \text{Growth Ledgers})$，确保推理服务**零原始病历留存、零原例检索泄露**。
- **原例清除（Purge）后的持续更新协议（诚实边界）**：一旦为满足合规要求彻底销毁历史原始训练样本 $(X_t, Z_t)$，仅凭推理部署包无法对历史全量样本重新拟合精确岭回归 $P^*$。实际生产中支持两种标准恢复路径：(a) 在安全训练 enclave 中仅保留不可逆聚合充分统计量（低秩草图或增量 RLS / Woodbury 矩阵更新）以继续演进 $P^*$；或 (b) 冻结历史技能卡 ID 与人工编辑规则，仅基于新到授权病例窗口 $\Delta \mathcal{D}$ 做增量新卡发现与窗口内投影刷新。

### 4.4 线性几何自带的白盒可解释判别线索
对任意技能卡 $c$，其对原始输入词表的显式判别权重向量可闭式展开为：
$$w_c = P^* \Delta m_{Y,c} \in \mathbb{R}^D$$
- $w_c$ 中最大的正项即该卡的**正向纳入线索（Inclusion Cues）**（例如中医卡中的“浮紧 +0.34、喉肿 +0.33、浮弦 +0.28”）；
- $w_c$ 中最负的项即该卡的**负向排除线索（Exclusion Cues）**（例如“浮缓 -0.28、细数 -0.21、多汗 -0.15”）。
这些线索既可直接输入 §3.3 的卡片归纳 Prompt 帮助 LLM 提炼鉴别边界，又可随成长档案呈献给人类专家审计。

---

## 五、阶段 3：分层锚定单次读卡合成与前序因果 Shapley 成长档案

### 5.1 分层锚定 Markdown 合成（Grounded Tiered Synthesis）
将选出的主卡 $c_1$ 与互补副卡 $c_2$ 渲染为可读 Markdown，显式标注：
1. **OSP-NNLS 组合模式与配比**（如“主卡主导 82% / 副卡 18%”或“主副互补合方 58% / 42%”）；
2. **三层经验优先级**：
   - 高置信核心骨干（$\ge 70\%$，契合主证优先锚定前排槽位）；
   - 次高频常配佐药/常配标签（中医 $40\text{–}69\%$；通用多标签 $35\text{–}69\%$）；
   - 低频条件候选（命中特定触发词时加用）；
3. **鉴别边界（Differential Boundaries）与避坑警示（Pitfalls / Textbook Traps）**；
4. **精简技能成长档案警戒**（如有历史失配症状词，提醒大模型核对边界）。

冻结 LLM 在 **`temperature = 0`、单次 API 调用（Single-Call）** 下直接输出结构化 JSON 预测与自然语言推理。推理期**无任何数值后处理重排**，全部输出均由冻结 LLM 自主生成。

### 5.2 前序因果 2-Player 精确 Shapley 技能成长档案（Audit & Diagnostics Only）
> **定位铁律**：经 `S3.0/S3.1` 消融证伪，本模块**不用于**修改路由权重或触发频繁全卡改写，而是作为面向人类专家的**透明可审计成长记录（Skill Growth Ledger）**。

在训练流按块前移时，对每批**尚未进入记忆**的新增训练病例（严格前序因果，zero in-sample leakage），计算当前路由选出的双卡联盟 $\{a, b\}$ 的 4 个联盟效用 $v(\emptyset), v(\{a\}), v(\{b\}), v(\{a, b\})$，给出精确 2-Player Shapley 值与协同/冲突交互项：
$$\phi_a = \frac{1}{2}\big[(v(\{a\}) - v(\emptyset)) + (v(\{a, b\}) - v(\{b\}))\big], \qquad \phi_b = \frac{1}{2}\big[(v(\{b\}) - v(\emptyset)) + (v(\{a, b\}) - v(\{a\}))\big]$$
$$\Delta_{b|a} = v(\{a, b\}) - v(\{a\}), \qquad I(a, b) = v(\{a, b\}) - v(\{a\}) - v(\{b\}) + v(\emptyset)$$
结合经验贝叶斯（Empirical Bayes）收缩与 $\pm 1\text{pp}$ 死区（`deadband_eps = 0.01`），为每张卡自动生成人类可读的成长档案：
- 诞生来源与谱系（`initial / add / split`, `parent_uid`, `created_at`）；
- 前序调用次数、主/副卡角色分布、正/中/负贡献统计与 EB-Shapley 均值；
- **历史失配警戒特征（Failure Symptom Cues）**与样本外高频误报/漏报标签；
- **定向双卡协同/冲突对记录（Synergy / Conflict Pairs）**。

---

## 六、Algorithm 1 & Algorithm 2 伪代码（可直接转 LaTeX `algorithm2e`）

### Algorithm 1: Online Lossless Skill Discovery & Case-Free RSME Compilation
```text
Input:  Prefix stream D_t = {(x_i, y_i)}_{i=1}^t, PolicyV2 defaults, lam=1.0, svd_rank=256
Output: Case-free compiled router (P*, M, card_probs) + Markdown Skill Library {S_c}

1. For each revealed training case (x_i, y_i) in D_t:
     Update TF-IDF lexical & label IDF statistics incrementally.
     If i == n0:
         Initialize k0=30 cards via kMeans on Z_{n0}; calibrate tau_assign via LOO-cosine quantile.
     Else if i > n0:
         c*, sim <- argmax_c cos(z_i, mu_{Y,c})
         If sim >= tau_assign:
             Assign i to card c*; check Split(c*) [min_child>=8, cos<0.85, coh_gain>=0.025]
             and Refine(c*) [top8_drift>0.35].
         Else:
             Append i to novelty pool P_pool; every 24 pool arrivals run cohesive ball Add(P_pool).
     (Optional) On unseen training blocks, compute prefix-causal 2-player Shapley Growth Ledger.

2. Center label manifold: z_bar <- mean(Z_t); Delta_Z <- Z_t - 1 * z_bar^T.
3. For each active card c in {1..K_t}:
     Delta_m_full[c] <- unit(mean_{i in I_c} Delta_Z[i]).
     Compute empirical label probability vector card_probs[c].
4. If t > 2500 and svd_rank < min(K_t, V_Y):
     V_r <- top-r right singular vectors of Delta_m_full
     Z_target <- Delta_Z @ V_r^T;  M <- row_unit(Delta_m_full @ V_r^T)
   Else:
     Z_target <- Delta_Z;  M <- Delta_m_full
5. Solve (X_t^T X_t + lam * I_D) P* = X_t^T Z_target
     (exact dual solve if t <= 2500; sparse vectorized Block-CG otherwise).
6. For each newly created/refined card c (O(Delta C) calls total):
     Extract discriminative cues w_c = P* @ M[c] and top-2 confusable rivals from M @ M[c].
     Induce human-readable Markdown Skill Card S_c via 1 frozen-LLM call.
7. Discard raw cases (X_t, Z_t); deploy only (P*, M, card_probs, {S_c}, Growth Ledgers).
```

### Algorithm 2: Case-Free Inference via `CDM-SP + OSP + NNLS` & Grounded Synthesis
```text
Input:  Unseen query x_q, compiled router (P*, M), Markdown cards {S_c}, osp_alpha=0.8, tau_dom=0.72
Output: Structured prediction y_hat and human-readable rationale

1. Extract sparse L2-normalized TF-IDF vector q from x_q.
2. z_hat <- P*^T q;  s <- M @ z_hat.                         // O(nnz(q)*r + K_t*r), <0.2 ms
3. c1 <- argmax_c s[c];  s1 <- max(0, s[c1]).
4. r_perp <- z_hat - osp_alpha * s1 * M[c1].                 // Orthogonal residual pursuit
5. c2 <- argmax_{c != c1} (M[c] @ r_perp).                   // Complementary secondary skill
6. (u1*, u2*) <- ExactTwoCardNNLS(s[c1], s[c2], M[c1] @ M[c2]).
7. rho1 <- u1* / (u1* + u2*);  rho2 <- 1 - rho1.
8. mode <- "dominant_primary" if rho1 >= tau_dom else "complementary_dual".
9. Render Markdown cards S_{c1}, S_{c2} with priority tiers, (rho1, rho2), mode, and ledger alerts.
10. Return single-call frozen-LLM JSON synthesis(x_q, rendered_cards, mode) at temperature=0.
```

---

## 七、时空复杂度与工程实测效率（含完整字节账本与 4 阶段实测延迟）

| 维度 | 理论复杂度 | 实测数据（`Gancao-EMR`, $N=18\text{K} \to C=451$；及 5 基准范围） | 对比参考 |
|---|---|---|---|
| **记忆对象压缩与隐私** | $O(C)$ 技能卡，**0 原始病例驻留** | 451 卡（**39.9×** 对象压缩；5 基准 **33.8×–85.7×**），部署期 0 原例 | `Case-RAG` / `ExpeL`: $O(N)$ 全量原例 |
| **序列化部署字节（MB）** | $O(Dr + Cr + \sum |S_c|)$ | 纯 Markdown 技能书仅 **`1.40 MB`**（gz `0.37 MB`；5 基准 `0.24–1.40 MB`）；全套部署包（含 $P^*$）：`Gancao` `99.1 MB` f32 / **`32.0 MB` f16+gz**；`DDXPlus` **`0.45 MB`** gz；`EUR-LEX` `44.95 MB` f16+MD | `Direct Ridge` $P$: `246.7 MB` f32（大 **2.65×**）；`Case-RAG` 原始/gz：`Gancao` `56.5/28.8 MB`，`EUR-LEX` `117.3/39.7 MB`，`DDXPlus` `31.0/6.4 MB` |
| **4 阶段端到端延迟** | CPU: $O(\text{nnz}(q)\cdot r + Cr)$；LLM: $O(1)$ | `Gancao` p50：TF-IDF `0.367 ms` + Router `0.217 ms` + Prompt `0.382 ms` = **CPU 总计 `0.996 ms`（占 `0.026%`）**；5 基准 CPU 总计 `0.28–1.12 ms`；**Stage-4 严格无缓存实时 LLM 延迟 `3,829.8 ms` p50**（`mean 5,041.9 ms`, `n=20`, `0` 缓存命中） | Router 内核较 `v3` 快 **1,130×**；非 LLM 开销可忽略不计 |
| **训练 LLM 调用** | 懒加载部署 $O(C)$ / 实时全周期 $O(C_{\text{life}} + R)$ | `Gancao`: 部署 `451` / 全周期 `1,113` / 成长档案审计 **`0`**；`FiNER`: **`140 / 146 / 0`**；`DDXPlus`: **`173 / 319 / 0`** | `ACE`: 210–250 次仅消化 160 样本（少 75×） |
| **推理 LLM 调用** | $O(1)$（固定单次调用） | 每例 1 次冻结 LLM 调用 | 多轮反思/重排方法需 2–4 次 |
| **离线编译时间** | Block-CG $\le 35$ 步（单线程 CPU） | `DDXPlus`: `1.8 s`；`FiNER`: `13.4 s`；`PTM`: `17.8 s`；`EUR-LEX`: `38.5 s`；`Gancao`: `134.1 s`（18K, $D=95.5\text{K}$） | 纯 CPU，0 GPU，0 API 费用 |
