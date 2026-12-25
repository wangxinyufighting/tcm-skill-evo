# 实验设置、数据集统计、超参配置、评测与统计协议总编

> 本文件提供撰写 **Section 4.1 (Experimental Setup)** 与 **Appendix B/C/G** 所需的全部精确细节，所有数字均核对自实际运行脚本与封存的 `protocol` 元数据。

---

## 一、5 大基准数据集总览（4 个高壁垒领域 × 2 种语言 × 2 种任务范式）

| 基准 | 领域 & 语言 | 任务范式 & 标签规模 | 训练流规模 $N$ | 离线评测集 | 真 LLM 评测集 | 压缩卡数 $C$（压缩比） | 划分与零泄露防线 |
|---|---|---|---:|---:|---:|---:|---|
| **`Gancao-EMR` (主战场)** | 中医临床电子病历（中文，10 位执业医师） | 多标签处方（Top-15）+ 未见理法（证候/治法） | 18,000（Tier-1 3 医各 1,798–1,800） | `val` 2,000；规范 `test` **5,000** | `val` 300/500；规范 `test` **1,000**（100/医 × 10 医） | 451 卡（**40.0×**）*(注1)* | `assert_split_isolation` 校验病例 ID 与患者分组 0 重叠；`test` 严格一次性盲测 |
| **`PTM-Unique`** | 中医公开发表医案文献（中文，去重） | 多标签处方（Top-15） | 15,000 | `val` 693 | `val` 500 | 441 卡（**34.0×**）*(注1)* | 严格隔离 `train/val` 划分 |
| **`FiNER-139`** (`stalaei/finer_FinLoRA`) | 美国财务会计准则 US-GAAP XBRL（英文） | 单标签高基数分类（**139 类**，标记目标 span `[...]`） | 12,000 | 官方 `test` 抽样 1,000 | 官方 `test` 300 | 140 卡（**85.7×**） | 官方 `train/test` 划分 + 文本规范化 SHA-256 严格去重 |
| **`DDXPlus`** (NeurIPS 2022) | 西医临床鉴别诊断（英文，结构化病史与主诉渲染为自然语言） | 多标签鉴别诊断集合（**49 病种**，每例均 9.54 / 中位 8 项） | 12,000 | 官方 `test` 抽样 1,000 | 官方 `test` 300 | 173 卡（**69.4×**） | 官方 `train/test` 划分 + 文本 SHA-256 严格去重 |
| **`LexGLUE: EUR-LEX`** (ACL 2022) | 欧盟立法公报（英文长文法律条文） | 多标签主题分类（**100 个 EuroVoc 概念**，每例均 4.91 项） | 12,000 | 官方 `test` 抽样 1,000 | 官方 `test` 300 | 355 卡（**33.8×**） | 官方 `train/test` 划分 + 文本 SHA-256 严格去重 |

> **注 1（卡片数细微口径与无 Flush 连续流验证）**：在早期 `v4_0_zero_api` 曲线中，每个检查点额外触发了一次 `flush_pool()`，而单次流式实验（`v4_1_llm`、`v4_3`）采用统一 `seed=42` 交错流形成 `Gancao 451 卡` / `PTM 441 卡`。为彻底排除中间 flush 或单一种子影响，我们在 `v4_5` 诊断套件中执行了**零人工 `flush_pool()` × 3 种子对称打乱（`seed=42,43,44`）纯连续流验证**，全部 **15/15 条轨迹严格单调且 100% 成员守恒**（`Gancao 459.0±8.5 卡`, `PTM 467.7±17.2 卡`, `FiNER 139.7±0.5 卡`, `EUR-LEX 378.7±10.7 卡`, `DDXPlus 191.7±4.9 卡`）。同一实验内所有对比臂均严格共享完全相同的卡片集合。
>
> **注 2（Tier-1 三医生流）**：来自 `Gancao-EMR` 的 3 位代表性医生 `108635`（`N=1798, val=200/100, C=59`）、`124126`（`N=1798, val=200/100, C=51`）、`182`（`N=1800, val=200/100, C=67`），用于细粒度单医缩放曲线、因果消融与跨家族零权重可教性验证（共 `n=300`）。

---

## 二、模型与推理参数（100% 黑盒冻结 LLM，零梯度更新）

| 角色 | 模型标识 | 所属家族 | 解码参数 | 用途 |
|---|---|---|---|---|
| **主冻结阅读器 / 归纳器** | `workbuddy-ai/deepseek-v4.1-flash` | DeepSeek | `temperature=0.0`, `reasoning_effort=none`, strict JSON | 全部 5 基准的主评测、卡片归纳及 6 个外部基线的训练与评测 |
| **异构学生模型 1（跨家族迁移）** | `workbuddy-ai/kimi-k3.2-flash` | Moonshot (Kimi) | `temperature=0.0`, strict JSON | 零权重读取 DeepSeek 归纳的 Markdown 技能卡（Tier 1 `n=300`） |
| **异构学生模型 2（跨家族迁移）** | `workbuddy-ai/glm-5.4` | Zhipu (GLM) | `temperature=0.0`, strict JSON | 零权重读取 DeepSeek 归纳的 Markdown 技能卡（Tier 1 `n=300`） |
| **独立跨家族理法裁判** | `workbuddy-ai/kimi-k3.2-flash` | Moonshot (Kimi) | `temperature=0.0`, strict JSON | 对 `Gancao-EMR` 验证集 (`n=800`) 与规范盲测 (`n=1,000`) 评估未见证候与治法对齐 |
| **裁判一致性交叉校准参照** | `gpt-5.6-luna` | OpenAI 家族 | `temperature=0.0` | 在共同 800 例 `S2 v2` 病例上验证 `kimi-k3.2-flash` 裁判信度（证候 $r=0.804, \kappa=0.610$；治法 $r=0.845, \kappa=0.686$） |

- **传输失败与解析失败隔离原则**：所有网络/API 传输失败均自动重试，绝不以 `F1=0` 污染得分；所有基准预测 100% 完成有效响应后统一落盘封存。

---

## 三、完整超参数总表（全部 5 个基准零修改通用）

### 3.1 核心路由与合成超参（`V4Config`，全局锁定）
| 参数名 | 默认值 | 含义与作用 |
|---|---:|---|
| `lam` ($\lambda$) | **`1.0`** | **核心超参 1**：`CDM-SP` 岭回归正则系数 |
| `osp_alpha` ($\alpha$) | **`0.8`** | **核心超参 2**：`OSP` 正交残差追索投影扣除因子（设为 `0.0` 即退化为 `Top-2` 消融） |
| `dominant_ratio` ($\tau_{\text{dom}}$) | `0.72` | 归一化主卡权重 $\rho_1 = u_1^*/(u_1^*+u_2^*)$ 超过此值进入 `dominant_primary` 模式，否则 `complementary_dual` |
| `svd_rank` ($r_{\max}$) | `256` | 大规模流（$N > 2500$）且 $\min(C, V_Y) > 256$ 时的主技能子空间秩 |
| `dual_threshold` | `2500` | $N \le 2500$ 用对偶精确解；$N > 2500$ 用稀疏 Block-CG |
| `cg_max_iter` / `cg_tol` | `35` / `1e-3` | Block-CG 最大迭代步数与相对残差容差 |
| `replay_block` | `64` (Tier-1) / `512` (18K) | 严格前序因果 Shapley 成长档案重放块长 |
| `deadband_eps` | `0.01` ($\pm 1\text{pp}$) | 成长档案正向/中性/负向贡献判定死区 |
| `seed` | `42` | 全部聚类、抽样与 5,000 次 Bootstrap 的固定随机种子 |

### 3.2 在线无损建库超参（`PolicyV2`，沿用 v2 默认，5 基准 0 改动）
| 参数名 | 默认值 | 含义 |
|---|---:|---|
| `k` ($k_0$) / `n0` | `30` / `100` (单医) 或 `500` (大流) | 冷启动初始卡数与冷启动样本数 |
| `tau_floor` / `tau_quantile` | `0.18` / `0.20` | 留一余弦归属阈值下界与分位数 |
| `pool_batch` / `pool_min` / `pool_cohesion` | `24` / `5` / `0.31` | 新奇池检查批量、建卡最小簇规模与球形凝聚度门槛 |
| `split_min_card` / `split_every` / `split_min_child` | `24` / `12` / `8` | 触发分裂最小卡规模、检查步长与子卡最小样本数 |
| `split_gain` / `split_child_y_cos` | `0.025` / `0.85` | 分裂凝聚度净增益门槛与两子卡质心最大余弦上限 |
| `refine_drift` / `refine_wait` / `refine_growth` | `0.35` / `8` / `1.35` | Top-8 核心标签漂移触发修订阈值与冷却间隔 |

### 3.3 特征分词（零领域启发式规则）
- **中文病例**：标准中文词/二元字符切词 + 前缀 TF-IDF + L2 归一化（`archskill_scaling.py`）。
- **英文跨领域基准**：统一 `tokenize_english`（`general_rsme.py`）——标准英文 unigram + bigram + 通用英文停用词过滤，大规模流 $N \ge 200$ 启用标准 `min_df = 2` 去单次生僻词；若输入存在标记目标 `[span]`（如 `FiNER-139`），对**所有检索方法平等地**追加左右 8 词局部窗口特征 `SPAN:<tok>`，零任何会计/法律/医学正则规则。

---

## 四、评测指标精确定义

1. **中医处方评测（`Gancao-EMR` & `PTM-Unique`）**：
   - **`F1@15`**：预测 Top-15 去重规范中药集合 $\hat{Y}_{15}$ 与金标处方 $Y^*$ 的集合 F1（$\frac{2|\hat{Y}_{15}\cap Y^*|}{15 + |Y^*|}$）。
   - **`NC-F1@15`（Non-Core / Personalized F1@15）**：剔除训练集出现频率 $\ge 40\%$ 的高频常驻核心药集合 $H_{\text{core}}$ 后，在个性化差异化药味上的集合 F1（衡量是否真正克服共享先验塌缩、抓住辨证加减）。
   - **`P@5`（Precision@5）**：预测排名前 5 味核心君臣药命中金标处方的比例 $\frac{|\hat{Y}_5 \cap Y^*|}{5}$。
   - **未见理法对齐（`Syndrome` / `Treatment` Score & Equivalent %）**：训练阶段完全不提供任何证候或治法标签；推理时由独立异构裁判（`kimi-k3.2-flash`）比对生成证候/治法与医师原始病历金标，输出 `[0, 100]` 临床语义对齐分及临床等价率（`equivalent=True` 占比）。
2. **多标签跨领域评测（`EUR-LEX` & `DDXPlus`）**：
   - **`Micro-F1`**：跨所有测试样本汇总 $(TP, FP, FN)$ 计算的全局 Micro-F1（`LexGLUE` 官方主指标）。
   - **`Sample-F1`（`DDXPlus` 上即 `DDF1`）**：逐病例计算集合 F1 再取均值（`DDXPlus` 官方鉴别诊断主指标）。
   - **`Tail-F1`**：剔除训练集频率 $\ge 20\%$ 的高频头部标签后，在长尾标签子集上的逐例 F1（`EUR-LEX` 含 5 个头部标签，`DDXPlus` 含 20 个头部病种）。
   - **`P@5`**：排序前 5 个预测标签的精确率。
3. **高基数单标签评测（`FiNER-139`）**：
   - **`Pass@1 Exact Accuracy (Acc@1)`**：排名第 1 的预测标签与金标完全一致的比例（`ACE` ICLR 2026 主指标）。
   - **`Recall@2 (R@2)`**：金标出现在模型输出 Top-2 候选中的比例。
   - **`Macro-F1`**：按测试集所有出现类别等权平均的宏 F1。

---

## 五、Split-and-Tuning 隔离总表、防泄露与隐私/API 日志说明（Reproducibility, Rigor & Privacy）

### 5.0 全部 7 大基准的 Split-and-Tuning 隔离总表

| 基准 | Train 规模 | Val / Dev 用途 | Locked Test 规模 | 接触 `Val` 的超参 / 模板决策 | `Test` 集调参次数 |
|---|---:|---|---:|---|---:|
| **`Gancao-EMR`** | 18,000 | `val 2,000` / `Tier-1 val 300`：选定唯一路由超参 $\lambda=1.0, \alpha=0.8$、$\tau_{\text{dom}}=0.72$、7 臂消融、编辑安全性、口语改写及 `Concise-Rule` 模板 | 5,000 离线 / 1,000 LLM | 全部超参、模板与消融均仅在 `val` 完成 | **0 次**（锁定盲测禁 $\alpha$ 扫频；事后基线明确标为 Post-Hoc） |
| **`PTM-Unique`** | 15,000 | `val 693` 离线 / `500` LLM（直接零改动迁移 `Gancao` 锁定超参） | — | 无新增超参调整 | **0 次** |
| **`FiNER-139`** | 12,000 | 零额外调参，直接复用锁定 $(\lambda=1.0, \alpha=0.8)$ | 1,000 离线 / 300 LLM | 仅检查合法词表对称性（全 7 臂一致） | **0 次** |
| **`DDXPlus`** | 12,000 | 零额外调参，直接复用锁定 $(\lambda=1.0, \alpha=0.8)$ | 1,000 离线 / 300 LLM | 无超参调整 | **0 次** |
| **`LexGLUE: EUR-LEX`** | 12,000 | 零额外调参，直接复用锁定 $(\lambda=1.0, \alpha=0.8)$ | 1,000 离线 / 300 LLM | 无超参调整 | **0 次** |
| **`NVIDIA Aegis 2.0`** | 12,000 | 零额外调参，直接复用锁定 $(\lambda=1.0, \alpha=0.8)$ | 1,000 离线 / 300 LLM | 仅按任务平均标签数 `target_k=2` 设置紧凑多标签通用提示模板（全 8 臂一致） | **0 次** |
| **`BioCreative VI ChemProt`** | 6,600 | 零额外调参，直接复用锁定 $(\lambda=1.0, \alpha=0.8)$ | 1,000 离线 / 300 LLM | 无超参调整 | **0 次** |

### 5.1 隐私合规与第三方 API 日志声明（Broader Impact & Privacy）
- **公开脱敏研究语料**：全部 7 个基准均来自公开脱敏科研数据集（`Gancao-EMR` 为公开发布的脱敏中医处方数据集，其余 6 个均为公开学术基准），训练与评测中未接入任何医院实时 PHI 电子病历，且所有代码与报告均经零密钥/零患者隐私自动扫描。
- **第三方 API 日志边界与本地化部署路径**：我们明确指出，推理期“零原始训练病例留存”消除的是**历史训练集泄露与原病历库驻留风险**；若在真实医院/律所生产环境中将当前查询文本发送至外部第三方托管 API，仍须受制于外部 API 日志与数据合规约束（如 HIPAA / 医疗数据不出院规范）。得益于 RSME 经实证验证的**跨家族零权重可教性（`Fig. 3` & Q5）**，真实敏感场景可直接将脱敏编译的纯文本 Markdown 技能书（`0.24–1.40 MB`）部署至**院内/本地私有化开源权重冻结大模型**，实现端到端零外传、零第三方 API 日志留存。

### 5.2 Pre-Reveal Atomic `seal()` 防泄露屏障与盲测禁扫频红线
   - 全部真 LLM 实验（`v4_1`, `v4_2`, `v4_3`, `v4_4`, `v4_5` 7 臂消融）在读取测试/验证集金标之前，必须将全部预测通过临时文件 + `fsync` + `os.replace` 原子写入磁盘，重读并校验 SHA-256 摘要完成 `seal()` 后，才允许进入打分阶段。
   - `Gancao-EMR test`（5,000 例）在全研究周期内严格冻结；即使在 `v4_5` 诊断套件中，`Gancao-EMR (test 5K)` 也通过 `allow_alpha_sweep=False` 严格禁止任何 $\alpha$ 超参扫描（仅运行锁定 $\alpha=0.8$ 的只读基线对比与静态几何统计），一切 $\alpha$ 扫频严格限制在验证集/非锁定盲测集上。
   - Stage-4 LLM 端到端延迟测量采用**独立临时缓存 + `allow_legacy_cache_fallback=False` + 断言 `res.cached is False`**，确保 0 缓存命中污染。
   - 50 例中医临床审计采用**参考引导双盲协议（Reference-Guided Double-Blind Audit）**：10 医各 5 例均衡抽样 + 5 层裁判分歧分层 + 病例内 A/B 随机脱敏盲化，并配备 **Horvitz-Thompson 分层逆概率加权（IPW）总体无偏估计**与双医师重叠 IAA 自动评分脚本。
2. **配对统计显著性检验**：
   - **病例级**：同一批测试样本上执行 **5,000 次配对 Bootstrap 重抽样（`seed=42`）**，报告均值差 $\Delta$、95% 置信区间 `[CI_lo, CI_hi]` 与双侧检验 $p$ 值，并在同族多指标/多臂比较内应用 **Holm-Bonferroni 校正（$p_{\text{holm}}$）**。
   - **医生级稳健性（`Gancao-EMR` 10 医生）**：将每位医生作为一个独立聚簇，对 10 位医生的均值差枚举全部 $2^{10}=1,024$ 种符号翻转，计算**精确双侧符号翻转检验（Exact Sign-Flip Permutation Test）** $p$ 值。
   - **理法裁判防冗长偏差审计（OLS 控长度）**：为排除“输出更长导致裁判打高分”的混杂效应，在医生固定效应下，对预测证候/治法的**字符长度差与条目数差**做 OLS 回归控制，报告控长度后的净增益 $\Delta_{\text{OLS}}$ 与 $p_{\text{holm}}$。

---

## 六、一键复现命令清单（在仓库根目录执行）

```bash
# 1. 运行全部 60 项离线单元测试（零网络、零 API Key）
python -B -m pytest -q -p no:cacheprovider tests/test_v4_diagnostics.py tests/test_general_rsme.py tests/test_archskill_v4.py tests/test_archskill_v3.py tests/test_s3_1_controls.py

# 2. 五流 Zero-API 单调缩放与消融（含延迟基准与成长档案导出）
python -B scripts/run_scaling_v4_zero_api.py

# 3. 中医真 LLM 验证与同卡因果消融（Tier-1 + Gancao + PTM-Unique）
python -B scripts/run_scaling_v4_llm.py

# 4. 独立跨家族理法裁判 + 跨家族零权重可教性 + 纯卡文 0-Router 消融
python -B scripts/run_v4_judge_and_transfer.py
python -B scripts/run_v4_puretext_transfer.py

# 5. Gancao-EMR 规范测试集一次性盲测（5,000 离线 + 1,000 真 LLM + 1,000 跨家族裁判）
python -B scripts/run_v4_final_blind_test.py

# 6. 三大英文跨领域泛化 7 臂对照（FiNER-139 / EUR-LEX / DDXPlus）
python -B scripts/run_v4_generalization.py --benchmarks finer,eurlex,ddxplus

# 7. 审稿人高 ROI 诊断套件（Direct Ridge / 几何诊断 / 字节账本 / 3 种子无 Flush / 7 臂同卡 LLM 消融 / 50 例盲审导出）
python -B scripts/run_v4_cpu_diagnostics.py
python -B scripts/run_v4_multiseed_noflush.py
python -B scripts/run_v4_factorial_ablation.py --workers 32
python -B scripts/export_v4_clinical_audit_50.py

# 8. 重新生成全部 5 张 300-DPI 论文主图（PDF/PNG）与 LaTeX 三线表
python -B scripts/generate_v4_paper_artifacts.py
python -B scripts/generate_v4_diagnostic_artifacts.py
```
