# v8 第 1、2 步：先修底座，先量信号

代码在 `src/tcmskill/foundation/`（子包）和两个新脚本里；`knowledge*.py`、`mock.py`、`llm.py` 等既有模块一行未改。
既有训练与 `eval_working_skills.py` 会校验这些文件（以及 `src/tcmskill/*.py` 的清单）的哈希，放进子包可以保证旧运行目录照常续跑和评测。

## 第 1 步：底座四组对比（`scripts/eval_foundation.py`）

| 改动 | v7 | v8 底座 |
|---|---|---|
| 医案记忆 | 只用已揭晓的练习病例，并排除描述相同的病例 | 全部训练集（同 CaseRAG all_train），只排除病例自己 |
| 知识包 | relation / syndrome / herb / case 证据条目轮流拼接，JSON 原样塞进提示 | 候选药表：病例中未被否定的症状 → 药–症关系 → 每味药覆盖几个症状，按覆盖数 ↓、覆盖字数 ↓、训练频次 ↓ 排序，默认前 30 味，只保留词表内药名 |
| 生成格式 | 每味药必须给 reason / case_quotes / evidence_ids | `{"analysis": "...", "herbs": [...]}`，不要求引用 |
| 核查 | 生成时的引用有效率 | 事后评分：KnowledgeJudge 的症状覆盖率、有据用药比例、配伍风险；处方落在药表 / 医案内的比例；材料对原方的覆盖（诊断用） |

四组（同一中性提示词，只改材料）：`zeroshot`（只有原文）、`empty`（多一个空的候选药表栏）、`table`（候选药表）、`table_cases`（候选药表 + 全训练集前 5 医案）。可选第五组 `cases`（只有医案，≈ CaseRAG），用来拆开两种材料各自的贡献。

```bash
export DEEPSEEK_API_KEY=...
# 先不花钱看流程（mock 分数无意义）
python scripts/eval_foundation.py --out runs/foundation_mock --llm mock --n 20
# 正式：test 前 500 例（与此前 test500 同一批，res.select("test", 500)）
python scripts/eval_foundation.py --out runs/foundation_test500 --set llm.workers=8
# 追加只用医案的一组
python scripts/eval_foundation.py --out runs/foundation_test500 --arms cases --set llm.workers=8
```

- 默认关思考（与训练中开方一致），`--thinking` 打开；`--table_k`、`--case_k` 调材料大小。
- 输出：`report.md`（各子集 F1、P/R、味数、处方在表内 / 医案内、照抄 C1 比例、配对 bootstrap）、`metrics.json`、每组 `preds_<arm>.json`（逐例输出、分数和一个示例提示）、`materials.json`（每例的药表与医案）。
- 同一 `--out` 重跑会直接读已完成的组；设置或材料变了会重跑该组（已付费请求走缓存）。
- 判断：`table_cases` 应回到约 0.39（实验记录里 CaseRAG 全训练集 k5 为 0.388–0.394）。到了再做技能。

### 不调 API 已经能看到的材料质量（test500）

| 候选药表前 k 味 | 平均味数 | 覆盖原方的比例 | 表内药是原方的比例 |
|---|---|---|---|
| 10 | 7.3 | 0.125 | 0.109 |
| 30（默认） | 17.1 | 0.191 | 0.076 |
| 全部 | 41.6 | 0.217 | 0.055 |

- 10.2% 的病例一个症状都匹配不上，药表为空。
- 前 5 个相似医案的药合在一起覆盖原方 0.629。
- 也就是说，PTM 的药–症关系表即使不截断也只覆盖原方约 22% 的药，候选药表能提供的增益预计有限；底座能否回到 0.39 主要取决于全量医案。`table` − `empty` 和 `table_cases` − `cases` 两个对比会直接给出答案。

## 第 2 步：先量信号（`scripts/measure_signal.py`）

只读已有运行的 `steps/step_*.json`，不调 API：

```bash
python scripts/measure_signal.py runs/knowledge_v7_auditfix64 runs/knowledge_v7_auditfix_n500_seed42 \
  --out reports/signal_v7.md
```

报告每个运行的：

- 各视角平均 F1，并拆成普通候选（`/base`）与用了工作技能的探索候选（`/explore`）；
- k 选 1 上限（每例事后挑最好的候选）、上限 − 平均（带 95% CI）、上限 − 最好的单一视角；
- 全 0 病例占比（所有候选 F1 都是 0）、所有候选处方完全相同的占比；
- 优劣对数量、来源（F1 差 / 知识同分比较）、两方处方只差一味药的占比（按来源分开）、对称差分布。

**判断**：上限 − 平均 < 0.05（`--threshold`）→ 这组候选没有可学内容，应先改候选的生成方式（比如底座、温度、材料差异），而不是继续调技能学习。

旧 steps 没有保存优劣对时，按 F1 差 ≥ `--min_gap` 重算，只用于计数。

## 还没做的（下一步）

底座通过后，再把 `FoundationRetriever` / `FoundationPolicy` 接入 `KnowledgeEvolver`（需要新的协议版本和新运行目录）。为了不破坏旧运行的哈希校验，这一步留到第 1 步结果出来后再改。

## 第 1、2 步结果（test500，2026-11-14）与之后的调整

- `cases`（只给全量医案）0.430，是最好的底座；候选药表放进提示词有害（`table − empty` −0.035，`table_cases − cases` −0.034，均 p<0.001）。
- 加药表后"症状覆盖 / 有据用药"上升而 F1 下降：药–症知识指标与 F1 方向相反。
- v7 的 steps：平均 0.158、上限 0.261（低于零样本 0.252），信号主要来自底座缺陷，不能用来判断新底座。

于是：

1. **知识库退出生成和奖励**：底座只给全量医案；评分只用 F1、soft F1（同功效类别半分）、治法级 category F1（`foundation/judge.py`，功效类别分布重合）；优劣对只按 F1 差，没有知识同分比较。旧的 v7 流程若还要跑，加 `--set knowledge.knowledge_tiebreak=false`（没有改 `configs/default.yaml` 的默认值，以免旧运行续跑时协议不一致）。
2. **新底座上换候选再量信号**：`scripts/signal_strategies.py`。
3. **噪声对照**：同一策略（free）以温度 0.7 独立采样 4 次。每次采样用单独的缓存库，提示词完全相同，断点续跑不会重复付费。
4. **按结果分岔**：报告第一行给出判定。

## 第 3 步：策略候选 vs 噪声底噪（`scripts/signal_strategies.py`）

| 候选 | 内容 | API |
|---|---|---|
| copy | 照抄最相似医案 C1 | 不调 |
| vote | 前 5 医案按相似度加权投票，味数取医案味数的加权平均 | 不调 |
| free | LLM 看医案自由开方（与底座 `cases` 组同一提示词，温度 0） | 调 |
| select | LLM 选方加减，处方 = 底方 − remove + add（第 2 阶段的提示词） | 调 |
| free_s0..s3 | 噪声组：free 以温度 0.7 独立采样 4 次 | 调 |

```bash
python scripts/signal_strategies.py --out runs/signal_v8_mock --llm mock --n 40          # 流程检查
python scripts/signal_strategies.py --out runs/signal_v8_train500 --set llm.workers=8      # 训练集前 500 例（之后学技能的分布）
python scripts/signal_strategies.py --out runs/signal_v8_val500 --split val --set llm.workers=8   # 可选：与测试同分布
python scripts/measure_signal.py runs/signal_v8_train500/strategies runs/signal_v8_train500/noise
```

- 医案记忆为全部训练集，只排除病例自己，所以训练病例同描述的兄弟病例仍可被检索到，与测试时一致。
- 判定：**无先例**子集上，策略组的"上限−平均"减噪声组的"上限−平均" ≥ `--margin`（默认 0.03）→ 通过。报告同时给配对 bootstrap 的 95% CI。
- 报告还包括：各子集、各策略的 F1 / soft F1 / category F1；事后最好策略的分布；按 PTM 20 个病证类别（cat）的各策略 F1 与两组上限−平均（"先统计"那一半，通过后用于"后总结"）；soft F1、category F1 与 F1 的同向性检查。
- 输出 `strategies/steps/`、`noise/steps/`，格式与训练运行一致，`measure_signal.py` 可直接读。
- 费用：free、select 和 4 次噪声采样共 6 × n 次请求，约为底座单组的 6 倍（底座五组 500 例共 $0.63，按此估算 500 例约 $0.8）。

## 第 3 步补充：不花 API 的两个确认（`scripts/analyze_signal.py`）

读 `signal_strategies.py` 的输出目录，不调 API：

```bash
python scripts/analyze_signal.py runs/signal_v8_train500            # 生成 analysis.md / analysis.json
python scripts/analyze_signal.py runs/signal_v8_train500 --copy_sim 0.9 --folds 5 --repeats 20
```

1. **上限对上限**：每例 max(策略组) − max(噪声组)，配对 bootstrap 的 95% CI；判定仍以无先例子集 ≥ 0.03 为准，并注明 CI 下限是否也过阈值。"上限−平均"会被 copy / vote 较低的平均水平撑大，这里改为直接比两组能达到的上限。
2. **交叉验证的策略选择器**：特征只用事前可知的量（C1 相似度、C1 与 C2 的相似度差、是否并列、病证类别 cat 独热、描述长度取对数，另加 C1 的味数——v4 学到的照抄规则用过它）。两种学习器：逐策略回归 F1 后取最大（梯度提升树），多分类预测最好策略（逻辑回归）。按描述分组 K 折（同描述不跨折），重复多次取平均。对照：全用 free、照抄规则（C1 相似度 ≥ 0.9 且无并列 → copy，否则 free）、各单一策略、事后上限；配对 bootstrap 给选择器 − free、选择器 − 照抄规则 + free。
3. 读法：上限对上限通过只说明策略之间的差异超过采样噪声；选择器显著好于"照抄规则 + free"，才说明这些差异事前可利用。

## 动手前的两个诊断：治法（`scripts/diagnose_principle.py`）

功效类别来自 PTM herb_category（30 类）；每味药 1 份权重平分到它的类别上，治法级 category F1 = 2·Σmin / (Σ预测 + Σ原方)。

```bash
# 1. 治法可预测性（不调 API）：训练集上拟合，val 选 Ridge alpha，test500 上与底座实际处方的 category F1 比
python scripts/diagnose_principle.py predict --foundation_dir runs/foundation_test500 --out runs/principle_diag
# 2. 治法神谕（约 500 次调用；base 与 eval_foundation 的 cases 组提示相同，走缓存不重复付费）
python scripts/diagnose_principle.py oracle --out runs/principle_diag --set llm.workers=8
# 可选：再加"预测的治法"作提示（可部署版本，再 500 次）
python scripts/diagnose_principle.py oracle --out runs/principle_diag --arms base,oracle,predicted --set llm.workers=8
```

- predict 的预测器：训练集平均构成（prior）、C1 的构成、kNN5 / kNN20 相似度加权平均、Ridge（字符 1–3 元 TF-IDF → 30 维构成）。每个还给一行"味数换成原方"的诊断，区分构成比例和味数各自预测得如何。参照是底座各组（cases / zeroshot / table_cases）实际开出的处方的 category F1，并给配对 bootstrap。
- 注意：category F1 的底很高，常数预测（训练集平均构成）在 test 前 60 例上已有约 0.40，所以 0.52 的意义要对照 prior 来读。
- oracle：底座 cases 组提示 + 一栏【治法提示】（原方各功效类别约几味）。报告药物 F1、category F1（检查是否按提示开方）、soft F1、味数，以及 oracle − base 的配对 bootstrap；无先例子集上 Δ ≥ 0.03 且 CI 下限 > 0 判为"判对治法有用"。

## 治法多假设的三个诊断（`scripts/diagnose_hypotheses.py`）+ 排序指标

所有底座脚本的评分新增 **p@N / r@N / nDCG@N（N=5、10）**，按处方中的药物顺序计算（`foundation/judge.py: rank_metrics`）。`eval_foundation.py` 复用已保存的输出时按当前代码重新评分，所以对 `runs/foundation_test500` 重跑一次（不花钱）就能得到新指标。

```bash
python scripts/diagnose_hypotheses.py leak --out runs/hyp_diag --foundation_dir runs/foundation_test500       # 不调 API
python scripts/diagnose_hypotheses.py coverage --out runs/hyp_diag --foundation_dir runs/foundation_test500   # 不调 API
python scripts/diagnose_hypotheses.py multi --out runs/hyp_diag --set llm.workers=8                           # 约 2000 次调用
```

1. **leak**：给定原方功效类别构成，贪心地按类别从前 K 个医案取高频药组方（可用全训练集频次兜底），看药物 F1。对照：只知道味数（前 20 医案高频药取原方味数）、照抄 C1、底座实际处方；另给两种提示粒度（取整到 0.5 = 治法神谕实际用的；只给主要类别集合、不给味数）。
2. **coverage**：前 K（1、3、5）个医案各自的构成中最接近原方的 category F1，以及同样做法的药物 F1；参照：训练集平均构成（常数）、底座实际处方。
3. **multi**：一次调用让 LLM 给出 3 个不同的辨证 / 治法假设各开一方；对照同一底座提示在温度 0.7 下采样 3 次（单独缓存）、照抄前 3 医案、底座单方。报 F1@1、F1@3、3 方平均、category F1@1/@3、soft F1@3，以及 3 方合并排序（出现次数 ↓、最好位置 ↑）后的 p/r/nDCG@5/10；配对 bootstrap；无先例子集上 F1@3 比噪声组高 ≥ 0.03 判为成立。调用数：多假设 500 + 噪声 1500（底座单方走缓存）。

### test500 上不调 API 的结果

leak（药物 F1）：

| 方法 | 全部 | 去重 | 无先例 |
|---|---|---|---|
| 按类别组方：前 20 医案 + 全训练集兜底 | 0.655 | 0.602 | 0.624 |
| 同上，提示取整到 0.5 | 0.644 | 0.589 | 0.611 |
| **只用全训练集频次（不看描述、不看医案）** | **0.477** | 0.469 | 0.480 |
| 同上，提示取整到 0.5 | 0.462 | 0.453 | 0.462 |
| 只给主要类别集合：前 20 医案 + 兜底 | 0.444 | 0.405 | 0.419 |
| 只给主要类别集合：只用全训练集频次 | 0.281 | 0.275 | 0.287 |
| 对照：只知道味数，前 20 医案高频药 | 0.373 | 0.324 | 0.342 |
| 对照：照抄 C1 | 0.378 | 0.259 | 0.284 |
| 参照：底座 cases 组（eval_foundation） | 0.430 | 0.339 | 0.363 |

- **带味数的类别构成泄漏严重**：不看描述和医案，只凭构成从全训练集取药就有 0.477，已超过底座 0.430。30 类、每味药按类别平分权重，构成里的小数几乎能反推出具体是哪味药。因此带味数的治法神谕（`diagnose_principle.py oracle` 默认的 `--hint_level counts`）主要测到的是泄漏，不能回答"判对治法有没有用"。
- 只给主要类别集合时，不看医案只有 0.281（≈ 零样本 0.252），泄漏小得多；配合前 20 医案 0.444。治法神谕应改用 `--hint_level set`。
- 前 20 个医案的药合在一起覆盖原方 82%（前 5 个 63%），药大多在医案里，难点是选。

coverage（category F1；训练集平均构成的常数预测为 0.373）：

| | 全部 | 去重 | 无先例 |
|---|---|---|---|
| C1 | 0.526 | 0.436 | 0.454 |
| 前 3 中最好 | 0.636 | 0.557 | 0.575 |
| 前 5 中最好 | 0.670 | 0.597 | 0.610 |
| 药物 F1：C1 / 前 3 最好 / 前 5 最好 | 0.378 / 0.476 / 0.512 | 0.259 / 0.362 / 0.403 | 0.284 / 0.388 / 0.426 |

前 3 中最接近原方治法的是 C1 的只占 54%（270/500），C2、C3 各约 22%–24%。
