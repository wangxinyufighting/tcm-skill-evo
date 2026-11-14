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
