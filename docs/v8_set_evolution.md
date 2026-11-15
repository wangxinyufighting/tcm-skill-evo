# set-evolution-v8 第 2 版：实现说明

按《v8 更新策略与编码指南》第 2 版实现：推理主体回到 agent（内在知识 + 病例库 + 技能 + 外部知识），程序化方法降为工具和基线，外部知识按需查询并进账本，判定线在 agent 的真实结果上判。第 1 版的离线 M0 判定、模糊度分配、G0–G3 生成器已删除（`uncertainty.py`、`policy.py`、`candidates.py`）。新入口、新目录；`knowledge*.py`、`evolve_knowledge.py`、旧 runs 均未改动。

## 模块（`src/tcmskill/sets/`）

| 模块 | 内容 |
|---|---|
| `principle.py` | 治法构成（30 类，一味药属多类时平分）、类别集合、按治法构成聚类、按类别组方 |
| `resources.py` | 病例库 `CaseLibrary`（只收训练病例；练习时可排除同描述）、相似病例分型统计、`Knowledge` 查询（按治法取候选药、药物知识、药症关系、方剂与证治知识）、`FormulaKG` 知识图谱加载 |
| `agent.py` | 起草（辨证、治法、主方、自评把握、要几个备选、查询请求）→ 有查询时系统取回结果再定稿 → 要备选时单独一次调用给不同治法的备选；单例心得提示；统一的候选集合 |
| `ledger.py` | 记账单位：技能文档@版本，或知识资源 `res:名称`；配对抽样、ΔF1 / ΔF1@K / Δcategory F1 及 95% CI；止损 |
| `curator.py` | 技能库版本管理（含合并去向）；统计材料（通用、输出策略与知识使用、各类别）；agent 自己整理（开思考）；三项校验 |
| `stream.py` | 先预测后揭晓；计划与生成先落盘；单例心得；整理触发；止损；`state.json` 单点原子提交 |
| `baselines_sets.py` | 底座单方、重采样、照抄前 K、程序分型组方、未学习的一次列 K 种治法；平均分配 |

## 资源开关（每项进协议签名，`--opt res_<名称>=true|false`）

| 名称 | 内容 | 默认 |
|---|---|---|
| `case_types` | 相似病例分型统计（备选时提供） | 开 |
| `principle_herbs` | 按治法取候选药（查询类型 `principle`） | 开 |
| `herb_knowledge` | herb_category 功效主治原文（查询类型 `herb`） | 开 |
| `symptom_relations` | PTM 药症关系表（查询类型 `symptom`，不整表注入） | 开 |
| `formula_kg` | 方剂与证治知识图谱（查询类型 `formula`） | 关；给 `kg_dir` 后才能开 |
| `lookup` | 按需查证这一步（关掉后不提供任何查询） | 开 |

## 入口

```bash
# M1：未学习的 agent 在 val 上跑全套指标、基线和资源消融
python scripts/eval_sets.py --split val --n 500 --out runs/sets2_m1_val --set llm.workers=8 \
  --ablate case_types,principle_herbs,herb_knowledge,symptom_relations,lookup
# M2：学习循环试跑
python scripts/evolve_sets.py --run runs/sets2_s2000 --n_stream 2000 --set llm.workers=8
# 加知识图谱
python scripts/evolve_sets.py --run runs/sets2_kg --n_stream 2000 --opt kg_dir=data/external/tcm_kg --opt res_formula_kg=true
# 最终测试：冻结技能库、未碰过的测试病例
python scripts/eval_sets.py --split test --skip 500 --n 2000 --skills runs/sets2_s2000 --out runs/sets2_test --set llm.workers=8
```

- 先用 `--llm mock` 跑通并估费。mock 下 1000 例数据流约 $3.0（底座 cases 组 1000 例约 $0.59）；mock 的 agent 每例都查询、都要备选，这是上限。
- `eval_sets.py` 中 agent 每例都给 K−1 个备选（同预算比较需要），同时记录它自己要的个数：自主分配只取它要的个数，平均分配（同预算）和永远 K 个从同一组候选里截取；重采样等基线也用同一分配。

## 报告

- `eval_sets.py` 首行：P1、P2、P3 判定（阈值预先写死）；按"1 个 / agent 自主 / 平均分配 / 永远 K 个"分组的 F1@1 或 F1@K、category F1、每例调用数、各子集；分型覆盖率；单方与合并排序的 p/r/nDCG@5/10 分列；把握度曲线（agent 自评把握从高到低，底座按同一顺序作对照）；资源消融表；费用。程序基线标"基线，非上限"，F1@K 标"不可部署"。
- `evolve_sets.py` 首行：P0（同一批抽样病例上有技能 − 无技能的配对 ΔF1@1 及 CI）；两条累计曲线、平均方数、每例调用；技能文档账本与知识资源账本；查询统计。`curation_log.jsonl` 记录每次整理的统计材料、动作、校验结果；`records/` 里有逐例候选、治法说明、查询与结果、单例心得。

## 指南第 7 节待确认项的默认值

1. **外部知识**：项目里的 `tcm_kg` 可作方剂与证治来源，放到 `data/external/tcm_kg/`，用 `kg_dir` 开启。只读 `entitymapping.txt`、`relationmapping.txt`、`kg_final_*.txt`（优先 two_hop），只用 症状 / 证候 / 治法 / 主治 / 中药 / 功能 六种关系；`herbPair-*`、`symPair-*`（处方共现表）和 `train.txt` / `test.txt`（另一数据集的处方）一律不读，目录里若有名为 `kg_final_*` 的共现文件会直接报错（6.3-4，有单元测试）。注意它来自另一个数据集（360 症状、753 味药），实体名与 PTM 不完全一致。
2. 止损：默认开，只作用于技能文档；知识资源只记账、不自动关闭。
3. K ≤ 3。
4. 按需查证：默认开（`res_lookup`），由 M1 的资源消融决定是否保留。

## 选最简单实现的地方（指南未规定）

- 练习时排除同描述病例：仍按 6.3-2 默认开启。开启时数据流里先例类型恒为 none，"何时照抄"学不到；需要时 `--opt exclude_same_text=false`。
- 账本配对的"不提供它"只重做主方，ΔF1@K 用原来的备选配新主方算。
- 单例心得每例一次调用（非思考）；整理时取该文档相关的最近 20 条。
- 拆分不单独实现，由"分型清单"小节承担；合并只在类别文档之间，被并入的文档记 `alias`，之后该类别病例用目标文档。
- 无技能曲线只在已有技能文档的抽样病例上算（`curve_p=0.1`）。
- 新代码约 1700 行，略超指南 1500 行的目标。
