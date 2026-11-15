# set-evolution-v8：实现说明

按《v8 更新策略与编码指南：不确定性感知的集合式开方 + 流内技能整理》实现。协议名 `set-evolution-v8`；新入口、新目录，不改 `evolve_knowledge.py`、旧 runs 和 `knowledge*.py`。

## 模块（`src/tcmskill/sets/`）

| 模块 | 内容 |
|---|---|
| `principle.py` | 治法构成（30 类，一味药属多类时平分）、类别集合、按类别组方（贪心）、按治法构成聚类（category F1 + 设施选址贪心，确定性）、分型组方 |
| `uncertainty.py` | 病例库（只收训练病例，入库前检查）、检索（可排除同描述）、先例类型、模糊度三种定义：dispersion（前 5 医案治法构成两两 category F1 的加权平均取 1 −）、sim（1 − C1 相似度）、margin（1 − C1 与 C2 相似度差） |
| `candidates.py` | G0 主方（底座 cases 组提示 + 可选医案旁标注治法类别集合 + 可选技能文档；不标注、无技能时与底座提示逐字相同，走缓存）；G1 先例；G2 分型组方（前 20 医案聚成至多 3 型，程序组方，类别附件里的分型一起按医案支持度排序）；G3 独立温度采样；基线"一次列 K 种治法"；统一的有序集合 `assemble` |
| `policy.py` | K(x)：自适应（u 的两个阈值）、平均分配（按病例 ID 哈希）、永远 K；阈值网格拟合（预算 ±0.05 内 F1@K 最高）；备选来源：有先例 → G1，否则 → G2 |
| `ledger.py` | 按"文档@版本"记账；配对抽样（病例 ID + 种子确定）；ΔF1、ΔF1@K、Δcategory F1 及 95% CI；止损 |
| `curator.py` | 技能库版本管理（原地修订、保留历史、可退回）；程序统计表与结构化附件（分型构成、核心药组、描述线索、各生成器得分）；整理者调用（开思考）；三项校验 |
| `stream.py` | 先预测后揭晓的主循环；计划和生成结果先落盘；`state.json` 单点原子提交；续跑 |

评分与指标复用 `foundation/judge.py`（F1、P、R、soft F1、category F1、p/r/nDCG@5/10、多方合并排序 `merged_ranking`）。诊断脚本里原有的治法构成、按类别组方、合并排序已抽到上述模块，`diagnose_principle.py`、`diagnose_hypotheses.py` 改为调用（输出逐字不变，已核对）。

## 入口

```bash
# M0（不调 API）：test 前 500 作开发集，主方取 eval_foundation 的 cases 组，噪声组取 diagnose_hypotheses multi 的 3 次采样
python scripts/eval_sets.py m0 --main_dir runs/foundation_test500 --noise_dir runs/hyp_diag --out runs/sets_m0
# M1（val，静态版本，约 500 × 6 = 3000 次调用：G0 两种、3 次采样、一次列 3 种治法）
python scripts/eval_sets.py run --split val --n 500 --out runs/sets_m1_val --set llm.workers=8
# M2（数据流；先用 mock 估费用）
python scripts/evolve_sets.py --run runs/sets_v8_mock --llm mock --n_stream 2000
python scripts/evolve_sets.py --run runs/sets_v8_s2000 --n_stream 2000 --set llm.workers=8
# 最终测试：冻结的技能库、未碰过的测试病例
python scripts/eval_sets.py run --split test --skip 500 --n 2000 --skills runs/sets_v8_s2000 --out runs/sets_test --set llm.workers=8
```

- `evolve_sets.py --opt key=value` 覆盖默认值（`stream.py` 的 `DEFAULTS`），例如 `--opt stop_loss=false`（消融）、`--opt warm_start=true`（全量病例库热启动）、`--opt exclude_same_text=false`、`--opt annotate=false`。
- 同一 `--run` 重跑即续跑；设置与 `protocol.json` 不一致时拒绝。
- 2000 例的 mock 估算费用约 $1.7（mock 的整理者输出很短，真实开思考会更贵）；平均输出 1.52 个方。

## 报告

- `eval_sets.py`：首行 P1 / P2 / P3 判定（阈值预先写死）；按预算 1、1.5、2.0、3 分组的 F1@K、category F1@K、平均输出方数、各子集；同预算的重采样行固定在表里；单方与合并排序的 p/r/nDCG 分列；分型覆盖率；把握度曲线；预算不一致默认拒绝比较（`--allow_budget_mismatch` 放行并标注）。M0 另报三种模糊度与多输出增益的 Spearman 及高低 20% 的增益、多次采样投票的 F1@1；run 另报医案旁标注治法（和技能）对主方的影响。
- 自适应分配在评测集上用 2 折交叉拟合阈值（一折拟合、另一折使用）。
- `evolve_sets.py`：两条累计曲线（同一批抽样病例上"病例库 + 技能"与"只有病例库"）、F1@1、F1@K、平均方数、照抄 C1、活跃文档数、费用；账本各版本；`curation_log.jsonl` 记录每次整理的统计表、动作、校验结果。

## 第 7 节待确认选择的默认值

1. 止损：开（`stop_loss=false` 做消融）。
2. 主实验：真实流式（病例库从空开始）；`warm_start=true` 只用于快速验证。
3. K ≤ 3，预算 1.5 和 2.0；数据流默认预算 1.5。
4. 单例记录：只由程序生成（每个候选的得分、最接近原方的来源、原方类别集合、描述），不调 LLM。

## 选最简单实现的地方（指南未规定）

- **练习时排除同描述病例**（6.3 第 2 条，默认开）：开启时数据流里先例类型恒为 none，G1 只作为"相似医案"出现，"何时照抄"的统计表里也就没有同描述先例。若希望在数据流里学到照抄规则，需 `--opt exclude_same_text=false`（数据流中过去揭晓的同描述病例本来就是合法信息）。这一条与指南第 2 节"有先例时照抄是第一条技能"有张力，请确认。
- 整理者动作只有保留、改写、删除，没有"合并"（每个 cat 一份文档，合并对象不明确）。
- 无技能的曲线只在抽样病例上算（`curve_p=0.1`），其余病例不生成无技能主方，以控制费用（总调用约为底座的 1 + 0.25 × 有技能比例 + 0.1 倍，另加整理者调用）。
- 数据流内的 K 阈值在每批之后用全部已揭晓记录重拟合（满 100 例之前用平均分配）。
- 消融里除止损、标注、热启动外（无账本、无聚合、无治法标签、LLM 执行治法）尚未实现，留到 M3。
