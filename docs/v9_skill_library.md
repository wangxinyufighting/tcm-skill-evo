# skill-library-v9.3：开方技能库

据《v9 开方技能库：设计与编码指南（第 3 版）》实现。代码在 `src/tcmskill/skilllib/`，只新增，不导入 `knowledge_*`、`skillbook`、`skills`、`induce`、`govern`。

## 一例的循环（训练）

```text
检索（不调 LLM）：医案（只排除本例自身）、同文先例、候选技能卡（前 12 张 + 鉴别/并列相连的卡）、图谱候选证
→ 读题排序 1 次：关键表现、图谱症状、每张候选卡适用与否、临时思路（可为 0 条）、排序、输出张数（1–3）
→ 8 个位置分配，连同检索与读题结果写入 plans/<cid>.json（揭晓前落盘）
→ 8 次"按一条思路开一张方"，输出写入 rollouts/<cid>.json
→ 读取原方，给每个方案打分；交卷指标 F1@1 / F1@out / F1@3 只用各思路的首次执行
→ 复盘 1 次（开思考）：还原原方思路 → 对比得失 → 写卡 + 入库操作（新增 / 并入 / 修订 / 建立鉴别）
→ 三项程序校验（只针对学到的卡），不通过带着错误重试一次，仍不通过照存并打 needs_fix
→ 每张用到的卡（含种子卡）记一条战绩；病例入库；写 cases/<cid>.json；原子提交
每 organize.every 例：定期复习学到的卡（改写 / 存疑 / 保持；文本相近的卡组交 agent 判断归纳或不归纳）
```

**种子卡**（正文固定，不被改写、并入或归纳；照常排序、使用、记战绩）：

| id | 标题 | 何时进入候选 |
|---|---|---|
| S0 | 通用开方（沿用底座 cases 组提示词） | 每例必跑 |
| S1 | 以最相似医案为底加减 | 病例库非空 |
| S2 | 沿用先例 | 存在同文先例 |

学到的卡从 S3 起编号。

**8 个位置**：可用种子卡先占位 → 按排序依次放入适用的技能卡和临时思路（同一条思路只占一个位置）→ 仍有空位时按排序从第一名起轮流重复采样（温度 `resample_temperature`）。程序不比较思路之间的相似度。

## 命令

```bash
python scripts/make_block.py --list
python scripts/make_block.py --block 咳喘 --out data/blocks/咳喘.json

# 把 entitymapping.txt、relationmapping.txt、kg_final_two_hop.txt 放进 kb/tcm_kg/（其余文件加载器拒读）
python scripts/run_skill_library.py --llm mock --run_name sl_mock --set skilllib.n_stream=40
python scripts/run_skill_library.py --llm openai_compatible --run_name sl_kechuan --set skilllib.n_stream=20   # 冒烟
python scripts/run_skill_library.py --llm openai_compatible --run_name sl_kechuan --set skilllib.n_stream=200
python scripts/run_skill_library.py --llm openai_compatible --run_name sl_kechuan                             # 续跑到整块

python scripts/eval_skill_library.py --run_dir runs/sl_kechuan --split val
python scripts/eval_skill_library.py --run_dir runs/sl_kechuan --split final_test
python scripts/export_skill_review.py --run_dir runs/sl_kechuan --n 60 --out review/sl_kechuan
```

配置：`configs/default.yaml` + `configs/skilllib.yaml`（`--set skilllib.xxx=...` 覆盖）。消融：`skilllib.n_paths=4`、
`skilllib.review.see_rollouts=false`、`skilllib.kg.enabled=false`、`skilllib.review.use_herb_info=false`、
`skilllib.organize.enabled=false`、`skilllib.allow_drafts=false`。

## 冻结评测

| 组 | 做法 | 每例调用 |
|---|---|---|
| `full` | 读题排序，取排序前「输出张数」条思路各开一张方 | 2–4 |
| `seeds_only` | 同一流程，技能库里只有种子卡 | 2–4 |
| `no_skill` | 只按 S0 开一张方 | 1 |
| `resample3` | S0 在 `resample_temperature` 下采样 3 次 | 3 |
| `copy3` | 照抄前 3 个相似医案 | 0 |

配对 bootstrap：full 的 F1@1 − no_skill；full − seeds_only（F1@1、F1@out）；同张数对比（重采样、照抄取前 n 张，n = full 的输出张数）。

## run 目录

| 文件 | 内容 |
|---|---|
| `config.json`、`protocol.json` | 完整配置；协议名 `skill-library-v9.3`、块名与四个列表的哈希、图谱文件哈希、模型名、方法设置 |
| `state.json` | 游标、已处理病例、库版本、入库操作计数、复习记录 |
| `library.json`、`library.prev.json`、`snapshots/` | 技能库（含种子卡）、上一次提交的库、定期快照 |
| `plans/<cid>.json` | 揭晓前：检索、读题排序（含剔除项）、8 个位置 |
| `rollouts/<cid>.json` | 揭晓前：8 个方案 |
| `cases/<cid>.json` | 方案及得分、交卷指标、临时思路、复盘全文与校验、入库操作、战绩 |
| `stream_log.jsonl`、`organize_log.jsonl` | 曲线数据；复习明细 |
| `usage.json`、`usage_sessions.jsonl`、`*_calls.jsonl` | 调用量与费用（重复采样实例单列为 resample_k） |
| `report.md` | 曲线、库统计、实现说明 |

## 防泄漏（每条都有测试，见 `tests/test_skilllib_*.py`）

1. 读题排序与 8 次开方的提示词与当前病例自身的原方无关（反事实测试：换掉原方，提示词逐字不变；守卫测试：原方只在 8 个方案落盘之后才被读取）。更早病例（含同文先例）的原方可以出现。
2. 病例库检索只排除当前病例自身；当前病例在复盘完成后才入库。
3. val、dev_test、final_test 不入病例库、不产生技能、不更新战绩（块文件有重叠直接拒绝）。
4. 评分发生在 8 个方案全部落盘之后。
5. 图谱加载器只读三个白名单文件，拒读 `symPair-5.txt`、`herbPair-40.txt`、`train.txt`、`test.txt`、`kg_final_one_hop.txt`。

## 与指南不同、需要知道的地方

- 配置单独放在 `configs/skilllib.yaml`，mock 输出在运行时注册，没有改 `default.yaml` 和 `mock.py`：knowledge-evolution-v7 的协议对二者取哈希，改了会让旧 run 拒绝续跑和评测。
- 其余自行决定之处见 `skilllib/__init__.py` 的 `IMPLEMENTATION_NOTES`，每份 `report.md` 末尾都会列出。
