# skill-library-v9：开方技能库

据《v9 开方技能库：设计与编码指南（第 2 版）》实现。代码在 `src/tcmskill/skilllib/`，只新增，不导入 `knowledge_*`、`skillbook`、`skills`、`induce`、`govern`。

## 一例的循环（训练）

```text
检索（医案、技能、图谱候选证；不调 LLM）
→ 读题分路 1 次（关键表现、图谱症状、互不相同的证与治法假设、描述是否足以定治法）
→ 8 路分配，连同检索与读题结果写入 plans/<cid>.json（揭晓前落盘）
→ 8 路并发开方 8 次，输出写入 rollouts/<cid>.json
→ 读取原方，给每个方案打分（F1、soft F1、category F1、p/r/ndcg@5/10）
→ 复盘 1 次（开思考）：还原原方思路 → 对比得失 → 写卡 + 入库操作（新增 / 并入 / 修订 / 建立鉴别）
→ 三项程序校验，不通过带着错误重试一次，仍不通过照存并打 needs_fix
→ 更新战绩、病例入库，写 cases/<cid>.json，原子提交
每 organize.every 例：定期复习（改写或存疑；归纳总纲）
```

| 路 | 来源 |
|---|---|
| 1 自主 | 底座 cases 组提示词，只看医案 |
| 2 医案 | 以最相似医案为底加减（库空则改假设路） |
| 3–5 技能 | 治法互不相同（principle bigram Jaccard < 0.5）的前 3 条技能（不足改假设路） |
| 6–7 假设 | 读题给出的、未被技能路覆盖的证与治法假设；不够时要求"另一种思路" |
| 8 部署 | 前 5 条技能 + 相连的卡，自己决定跟随与否，1–3 张方；测试时就用它 |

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

配置：`configs/default.yaml` + `configs/skilllib.yaml`（`--set skilllib.xxx=...` 覆盖）。消融：`skilllib.n_paths=4|1`、
`skilllib.review.see_rollouts=false`、`skilllib.kg.enabled=false`、`skilllib.review.use_herb_info=false`、`skilllib.organize.enabled=false`。

## run 目录

| 文件 | 内容 |
|---|---|
| `config.json`、`protocol.json` | 完整配置；协议名、块名与四个列表的哈希、图谱文件哈希、模型名、方法设置 |
| `state.json` | 游标、已处理病例、库版本、入库操作计数、复习记录 |
| `library.json`、`library.prev.json`、`snapshots/` | 技能库、上一次提交的库、定期快照 |
| `plans/<cid>.json` | 揭晓前：检索、读题、8 路分配、部署路的技能 |
| `rollouts/<cid>.json` | 揭晓前：各路输出 |
| `cases/<cid>.json` | 各方案及得分、部署路全部方案、复盘全文与校验、入库操作、战绩 |
| `stream_log.jsonl`、`organize_log.jsonl` | 曲线数据；复习明细 |
| `usage.json`、`usage_sessions.jsonl`、`*_calls.jsonl` | 调用量与费用 |
| `report.md` | 曲线、库统计、实现说明 |

## 防泄漏（每条都有测试，见 `tests/test_skilllib_*.py`）

1. 读题分路与 8 路的提示词与当前病例原方无关（反事实测试：换掉原方，提示词逐字不变；守卫测试：原方只在各路输出落盘之后才被读取）。
2. 训练时检索排除本例及描述相同的病例，也排除来源中含这类病例的技能卡。
3. val、dev_test、final_test 不入病例库、不产生技能、不更新战绩（块文件有重叠直接拒绝）。
4. 评分发生在各路输出全部落盘之后。
5. 图谱加载器只读三个白名单文件，拒读 `symPair-5.txt`、`herbPair-40.txt`、`train.txt`、`test.txt`、`kg_final_one_hop.txt`。

## 与指南不同、需要知道的地方

- 配置单独放在 `configs/skilllib.yaml`，mock 输出在运行时注册，没有改 `default.yaml` 和 `mock.py`：knowledge-evolution-v7 的协议对二者取哈希，改了会让旧 run 拒绝续跑和评测。
- 其余自行决定之处见 `skilllib/__init__.py` 的 `IMPLEMENTATION_NOTES`，每份 `report.md` 末尾都会列出。
