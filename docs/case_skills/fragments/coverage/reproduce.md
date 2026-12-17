# 词表补全实验复算

本阶段继承[片段实验的训练和测试材料](../reproduce.md)。从没有数据的检出目录可直接运行 `python scripts/check_case_reports.py`，它只核对已提交摘要和代码指纹。离线单元测试使用合成病例。

```powershell
python -m pytest -q tests/test_case_coverage.py
python scripts/check_case_reports.py
```

## 重建统计和学习轨迹

要重放下列步骤，须先按[上轮说明](../reproduce.md)恢复先前训练和预测。训练流的逐窗排名在 `runs/exp/fragments/<划分>/shown/rollouts/` 下。如果上轮使用了其他回放目录，可将上轮的 `shown` 完整目录放入对应位置。默认本地缓存及 PTM 原文均不入 Git。以下命令使用已发布的模型回答。回放目录须为空，保留已提交的锁、回答及测试摘要做一致性核对。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/audit_fragment_tail.py
python scripts/recover_fragment_vocab.py
python scripts/project_fragment_vocab.py
python scripts/coverage_inputs.py practice
python scripts/coverage_inputs.py test
python scripts/learn_coverage.py --replay runs/exp/coverage_replay
python scripts/lock_coverage.py --replay runs/exp/coverage_replay
python scripts/bench_coverage.py
python scripts/eval_coverage.py
python scripts/changes_coverage.py
python scripts/sensitivity_coverage.py
python scripts/plot_coverage.py
python scripts/check_case_reports.py
```

绘图脚本可用 `--font` 指定中文字体。敏感性检查还需要原有 SDPR 和扩展训练的基线预测文件。

`recover_fragment_vocab.py` 在恢复标签前会保存同一套二十项初猜和所有训练行的输入计划。原有共同初猜里有一个名字不在原生词表中，按词表顺序补足一项。初猜不参与技能排名或选优。之后只在具有原始训练组且通过旧标签签名检查的记录上取回缺列。所有文件校验时使用规范化换行。

## 在线学习和复核

实际在线学习运行的是不带 `--replay` 的 `learn_coverage.py`，随后用不带回放参数的 `lock_coverage.py` 导出结构化模型回答和学习锁。线上重跑可能改变模型输出，须保留各自独立的产物。模型通过本地 Magpie 的免费标志检查，使用冻结的 `workbuddy-ai/deepseek-v4.1-flash`。程序共请求 24 次，缓存复用 18 次，回放 42 次均未联网。

初次训练后规范化了输入脚本的一处导入排版。语法树校验确认逻辑一致，独立目录重建了 14 份输入，所有数值数组摘要和查询计划均与排版前完全一致。随后离线重放 112 个窗口及 65,602 次训练预测，逐窗检查起点等于上轮当时的排名。测试的 119 组排名在提交 `816e986` 时已经冻结，计分时核对预测摘要后再读取本轮参考标签。
