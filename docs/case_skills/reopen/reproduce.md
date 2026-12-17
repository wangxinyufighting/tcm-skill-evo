# 校验已发布结果

在仓库根目录运行。仅用 Python 标准库即可校验公开的代码摘要、学习锁、输入承诺、前轮对照、命中整数、分组均值、净换入和结论判据。

```powershell
python scripts/check_case_reports.py
```

## 复现整条流程

需要[上一轮的复现产物](../bridge/reproduce.md)，包括所有训练窗口、已恢复的状态、原文输入、SDPR 初稿、测试对照、辅助历史以及主任务特征数组。仓库保留了本轮 27 条去重的结构化模型回复和摘要，未发布历史病例明细、权重或本地缓存。用无网络单元测试可以先检验预测与揭晓的顺序、训练隔离、恢复一致性。本地应用了项目测试依赖并使用 CPython 3.12。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pytest -q tests/test_case_reopen.py
python scripts/reopen_auxiliary.py
python scripts/reopen_inputs.py
python scripts/learn_reopen.py --replay runs/exp/reopen_replay
python scripts/lock_reopen.py --replay runs/exp/reopen_replay --parent-run runs/exp/bridge_replay --restore
python scripts/diagnose_reopen.py
python scripts/bench_reopen.py
python scripts/eval_reopen.py
python scripts/followup_reopen.py
python scripts/plot_reopen.py
python scripts/check_case_reports.py
```

回放目录开始时须为空。若上轮在线运行的窗口仍在默认位置，省略 `--parent-run`。若状态已经存在，不需要再次 `--restore`。重放按实际请求摘要精确取回本轮回复，先重算所有训练窗和准入决策，逐条比较前一版在相同窗的起点排名，随后验证测试排名。作图可以用 `--font` 指定本地中文字体。

## 新的在线实验

新实验使用独立工作副本和独立输出目录，避免覆盖已提交的证据。先连接 Magpie 的免费 DeepSeek 模型。省略 `learn_reopen.py` 和 `lock_reopen.py` 的回放参数可调用模型并导出新锁。新模型回复可能改变后续提示和成绩，不能和旧锁混用。在线阶段只对已揭晓训练病例做技能归纳。本轮 16 条轨迹共用 27 次实际请求和 21 次缓存命中，复算则为 48 次缓存命中。
