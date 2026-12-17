# 核验二十项内的排序技能

快速核验只需要仓库和 Python 标准库。命令会验证来源、指纹、覆盖数、逐窗晋升、对照、均值和净命中关系。

```powershell
python scripts/check_case_reports.py
```

完整重放需要[上轮的源数据、缓存和输出](../reopen/reproduce.md)。本轮保存了 27 条去重的 DeepSeek 结构化回复，没有提交原始病例和逐例预测。原始运行通过 Magpie 检查模型免费状态，27 次真实请求及 21 次缓存命中，重放 48 次全部命中缓存。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pytest -q tests/test_case_within.py
python scripts/diagnose_within.py
python scripts/learn_within.py --prepare practice
python scripts/learn_within.py --prepare test
python scripts/learn_within.py --replay runs/exp/within_replay
python scripts/lock_within.py --replay runs/exp/within_replay --parent-run runs/exp/reopen_replay --restore
python scripts/bench_within.py
python scripts/eval_within.py
python scripts/retention_within.py
python scripts/plot_within.py
python scripts/confirm_within.py select --replay runs/exp/within_replay
python scripts/confirm_within.py submit
python scripts/confirm_within.py score
python scripts/check_case_reports.py
```

回放输出目录开始时须为空。前一阶段若为在线训练，省略 `--parent-run` 即可。若本轮的状态早已存在，可以省略 `--restore`。重放不向模型发送请求。重新在线学习时在独立副本运行无回放参数的 `learn_within.py` 和 `lock_within.py`，保存新的锁及后续提交。历史模型的回复和新的在线结果不可混用。

训练时的程序依次使用原来每窗开始时已经准入的父技能。当前病例只贡献查询特征。取训练前缀的共现计数时排除当前病例和非训练行。先提交预测再揭晓标签，遇到请求中断会从最后一份完整状态继续。重放重新生成所有训练阶段预测，检查 128 个窗口的输入、得分和父版本排名，逐项校验每个候选集合。测试时对已签名预测按行复算十项指标，并使用原作者函数复核选定版本的 SDPR 多参考结果。
