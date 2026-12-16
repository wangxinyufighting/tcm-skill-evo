# 复算同文异方实验

[结果](README.md) · [协议](protocol.md) · [学习签名](lock.json) · [模型回复](answers.json) · [窗口审计](audit.json) · [排名签名](submitted.json) · [指标](scores.json)

沿用[联合匹配实验](../moments/reproduce.md)的原始划分、前缀、全量历史、证据与同一张排名。只对五个 HBA-Net 划分与 SDPR 做补充练习。输入准备借用已经完成的历史学习，单独保存练习名单、提交、揭晓摘要和反事实证据。复算在仓库根目录执行，使用 CPython 3.12，单线程 BLAS。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/repeat_cases.py
python scripts/repeat_inputs.py
python scripts/learn_repeat.py --replay runs/exp/repeat_replay
python scripts/audit_repeat.py --replay runs/exp/repeat_replay --restore
python scripts/bench_repeat.py audit --replay runs/exp/repeat_replay
python scripts/bench_repeat.py predict
python scripts/bench_repeat.py commit
python scripts/eval_repeat.py
```

回放目录开始时应为空。24 次提示匹配重放，零网络调用。原在线实验是 14 次真实请求和 10 次缓存命中。完整反馈和隐藏反馈同一门槛，隐藏回复在相同输入时跨组复用。每组 6 个训练窗口、2 次反思。回放签名为 `a29aaa7a773b1485462c89288c232b01970bd26f3759a2b651714ff0536f61e7`。`--restore` 只写入不冲突的已核验状态，便于后续评估。原实验[协议、程序和 138 份排名摘要](https://github.com/wangxinyufighting/tcm-skill-evo/commit/466e51c)在计分前已推送。排名与完整数据保留于本地忽略目录。

离线测试使用 `python -m pytest -q tests/test_case_repeat.py`。覆盖按主治和整套标签留出、移除同文病例的数值等价性、未见主治不受影响、提示和计划的真值不变性、先写盘再揭晓、排除非训练样本和自身、拒绝非法提案及中断后精确恢复。

重新在线学习使用独立工作树，准备好相同前置数据与上述两次输入准备。通过本机 Magpie 确认免费模型后才启动。新输出可能与旧签名不同，建议保存在独立的报告目录。

```powershell
$report = "runs/exp/repeat/new_report"
python scripts/learn_repeat.py
python scripts/bench_repeat.py lock --docs $report
python scripts/audit_repeat.py --replay runs/exp/repeat --docs $report
python scripts/bench_repeat.py predict --docs $report
python scripts/bench_repeat.py commit --docs $report
python scripts/eval_repeat.py --docs $report
```
