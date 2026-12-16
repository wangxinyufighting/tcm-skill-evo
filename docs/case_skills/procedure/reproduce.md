# 重放引用式技能

[报告](README.md) · [协议](protocol.md) · [模型输出](answers.json) · [原样复用审计](audit.json) · [训练签名](lock.json) · [排名摘要](submitted.json) · [指标和区间](scores.json)

按[同文实验](../repeat/reproduce.md)复原此前的证据与对照。完整审计还需要此前[高阶匹配](../moments/reproduce.md)及同文实验的训练状态，两个复算说明的 `--restore` 可以从离线回放安装验证过的状态。使用仓库根目录，CPython 3.12，单线程 BLAS。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/learn_procedure.py --replay runs/exp/procedure_replay
python scripts/audit_procedure.py --replay runs/exp/procedure_replay --restore
python scripts/bench_procedure.py audit --replay runs/exp/procedure_replay
python scripts/bench_procedure.py predict
python scripts/bench_procedure.py commit
python scripts/eval_procedure.py
python scripts/plot_procedure.py
```

回放目录需要为空。原在线记录为 Magpie 免费 DeepSeek 的 41 次真实请求和 31 次复用。隐藏反馈因为没有病例和成绩，会跨划分复用内容相同的请求。离线回放按实际提示哈希精确匹配了全部 72 次，未向模型发请求。程序核对了八条阅读课程与六条同文课程，各两种反馈的病例、探测排名得分和历史目标。合计 200 个窗口。训练签名为 `bffab8800b7e0d10a317723ddcb742a724bb3b9f051dfaf732c97724335622aa`。[计分前提交](https://github.com/wangxinyufighting/tcm-skill-evo/commit/bb553a7)包含协议、程序、模型回复和 136 份排名摘要。完整排名、缓存和病例不在 Git 中。作图可用 `--font` 指定中文字体。

离线单测运行 `python -m pytest -q tests/test_case_procedure.py`。两条流均验证未揭晓标签替换后提示与提交不变、磁盘写入前不访问标签、禁止测试记录写入和查询自身、非法操作拒绝、隐藏反馈隔离以及请求中断后精确恢复。

在单独工作树重新在线学习时，保留已核验的历史对照，使用独立报告目录。以前的模型服务端版本可能发生变化。学习先验证免费标识，网络中断不会被计为零分。传输故障后重新执行学习命令即可续跑。

```powershell
$report = "runs/exp/procedure/new_report"
python scripts/learn_procedure.py
python scripts/bench_procedure.py lock --docs $report
python scripts/audit_procedure.py --replay runs/exp/procedure --docs $report
python scripts/bench_procedure.py predict --docs $report
python scripts/bench_procedure.py commit --docs $report
python scripts/eval_procedure.py --docs $report
python scripts/plot_procedure.py --docs $report
```
