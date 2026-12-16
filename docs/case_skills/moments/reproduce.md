# 从原始运行复算联合证据实验

[主要结果](README.md) · [计分前方案](protocol.md) · [模型输出](answers.json) · [学习锁](lock.json) · [分支和排名摘要](submitted.json) · [窗口审计](audit.json) · [精确计分](scores.json)

先按[上一轮复算说明](../compositions/reproduce.md)准备好八个划分的历史训练前缀、起始证据、测试输入和已提交的对照排名。本次在相同数据上更换统计工具和技能接口。原始病例、完整排名、密钥与运行缓存不在 Git 中。训练与评测命令从仓库根目录执行，原运行使用 CPython 3.12 和单线程 BLAS。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/moment_cases.py
python scripts/learn_moments.py --replay runs/exp/moments_replay
python scripts/audit_moments.py --replay runs/exp/moments_replay --restore
python scripts/bench_moments.py audit --replay runs/exp/moments_replay
python scripts/bench_moments.py predict
python scripts/bench_moments.py commit
python scripts/eval_moments.py
python scripts/moment_sensitivity.py
python scripts/moment_exposure.py
python scripts/plot_moments.py
```

回放使用一个新的空目录。在线原实验经过 27 次实际请求、21 次缓存命中。隐藏反馈的提示只包含模型此前写出的程序，没有病例或结果，各划分共享这部分回复。离线重放共匹配 48 次请求，零次调用外部服务。审计器逐一核对 128 个窗口及 48 次提案的反馈，重建每次准入。训练签名为 `ccebcc03cd7ca4435638cced7d1196a75920d97710c5ab0683fe179a88d22f62`。如果已经有相同的在线训练记录，可省略 `--restore`。制图可用 `--font` 指定中文字体。

[程序、协议及学习结果](https://github.com/wangxinyufighting/tcm-skill-evo/commit/6eb78c2)和[盲测排名摘要](https://github.com/wangxinyufighting/tcm-skill-evo/commit/4dcb9be)分别在计分之前提交。评分验证以往对照、48 项候选及每个分支的实际执行，再读取标签。HBA-Net 和两组主治分组只用逐行口径。SDPR 另比同症多参考，使用作者原始指标函数复算三套完整输出。传输错误中断当前窗，重启相同命令可继续。已返回而格式错误的提案被拒绝。运行 `python -m pytest -q tests/test_case_moments.py` 验证。

需要在本地 Magpie 重新生成提案时，使用独立工作树和已复原的前置对照，先执行证据准备。在线结果可能不同，另存结果目录。

```powershell
$report = "runs/exp/moments/new_report"
python scripts/learn_moments.py
python scripts/bench_moments.py lock --docs $report
python scripts/audit_moments.py --replay runs/exp/moments --docs $report
python scripts/bench_moments.py predict --docs $report
python scripts/bench_moments.py commit --docs $report
python scripts/eval_moments.py --docs $report
python scripts/plot_moments.py --docs $report
```
