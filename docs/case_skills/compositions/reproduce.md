# 从病例流重放组合技能

[结果](README.md) · [计分前方案](protocol.md) · [生成回复](answers.json) · [冻结策略](lock.json) · [提交摘要](submitted.json)

先按[前一轮](../interventions/reproduce.md)复原旧原始输入、证据缓存、对照与旧测试预测。训练诊断还需要 [motifs](../motifs/reproduce.md) 的原始回放目录，包括 `runs/exp/motifs/<study>/shown/rollouts`。若只有回放，将 `scripts/learn_motifs.py` 的回放输出中各 study 的 shown 目录放到上述相应位置，已有实验文件不应覆盖。新主划分的准备只依赖 HBA 的原文输入、标签和共同初始先验。所有命令在仓库根目录运行。复现时使用 CPython 3.12，单线程 BLAS。数据、完整预测和缓存保留在忽略的 runs 目录。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/diagnose_compositions.py
python scripts/composition_cases.py prepare practice test controls
python scripts/learn_compositions.py --replay runs/exp/compositions_replay
python scripts/bench_compositions.py audit --replay runs/exp/compositions_replay
python scripts/audit_compositions.py --replay runs/exp/compositions_replay --restore
python scripts/bench_compositions.py predict
python scripts/bench_compositions.py commit
python scripts/eval_compositions.py
python scripts/plot_compositions.py
```

回放目录须为空。在线原实验调用经本地 Magpie 标记免费的 DeepSeek，51 次真实请求、21 次缓存复用。隐藏组完全相同的输入共用回复。离线运行按请求内容匹配 72 次，无模型请求，训练锁应为 `f210abbcd33bf4984d1d9399ed8f9e9a43047afa4c563a49c6e9abc9de622b0c`。审计器核对三种条件共 192 个窗口提交与反馈。`--restore` 仅在不存在冲突时安装已验状态，供后面的评测命令读取。已经有完全一致的在线状态时可省略该选项。绘图在非 Windows 环境可加 `--font` 指定中文字体。

[代码与训练签名](https://github.com/wangxinyufighting/tcm-skill-evo/commit/349e32f)和[154 份预测摘要](https://github.com/wangxinyufighting/tcm-skill-evo/commit/d1eda82)均在计分前提交。评分会重建策略、验证提交、再打开标签。有模型调用故障时重新执行学习命令，从最后一个完整窗口恢复。离线测试覆盖反事实标签替换、揭晓顺序、切分与自身隔离、程序合法性、未来窗准入、断线恢复。执行 `python -m pytest -q tests/test_case_compositions.py`。

若要重新在线学习，使用独立工作树，准备相同的旧实验数据并先运行主划分准备命令。新学习及新报告使用独立状态，保留原报告。不同服务端响应可能产生不同提案。

```powershell
$report = "runs/exp/compositions/new_report"
python scripts/learn_compositions.py
python scripts/bench_compositions.py lock --docs $report
python scripts/bench_compositions.py predict --docs $report
python scripts/bench_compositions.py commit --docs $report
python scripts/eval_compositions.py --docs $report
python scripts/audit_compositions.py --replay runs/exp/compositions --docs $report
python scripts/plot_compositions.py --docs $report
```
