# 复算限定条件的净收益

[主要结果](README.md) · [公开训练回复](answers.json) · [训练锁](lock.json) · [提交摘要](submitted.json) · [分数](scores.json)

## 先确认数据与对照

本轮直接沿用[分段技能实验](../motifs/reproduce.md)的冷启动排名、各自已揭晓的训练前缀、训练流分组、读法、候选池、初稿和全部已锁定的 157 份对照排名。实验锁定后，[旧版本的排名](https://github.com/wangxinyufighting/tcm-skill-evo/commit/2903ac2)没有变更。对照见[旧版分数](../motifs/scores.json)。数据都来自 PTM。已观察过这些划分的早期结果，故按配对探索报告，未将其作为新外部患者样本。

* 先按上轮的命令重建训练，保留 `runs/exp/motifs/verify`。继续执行上轮的 `check_motifs.py --restore`，以便读取旧状态和第一窗原反馈。未还原旧测试排名也可以复核训练。完整测试需上轮的原始输入、冻结草稿、各个对照逐行提交与上游 SDPR 的代码和数据。
* [学习锁](https://github.com/wangxinyufighting/tcm-skill-evo/commit/d205c63)指定主要比较为按规范主治分组的 6,665 行上，相对同一学习流程使用旧反馈的逐行 P@5 差异。每组使用此前同一组的 48 项候选池，没有按结果换候选。
* 每个提案窗预先保存所有基础读法作用于全体候选，以及四个条件单独生效时的预测。计算时以当窗实际部署版本为参照。前五、前二十都计入所有换入与被挤掉的真值。唯一更改的提示字段是各条件的换入、移除、净增三元组。当前反馈里的全列表样例仍对应全量执行。后续病例可产生不同输入和规则，未强行令两个智能体同步。
* [计分前的提交](https://github.com/wangxinyufighting/tcm-skill-evo/commit/e5c6c9e)包括控制臂、各阶段和消融共 200 份排名。每份均校验排名、输入顺序、训练和测试角色、候选池与历史提交摘要。全量排名、缓存、原始病例与模型权重均不在版本库内。

## 离线重放

从仓库根目录执行，Python 3.12。以下命令只用原训练数据和本轮导出的 21 条提案回复。若任一提案对应的请求摘要变化，重放会失败。第二条命令与上轮的完整重放记录逐项核对首窗输入。如果指定 restore，会把核对后的训练状态写到新目录，已有不同记录时退出。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/learn_interventions.py --replay runs/exp/interventions/replay
python scripts/check_interventions.py --control runs/exp/motifs/verify --replay runs/exp/interventions/replay --restore
```

在旧测试对照均已复原且校验摘要一致时，可以继续核对评估。在 Windows 之外如需重画图，可用 `--font` 指定安装的中文字体名。

```powershell
python scripts/bench_interventions.py predict
python scripts/bench_interventions.py commit
python scripts/bench_interventions.py score
python scripts/plot_interventions.py
```

## 在线学习

用独立工作区准备好相同的对照文件。程序只会请求本地 Magpie 标为免费的 DeepSeek 型号。状态按窗写盘。网络错误会中断，重新执行后回到未提交的窗口。历史提案的字段顺序统一，保证缓存重放时后续提示不变。在线学习可能产生新结果，新报告应写入独立目录。控制臂不同会触发旧提交校验失败。

```powershell
$report = "runs/exp/interventions/report"
python scripts/learn_interventions.py
python scripts/bench_interventions.py lock --docs $report
python scripts/bench_interventions.py predict --docs $report
python scripts/bench_interventions.py commit --docs $report
python scripts/bench_interventions.py score --docs $report
python scripts/plot_interventions.py --docs $report
```

离线测试覆盖预揭晓落盘、真实标签反事实替换、拒绝自引用和非训练记录、两段组合选择、改变另一类候选时的损失计算、传输错误恢复及断点一致。执行 `python -m pytest -q tests/test_case_motifs.py tests/test_case_scoped.py`。
