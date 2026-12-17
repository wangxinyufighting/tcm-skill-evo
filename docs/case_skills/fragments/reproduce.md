# 复算原文片段实验

只核对公开材料时，在仓库根目录运行 `python scripts/check_case_reports.py`。该脚本使用标准库核对锁、逐次准入、控制预测的一致性、净命中数、配对差值、均值和结论。重算原始预测、区间和逐次命中的证据需要本地历史文件。

## 离线回放

先按[上一阶段](../within/reproduce.md)准备本地数据、旧模型输出、历史承诺、原文读法和统计数组。仓库提交了新模型的结构化回复。历史原始病例、预测和模型权重不进 Git。以下命令在 Windows、CPython 3.12、单线程 BLAS 下执行。首次回放时选择空目录。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pytest -q tests/test_case_fragments.py
python scripts/fragment_inputs.py practice
python scripts/fragment_inputs.py test
python scripts/diagnose_fragments.py
python scripts/learn_fragments.py --replay runs/exp/fragments_replay
python scripts/lock_fragments.py --replay runs/exp/fragments_replay --parent-run runs/exp/within_replay --restore
python scripts/bench_fragments.py
python scripts/eval_fragments.py
python scripts/capacity_fragments.py
python scripts/eval_capacity_fragments.py submit
python scripts/eval_capacity_fragments.py score
python scripts/plot_fragments.py
python scripts/check_case_reports.py
```

若原训练窗在默认位置，省略 `--parent-run`。状态已经存在时可省略 `--restore`。[组合对照](capacity.md)在部分主结果已知后追加，可单独复算。绘图默认使用微软雅黑，其他环境可用 `--font` 指定已安装的中文字体。没有历史产物时，单元测试仍可不用数据集独立检验片段分解、防泄漏、恢复等价性和长尾准入。仅核验已发布的摘要可直接运行 `python scripts/check_case_reports.py`。

## 原始在线流程

使用 Magpie 免费的 DeepSeek，调用前由客户端检查模型免费标志。每份训练流在第 1、3、5 窗后调用模型。16 条轨迹产生 27 次请求和 21 次缓存命中，回放通过请求摘要复用全部 48 条回复，不需要密钥。重新调用模型可能得到不同的程序，使用独立输出副本，在上述两个学习与锁定脚本中去掉回放参数即可生成另一套记录。请保留其新回复、学习锁和测试提交，不要混用历史结果。

辅助历史与主任务按规范化原文隔离。每条查询只读取历史表中的统计量。二十项必须在普通版所有干预中保持不变。训练时检查新程序的起点排名与上轮等权对照逐行一致。每窗落盘后才访问本窗标签。模型请求中断不记零分，重跑从最后提交的完整窗口继续。
