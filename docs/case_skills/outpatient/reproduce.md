# 独立患者实验复算

[研究问题与冻结协议](protocol.md) · [结果与限制](README.md)

在研究分支根目录运行。纯汇总复核只依赖 Python 标准库，检查训练统计、晋升规则、版本、预测和分数摘要链、前五与前二十的命中算术、集合指标及分档守恒。无需下载病例、安装模型或连接代理。原始排名和重采样区间的重算需要下一节的本地数据。

```powershell
python -S scripts/check_case_reports.py
python -m pytest -q tests/test_case_outpatient.py
```

## 本地重算

使用干净的工作副本。仅限有条件妥善处理该数据的非商业研究环境。发布者说明没有伦理审查和知情同意。请先阅读[数据说明和许可](https://huggingface.co/datasets/johnson/TCM-Andrology-EMR/tree/67bbf081d9ebe69f58594fccc0ac55d2af7d8803)，不要把病例或逐条输出上传或发送至模型。首次下载固定版本的 11 个文件并校验 SHA-256。数据和中间产物位于忽略目录 `runs/upstream/andrology` 和 `runs/exp/outpatient`。仓库提交的只有汇总、整批校验值、程序和不含病例的模型回复。

实验平台 Windows，CPython 3.12.1，NumPy 2.4.2，SciPy 1.17.0，scikit-learn 1.8.0，PyTorch 2.13.0+cpu。使用项目依赖和上述 CPU 版 PyTorch。浮点库或版本不同可能改变平票的顺序。严格复算发现摘要不同时会失败。不要覆盖已提交的记录来跳过检查。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/outpatient_cases.py download
python scripts/outpatient_cases.py pilot
python scripts/outpatient_history.py
python scripts/learn_outpatient.py --replay runs/exp/outpatient/trials
python scripts/lock_outpatient.py
python scripts/outpatient_baselines.py
python scripts/outpatient_transfer.py
python scripts/bench_outpatient.py
python scripts/eval_outpatient.py
python scripts/diagnose_outpatient.py
python -S scripts/check_case_reports.py
```

只首次下载需要外网。回放目录必须为空。离线复放根据模型、完整提示、采样参数、请求类型和代理地址计算键，任何不符均停止。若需要核对两次复放的一致性，执行下列命令，第二个目录也必须为空。

```powershell
python scripts/learn_outpatient.py --replay runs/exp/replay_second
python scripts/lock_outpatient.py --check runs/exp/replay_second
```

绘图只需汇总记录、Matplotlib 和可用的中文字体。默认用 Microsoft YaHei，可用 `--font` 指定本地字体。

```powershell
python scripts/plot_outpatient.py
```

## 关于模型和冻结

初始采集由 `python scripts/learn_outpatient.py` 调本地 Magpie 的免费 DeepSeek，训练结束后用 `python scripts/lock_outpatient.py --export` 单独导出经过结构检查的七份回复。两组共用第一次提案。重新采样属于新实验，需独立目录和新的提交记录。上面的严格复算不调用模型。

测试暴露只有一窗时晋升函数无候选的边界情况。实际每两窗晋升一次。评分前修正为证据不足时回退综合参照，并复放了全部训练决策。修正前后的两条训练轨迹、两组留出集各 38 个排序及五个发布方集合的内容均相同。最终冻结依据为[评分前提交](https://github.com/wangxinyufighting/tcm-skill-evo/commit/6e80210549b4090fbe65a28feaa3ae28cd77c1f6)。
