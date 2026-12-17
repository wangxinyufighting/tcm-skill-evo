# 从病例重新执行辅助证据实验

[研究问题和判据](protocol.md) · [展示顺序补充实验](order/protocol.md) · [实验结果](README.md)

## 仅核查仓库记录

运行 `python scripts/check_case_reports.py`。只需要标准库。脚本核对方法与代码摘要、既有对照、两次排名提交之间的一致性、评估目标、分组加权、差值和若干计分复核记录。它无法从摘要恢复病例、重算原始指标或重新估计区间。

## 运行条件

在仓库根目录运行，实测 CPython 3.12，BLAS 单线程。保留[阅读实验](../readings/reproduce.md)中词表外训练历史的原始承诺、扩充对照，以及[前一版本](../procedure/reproduce.md)训练状态、候选输入和测试预测。上一轮的 `--restore` 会核验并安装状态。若回放窗留在独立目录，下面的 `--parent-run` 要指向该目录。它要求真实逐窗文件，不能只有摘要。

自包含的部分是本轮的新源代码和 DeepSeek 的结构化训练回复。历史原文、标签、预测明细、图模型权重、数组缓存均不进 Git。按前述说明准备外部数据、历史回复及先前评测产物才能从头核验。若重新向模型请求旧评测初稿或 RAG 结果，服务的输出可能改变，历史摘要检查会拒绝混用。

## 不重新请求模型

下列两个回放目标首次使用时须为空。阅读辅助历史及重做所有监督对照需要额外的 CPU 时间。回放按实际发送的请求摘要查找回复，缺失时直接报错。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/bridge_inputs.py
python scripts/diagnose_bridge.py --parent-run runs/exp/procedure_replay
python scripts/learn_bridge.py --replay runs/exp/bridge_replay
python scripts/lock_bridge.py --replay runs/exp/bridge_replay --parent-run runs/exp/procedure_replay --restore
python scripts/bench_bridge.py predict
python scripts/seal_bridge.py
python scripts/subset_bridge.py seal
python scripts/bridge_controls.py
python scripts/bench_bridge.py commit
python scripts/order_bridge.py --replay runs/exp/bridge_order_replay
python scripts/growth_bridge.py --order-run runs/exp/bridge_order_replay
python scripts/bench_order_bridge.py forecast
python scripts/eval_bridge.py
python scripts/subset_bridge.py score
python scripts/bench_order_bridge.py score
python scripts/plot_bridge.py
python scripts/guard_bridge.py predict --order-run runs/exp/bridge_order_replay
python scripts/guard_bridge.py score --order-run runs/exp/bridge_order_replay
python scripts/check_case_reports.py
```

原始在线运行的旧窗口位于 `runs/exp/procedure`，这种情况下省略 `--parent-run` 即可。不同划分的监督对照可以用 `--studies` 分配到不同进程，每份结果独立核对。主实验的重放会在默认目录安装所需的辅助证据摘要，`--restore` 还会安装通过审计的状态。用 `--font` 指定系统已安装的中文字体。

## 在线学习记录

主实验先检查本地 Magpie `/v1/models` 中 `workbuddy-ai/deepseek-v4.1-flash` 的免费标记。训练、倒序及固定打乱均为零温度。网络中断后重新执行相应的学习命令，已提交窗口逐一校验。模型输出无效会导致本轮没有合法提案，传输失败会中止，不能作为零分继续。所有测试预测均由已学程序执行。

在保留前一版本产物且尚未生成本轮本地状态的新工作树里，可以用 `python scripts/learn_bridge.py` 和 `python scripts/lock_bridge.py` 生成新的回复及策略。随后照常重放和冻结。两种顺序的在线学习为 `python scripts/order_bridge.py`，在主实验排名提交之后运行。请把新实验的报告和状态放在独立工作树，保留原报告用于核查。冻结函数遇到不同内容会停止，不能覆盖已有记录。

- [主实验回复](answers.json)共 41 个不同请求键，在线 41 次请求和 31 次缓存复用。[无网络重放](audit.json)复核 200 个窗口，比较 83,654 行次旧策略排名。主策略摘要为 `abf9b60caa10a7996ef47f088267672725e5ff2a00713e5ab66597a2883f7247`。
- [两个补充顺序](order/answers.json)共 60 个不同请求键，在线客户端累计 61 次响应和 40 次缓存复用。响应次数含重试。最终 [100 次离线匹配](order/audit.json)均成功。每一窗都核验了基础操作和成绩的对应关系，十份原序处理的整套测试排名均与主实验相同。
- [训练中的晋升追踪](order/growth.json)使用上方的独立回放或默认目录中的在线状态。每次比较均只用一次晋升后的首个窗口，按此前成绩择优的固定对照不会用末窗选操作。
- 运行 `python -m pytest -q tests/test_case_bridge.py` 可独立验证本轮训练循环、原始标签替换、分区隔离、中断恢复、提示顺序与等权平均。完整离线套件沿用[旧 SDK 兼容配置](../reproduce.md#显式反馈的独立验证)。
