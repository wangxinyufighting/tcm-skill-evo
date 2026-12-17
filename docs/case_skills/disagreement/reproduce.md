# 再现读法分歧实验

[上轮的复算步骤](../register/reproduce.md)准备了主训练、练习窗口和封存排名。本轮直接使用相同的已验证支持矩阵，另需[早期实验](../scoped/README.md)中各原生划分的 `runs/exp/scoped/<划分>/valid/agent/predictions.json` 和测试对应文件。复放目录开始时为空。图脚本可用 `--font` 指定中文字体。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/disagreement_inputs.py
python scripts/learn_disagreement.py --replay runs/exp/disagreement_replay
python scripts/lock_disagreement.py --replay runs/exp/disagreement_replay
python scripts/bench_disagreement.py
python scripts/eval_disagreement.py
python scripts/paired_disagreement.py
python scripts/paired_disagreement.py --score
python scripts/trace_disagreement.py
python scripts/plot_disagreement.py
python scripts/check_case_reports.py
```

完整在线实验使用不带 `--replay` 的学习和锁定脚本，再在独立目录离线复放两步。在线由 Magpie 检查免费标记，限定 `workbuddy-ai/deepseek-v4.1-flash`，温度为零。本阶段 48 次提案中有 21 次缓存复用，含重试共 29 次网络请求。导出 27 个模型响应键。复放按原始提示键查找已发布回答，无需网络。

[5c855a7](https://github.com/wangxinyufighting/tcm-skill-evo/commit/5c855a7) 在本阶段评分前保存了程序、模型回答、逐轮晋升、验证方案和 185 组预测摘要。之后的同病例对照是事后研究，分两步提交和计分。前一步恢复旧排序器在同一测试病例上的已有预测，应用完全相同的九个已定方案，将所有列表写盘，后一步才读取这些病例的参考。原始数据和逐行预测不提交。

仅检验摘要和离线合成数据时运行以下两条。前者只用标准库，检查指纹、参考来源、逐次准入、分母和差值，不能从摘要重建每例置信区间。

```powershell
python scripts/check_case_reports.py
python -m pytest -q tests/test_case_register.py tests/test_case_disagreement.py
```
