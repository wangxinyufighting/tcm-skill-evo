# 复放纠错实验和诊断

从[上一轮复现](../disagreement/reproduce.md)的运行目录继续。保留各划分按窗写入的原始状态、提示、排名和证据矩阵。特别需要早期 scoped 的 shown、两份原文隔离实验 compositions 的 curves、register 和 disagreement 的 shown、fragments 和 coverage 的分数表。推理阶段不向代理发送新的测试请求。原始病例、逐行标签、逐行排名、SQLite 和第三方权重均未入库。

## 无数据复核

```powershell
python -S scripts/check_case_reports.py
python -m pytest -q tests/test_case_renewal.py
```

前者仅用标准库，核对源文件与提交摘要、晋升规则、跨阶段参考和排名一致性、分母、分组和效应加总。测试覆盖盲化、练习历史隔离、通信中断后的恢复、同组重配期望、交叉换位和建图频数。摘要不足以独立恢复模型预测或置信区间。

## 完整复算

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/renewal_inputs.py
python scripts/pilot_renewal.py
python scripts/margin_renewal.py
python scripts/renewal_scale.py practice
python scripts/renewal_scale.py test
python scripts/learn_renewal.py --replay runs/exp/renewal_replay
python scripts/lock_renewal.py --replay runs/exp/renewal_replay
python scripts/bench_renewal.py
python scripts/eval_renewal.py
python scripts/allocation_renewal.py
python scripts/allocation_renewal.py --score
python scripts/case_specificity.py
python scripts/case_specificity.py --score
python scripts/specificity_controls.py
python scripts/check_hba_release.py
python scripts/plot_renewal.py
python scripts/plot_specificity.py
python scripts/check_case_reports.py
```

- 复放时指定新的空目录。在线学习与锁定时去掉两条命令的 `--replay`，只用 Magpie 标记免费的 `workbuddy-ai/deepseek-v4.1-flash`。在线训练 43 次请求和 29 次缓存命中。复放按提示键读取[已存回答](answers.json)，另做 72 次逐提示核验。模型版本或输出变化会触发冻结检查。图脚本可用 `--font` 指定已安装中文字体。
- [重放摘要](audit.json)计入 8 个任务、3 组反馈、每组 8 窗，共 192 窗的 108,180 次病例呈现。每个版本下多份程序可产生完全相同的排名。共计 11,899,680 条候选，矩阵去重后保存 9,714,732 条。不同组和不同划分可重复相同原文。
- [b30915e](https://github.com/wangxinyufighting/tcm-skill-evo/commit/b30915e) 在本轮计分前提交了假设、模型回应、训练选择和 155 组测试排名摘要。[07c88d0](https://github.com/wangxinyufighting/tcm-skill-evo/commit/07c88d0) 发布得分和 100 组新交叉排名摘要。[834a52a](https://github.com/wangxinyufighting/tcm-skill-evo/commit/834a52a) 在同症状重配计分前提交了六组分配摘要。两次追加检验均由已知的主结果触发。其他方法的重配直接使用此前封存的排名，不产生新提案。
- HBA-Net 的输入准备见[五个原生划分](../hba/reproduce.md)。发布文件检查需要 Git 和支持 `weights_only=True` 的 PyTorch，先比对权重 SHA-256 再在 CPU 上读取张量形状。其余诊断不依赖这些权重，也不会从权重猜测超边顺序。
