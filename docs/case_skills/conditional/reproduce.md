# 复算病例鉴别实验

[上一轮](../renewal/reproduce.md)准备了各划分的病例、先前每窗在用技能的排名、练习和测试的连续分值。沿用同一份文件，没有更新共享旧协议。以下两条只用检出的提交内容，无需 PTM、代理和模型密钥。

```powershell
python -S scripts/check_case_reports.py
python -m pytest -q tests/test_case_conditional.py
```

标准库脚本检查程序摘要、固定探针数量、准入记录、对照来源、分母、净命中、重配效应和区间判定。它不能凭摘要重新跑出每例预测或重抽区间。离线单测另用合成病例检查先保存后揭晓、变更未揭晓标签后计划和提示不变、历史隔离、打分顺序、通信中断与恢复。

## 从既有数据和先前运行产物独立复放

先在空输出目录按下列次序复算。首次离线复放从已发布的 [DeepSeek 回答](answers.json) 恢复完整轨迹，第二份独立目录用于核对。保留既有在线轨迹时跳过第一条 learn 命令。脚本拒绝非空复放目录。绘图默认用 Microsoft YaHei，可传入 `--font` 指定本机中文字体。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/pilot_conditional.py
python scripts/conditional_inputs.py practice
python scripts/conditional_inputs.py test
python scripts/learn_conditional.py --replay runs/exp/conditional/trials
python scripts/learn_conditional.py --replay runs/exp/conditional_repeat
python scripts/lock_conditional.py --replay runs/exp/conditional_repeat
python scripts/audit_conditional.py
python scripts/bench_conditional.py
python scripts/eval_conditional.py
python scripts/plot_conditional.py
python -S scripts/check_case_reports.py
```

在线流程用下列两条替换第一次复放。只在代理确认模型 `workbuddy-ai/deepseek-v4.1-flash` 免费时请求。若版本或提案更改，将无法得到相同摘要，已有实验的固定回答不能覆盖。

```powershell
python scripts/learn_conditional.py --studies 42 3407 1234 2024 777 sdpr fresh grouped
python scripts/lock_conditional.py --export
```

## 追溯

- [f7d59cd](https://github.com/wangxinyufighting/tcm-skill-evo/commit/f7d59cd) 包含计分前的实现、实验方案、先导和模型回应。正式版本 48 次提案，代理请求 29 次（含重试），21 次缓存复用，27 个唯一回应键。另有首批作废实验，因先取峰还是先求差的实现差异而丢弃。纠正后另用全新缓存在线学习。两轮均未将测试参考用于提示。
- [4e55747](https://github.com/wangxinyufighting/tcm-skill-evo/commit/4e55747) 在本轮计分前包含 8 个任务、16 条训练轨迹、128 个训练窗和 131 组测试排名的摘要。两臂对划分 42 的先导分别核对了 121 × 4,128 个逐行排名。输入校验要求冻结的源版本一致。原始病例、运行时提示、代理缓存和标签不上传。
- 统计量和入选规则见[方案](protocol.md)。[锁定记录](lock.json)以划分为键，逐个列出提案、两种验收、候选数截齐的决定、固定探针与实际部署成绩。[审计](audit.json)另列每次采用后再过两窗的收益。独立复算前五与前二十，SDPR 另用作者函数校对多参考口径。
