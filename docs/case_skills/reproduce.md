# 复现实验

在仓库根目录执行。先按[数据与训练步骤](../case_skills.md#复现)取得指定版本的两个仓库并生成 `runs/exp/inputs`。历史实验使用 Windows、Python 3.12、NumPy 2.4.2、SciPy 1.17.0、scikit-learn 1.8.0 和 CPU 版 PyTorch 2.13。建议将 OpenBLAS 和 OMP 线程数设为 1，在一个干净的工作树运行。所有中间文件留在 `runs/`。主分支不同版本的 PTM 清洗结果不能代替本实验输入。

## 最短的离线路径

已下载公开数据后，以下步骤在没有模型服务、没有 GPU 的机器上重放选定的 V8 与分流技能训练。使用 SHA-256 索引的[初次训练回复](train_responses.json)和[后续训练回复](credit_responses.json)。后者包括 2,988 份训练草稿和三个程序接口的 15 次回复。保留字段仅包括训练时模型产生的结构化结果，不含原请求、单独的参考标签字段、验证集或测试集模型输出。模型的自由文字说明有可能引用它在训练中看到的内容。

```bash
python scripts/align_sdpr.py --out runs/exp/inputs
python scripts/evolve_case_skills.py --out runs/exp/practice --texts runs/exp/inputs --practice --replay docs/case_skills/train_responses.json
python scripts/forward_case_skills.py drafts --texts runs/exp/inputs --out runs/exp/forward --replay docs/case_skills/credit_responses.json
python scripts/credit_case_skills.py learn --routed --replay docs/case_skills/credit_responses.json
python -m pytest -q tests/test_case_skills.py
```

若要验证中断恢复，运行第一条学习命令时先加 `--stop 8`，再运行完整命令。散列以排序后的 UTF-8 JSON 加末尾换行为准，忽略磁盘的换行风格和键顺序。断点文件保留提示中字段的插入顺序，否则续跑后可能发生提示变化。若改变数据、模型或提示，严格离线重放在找不到对应请求时就会终止。

```bash
python -c "import sys,pathlib; sys.path.insert(0,'src'); from tcm_evo.io import read_json,digest; p=pathlib.Path; print(digest(read_json(p('runs/exp/practice/state.json'))),digest(read_json(p('runs/exp/routed/state.json'))))"
```

两个摘要分别见 [selection.json](selection.json) 的 `development.v8.state_sha256` 和 [extra_lock.json](extra_lock.json) 的 `state`。报告的逐例重算还需要实跑公开数据上的对照。预先导出的训练回复不能替代冻结的评估草稿。

## 主实验

完整复跑时，从干净的输出目录按[方法说明](../case_skills.md#复现)训练各版本和基线。免费代理上的模型需要仍可访问，环境变量名是 `MAGPIE_API_KEY`。服务端更新、返回格式、运算顺序和随机性都可能改变数值。新实验的报告路径用 `runs/exp/report`，保留本仓库的历史选择文件。主实验只在验证上选程序，先取得测试草稿，后核对选中版本，再计算测试指标。

以下批处理用 PowerShell。前提是已完成八个版本的训练和验证集的两种原始输入对照。各行等价于逐条执行相应 CLI。

```powershell
$versions = @("agent", "revised_replay", "gated", "center", "errors", "repair", "transfer", "practice")
for ($i = 0; $i -lt $versions.Count; $i++) {
  $n = $i + 1
  python scripts/eval_case_skills.py --run "runs/exp/$($versions[$i])" --texts runs/exp/inputs --drafts runs/exp/text_llm/valid/bare/predictions.json --out "runs/exp/v$n" --curve
}
python scripts/diagnose_case_skills.py --run runs/exp/practice --texts runs/exp/inputs --eval runs/exp/v8 --out runs/exp/report
python scripts/sdpr_llm.py --out runs/exp/id_holdout --split test --workers 2 --predict-only
python scripts/sdpr_llm.py --out runs/exp/text_holdout --texts runs/exp/inputs --split test --workers 4 --predict-only
python scripts/lock_case_skills.py --exp runs/exp --out runs/exp/report/selection.json
$selection = Get-Content -Raw -Encoding UTF8 runs/exp/report/selection.json | ConvertFrom-Json
python scripts/eval_case_skills.py --run "runs/exp/$($selection.run)" --texts runs/exp/inputs --out "runs/exp/$($selection.method)" --drafts runs/exp/text_holdout/test/bare/predictions.json --split test --lock runs/exp/report/selection.json
python scripts/sdpr_controls.py --out runs/exp/controls --texts runs/exp/inputs --split test
python scripts/sdpr_reference.py --out runs/exp/sdpr --test
python scripts/smgcn_reference.py --out runs/exp/smgcn --test
python scripts/smgcn_reference.py --out runs/exp/smgcn_bce --bce --threads 1 --test
python scripts/smgcn_reference.py --out runs/exp/smgcn42 --seed 42 --threads 1 --patience 30 --test
python scripts/report_case_skills.py --exp runs/exp --lock runs/exp/report/selection.json --out runs/exp/report
```

`report_case_skills.py` 核对图模型停止条件、验证选择、主方法、单参考组等价性和同候选集合，再生成两张全表。历史协议的完整消融集要求选中版本具备相应的纠错与术语技能。如果使用不同模型回复导致方法变化，不能假定历史消融都存在。

### 更换训练顺序

```powershell
foreach ($seed in 7, 2026) {
  python scripts/evolve_case_skills.py --out "runs/exp/practice$seed" --texts runs/exp/inputs --practice --seed $seed
  python scripts/eval_case_skills.py --run "runs/exp/practice$seed" --texts runs/exp/inputs --drafts runs/exp/text_llm/valid/bare/predictions.json --out "runs/exp/seed$seed"
}
python scripts/stability_case_skills.py --exp runs/exp --out runs/exp/report/stability.json
```

### 内部前瞻实验

源程序始终使用 V8 对应时点的断点。若未做上述离线重放，应先生成 `drafts`。以下命令用已揭晓训练前缀学习、冻结程序，再在末两窗计算内部对照。选择前缀时不使用官方验证或测试标签。使用相同划分的后续技能训练会再利用这两窗，因而内部对照仅用于研究过程。

```powershell
if (-not (Test-Path -LiteralPath runs/exp/forward/bare/predictions.json)) {
  python scripts/forward_case_skills.py drafts --texts runs/exp/inputs --out runs/exp/forward
}
foreach ($job in "lr", "learn", "swaps") {
  python scripts/forward_case_skills.py $job --texts runs/exp/inputs --out runs/exp/forward
}
python scripts/forward_case_skills.py learn --typed --texts runs/exp/inputs --out runs/exp/forward
python scripts/forward_case_skills.py freeze --texts runs/exp/inputs --out runs/exp/forward --report runs/exp/report
python scripts/forward_case_skills.py evaluate --typed --swap --texts runs/exp/inputs --out runs/exp/forward --report runs/exp/report
```

### 重叠片段和额外 PTM 检验

用另一目录准备含有词表外标签的 PTM 子集。生成原文对照时 `test` 是这一独立目录中的文件名。三种接口都要求新技能至少经两个窗口检验，且累计收益为正、胜窗多于负窗。按验证集逐行 P@5 选其一，平分时按下列顺序优先。重跑时，后续比较依赖 V8 原始评估草稿及其相应测试结果。正式数据已在主实验使用，`exploratory` 仅作事后分析。结果与 `extra` 分开保存。

```bash
python scripts/extra_ptm.py --texts runs/exp/inputs --out runs/exp/extra
python scripts/sdpr_llm.py --data runs/exp/extra/data --texts runs/exp/extra/inputs --out runs/exp/extra/drafts --workers 4 --split test --predict-only
python scripts/credit_case_skills.py sdpr
python scripts/credit_case_skills.py controls
python scripts/credit_case_skills.py learn
python scripts/credit_case_skills.py learn --separate
python scripts/credit_case_skills.py learn --routed
python scripts/credit_case_skills.py valid --report runs/exp/report
python scripts/credit_case_skills.py valid --separate --report runs/exp/report
python scripts/credit_case_skills.py valid --routed --report runs/exp/report
python scripts/credit_case_skills.py lock --report runs/exp/report
python scripts/attribute_case_skills.py --report runs/exp/report
python scripts/credit_case_skills.py exploratory --report runs/exp/report
python scripts/credit_case_skills.py extra --report runs/exp/report
```

`learn` 可加 `--replay docs/case_skills/credit_responses.json` 精确重放训练回复，前提是使用历史 V8 和历史草稿。重新采样时请使用全新的输出目录，预先保存的排名有冲突时程序会拒绝覆盖。

## 显式反馈的独立验证

以下脚本只读取训练和验证集，依赖 V8、分流实验、完整的后两窗草稿和验证集草稿。第一轮提示实验需要历史程序的第一轮回复和相同的反馈包。在此之后反复调用四种提示，重放缓存对应 35 次额外生成。执行反馈试验的两组各自学习。最后两条命令使用相同的第一次选择，另行请求局部修改。

```bash
python scripts/probe_case_skills.py --out runs/exp/report/probe.json --replay docs/case_skills/probe_responses.json
python scripts/repeat_case_skills.py --out runs/exp/report/repeat.json --replay docs/case_skills/probe_responses.json
python scripts/feedback_case_skills.py learn --replay docs/case_skills/feedback_responses.json
python scripts/feedback_case_skills.py valid --report runs/exp/report/feedback.json
python scripts/feedback_case_skills.py learn --edit-from docs/case_skills/feedback_responses.json --replay docs/case_skills/edit_responses.json
python scripts/feedback_case_skills.py valid --edit-from docs/case_skills/feedback_responses.json --report runs/exp/report/feedback_edits.json
```

测试套件使用本地模拟传输。默认环境的 SDK 会检查未安装的可选 HTTP 传输库。为了也运行旧传输测试，本次在忽略目录安装了受支持的 SDK 版本，仅在测试进程临时使用。PowerShell 的等价命令如下。

```powershell
python -m pip install --target runs/exp/sdk_qa --no-deps "openai==1.109.1"
$env:PYTHONPATH = (Resolve-Path -LiteralPath runs/exp/sdk_qa).Path
python -m pytest -q -rs tests
```
