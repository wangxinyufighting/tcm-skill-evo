# 重放本轮实验

从仓库根目录执行下列 PowerShell。PTM、SDPR 和 SMGCN 的版本及获取步骤见[初始实验](../../case_skills.md#复现)。时间顺序和统计口径见[协议](protocol.md)。代码使用 Python 3.10 以上，实跑采用 3.12。历史数据、代理缓存和模型权重均留在忽略目录。新建独立的输出副本可避免混用已冻结的预测。

## 离线重建学习过程

先按[上一轮离线命令](../reproduce.md#最短的离线路径)生成对齐输入、practice、forward/bare 和 routed 断点。以下命令用本次实跑导出的训练回复重建所有提示、技能及窗口选择，不加载评估标签。只需使用下载好的公开原始数据和仓库内的训练回复。首次生成阅读工具的中间矩阵需要数分钟。重放终点必须是空目录。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$docs = "docs/case_skills/readings"
python scripts/unmapped_cases.py prepare
python scripts/learn_readings.py warm
python scripts/unmapped_cases.py practice --replay "$docs/training_answers.json"
python scripts/learn_readings.py prepare
python scripts/replay_readings.py --scope sdpr --target runs/exp/rebuild_sdpr
python scripts/replay_readings.py --scope unmapped --target runs/exp/rebuild_unmapped
```

脚本重新生成训练草稿，并和原输入顺序、公开提示的请求散列、入选程序及锁定状态摘要逐项核对。脚本不会在缓存未命中时切换到联网模型。原任务的草稿来自上一轮的 credit_responses.json。新增训练回复只有模型生成的结构化结果，包含自由文字的经验和模型在经验中引用的个别训练信息。没有发布评价草稿、测试原文或测试参考方。因而离线重放验证训练阶段，独立重跑全部模型评价还需要下列步骤。

## 在线学习与全部对照

原始划分的基础对照、原模型权重和两批评估草稿按[上一轮完整命令](../reproduce.md)生成。本轮使用本机 Magpie 的免费 DeepSeek，若服务没有将该型号标记为免费则中止。原始生成用 6 个工作线程跑留出草稿及 RAG，2 个线程跑训练草稿，技能的每次写作只有一个请求。新运行请将报告留在新的目标目录。

```powershell
$report = "runs/exp/readings/report"
python scripts/unmapped_cases.py prepare
python scripts/learn_readings.py warm
python scripts/unmapped_cases.py practice --workers 2
python scripts/learn_readings.py prepare
foreach ($domain in "original", "extended", "unmapped") {
  foreach ($rotation in 0, 2, 4) {
    python scripts/learn_readings.py learn --domain $domain --rotation $rotation
    python scripts/learn_readings.py learn --domain $domain --rotation $rotation --masked
  }
  if ($domain -ne "unmapped") {
    python scripts/learn_readings.py joint --domain $domain
    python scripts/learn_readings.py joint --domain $domain --masked
  }
}
python scripts/unmapped_cases.py drafts --workers 6
python scripts/unmapped_cases.py rag --workers 6
python scripts/unmapped_cases.py rag --split test --workers 6
foreach ($split in "valid", "test", "unmapped") {
  python scripts/unmapped_cases.py controls --split $split
}
python scripts/mlknn_reference.py
python scripts/mlknn_reference.py --extended
```

需要逐步重放已有轨迹时，可给 learn、joint 两种命令加 `--replay "$docs/training_answers.json"`。对练习草稿也使用相同选项。若生成新的模型回复、运行顺序导致提供者输出不同、上游模型更新或数值库发生变化，应将其作为新实验保留，不能预设成绩相同。重复的提示使用同一份缓存，轮换实验只检验顺序变化，不能作为独立抽样。

## 锁定与检验

```powershell
python scripts/bench_readings.py prepare
foreach ($scope in "sdpr", "unmapped") {
  python scripts/audit_readings.py --scope $scope --out $report
  python scripts/bench_readings.py lock --scope $scope --out $report
  python scripts/bench_readings.py predict --scope $scope --out $report
}
foreach ($domain in "original", "extended") {
  python scripts/bench_readings.py score --scope sdpr --domain $domain --split valid --out $report
  python scripts/bench_readings.py score --scope sdpr --domain $domain --split test --out $report
  python scripts/check_sdpr_metrics.py --domain $domain --out $report
  python scripts/analyze_readings.py --domain $domain --out $report
  python scripts/diagnose_updates.py --domain $domain --out $report
}
python scripts/bench_readings.py score --scope unmapped --domain unmapped --split unmapped --out $report
python scripts/analyze_readings.py --domain unmapped --out $report
python scripts/diagnose_updates.py --domain unmapped --out $report
python scripts/plot_readings.py --out $report
```

* 锁定文件记录程序、统计来源、学习状态、主次端点、代码与草稿散列。锁定后预测步骤核对同一版本。两份锁定文件分别覆盖已有 SDPR 划分和无症状词留出集。所有比较读取同一份逐例提交，按各自训练语料确定高频标签。
* `scripts/check_sdpr_metrics.py` 要求 SDPR 源文件和测试 ID 文件与指定提交的 LF 散列完全相同。只加载作者的 test、dcg_at_k 和 ndcg_at_k 三个函数，绕过全局训练图初始化。适配 NumPy 2 中已删除的 asfarray，原函数体不变。冻结排名通过模拟打分矩阵输入，未填位置给不在参考词表内的独立编号，不按词表顺序补齐。正向验证比较 P、R、NDCG、R-MRR 在 K 为 5 和 20 时的全部结果，容许绝对误差小于 10⁻¹⁰。
* 组内贡献分解和三顺序差值由 analyze_readings.py 读取固定排名计算。绘图只使用已汇总的表格，需要微软雅黑、思源黑体或另一种受支持的中文字体。
* diagnose_updates.py 对已计分的预测做事后分析。它核对训练状态、查询标签和排名摘要，给出相同输入约束下的逐行精确率上限、候选取代现任之前及之后的差值，以及相对首个被采用版本的前五换位。对扩展条件还需原训练量的测试报告，用于同一批病例上的配对比较。额外分析不参与选择方案。
* 如需重建新训练的离线重放包，在两组都训练结束后执行 `python scripts/audit_readings.py --scope unmapped --out $report --export`。两个范围合并导出，本次共有 2,622 个不同请求键。新实验应在独立缓存中进行。
* 对第三方提供者可能产生的传输异常，恢复原命令即可利用缓存。模型已完成的无效草稿计空，不重抽。原始划分有 1 种无效输入。训练草稿与评价草稿的请求分开缓存。
* 全量离线测试沿用[旧 SDK 兼容配置](../reproduce.md#显式反馈的独立验证)。本轮新增用例单独运行 `python -m pytest -q tests/test_case_readings.py`。
