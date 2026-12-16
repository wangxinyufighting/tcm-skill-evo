# HBA-Net 五个划分的学习与复现

## 可证伪的问题

在[原文留出实验](../readings/README.md)中，第二次晋升只凭前五微小优势通过，前二十在练习时已经损失命中。新程序能否在其他划分迁移？允许模型看到真实错误，能否超过看不到反馈的同一智能体？把长尾与前二十纳入准入条件，是否能防止退步？锁定主指标为五个划分的 agent 平均逐行 P@5，另报 K 为 5、10、20 的 P、R 和逐行 F1，以及前五中不属于训练高频前二十的正确标签数除以五。

[HBA-Net 论文第 4 节](https://www.mdpi.com/2073-8994/18/12/2081)把重复模式挖掘限制在训练集，并按完整症状与药物集合分组切分。本次使用[作者发布版本](https://github.com/1678206383/HBA_Net/tree/f33c1b57840b724b5ebd3f7a6d81bca001394a72)中的原始 JSON 和未修改的 [group_split](https://github.com/1678206383/HBA_Net/blob/f33c1b57840b724b5ebd3f7a6d81bca001394a72/src/split_utils.py)，运行 [run_seeds.py](https://github.com/1678206383/HBA_Net/blob/f33c1b57840b724b5ebd3f7a6d81bca001394a72/src/run_seeds.py) 的 42、3407、1234、2024 和 777。每次训练、验证、测试各 20,259、6,753、6,753 行。验证集未用于选择。各训练集不共享病例统计、结果反馈、候选技能或检查点。五个划分相互有重合，且 PTM 也是此前实验的来源，属于跨划分复验。不能将五个测试集的行数相加当作独立样本量。

## 如何把原文和原始标签对应起来

从 [PTM](https://github.com/yao8839836/PTM/tree/597cf09fece58c787093212c4063c3ca9aeea633) 的原始行依次恢复症状与药物，逐项核对 pre_symptoms、pre_herbs 两份 ID 序列。保留 33,765 行，完整签名重复的记录原样保留。再逐行逐位置验证每个 PTM ID 都稳定对应 HBA-Net JSON 中的一个名称，反向也唯一。在 390 个症状和 811 个药物中，非零 ID 都对应原词表前一项，零号也有独立对应字符串。因而按 ID 使用 PTM 原文词表可以保持签名分区、集合交集和命中数不变。名称本身不用于推断 HBA-Net 图模型的语义能力。数据准备时用标签验证顺序和分组，预测时单独加载无标签输入。

公开仓库没有 run_seeds.py 要求的五组训练超边文件，也没有 README 所列的 hyperedge_mining.py。HBA-Net、HHPL、FMCHS 的数字引自论文表 3。没有对论文的汇总值做配对检验。本地同原文监督对照为独立的 811 个二元逻辑回归，零正例的标签不参与，另以字符 TF-IDF 相似度的平方给 10 与 50 个近邻投票。所有方法都限于各自训练集，主方法不检索病例。

## 从病例生成技能

1. 空记忆下，Magpie 免费 DeepSeek 给出一份与输入无关的初始排名，供第一批训练病例共用。只用它启动流程，不作为逐例无技能基线。以规范主治为单位，用种子 731 打乱训练组，先保留约 4,096 条作练习。将其余 16,131 或 16,163 条的计划和初始排名整体写盘后，揭晓并构造三个阅读工具。练习和证据两部分不共享规范主治。
2. 三种工具分别读连续片段、有间隔的字对和区分前后半的片段。冻结统计后，按相同主治及症状分组形成六个窗口。每窗先保存全部程序产生的排名，后揭晓。前四窗各请求模型提三条技能，观察得失、触发成败的病例、真实标签与过往程序。提案可按历史证据覆盖的片段数选择分支、改变三个工具的权重、补偿低背景标签、奖励或抑制三种读法之间的分歧。代码仅解释有界数值参数。研究者定义操作空间和固定探测，具体选择由模型提出。
3. 每条提案与当时起点、现任在两者都已提交的后续窗口上比较。两项比较各要求至少两窗前五净改善、累计前五净改善、前二十及长尾不下降。多条过关时按两项比较中较小的回缩收益取胜，分子为十六倍前五净命中加前二十净命中，分母为共同考察行数加一千。长尾指证据前缀中频次排名前二十以外的标签。最终评价使用完整训练集前二十定义长尾。
4. masked 可以看固定探测和自己的历史提案，提案时看不到病例与得分，准入仍使用真实得分。relaxed 对真实反馈组的同一批候选按旧准入规则重放，准入取决于加权收益且前五累计不下降。它从未影响提案，不能代表把旧门槛重新接入智能体后的完整轨迹。first 冻结第一次晋升。span 和 uniform 分别固定为连续片段、三种读法等权。
5. 最终从各自完整训练集重建证据，固定程序为每个输入交一套前二十排名。无测试时模型调用、无跨划分规则传递。每个 K 按[作者评价实现](https://github.com/1678206383/HBA_Net/blob/f33c1b57840b724b5ebd3f7a6d81bca001394a72/src/evaluate.py)先逐行计算再取平均，报告五个划分等权均值与样本标准差。按定义一致性复算，不加载上游权重。

## 命令

以下命令在本仓库根目录执行。需先按[原实验](../../case_skills.md#复现)获取 PTM。用新的实验目录可以避免混入先前状态。读取本次提交的 25 份不同训练回复可以离线重建十条轨迹。相同请求共享缓存，尤其是屏蔽组。提示不同会立即报错，离线模式不会使用外部服务。

```powershell
git clone https://github.com/1678206383/HBA_Net.git runs/upstream/HBA_Net
git -C runs/upstream/HBA_Net checkout f33c1b57840b724b5ebd3f7a6d81bca001394a72
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$docs = "docs/case_skills/hba"
python scripts/hba_cases.py prepare
python scripts/learn_hba.py --replay "$docs/training.json" --target runs/exp/hba/rebuild
python scripts/bench_hba.py audit --source runs/exp/hba/rebuild
```

要从上述重放继续离线评分，请在新实验目录中把核对过的轨迹复制到相应种子的标准路径。处理器、浮点库或训练对照版本不同可能令排名摘要变化，此时应另存为新报告。下面的核对命令会拒绝覆盖已有训练轨迹。

```powershell
foreach ($seed in 42,3407,1234,2024,777) {
  foreach ($name in "shown","hidden") {
    $dst = "runs/exp/hba/$seed/$name"
    if (Test-Path -LiteralPath $dst) { throw "已有轨迹 $dst" }
    Copy-Item -LiteralPath "runs/exp/hba/rebuild/$seed/$name" -Destination $dst -Recurse
  }
}
python scripts/bench_hba.py predict
python scripts/hba_cases.py controls
python scripts/bench_hba.py score
```

完整在线复验使用同一免费代理，按以下次序运行。不要把新实验写入已提交的报告路径。只要五个划分中有一个方法的排名缺失，commit 就会拒绝生成提交摘要。score 在核对摘要之后才加载测试参考方。

```powershell
$report = "runs/exp/hba/report"
python scripts/hba_cases.py prepare
python scripts/learn_hba.py
python scripts/bench_hba.py lock --out $report
python scripts/bench_hba.py predict --out $report
python scripts/hba_cases.py controls
python scripts/bench_hba.py commit --out $report
python scripts/bench_hba.py score --out $report
python -m pytest -q tests/test_case_exchange.py
```

主方法与对照的预测计算互相独立，本地对照与训练并行。训练集及测试集的原始行、标签和逐例排名保留在忽略目录。仓库只发布训练回复、决策轨迹、摘要和聚合成绩。
