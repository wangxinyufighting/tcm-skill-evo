# 独立学习前五和补齐规则的协议

[结果与局限](README.md) · [提案回复](answers.json) · [训练与锁定](lock.json) · [提交的排名和候选池](submitted.json) · [计分与复核](scores.json)

## 研究问题与数据边界

[上一轮](../scoped/README.md)把一个改动应用于条件外病例时，前五少命中 90 次，前二十多命中 191 次。一个触发开关会同时放弃前二十的收益。直接用过去某个药名漏掉多少次来校正分数，在种子 42 已揭晓的练习窗口间反复变号。为找可以复用的依据，研究者在历史训练记录中探索了单字、跨字、分句和行文结构。探索中将远距字对与句子结构合并，在 42、3407、1234 的练习病例上相对上轮的固定混合读法分别多命中 105、31、62 个前五，SDPR 却少 47 个。该探索使用过训练目标，只用于设计操作空间。正式学习重新提交候选，每条规则要经过未来训练窗检验。

主检验使用与[五组实验](../hba/reproduce.md)相同的 33,765 条 PTM 记录和 811 个原始标签。根据去引文、规范化、只保留字母数字和汉字后的主治摘要重新分组。将 `digest(["ffe7f65", text_key(text)])` 的前十二个十六进制数位转成整数，模五为零的整组留出。盐值来自上轮提交。训练 27,100 行、21,547 组，测试 6,665 行、5,299 组。分配只看主治。主终点为新划分终版的逐行 P@5，比较只留首轮、屏蔽反馈、训练内选固定程序。每项比较都报告，不在三者中择优。

这个新划分隔离相同主治。PTM 是多轮开发共同使用的数据源，其他历史划分可能出现同一条记录，因而只能作为同源复验。再对原五个 HBA-Net 测试划分和原 SDPR 测试分别学习和评估，作为已观察过测试集上的探索。每个实验自己的训练和测试严格隔离。SDPR 的原文还原依赖标签联合签名，见[原文链接说明](../../case_skills.md#原文还原边界)。SDPR 的组合程序另用此前学习的同症技能。未引入模型训练、外部图或检索病例参与主方法。

## 原文证据

每组先从冷启动的相同常量排名出发。主检验把 23,004 行划给证据前缀，4,096 行用来练习。其余六组沿用[局部技能实验的前缀和练习划分](../scoped/reproduce.md)。新划分的前缀和练习没有相同主治。练习阶段只使用前缀作为证据。测试阶段按同一程序把证据更新至全部训练记录。固定起点取上轮的 fixed_mix，即三种原文读法，加上单个和成对的共现支持，各乘 0.2。SDPR 同样叠加原无技能初稿。所有程序只在起点的前 48 项内调整顺序。同症组合版是单独的比较，仍可调整全部词表。

对每种原文读法，一条记录中的表达去重，仅保留训练证据中至少出现两次的表达。对表达 t 和候选 h，支持为 `(n(t,h) − n(t) P(h))/(n(t)+6)`，P 是训练平滑频率。求和后除以匹配表达数加二的平方根，乘以下表的单位。证据由训练计数产生，推理无需查找历史病例。语料的写作时代、方书体例和预处理都可能影响这些统计，不能把学到的关联认作临床机理。

| 读法 | 使用的信息 | 单位 |
|---|---|---:|
| edge | 各连续汉字段首末字及全文汉字开头两字 | 0.45 |
| shape | 段长、段数、篇幅和部分标点 | 0.45 |
| link | 按汉字顺序计算的有序字对，位置差 4 至 13 | 0.18 |
| distant | 有序字对，位置差 14 至 26 | 0.14 |
| seam | 当前段尾和其后三段内的段首，或两段的段首 | 0.36 |
| letter | 全文去重单字 | 0.32 |

研究者定义读法、步长单位和允许的操作。智能体根据病例提出具体的执行规则。每条规则由读法、逐候选条件、前五系数、补齐系数和文字理由组成。条件可限直接支持、间接支持、常见、稀有、只接受正向证据或只接受负向证据，也可不限。直接支持指基础原文增量为正且不小于两倍加权共现增量。稀有指 P < 0.04。系数范围为 −0.75 到 1.5。文字理由只作审计记录，实际行为以数值和条件为准。负系数会翻转原证据方向。

## 学习与对照

八窗练习按同规范主治或同有序症状的连通分量划开，避免把同一组拆到未来练习窗。第 1、3、5 窗落盘并揭晓后，模型从本窗的换入、换出、命中变化和真实病例产生最多四条提案。每次都比较探测程序相对本窗部署版本的变化，另给最新晋升结果。第 2–3、4–5、6–7 窗，各自对当前程序和候选做完整交叉。一侧含四个候选再加不修改的版本，两侧组合最多 25 套排名，每套都在揭晓前写盘。第 8 窗只执行和记录。

先保持补齐段不变。前五在两窗各不亏、合计至少多命中一次才可替换，选合计最多的，若并列则优先最差一窗收益更高者。再固定这五项，对补齐段比较前二十净命中，用相同规则选择。第六至二十位跳过与前五重复项，整套程序始终只交一份有序列表。后续调用在已通过的规则上累加。单次晋升不代表显著性检验。前五不变时，补齐不会使它变差。反向则不成立。

* first、second 分别保留前一轮、前两轮的决定，包括未晋升的情况。proposal 为首个原始提案。front、back 只执行各自入选的一段。hidden 不看病例、成绩、晋升信息，但晋升仍用真实分数。它衡量提案时获得反馈的价值。
* 固定程序包括原始混合读法、六种单一读法、edge + shape + link 的一单位和半单位两种组合。九个方法全部用相同前缀和练习记录，按 16 倍前五加前二十命中数选择 best_fixed。选择只用练习标签，独立于模型晋升。静态对照在训练揭晓后回放，不能作为在线成绩。
* 所有指标以固定排名计算。每行计算 P、R、F1 再平均，长尾为前五命中且不在该组训练最高频二十种内的个数除以五。配对区间使用 10,000 次有放回的组重采样，主检验与五组复验以规范主治为单位，SDPR 以有序症状为单位。五个划分重复出现的主治也一起重采样。区间未校正多次比较，不包含重训不确定性。
* 预测与证据摘要核对后才打开测试参考。逐位置累积命中独立复算全部逐行分数，SDPR 两个新程序的多参考 P 和 R 另用已校验源码的作者函数复算。oracle_precision 仅使用已揭晓标签测定候选范围的事后上限，不能参与实际选择。

## 运行与重放

先按[上一轮复算说明](../scoped/reproduce.md)取得 HBA-Net、SDPR、PTM、原始输入和训练断点。训练阶段依赖 HBA 的 dataset.json、prior.json 等输入及 SDPR 的训练初稿和 routed 记录。涉及原排名的复核还需保留上一轮的逐行提交文件和评估初稿，摘要应与该轮公开记录相同。没有在仓库公开原始数据、所有草稿和训练权重。实验在 Python 3.12、CPU 单线程 BLAS 下执行。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/motif_cases.py prepare
python scripts/motif_cases.py practice
python scripts/learn_motifs.py --replay runs/exp/motifs/verify
python scripts/check_motifs.py --replay runs/exp/motifs/verify
```

离线重放使用 [answers.json](answers.json)，输出到新的空目录。模型经 Magpie 检查 `workbuddy-ai/deepseek-v4.1-flash` 的 free 标记。最初在线返回和 SQLite 排序后的字段顺序不同，导致后续提示的请求摘要不同。固定传给下一轮的字段顺序后，所有组用已缓存的相同回复重新学习。缓存包含最初的 27 条回复，其中有早期屏蔽提示的不同字段顺序版本。最终 14 条轨迹合计 42 次提案调用，重放没有联网。缺失任何提示会直接失败。上述 check_motifs 逐组核对训练结果，无需测试预测或模型服务。要继续离线复算，按前述协议恢复上一轮逐行排名和草稿，再执行以下命令。

```powershell
python scripts/motif_cases.py controls
python scripts/motif_cases.py test
python scripts/check_motifs.py --replay runs/exp/motifs/verify --restore
python scripts/bench_motifs.py audit --replay runs/exp/motifs/verify
python scripts/bench_motifs.py predict
python scripts/bench_motifs.py commit
python scripts/eval_motifs.py
```

restore 会重新计算训练内的固定对照，把核对过的状态和匹配实验要验证的第一窗反馈安装到推理目录。全部训练提交留在重放目录。实际在线运行需使用新的实验输出目录和本地代理。固定模型的不同请求可能得到不同结果。

```powershell
$report = "runs/exp/motifs/report"
python scripts/motif_cases.py prepare
python scripts/motif_cases.py controls
python scripts/motif_cases.py practice
python scripts/motif_cases.py test
python scripts/learn_motifs.py
python scripts/bench_motifs.py lock --docs $report
python scripts/bench_motifs.py predict --docs $report
python scripts/bench_motifs.py commit --docs $report
python scripts/eval_motifs.py --docs $report
```
