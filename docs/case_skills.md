# 从病例反馈学习可执行技能

**独立患者检验**　[反馈学习与隐藏反馈的配对比较](case_skills/outpatient/README.md) · [训练观察和评分前判据](case_skills/outpatient/protocol.md) · [频次与命中取舍](case_skills/outpatient/patients.png) · [核验与复算](case_skills/outpatient/reproduce.md)

**原文鉴别技能**　[正反例学习、区分收益与逐次退步](case_skills/conditional/README.md) · [先导和预定判据](case_skills/conditional/protocol.md) · [训练和测试对比图](case_skills/conditional/transfer.png) · [核对和复放](case_skills/conditional/reproduce.md)

**原文信息与记忆更新**　[同症状病例中各系统的区分收益](case_skills/renewal/specificity.md) · [上游升级后的经验迁移](case_skills/renewal/README.md) · [高频与其他标签之间的取舍](case_skills/renewal/allocation.png) · [复算和核验](case_skills/renewal/reproduce.md)

**读法分歧与适用范围**　[固定原文和技能，只更换初始排名](case_skills/disagreement/README.md) · [两种排序器的增量](case_skills/disagreement/paired.png) · [冻结记录和复算](case_skills/disagreement/reproduce.md)

**候选纠错实验**　[何时值得引入稀有项，何时应保留前五](case_skills/register/README.md) · [配对区间](case_skills/register/effects.png) · [逐次晋升与错例分解](case_skills/register/diagnosis.json)

**词表补全**　[补齐 58 个缺标项后，智能体怎样学习取舍](case_skills/fragments/coverage/README.md) · [稀有标签和中频标签的分层核查](case_skills/fragments/frequency.md) · [名称嵌套带来的变化](case_skills/fragments/coverage/labels.png)

**原文片段**　[学习区分原文中的重复与独有证据](case_skills/fragments/README.md) · [同提案上限的随机对照与组合枚举](case_skills/fragments/capacity.md) · [配对区间](case_skills/fragments/effects.png)

**上一轮**　[固定候选的排序技能及长尾代价](case_skills/within/README.md) · [两轮晋升后的证据](case_skills/within/retention.json)

**新增实验**　[扩大候选、池内重排和隐藏反馈对比](case_skills/reopen/README.md) · [预先锁定的比较](case_skills/reopen/protocol.md)

**后续实验**　[按条件实际执行的反馈、七组对照与 SDPR 复算](case_skills/interventions/README.md) · [主治分组与前五、补齐独立学习](case_skills/motifs/README.md)

**局部技能实验**　[五组 PTM 验证、SDPR 作者计分与后续改写的净收益](case_skills/scoped/README.md)

**后续实验证据**　[原文技能、SDPR 复算与 5,155 条独立留出](case_skills/readings/README.md) · [HBA-Net 的五个 PTM 划分](case_skills/hba/README.md)。以下保留早期实验记录。

[研究结论](case_skills/results.md) · [主实验测试表](case_skills/test/comparison.md) · [后续实验](case_skills/followup.md) · [反馈机制对照](case_skills/feedback.md) · [完整复现命令](case_skills/reproduce.md)

研究问题是冻结模型能否从已揭晓病例学会改变后续药物排序的程序。任务是预测方书里的标签。标签吻合度不能衡量疗效。整个主方法没有梯度更新，预测时也不取回原病例或访问外部药典。只有对照程序训练模型或做病例检索。

## 现象与可证伪的问题

旧咳喘实验的本地报告 `reports/minimal_loop_dsv41/obs_val_rest647.md` 中，条件卡 P@5 为 31.84%，错配卡为 32.15%。这提示应分别测量药名提示、正确触发和病例迁移。旧结果使用不同的病例和规范化词表，只用来提出假设。

* [ExpeL](https://arxiv.org/abs/2308.10144) 从经验中抽取可复用的见解。[Voyager](https://arxiv.org/abs/2305.16291) 用程序保存技能并借助环境反馈迭代。这里同一主治可对应多方，单次命中很难像游戏任务完成那样证明规则有效。让每个新程序在未来一批未揭晓病例上与旧程序竞争。
* [ACE](https://arxiv.org/abs/2510.04618) 研究长期上下文在反复改写中丢失细节的问题。保留程序版本、触发证据和新旧输出，还需要检查细节是否有用。[技能负迁移研究](https://arxiv.org/abs/2608.11888) 指出表面相关的技能也会误导执行。这里分别做错配、去掉草稿修正和单条修正前瞻对照。
* [SMGCN](https://arxiv.org/abs/2002.08575) 建模症状和药物的多图联系。[SDPR](https://ieeexplore.ieee.org/abstract/document/10840223) 进一步建模证候与治法。要检验技能到底学到了什么，应同时对比症状图模型、原文检索、原文监督学习，以及输入相同但没有技能的智能体。
* [SkeMex](https://arxiv.org/abs/2606.09365) 将交互轨迹提炼成结构化技能，用环境反馈判断何时复用或淘汰。这里能逐项测试程序，进一步区分形成统计证据的病例信息、写程序时的成败摘要和执行后精确的得失反馈。对照应同时保留能用的工具和病例证据，避免把删除全部记忆的损失都归给反思。
* [ReasoningBank](https://arxiv.org/abs/2509.25140) 把成功和失败都作为学习来源。[GEPA](https://arxiv.org/abs/2507.19457) 用执行反馈改进候选程序与提示。这里有明确标签，能逐例计算在同一份草稿、同一主程序上开启一条规则会增加或损失多少命中。变化的主程序会让反例分布也变化，单窗口通过只能提供暂时依据。

## 先确定问题再计分

[SDPR 作者代码](https://github.com/ywjawmw/SDPR/tree/a778503f6e809e525650238cd1f79c0bf04bf342) 的 Herb 划分为 21,755 / 1,162 / 3,443 行。维持原 360 个症状 ID 和 753 个药物 ID，不做别名合并。模型排行榜的前 K 个位置用去重药名，缺位和词表外名称记未命中。R@K 分母为参考方大小，F@K 为逐行 F1 的均值。按行等权。默认报告 K 为 5、10、20。

* **逐行 P@5** 是主要指标。每行只能与自己的原方比。另报训练频次前 20 以外的命中数除以 5，检查是否牺牲了长尾。
* **SDPR P@5** 是指定论文代码的比较口径。[加载器](https://github.com/ywjawmw/SDPR/blob/a778503f6e809e525650238cd1f79c0bf04bf342/utils/load_dataset.py#L114-L164) 按原始有序症状串收集同组所有参考方。[评分器](https://github.com/ywjawmw/SDPR/blob/a778503f6e809e525650238cd1f79c0bf04bf342/utils/batch_test.py#L76-L126) 在每个 K 对每行取命中最多的那一方，并保留最先遇到的并列项。每行仍计一次。不能把两个口径混排。原文方法可以在一组内产生不同预测。
* 配对重采样单位是有序症状组，共 483 个验证组、1,043 个测试组。每次抽入组内全部行，保持原指标的行加权。区间反映固定模型和参考集上的病例抽样波动，不包含重新训练及模型选择的不确定性。验证集为开发集。只允许在验证集选方法，测试集只读冻结排名。

### 原文还原边界

SDPR 不提供 PTM 原始行号。`scripts/align_sdpr.py` 在独立数据准备阶段对 [PTM](https://github.com/yao8839836/PTM/tree/597cf09fece58c787093212c4063c3ca9aeea633) 原始串做子串重建，逐行核对两个原始 ID 文件。再用完整症状集合和完整原始药物集合的**精确联合签名**做有监督的记录链接。这一步用到了各划分的标签，不能描述成无标签还原。无相似度挑选、无模型参与。签名跨划分不重复。若一签名有多条原始记录，固定按 PTM 行序取首条。投给模型的文件只包含病例 ID、症状词和清理书名引文后的主治。训练、验证、测试各自沿用 SDPR 的行号和标签。审计文件仅用于分析。没有给模型 PTM 行号、匹配次数或邻居真值。

| 划分 | 全部对齐 | 匹配多行 | 有多种不同主治 | 规范主治见于训练 |
|---|---:|---:|---:|---:|
| 训练 | 21,755 | 3,587 | 692 | — |
| 验证 | 1,162 | 207 | 37 | 155 |
| 测试 | 3,443 | 64 | 10 | 475 |

另报去除主治有歧义的行和未见主治的子集。首次部署到没有目标药物的病例时，应直接输入其原始描述，不能通过链接恢复输入。相同测试行的差异同时包含信息量和方法差异，所以用原文无技能、原文 RAG 和监督文本基线区分两者。这里不复现 SDPR 的整方检索任务。

## 具体学习过程

1. 先按规范主治成组，再用固定种子打乱训练组。首窗至少 64 例用无经验的 DeepSeek 预测。后续按 2,048 例分窗，边界处保留同文组完整。每窗对前 32 种不同输入额外取得无经验草稿以测量人群外推效果。这个采样设计节省了请求，也造成训练时常无草稿、部署时都有草稿的差异。
2. Magpie 的免费 `workbuddy-ai/deepseek-v4.1-flash` 阅读成功与失败病例、漏药、误报、前一轮程序及得分，写出教训和两条可执行表达式。第一条给每个触发条件和候选药计算证据，第二条组合这些证据、背景率与可选的模型初稿。解释器只接受白名单实数运算，不执行生成的 Python。操作空间和候选评估由研究者设计，具体表达式和术语改写来自模型。文本线索为同一段内 1 至 4 字片段，另有症状词和完整症状组。只暴露至少三条已揭晓训练病例支持的计数。计数本身可以有预测力，必须和静态或条件频率基线比较。
3. 预先落盘本窗全部方案、预测、草稿和对照，再读本窗药物。网络传输失败中止且不提交。无效排名计空，不能生成合法技能时保留原方案。程序胜负使用 0.65 倍逐行 P@5、0.20 倍逐行 P@20 和 0.15 倍窗内 SDPR P@5。挑战者需超过 0.001 才替换首选。该阈值是工程选择，不代表显著性。跨窗保存状态和摘要，恢复和评估时验证历史预测及已揭晓记录的散列，重建计数。每窗的预先首选与揭晓后胜出方案不同，不能把后者的当窗分数当作在线部署成绩。
4. V1 只学习排序程序。V2 加入草稿术语改写，允许智能体根据历史案例提议衰减或共享草稿信号。V3 前瞻比较同一程序单条开关改写，至少两次净命中为正的胜例且胜多于负才启用，并用全窗与有草稿子集按 3 比 1 评价程序。子集内逐行 P@5 和 P@20 权重为 4 比 1。V4 将每条线索的分数减去该药与线索独立时的程序输出，以检验重复计入背景概率是否损害效果。提示词也随轮次更新，各版之间不构成严格单因素消融。
5. 冻结验证时 `agent` 和去技能对照共用原文 DeepSeek 的同一份预测。另报去掉草稿、只给程序症状词且无草稿、保留最终证据但换回最初的程序、打乱病例与证据簿查询的对应关系、禁用术语改写。打乱查询保留草稿和全局统计，会改变每例触发的药名分布，只能检验病例与证据的对应关系。

### 从失败迁移

进一步的 `same_pool` 先固定每例原前 20 名的无序集合，使用原草稿和另一例的主治证据对它重新排序。并列按固定词表处理。它保留候选生成阶段的真实线索，隔离排序阶段的线索作用。此对照的 P@20 应与原方案完全相同。

在开发集上，V4 与文本逻辑回归的逐行 P@5 分别为 37.75% 与 38.50%。按清理后的主治字数分层，少于 9 字时为 33.93% 与 30.99%，40 字及以上时为 42.35% 与 44.22%。后者包含 204 行。V4 在高频 20 个标签之外的命中数除以总槽位为 10.67%，文本回归为 13.18%。这提示长描述的重叠片段可能反复强化高频药。开发时还试过非相邻字对、按长度和先验缩放，以及用历史漏报减误报。直接给 V4 的片段纠错项乘 0.15 在验证达到 38.64%，改到 0.4 跌到 36.57%。这些是研究者的探索性试验，用于设计提示和反例工具，不是智能体的成绩。开发集反复使用过，不能作为最终检验。

* V5 在每个触发条件下记录原首选程序的前五漏报数 M 和误报数 F，以全部已揭晓行的对应率 U、V 为背景。自动对照在 M=NU、F=NV、C=NP 时的输出。漏报和误报始终对照**揭晓前**首选，避免用当窗胜者回填。智能体同时重写主排序与纠错。验证 P@5 为 35.89%，去掉草稿为 37.47%。把草稿强度、正文处理和纠错耦合在一起使归因困难。
* V6 固定 V4 的主程序学习流程，另请同一个 DeepSeek 写加性纠错程序。每窗揭晓前，分别保存原首选和逐条加纠错后的完整排名。按逐行 P@5 与 P@20 的差值以 4 比 1 加权，乘以当窗行数累计。按累计量除以样本数加 4,096 的和，保留两条，允许模型每轮补充两条。至少检验两窗、胜多于负且累计正收益才可用。评估时 `no_errors` 将反例计数置为独立背景。如果程序还依赖其他特征，该对照未必等价于完全移除纠错，完全移除可对比 V4。
* V7 进一步让模型读到每条纠错造成的换位胜、负、平局次数和一对真实反例，并明确区分表达式的变量作用域，提示尝试不同量级的调整。没有让智能体读取验证或测试标签。保留旧程序的确定性请求缓存，同一训练流避免再次请求相同草稿。
* V8 在纠错通过至少两窗后，模型再练习修改原程序。反馈包括实际改动、成功和失败实例及配对得分。候选操作包括调整强度、简化为全文分支、区分长短文本和自主探索。针对开发时观察到的强度敏感性给了系数范围提示，因此并非完全无引导发现。V7 的一条说明把 L 误解为整篇长度，实际执行时 L 一直是片段长度，V8 显式指出这一点。采用新的纠错程序仍需再经过两窗相对于主程序的前瞻检验。它没有被要求在每窗都击败旧纠错，因此另报与前一版本的差值。程序表达式比生成的自然语言说明更适合核查。

这里的 V1 到 V8 仅是本次病例实验的版本号，与仓库旧版协议编号无关。固定对照 `count` 取各原文线索经验率的均值排序，`smoothed` 使用研究者指定的回缩量 10、原文平方根折减、少量关键词、整组与草稿证据。两者使用相同的计数，不调用学习出的公式或术语改写。

完整比较表的 JSON 也包含作者版本的 NDCG 和 Rank-MRR。前者的理想顺序来自实际前 20 个预测的命中向量排序，后者依赖参考方中药物的原始顺序。常规逐行 NDCG 以参考方标签数与 K 的最小值作为理想命中数。注意两种 NDCG 的分母不同。

## 复现

使用仓库根目录，另需 NumPy 2.x、支持安全加载和显式安全类路径的 PyTorch 版本。本机实验使用 CPU。受限环境下可先只跑离线测试。Magpie 客户端在建立连接时检查模型列表中的免费标记。试验数据库、原始文本、单例输出、外部项目与权重均留在忽略的目录中。

```bash
git clone https://github.com/ywjawmw/SDPR.git runs/upstream/SDPR
git -C runs/upstream/SDPR checkout a778503f6e809e525650238cd1f79c0bf04bf342
git clone https://github.com/yao8839836/PTM.git data/raw/PTM
git -C data/raw/PTM checkout 597cf09fece58c787093212c4063c3ca9aeea633
python scripts/align_sdpr.py --out runs/exp/inputs
python scripts/sdpr_llm.py --out runs/exp/llm --split valid
python scripts/sdpr_llm.py --out runs/exp/text_llm --texts runs/exp/inputs --split valid --workers 3
python scripts/sdpr_controls.py --out runs/exp/controls --texts runs/exp/inputs
python scripts/sdpr_reference.py --out runs/exp/sdpr
python scripts/smgcn_reference.py --out runs/exp/smgcn
python scripts/smgcn_reference.py --out runs/exp/smgcn_bce --bce --threads 1
python scripts/smgcn_reference.py --out runs/exp/smgcn42 --seed 42 --threads 1 --patience 30
python scripts/audit_sdpr.py --out runs/exp/audit_sdpr.json
python scripts/evolve_case_skills.py --out runs/exp/agent --texts runs/exp/inputs
python scripts/evolve_case_skills.py --out runs/exp/revised_replay --texts runs/exp/inputs --revised --cache runs/exp/agent/cache.sqlite
python scripts/evolve_case_skills.py --out runs/exp/gated --texts runs/exp/inputs --gated --cache runs/exp/agent/cache.sqlite
python scripts/evolve_case_skills.py --out runs/exp/center --texts runs/exp/inputs --center --cache runs/exp/agent/cache.sqlite
python scripts/evolve_case_skills.py --out runs/exp/errors --texts runs/exp/inputs --errors --cache runs/exp/agent/cache.sqlite
python scripts/evolve_case_skills.py --out runs/exp/repair --texts runs/exp/inputs --repair --cache runs/exp/agent/cache.sqlite
python scripts/evolve_case_skills.py --out runs/exp/transfer --texts runs/exp/inputs --transfer --cache runs/exp/agent/cache.sqlite
python scripts/evolve_case_skills.py --out runs/exp/practice --texts runs/exp/inputs --practice --cache runs/exp/agent/cache.sqlite
python scripts/eval_case_skills.py --run runs/exp/agent --texts runs/exp/inputs --drafts runs/exp/text_llm/valid/bare/predictions.json --out runs/exp/v1 --curve
python -m pytest -q tests
```

其他版本评估时更换 `--run` 与 `--out`。冻结测试使用 `--split test`，去掉 `--curve`，并更换草稿路径。图模型选定检查点后用同命令加 `--test`。比较脚本接受 `--arm 名称=预测目录` 多次，目录内必须已有完整的 `predictions.json`。建议设置单线程 BLAS 以避免并行程序争用。

### 离线复现与锁定

训练阶段的 [结构化模型输出](case_skills/train_responses.json) 以原始请求的 SHA-256 为键，只含模型返回的排名、程序和术语改写。它不含参考方、模型请求正文或网络凭据。重放仍需按相同版本重新准备公开数据，每一轮重新构造输入、预测、揭晓并评分。任何请求变化都会中止。验证和测试比较还需要对应的无技能、RAG 和图模型预测，实时模型服务变化可能影响重跑。这些结果不能用于临床选药。

```bash
python scripts/evolve_case_skills.py --out runs/exp/replayed --texts runs/exp/inputs --practice --replay docs/case_skills/train_responses.json
python scripts/eval_case_skills.py --run runs/exp/replayed --texts runs/exp/inputs --drafts runs/exp/text_llm/valid/bare/predictions.json --out runs/exp/v8 --curve
python scripts/diagnose_case_skills.py --run runs/exp/replayed --texts runs/exp/inputs --eval runs/exp/v8 --out runs/exp/growth
```

原实验先用 `--predict-only` 生成冻结的无技能和 RAG 输出，再用 `scripts/lock_case_skills.py` 根据八个完整版本的逐行验证 P@5 选出主方法。并列取较早的版本。锁文件记录训练状态、输入、草稿和源数据摘要。评估带 `--lock` 会核对摘要、最终程序和术语表。对比报告另列未见原文、无歧义、正文未显式包含两字及以上词表药名及三者交集。词表子串检测可能把普通词误判为药名。

### 训练对照的复现差异

* SDPR 仓库只提供第一阶段序列化对象，缺少原始加载器要求的部分文件。直接从指定版本的对象读取第一阶段网络与图，第二阶段调用上游注意力、前向传播和多任务损失。比照作者脚本用 512 例抽样、步长 6、搜索上界 26、温度 0.3、学习率 0.00002。保留加载对象原有的损失分母 1,024。CPU 端缓存图、合并稀疏分块、只对不同的负例组合计算无填充注意力。训练种子 1,234。初始化与旧软件环境、浮点运算次序可能不同。按验证集 SDPR P@5 每 10 轮选点，连续 5 次未改善则停止，最多 2,000 轮。区别于作者脚本未实际启用的提前停止。报告本机复现，不将其称作论文原数值。
* SMGCN 采用 SDPR 仓库的 PyTorch 类和 [原作参数](https://github.com/yuanyuansiyuan/ICDE-2020-SMGCN/blob/43f13083f8e38fbb6d169dc23de5f09af4de05f3/SMGCN.sh)，从当前训练集重建三张图。另列替换成二元交叉熵的稳定性对照。两种损失必须分开标注。
* 在 S1 的五行训练样本上，对照上游代码，稀疏图加速前后输出完全一致，100 个负例分数最大绝对误差小于 0.000001。原检查点携带的症状药物图与仅由训练集重建的图一致，症状共现图和药物共现图分别有 82 和 426 个矩阵元素不同。无法仅凭差异断定原因。原始加权损失的 SMGCN 在种子 1234 上不稳定，加跑种子 42 并延长等待收敛的轮数，避免只与失败训练比较。
* 原文检索按训练语料字符 1 到 3 元 TF-IDF 余弦相似度取前 8 例给同一 DeepSeek。ID 检索使用症状集合 Jaccard。另算相似度平方加权的 10 和 50 近邻投票，以及同一文本特征的逐药逻辑回归。检索和回归程序都不在主方法的调用路径上。
