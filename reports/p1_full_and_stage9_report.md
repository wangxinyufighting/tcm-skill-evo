# P1 全量结果与 Stage 9 DiffSkill 单医生冒烟报告

**范围：** P1 Stage 4–8 三医生完整运行，Stage 9 仅医生 `108635` 的前 100 例训练流与 100 例 val。底层模型保持冻结，结果仅来自已落盘 P1 train/val 产物。结果 JSON：[`runs/p1_full/results.json`](../runs/p1_full/results.json)；Stage 9 快照：[`runs/p1_full/stage9_diffskill_smoke.json`](../runs/p1_full/stage9_diffskill_smoke.json)。

> **数据访问注记：** 研究方核实规范 GroupSplit seed=42 为 train 18,000 / val 2,000 / test 5,000，三者互斥；P1 三位医生的 1,500 训练和 300 val 记录分别完全属于规范 train/val，与冻结 test 交集为零。原官方 split 的 4 组跨组重复已弃用。按各医生 P1 ID 清单聚合前缀（本报告不输出具体 ID）：108635 train `gc_test_` 357/500 (71.4%)、val 21/100 (21.0%)；124126 为 347/500 (69.4%)、19/100 (19.0%)；182 为 374/500 (74.8%)、19/100 (19.0%)；合计 train 1,078/1,500 (71.9%)，val 59/300 (19.7%)。`gc_test_` 是原始 Parquet split 的来源标签，不是规范 split 标签；[选样代码](../scripts/run_p1_t0_analysis.py#L691)按 `case_id` 字典序取每位医生训练集前 500 条，因此 `gc_test_` 来源占比较高。验证集按医生用 seed 42 打乱，抽取 100 条后再排序。证据见 [P0 报告](p0_rationale_induction_report.md) §1.1、L145、L340 与 [`src/rskill/data.py`](../src/rskill/data.py#L399) 的原始 ID 生成和 L518–599 的 GroupSplit/manifest 实现。

> **边界问题披露：** 当前 runner 在 [`scripts/run_p1_experiment.py`](../scripts/run_p1_experiment.py#L3075) 先调用 `load_gancao_emr()`；该函数会逐份读取官方 `train/valid/test` Parquet（[`src/rskill/data.py`](../src/rskill/data.py#L369-L399)），之后才在内存中套用规范 split manifest（runner L3076–3078）。因此本轮 runner 启动时确实物化了规范 test 的原始记录，违反了冻结集不得读取的要求。可见的下游取样、训练、评测仅指定规范 train/val。全量标签映射仍在进程中，未经逐请求审计，具体限制见第 13 节。本轮离线补充只读取 P1 结果汇总、独立的三医生清单、对应 val 预测和 Judge 产物，未加载原始数据、全量划分或冻结集。

## 1. 完成范围与 Stage 4 计数

| 阶段 | 已完成范围 | 可核查计数 |
|---|---|---:|
| Stage 0–3 | 沿用此前的参照和进化方法产物 | 交接时已有 53 个 SQLite 缓存 |
| Stage 4 | 12 个非 DC、非 Oracle LLM 方法的 LLMRationaleJudge | 102/102 个独立 Judge 文件；每医生 34 个 |
| Stage 5 | 修复版 dynamic_cheatsheet 从训练流 0–500，step 100/250/500 val + Judge | 3×500 train；9 个 checkpoint 评测/Judge |
| Stage 6 | B1 三臂 + B2 两臂，三医生各 100 val + Judge | 15 个 arm×doctor 评测单元；9 个新 Judge 文件，基线重用 6 个 |
| Stage 7 | 6 个低预算读病例 LLM 参照 | 6×3×100=1,800 val；按设计无 Judge |
| Stage 8 | 三医生各自前 500 训练流 d0 草稿 | 1,500 草稿；1,499 个有效、1 个无效；截断 0 |
| Stage 9 | 108635×100 train/100 val 两种应用 | 2 arms；100 val；100/100 train 和 val d0 均复用 |

既有 `runs/p1_full/bge_m3_embedding_cache.npz` 中 3,297 个 1,024 维向量覆盖 B2 的 600 条记忆及 300 条 val 查询，文件保留未覆盖；Stage 4–8 的 resume 从已有产物恢复，没有新增嵌入服务调用。

`12×3×3=108` 是把每个方法都当成 3 个独立 checkpoint 的名义格数；`zero_shot_llm` 的 3 个 checkpoint 使用同一医生不变输出，故每医生只落一份 invariant Judge。唯一文件数因此是 `3×(11×3+1)=102`。进度条 `72/102` 是当时已落盘的唯一 Judge 文件数（不是最终数）；最终为 102/102。`judge/` 目录总计 121 个 JSON：102 Stage 4、9 Stage 5、9 Stage 6 新增、1 Stage 9；Stage 6 的另外 6 个 arm 复用了 Stage 4 的 ExpeL-full 与 ReasoningBank 基线 Judge。

## 2. 统计口径

P1 以三医生等权平均为宏指标，对照为 `zero_shot_llm`、`case_rag_k5`、`zero_shot_profile`。每个差值均为方法减对照。1,989 格宏差值中，585 格有补充配对推断，1,224 格只报告差值，180 格因无 Judge 不适用。Stage 6/7 沿用按医生与 `text_key` 组合键成簇后合并的口径，n=300。

### 2.1 原检验与补充范围

原 [分医生检验](../scripts/run_p1_experiment.py#L1485) 的 3,645 行完整保留。每个医生、检查点、对照和指标分别做 Holm 校正。全部方法族对其余 17 种方法校正 P@5、F1@15、NC-F1@15（40%），对有 Judge 的其余 12 种方法校正证候语义分。8 种进化方法另成一族，覆盖这四项及 F1@5、NDCG@5、证候等价率、治法等价率、治法语义分。

本次 [补充分析](p1_full_paired_supplement.csv) 覆盖三个检查点和三个对照。宏平均按检查点、对照和指标分别校正，Cov@5 用 17 方法族，四项 Judge 各用 12 方法族，另列各项的 8 方法族。共 945 行，含 585 个不同差值及 360 个重叠的进化方法比较。分医生新增 1,647 行，每医生 549 行，包含 Cov@5 两族及证候等价率、治法等价率、治法语义分的 12 方法族。已保存的检验不替换。补表 `scope` 中 `doctor_1` 至 `doctor_3` 按报告开头数据访问注记的医生列出顺序，`macro` 为等权宏平均。

### 2.2 配对与重采样

三医生清单的 [唯一文本计数](../scripts/run_p1_t0_analysis.py#L731) 与 [评测簇数](../src/rskill/metrics.py#L385) 均为每医生 100 例、100 个 `text_key`。去除跨检查点复用后，144 份 val 预测及 111 份 Judge 均与相应清单一一对应，三份清单合计 300 个互异验证 ID。每医生内一例即一簇，按排序后的验证 ID 对齐，仅在内存中处理键。现有清单和逐例产物没有原始 `text_key` 映射，[既有合并统计](../scripts/analyze_p1_interim.py#L220) 又加了医生前缀，无法证实跨医生文本互异。300 指三个医生层内合计的簇数，跨医生同文产生的相关性无法估计。

先逐项核对 162 个 Cov@5 和 468 个 Judge 分医生点估计，全部与原表相符（绝对误差小于 10⁻¹²）。[补算程序](../scripts/p1_paired_inference.py) 用 seed 42 一次生成三个独立的医生抽样块，每层有放回抽取 100 簇，重复 5,000 次。同层各方法、对照、指标和检查点共享抽样，先在层内求配对差，再将同轮三个差值等权平均。按 [原双侧检验](../src/rskill/stats.py#L47) 取 2.5% 和 97.5% 分位区间，记原差为 Δ、抽样差为 Δ′，令 B 为 |Δ′ − Δ| ≥ |Δ| 的次数（浮点容差 10⁻¹⁵），双侧 p = (B + 1) / 5,001。原检验按文本键排序，补算按验证 ID 排序，有限次抽样结果不要求相同。

Judge 直接使用 [原评分规则](../scripts/run_p1_experiment.py#L1231) 的等价指示与语义分。Cov@5 每次重算该医生抽中病例有效 Top-5 药名的去重并集大小，除以固定医生活跃词表大小，预测失败计空列表。覆盖率对稀有药和重复抽样敏感，分位区间可能偏移，作为探索性结果解读。

下表的显著数汇集全部检查点和对照的全部方法族，阈值为各族内 p_holm < 0.05，未再跨族校正。后三列举第 500 步 ExpeL 减 Case RAG k=5 的同族宏差值，均用原始量纲。区间未作多重校正。

| 指标 | 显著数 / 比较数 | 示例差值 | 示例 95% CI | 示例 p_holm |
|---|---:|---:|---:|---:|
| Cov@5 | 133/153 | -0.0191 | [-0.0304, -0.0057] | 0.0110 |
| 证候等价率 | 4/108 | +0.0033 | [-0.0567, +0.0600] | 1.0000 |
| 证候语义分 | 20/108 | -0.0214 | [-0.0472, +0.0039] | 0.7231 |
| 治法等价率 | 4/108 | -0.0133 | [-0.0567, +0.0300] | 1.0000 |
| 治法语义分 | 7/108 | -0.0082 | [-0.0290, +0.0121] | 0.9640 |

### 2.3 无法补算的指标

现有 [P1 结果](../scripts/run_p1_experiment.py#L1550) 和 [中期汇总](../scripts/analyze_p1_interim.py#L438) 未保存逐例处方指标，隔离产物也没有 val 处方金标准。P@5 缺逐例 Top-5 命中数，F1@10/15 缺逐例命中数与金标准药数，NDCG@5 缺各名次命中标记与理想折损增益，NC-F1@15（30%/40%/50%）缺各阈值去核心后的逐例命中和分母。MacroR@5 需要每次重新统计各药的金标准出现数及命中数，再对当次出现的药等权平均，缺逐例金标准药集合。以上八项各 153 格均无法新增宏推断，分医生亦仅保留原检验范围。未用汇总 p 值、置信区间或相关系数反推样本。

[逐医生指标](p1_full_metrics_by_doctor.csv) · [宏平均指标](p1_full_macro_metrics.csv) · [宏平均差值与检验](p1_full_macro_deltas.csv) · [原分医生检验](p1_full_paired_contrasts_by_doctor.csv) · [补充检验](p1_full_paired_supplement.csv) · [逐例 F1@15–证候语义分相关](p1_full_correlations.csv)。宏差值表按 `contrast_family` 为进化方法选 8 方法族，其余选全部方法族。`macro_p_holm` 为补算结果，`p_holm_by_doctor` 只列原分医生结果，新增分医生检验请查补表。

## 3. P1 主结果：18 方法 × 3 checkpoint

百分比是三医生均值；NonCore F1 的主阈值为训练集医生级药物频率 ≥40%，30%/50% 仅作阈值敏感性分析。Judge 指标为同医生同 checkpoint 的 LLMRationaleJudge 等价率与语义分。

| Step | 方法 | P@5 | F1@10 | F1@15 | NDCG@5 | MacroR@5 | Cov@5 | NC-F1@15 30% | NC-F1@15 40% | NC-F1@15 50% | 证候等价 | 证候语义 | 治法等价 | 治法语义 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | Global frequency | 63.1% | 39.5% | 44.0% | 66.1% | 2.8% | 1.6% | 9.7% | 18.2% | 26.4% | N/A | N/A | N/A | N/A |
| 100 | kNN k=5 | 71.1% | 46.7% | 52.5% | 71.5% | 5.1% | 13.5% | 31.3% | 36.8% | 42.1% | N/A | N/A | N/A | N/A |
| 100 | kNN k=10 | 73.3% | 48.2% | 53.1% | 74.7% | 4.7% | 10.3% | 29.0% | 35.7% | 42.0% | N/A | N/A | N/A | N/A |
| 100 | Zero-shot LLM | 46.5% | 30.7% | 34.5% | 47.1% | 7.6% | 23.7% | 20.9% | 23.5% | 28.3% | 28.0% | 44.6% | 18.0% | 38.3% |
| 100 | Zero-shot profile | 64.7% | 40.1% | 43.9% | 67.0% | 4.6% | 11.0% | 16.7% | 23.5% | 31.9% | 30.3% | 46.5% | 17.0% | 37.9% |
| 100 | Case RAG k=5 | 60.4% | 39.3% | 44.6% | 61.2% | 8.1% | 23.0% | 30.8% | 34.6% | 39.0% | 32.0% | 48.1% | 19.7% | 40.2% |
| 100 | Case RAG k=5 + profile | 67.9% | 43.0% | 48.4% | 69.4% | 6.3% | 15.2% | 23.0% | 29.0% | 37.3% | 30.0% | 46.6% | 20.3% | 40.0% |
| 100 | Case RAG k=10 | 62.3% | 40.6% | 46.4% | 63.5% | 8.9% | 22.5% | 31.7% | 35.8% | 40.3% | 32.3% | 49.6% | 22.0% | 41.0% |
| 100 | Oracle syndrome+treatment | 53.5% | 34.0% | 36.6% | 55.9% | 9.0% | 24.4% | 21.1% | 24.0% | 29.3% | N/A | N/A | N/A | N/A |
| 100 | Oracle + formula | 60.8% | 36.0% | 37.6% | 62.8% | 10.7% | 25.7% | 22.3% | 24.8% | 30.4% | N/A | N/A | N/A | N/A |
| 100 | STaR rationale | 59.9% | 39.6% | 45.3% | 60.3% | 7.7% | 19.6% | 30.5% | 34.5% | 39.3% | 29.0% | 46.8% | 14.7% | 38.3% |
| 100 | ExpeL full | 63.7% | 41.1% | 46.6% | 65.5% | 7.5% | 18.6% | 30.0% | 34.9% | 38.8% | 27.0% | 45.7% | 17.7% | 39.3% |
| 100 | Dynamic cheatsheet | 64.3% | 40.8% | 44.7% | 66.4% | 7.5% | 17.8% | 29.1% | 33.9% | 38.1% | 21.0% | 40.9% | 17.0% | 39.4% |
| 100 | ACE | 64.0% | 40.2% | 45.6% | 65.4% | 7.2% | 18.2% | 29.4% | 34.6% | 38.7% | 21.7% | 39.8% | 10.0% | 33.5% |
| 100 | HypoGeniC | 61.0% | 38.2% | 41.0% | 63.3% | 6.6% | 18.2% | 25.4% | 29.8% | 32.6% | 25.7% | 44.5% | 15.0% | 37.6% |
| 100 | HtT | 58.1% | 35.7% | 39.6% | 59.4% | 7.4% | 16.3% | 23.0% | 27.2% | 31.7% | 25.0% | 43.0% | 20.0% | 38.6% |
| 100 | Training-free GRPO | 59.0% | 36.0% | 39.5% | 60.5% | 6.9% | 17.5% | 25.9% | 29.2% | 33.0% | 25.0% | 45.2% | 18.3% | 38.9% |
| 100 | ReasoningBank | 58.0% | 37.1% | 43.0% | 58.9% | 7.7% | 21.6% | 28.5% | 32.7% | 37.0% | 25.3% | 45.0% | 19.7% | 39.5% |
| 250 | Global frequency | 63.8% | 39.6% | 44.4% | 66.4% | 2.8% | 1.6% | 6.2% | 15.0% | 27.3% | N/A | N/A | N/A | N/A |
| 250 | kNN k=5 | 73.1% | 47.6% | 53.5% | 74.3% | 5.9% | 15.7% | 33.2% | 38.6% | 43.8% | N/A | N/A | N/A | N/A |
| 250 | kNN k=10 | 75.9% | 49.8% | 55.7% | 77.5% | 5.4% | 12.7% | 33.4% | 39.9% | 45.7% | N/A | N/A | N/A | N/A |
| 250 | Zero-shot LLM | 46.5% | 30.7% | 34.5% | 47.1% | 7.6% | 23.7% | 20.9% | 23.5% | 28.3% | 28.0% | 44.6% | 18.0% | 38.3% |
| 250 | Zero-shot profile | 63.3% | 40.3% | 44.6% | 65.2% | 4.8% | 11.5% | 17.6% | 24.0% | 33.0% | 32.3% | 46.3% | 16.0% | 37.9% |
| 250 | Case RAG k=5 | 61.5% | 40.0% | 46.5% | 62.3% | 9.3% | 22.2% | 31.9% | 35.7% | 40.5% | 29.7% | 47.4% | 17.7% | 39.0% |
| 250 | Case RAG k=5 + profile | 66.8% | 43.8% | 49.3% | 68.4% | 6.4% | 15.2% | 25.4% | 31.3% | 38.7% | 28.3% | 46.7% | 21.0% | 40.6% |
| 250 | Case RAG k=10 | 62.5% | 40.5% | 47.5% | 63.5% | 9.4% | 22.9% | 33.6% | 37.2% | 41.8% | 35.3% | 49.9% | 17.7% | 38.6% |
| 250 | Oracle syndrome+treatment | 53.5% | 34.0% | 36.6% | 55.9% | 9.0% | 24.4% | 21.1% | 24.0% | 29.3% | N/A | N/A | N/A | N/A |
| 250 | Oracle + formula | 60.8% | 36.0% | 37.6% | 62.8% | 10.7% | 25.7% | 22.3% | 24.8% | 30.4% | N/A | N/A | N/A | N/A |
| 250 | STaR rationale | 59.8% | 39.6% | 45.5% | 60.8% | 8.7% | 21.3% | 31.1% | 35.2% | 39.8% | 27.7% | 46.6% | 17.3% | 39.5% |
| 250 | ExpeL full | 65.2% | 41.2% | 47.1% | 66.7% | 8.4% | 20.4% | 32.2% | 36.2% | 40.1% | 26.0% | 45.2% | 15.7% | 38.0% |
| 250 | Dynamic cheatsheet | 61.2% | 40.0% | 44.8% | 63.3% | 7.0% | 17.9% | 29.7% | 33.3% | 38.5% | 23.7% | 43.2% | 21.7% | 39.0% |
| 250 | ACE | 66.5% | 40.6% | 45.9% | 67.7% | 7.9% | 20.2% | 30.9% | 35.1% | 39.0% | 21.3% | 40.6% | 15.0% | 36.6% |
| 250 | HypoGeniC | 60.6% | 37.1% | 40.1% | 62.6% | 7.2% | 20.5% | 23.3% | 27.6% | 31.2% | 32.7% | 48.5% | 19.3% | 39.8% |
| 250 | HtT | 58.7% | 37.5% | 41.0% | 60.4% | 6.3% | 16.1% | 23.9% | 28.2% | 32.9% | 26.3% | 44.9% | 20.7% | 39.2% |
| 250 | Training-free GRPO | 61.2% | 37.5% | 41.1% | 61.8% | 6.9% | 16.9% | 26.8% | 30.6% | 34.3% | 25.3% | 46.5% | 20.3% | 39.8% |
| 250 | ReasoningBank | 59.9% | 38.5% | 43.8% | 61.0% | 8.0% | 19.0% | 29.8% | 33.5% | 38.1% | 25.3% | 44.4% | 20.3% | 39.2% |
| 500 | Global frequency | 64.1% | 39.8% | 44.3% | 67.1% | 2.8% | 1.6% | 6.7% | 15.1% | 26.6% | N/A | N/A | N/A | N/A |
| 500 | kNN k=5 | 72.9% | 48.5% | 55.1% | 72.8% | 6.2% | 17.0% | 34.8% | 40.5% | 45.9% | N/A | N/A | N/A | N/A |
| 500 | kNN k=10 | 77.4% | 51.0% | 56.5% | 78.5% | 6.0% | 13.9% | 34.4% | 40.9% | 46.7% | N/A | N/A | N/A | N/A |
| 500 | Zero-shot LLM | 46.5% | 30.7% | 34.5% | 47.1% | 7.6% | 23.7% | 20.9% | 23.5% | 28.3% | 28.0% | 44.6% | 18.0% | 38.3% |
| 500 | Zero-shot profile | 64.4% | 40.8% | 45.0% | 67.0% | 4.9% | 12.0% | 17.2% | 23.5% | 32.8% | 28.7% | 46.4% | 15.7% | 37.9% |
| 500 | Case RAG k=5 | 61.5% | 40.9% | 47.5% | 62.5% | 8.9% | 22.1% | 32.5% | 36.6% | 41.6% | 27.7% | 47.3% | 20.3% | 40.3% |
| 500 | Case RAG k=5 + profile | 67.8% | 44.2% | 49.7% | 69.5% | 6.9% | 16.6% | 25.4% | 30.9% | 39.2% | 28.7% | 46.8% | 19.0% | 39.5% |
| 500 | Case RAG k=10 | 61.9% | 41.3% | 47.7% | 63.2% | 8.4% | 21.6% | 33.0% | 37.3% | 41.9% | 29.3% | 48.1% | 18.7% | 38.7% |
| 500 | Oracle syndrome+treatment | 53.5% | 34.0% | 36.6% | 55.9% | 9.0% | 24.4% | 21.1% | 24.0% | 29.3% | N/A | N/A | N/A | N/A |
| 500 | Oracle + formula | 60.8% | 36.0% | 37.6% | 62.8% | 10.7% | 25.7% | 22.3% | 24.8% | 30.4% | N/A | N/A | N/A | N/A |
| 500 | STaR rationale | 59.5% | 40.4% | 46.9% | 60.1% | 8.5% | 21.4% | 32.7% | 36.7% | 41.3% | 22.7% | 44.4% | 17.3% | 38.6% |
| 500 | ExpeL full | 64.9% | 41.9% | 48.5% | 67.2% | 7.1% | 20.1% | 33.2% | 37.8% | 40.8% | 28.0% | 45.2% | 19.0% | 39.5% |
| 500 | Dynamic cheatsheet | 63.3% | 40.3% | 44.4% | 64.7% | 7.6% | 16.9% | 29.0% | 32.5% | 37.3% | 27.7% | 45.0% | 14.7% | 38.2% |
| 500 | ACE | 56.7% | 33.9% | 38.1% | 57.7% | 6.8% | 19.0% | 26.7% | 30.7% | 33.4% | 20.7% | 35.9% | 9.7% | 30.2% |
| 500 | HypoGeniC | 59.2% | 36.5% | 40.2% | 61.6% | 6.5% | 18.3% | 22.9% | 28.1% | 31.2% | 30.0% | 46.5% | 20.3% | 39.3% |
| 500 | HtT | 60.2% | 37.6% | 41.1% | 61.7% | 6.6% | 15.9% | 23.0% | 27.4% | 32.8% | 30.3% | 46.4% | 20.3% | 38.7% |
| 500 | Training-free GRPO | 61.3% | 38.4% | 41.8% | 62.0% | 7.6% | 18.5% | 26.3% | 30.5% | 34.3% | 26.7% | 45.6% | 15.3% | 39.0% |
| 500 | ReasoningBank | 59.9% | 37.8% | 42.5% | 61.0% | 7.7% | 18.6% | 27.9% | 31.8% | 36.2% | 23.7% | 42.4% | 18.3% | 38.4% |

第 500 步，kNN k=10 的宏平均 F1@15（56.55%）和 NC-F1@15（40.90%）均居首。其 NC-F1@15 比 Case RAG k=5 高 4.29 个百分点，三位医生 108635、124126、182 对应的 17 方法族 p_holm 依次为 0.0216、0.1578、0.0336。

逐例相关性使用处方 **F1@15** 与证候语义分（[计算代码](../scripts/run_p1_experiment.py#L1478)）。有 Judge 的 13 种方法提供 117 组分医生结果（每组 n=100）和 39 组合并结果（每组 n=300）。其余 5 种无 Judge。第 500 步合并样本中，ExpeL 的 Pearson r=0.066、Spearman ρ=0.053，Case RAG k=5 为 0.027、0.016，ACE 为 0.496、0.451。相关性表列出未经多重校正的双侧 p 值。跨医生合并相关可能受医生间差异影响。

## 4. 调用、token 与端点

逐方法逐医生逐 checkpoint 的累计训练、主训练、curator、val 和 Judge 成本在 [成本附表](p1_full_costs_endpoints.csv)。其中累计训练各 checkpoint 不是独立新增量；应以 `live_calls`、`cache_hits` 和 `finish_reasons` 分列读取，token 列按 ledger 记录，缺值即不可追溯。`endpoints` 是缓存响应的端点来源标签，部分旧行保留 `legacy` 后缀；不能把它等同为 Stage 6–9 的实时 HTTP 请求分布。
各 cost ledger 记录 arm/method 级 prompt/completion/reasoning/total tokens；没有可复核的逐端点 token 细分，故不能按端点响应数比例反推 token 消耗。

以下只计首次有实网请求的阶段窗口，两端共用相同的阶段耗时分母。每格依次列成功次数、占本阶段成功数的比例、成功次数/秒和该端峰值在途数。耗时包括阶段内计算、等待和请求。Stage 4–5 运行时尚无这套路由计时，无法核算同口径分端吞吐。

| 窗口 | 耗时（秒） | WorkBuddy | OpenCode Go | 合计峰值在途 |
|---|---:|---:|---:|---:|
| Stage 6 | 806.906 | 2,674 / 99.04% / 3.3139 / 8 | 26 / 0.96% / 0.0322 / 4 | 8 |
| Stage 7 | 683.531 | 1,795 / 99.72% / 2.6261 / 6 | 5 / 0.28% / 0.0073 / 1 | 6 |
| Stage 8 | 435.828 | 1,499 / 99.93% / 3.4394 / 6 | 1 / 0.07% / 0.0023 / 1 | 6 |
| Stage 9 | 134.812 | 212 / 97.25% / 1.5726 / 8 | 6 / 2.75% / 0.0445 / 2 | 8 |
| 合计 | 2,061.077 | 6,180 / 99.39% / 2.9984 / 8 | 38 / 0.61% / 0.0184 / 4 | 8 |

四个窗口共尝试 6,218 次，传输成功 6,218 次，失败 0。两端各窗口均无额外重试，结束时剩余冷却为 0，未标记额度耗尽。遥测没有显示 429 或失败触发的端点冷却，也无法判断服务商内部是否限速。成功传输仍可能产生无效草稿。详见[路由遥测](p1_endpoint_router_telemetry.csv)。

Stage 8 的 WorkBuddy 累计占用 2,555.976 秒，峰值 6，因此至少有 425.996 秒在途。Go 的一个请求占用 18.688 秒。两端占用时长下界之和超过同一窗口 435.828 秒约 **8.86 秒**，证实存在两端同时在途。这里按[调度器持有请求槽位的时间](../src/rskill/llm.py#L1196)计算，精确重叠时刻和其他阶段的双端重叠时长无法从峰值反推。

Stage 6–9 的 `auto_dual` 由顺序回退改为并发调度，让各医生共享端点容量。使用已校准的 WorkBuddy（`http://127.0.0.1:3425/v1`）和 OpenCode Go（`https://opencode.ai/zen/go/v1`），全局上限分别为 8、4。[调度器](../src/rskill/llm.py#L1132)从可用端点中优先选择延迟指数移动平均 ×（在途数 + 1）最小者。合计服务时长除以完成数，WorkBuddy 平均 1.71 秒、Go 平均 18.96 秒。请求偏向响应较快的 WorkBuddy，符合该选择规则。遥测的 `avg_latency_seconds` 为窗口末的指数移动平均。

并发路由和 5 个双端单测在独立提交 `5658ad64d11d067a35e7424b7fe94b7069148508` 中，提交时间为北京时间 03:37:20，Stage 6 首个计时窗口于 03:38:53 开始。[测试源码](../tests/test_rskill.py#L418)覆盖优先路由与切换、双端失败脱敏、共享并发上限、在途去重与缓存复用、缓存优先与额度隔离。缺少带时间戳的启动前测试结果，无法确认 Stage 6 前的通过数。

**三文件离线验收。** 早先的 63 项通过来自含未提交 DiffSkill 代码和测试的工作区。该测试副本多两项，且冒烟用例显式提供了 `endpoint`。独立提交 `e77bf350` 上 60/61 通过，未提供该参数的原冒烟用例在 Stage 8 写汇总时失败。修复仅让 [Stage 8](../scripts/run_p1_experiment.py#L2477) 和 [Stage 9](../scripts/run_p1_experiment.py#L2877) 的 `opencode_disabled` 字段沿用历史缺省值，模拟调用仍走原有 Mock 路径。修复后的隔离源码快照运行 `python -m pytest tests/test_rskill.py tests/test_rskill_methods.py tests/test_diffskill.py`，61/61 通过。

Stage 0–5 在并发版恢复时的 `pre_stage6_endpoint_router` 为零尝试，Stage 6–8 再汇总亦为零尝试。Stage 6 成本表中 ExpeL full 和 ReasoningBank items only 的 6 组 Judge 复用旧账本，合计 1,200 次不重复计费。Stage 6 新增 900 次验证和 1,800 次 Judge。旧 `opencode_ledger` 未反映并发路由，实网尝试按 scheduler 统计。

## 5. 修复版 Dynamic Cheatsheet 与截断控制

归档 `dc_truncated_control` 的整段 curator 缓存（共 763 次，其中 749 次截断，附表中同一医生的两行快照共用该医生的整段分母）显示 98.0%–98.46% 的 `finish_reason=length`，各医生 step100 与 step250 快照相同，且只记录 4–5 次更新。修复版增加了记忆项落盘和可增长快照：step500 的 memory 约为 5–12 条、3,334–4,110 估计 token；三个 checkpoint 的走势和对应 val 效果见 [DC 对照表](p1_dynamic_cheatsheet_truncation.csv)。

**修复版没有消除 curator 截断。** step500 curator 累计截断率仍为 62.5%–69.3%（全训练调用数口径为 39.3%–44.3%）；修复版第 100/250/500 步的宏平均 F1@15 为 44.70% / 44.77% / 44.38%，NC-F1@15 为 33.94% / 33.27% / 32.54%。快照已变化，截断仍频繁。归档控制只保留训练 cost/meta 与 step100/250 快照，没有同口径 val/Judge 指标，无法给出控制组与修复组效果差值；本报告不从不同历史运行拼造因果对比。

## 6. Stage 6：B1/B2 消融

| Arm | P@5 (95% CI) | F1@15 (95% CI) | NC-F1@15 (95% CI) |
|---|---:|---:|---:|
| expel_full | 64.9% [61.3%, 68.4%] | 48.5% [46.5%, 50.5%] | 37.8% [35.6%, 40.0%] |
| expel_insights_only | 61.1% [57.9%, 64.4%] | 42.9% [41.0%, 44.7%] | 32.0% [30.0%, 34.0%] |
| expel_retrieval_only | 62.3% [59.0%, 65.5%] | 47.2% [45.1%, 49.3%] | 36.8% [34.5%, 39.0%] |
| reasoning_bank_items_only | 59.9% [56.6%, 63.1%] | 42.5% [40.7%, 44.4%] | 31.8% [29.8%, 33.8%] |
| reasoning_bank_items_plus_source | 62.4% [59.1%, 65.5%] | 46.4% [44.4%, 48.3%] | 35.1% [33.0%, 37.3%] |

| 计划差值 | Metric | Δ | 95% CI | p | p_holm | Holm family |
|---|---|---:|---:|---:|---:|---|
| expel_insights_only_vs_expel_full | p@5 | -3.7% | [-6.1%, -1.3%] | 0.0026 | 0.0078 | B1 pairwise p@5 (3 planned contrasts) |
| expel_insights_only_vs_expel_full | f1@15 | -5.6% | [-6.8%, -4.4%] | 0.0002 | 0.0006 | B1 pairwise f1@15 (3 planned contrasts) |
| expel_insights_only_vs_expel_full | noncore_f1@15 | -5.8% | [-7.5%, -4.1%] | 0.0002 | 0.0006 | B1 pairwise noncore_f1@15 (3 planned contrasts) |
| expel_retrieval_only_vs_expel_full | p@5 | -2.6% | [-5.2%, 0.1%] | 0.0602 | 0.1204 | B1 pairwise p@5 (3 planned contrasts) |
| expel_retrieval_only_vs_expel_full | f1@15 | -1.3% | [-2.7%, 0.1%] | 0.0698 | 0.0698 | B1 pairwise f1@15 (3 planned contrasts) |
| expel_retrieval_only_vs_expel_full | noncore_f1@15 | -1.1% | [-2.8%, 0.8%] | 0.2420 | 0.2420 | B1 pairwise noncore_f1@15 (3 planned contrasts) |
| expel_insights_only_vs_expel_retrieval_only | p@5 | -1.1% | [-4.1%, 1.7%] | 0.4723 | 0.4723 | B1 pairwise p@5 (3 planned contrasts) |
| expel_insights_only_vs_expel_retrieval_only | f1@15 | -4.3% | [-6.0%, -2.7%] | 0.0002 | 0.0006 | B1 pairwise f1@15 (3 planned contrasts) |
| expel_insights_only_vs_expel_retrieval_only | noncore_f1@15 | -4.7% | [-7.0%, -2.6%] | 0.0002 | 0.0006 | B1 pairwise noncore_f1@15 (3 planned contrasts) |
| reasoning_bank_items_plus_source_vs_reasoning_bank_items_only | p@5 | 2.5% | [0.6%, 4.5%] | 0.0100 | 0.0100 | B2 pairwise p@5 (1 planned contrast) |
| reasoning_bank_items_plus_source_vs_reasoning_bank_items_only | f1@15 | 3.8% | [2.8%, 4.8%] | 0.0002 | 0.0002 | B2 pairwise f1@15 (1 planned contrast) |
| reasoning_bank_items_plus_source_vs_reasoning_bank_items_only | noncore_f1@15 | 3.3% | [1.8%, 4.7%] | 0.0002 | 0.0002 | B2 pairwise noncore_f1@15 (1 planned contrast) |

Stage 6 `n=300`，差值方向是 contrast 名称中的前项减后项。B1 三个 pairwise 对照按每个指标 3 个 planned contrasts 校正；B2 每个指标只有 1 个 planned contrast。分医生对比仅存原始 p 值，校正适用于三医生合并结果。详见 [Stage 6 附表](p1_stage6_results.csv)。

## 7. Stage 7：低预算病例参照与预算前沿

| Arm | 整池估计 token 均值 | 每次完整 prompt token 均值 | P@5 | F1@15 | NC-F1@15 | Judge |
|---|---:|---:|---:|---:|---:|---|
| casebook_10 | 3218 | 4237.7 | 60.9% | 45.1% | 31.6% | 未执行 |
| casebook_25 | 7826 | 9453.1 | 63.0% | 46.8% | 34.7% | 未执行 |
| casebook_50 | 15984 | 18490.7 | 63.7% | 46.8% | 34.4% | 未执行 |
| case_rag_k5_pool_10 | 3218 | 2148.3 | 56.8% | 41.8% | 30.0% | 未执行 |
| case_rag_k5_pool_25 | 7826 | 2109.2 | 59.1% | 42.9% | 31.8% | 未执行 |
| case_rag_k5_pool_50 | 15984 | 2153.4 | 57.5% | 43.4% | 32.5% | 未执行 |

![3 医生 P1 与 Stage 7 记忆预算前沿](figures/p2_memory_budget_frontier_full.png)

总图对每个方法、每个检查点的预算和 NC-F1@15 分别取三医生均值，每医生 100 例 val。左侧列出 10 个未单独计量记忆文本的参照，账面零值不能作为零检索成本，Oracle 使用答案标签。右侧横轴为估计 token（对数刻度），进化方法取第 100/250/500 步的快照大小，圆点随步数变大。纵轴为核心药阈值 40% 的 NC-F1@15。

Stage 7 的 10/25/50 指每医生原型池病例数。[整池预算](../src/rskill/baselines.py#L109)按池内每条文本裁至 320 字符并加入药名后估算 token，三医生取均值。Casebook 展示全池，RAG 每次仅检索至多 5 条，因此整池预算相同而[完整提示用量](p1_stage7_results.csv)不同。原型池与持久技能快照的成本口径也有差异。

| 医生 | 分医生预算前沿 |
|---|---|
| 108635 | ![doctor 108635](figures/p2_memory_budget_frontier_108635.png) |
| 124126 | ![doctor 124126](figures/p2_memory_budget_frontier_124126.png) |
| 182 | ![doctor 182](figures/p2_memory_budget_frontier_182.png) |

## 8. Stage 8：d0 草稿

Stage 8 共 `1500` 条训练草稿，成功解析 `1499`，截断 `0`，实际调用 `1500`，温度 `0.0`、max_tokens `1024`。唯一无效草稿属于 124126（499/500 有效）。108635 和 182 各 500/500 有效，因此未影响冒烟。Stage 9 读取 108635 的草稿文件，训练仅使用前 100 条。训练和验证各命中 100/100 条 d0。

## 9. Stage 9：108635 单医生 DiffSkill 冒烟

| 方法 | n | P@5 | F1@10 | F1@15 | NDCG@5 | MacroR@5 | Cov@5 | NC-F1@15 30% | NC-F1@15 40% | NC-F1@15 50% | 证候等价 | 证候分 | 治法等价 | 治法分 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| global_freq | 100 | 78.2% | 46.6% | 51.7% | 81.7% | 2.9% | 1.6% | 0.0% | 7.7% | 21.7% | N/A | N/A | N/A | N/A |
| zero_shot_llm | 100 | 42.0% | 27.1% | 32.7% | 42.7% | 6.3% | 23.1% | 15.9% | 18.1% | 26.7% | 24.0% | 41.8% | 6.0% | 30.6% |
| zero_shot_profile | 100 | 75.8% | 45.0% | 51.6% | 78.4% | 3.8% | 8.2% | 5.3% | 12.2% | 31.0% | 26.0% | 43.6% | 11.0% | 31.6% |
| case_rag_k5 | 100 | 57.2% | 36.2% | 45.5% | 57.5% | 6.4% | 22.2% | 25.6% | 29.3% | 37.8% | 27.0% | 45.0% | 12.0% | 33.2% |
| expel | 100 | 67.2% | 40.7% | 48.5% | 69.4% | 4.9% | 14.9% | 20.7% | 27.4% | 35.1% | 23.0% | 42.7% | 11.0% | 34.8% |
| knn_k10 | 100 | 84.2% | 52.7% | 59.8% | 85.7% | 4.0% | 9.2% | 20.5% | 30.6% | 42.8% | N/A | N/A | N/A | N/A |
| diffskill | 100 | 43.6% | 27.4% | 33.0% | 43.9% | 6.3% | 23.1% | 15.9% | 18.2% | 26.8% | 21.0% | 41.4% | 11.0% | 31.7% |
| diffskill_programmatic | 100 | 42.0% | 27.1% | 32.7% | 42.7% | 6.3% | 23.1% | 15.9% | 18.1% | 26.7% | N/A | N/A | N/A | N/A |

Stage 9 的完整指标也保存在 [Stage 9 结果表](p1_stage9_results.csv)；样本外支持数、逐批提案/按原因拒收/接受数见 [批次诊断表](p1_stage9_batch_diagnostics.csv)。五批共 15 个提案、接受 1、转 pending 8；拒收原因计数：too-many-clauses 2、ungrounded 1、low-support 2、Wilson threshold 6；其余 hard reject 原因 0。类别计数是拒收/复核事件，不是互斥 proposal 行数：同一 pending 候选可跨批复核并再次记 reject。Pending 与 accepted 也属于状态转移，不按互斥类别相加。Active skill 的批次 OOS support 依次为 6、7、8；最终 `active=1, pending=3`。
Stage 9 的 zero-shot/case-rag/expel Judge 指标复用 Stage 4 中 108635、step100、同一 100 例 val 的落盘结果；global frequency 与 kNN 无 Judge。`diffskill_programmatic` 是程序化处方应用，不调用 Judge；因此 Judge N/A 不代表分数为 0。

同一 100 例 val 上，两种应用的技能触发率均为 8%。LLM 臂只对 8 例发起应用请求，其余 92 例沿用 d0。与零样本相比，LLM 臂 F1@15 高 0.23 个百分点（p_holm=0.4991），NC-F1@15 高 0.10 个百分点（p_holm=1）。程序化臂这两项均与零样本持平。与 Case RAG k=5 相比，两臂这两项均较低（各 p_holm=0.0004，每对照每指标校正两臂）。LLM 臂逐例 F1@15 与证候语义分的 Pearson r=0.095，Spearman ρ=0.070。

DiffSkill LLM application 与 programmatic application 的 NC-F1@15 差 `0.1%`；本冒烟不据此做泛化结论。Judge 只用于 LLM 应用：证候等价 `21.0%`、语义分 `41.4%`，治法等价 `11.0%`、语义分 `31.7%`；每项 n=100，5000 次 bootstrap、seed42。

**批次接受技能原文（全量，因仅有 1 条）：**

```text
[DS005] (oos_supp=8, prec=38%, ΔNC_F1=+0.5pp, util=0.043)
触发条件：[全部满足] 过敏体质 / 眼痒
差分操作：SUPPRESS(桂枝)：症见鼻痒喷嚏偏风热，医师未用桂枝温散。
临床理法：证候:风热痰浊、气机郁滞 | 治法:疏风通窍、清热化痰、理气养血 | 该医师在鼻病发作期偏好辛夷配伍柴胡、黄芩、蝉蜕、石菖蒲等疏风清热通窍之品，少用苍耳子、白术、桂枝等温补固涩药。
```

Stage 9 使用 `tfidf_svd_offline`，保留 Stage 4–8 已有的 BGE-M3 缓存。启动检查时 SSH、服务脚本和解释器可用，GPU 4 实际为 RTX 4090，已有其他进程占用。因此冒烟回退到本地嵌入，没有启动远端服务或本机隧道，也未干预原占用进程。嵌入差异可能影响近邻检索，结果仅代表本次配置。

**实现版本限制。** `results.json` 与 `stage9_diffskill_smoke.json` 的五批诊断一致，`rejected_too_many_clauses` 合计 2，`pruned_ops_count` 合计 27，提案及修订重试计数均为 0。剪枝计数可含复核事件，不能按独立技能数解读。前两项字段与未提交的 DiffSkill 改动吻合，[交付版从头训练的批次诊断](../src/rskill/methods/diffskill.py#L2650) 不生成它们。两臂[共用技能快照](../scripts/run_p1_experiment.py#L2663)，[程序化臂也加载该快照](../scripts/run_p1_experiment.py#L2716)。子句拒收、样本外操作筛选和提案预算差异可能影响两臂，应用重试还可能影响 LLM 臂。[旧快照可恢复批次诊断](../src/rskill/methods/diffskill.py#L2714)，未留存可核验的当时源码快照，无法确定各步运行的确切版本或量化分数影响。表中保留历史实测值，未用交付代码重跑冒烟。

## 10. 记忆快照摘录与问题

8 种进化方法在医生 108635 的第 100/250/500 步各选一条非标题内容，合计 24 条。STaR 保留抽象推理，三个检查点所选文字相同。其余 7 种方法各有 3 条不同摘录。详见[记忆快照来源、选择规则和脱敏摘录](p1_memory_snapshot_excerpts.csv)。

问题与建议：

1. DC 修复后仍有高 curator length 截断率，建议后续独立实验检查 curator 输出长度/增量更新策略，并在更改 protocol 或预算前另行版本化；本次结果口径不改。
2. Stage 7 没有 Judge，不能把病例参照的处方指标误读为理法等价性结论。
3. Stage 9 只有一位医生、100 例验证和 1 条被接受技能，是范围受限的 smoke test；尚不能支持三医生或 500 步结论。
4. 历史 Stage 4–5 的 scheduler request window 没有与当前路由一同记录；逐方法成本 ledger 可复核调用/token，而 endpoint router 的可靠 attempt 分布从 Stage 6 开始。
5. runner 启动时物化全体原始 Parquet 的数据边界问题需要单独修复后才能声称字面意义上的 test 不读取；本报告与本次离线构建不再访问源 test。

## 附录索引

- [每医生 18×3 指标、阈值与 memory size](p1_full_metrics_by_doctor.csv)
- [三医生宏平均指标](p1_full_macro_metrics.csv)
- [宏平均差值、区间和 p_holm](p1_full_macro_deltas.csv)
- [原分医生配对 bootstrap](p1_full_paired_contrasts_by_doctor.csv)
- [宏平均和分医生配对补充检验](p1_full_paired_supplement.csv)
- [每方法调用、token、截断和端点来源](p1_full_costs_endpoints.csv)
- [F1@15 与证候语义分逐例相关性](p1_full_correlations.csv)
- [Stage 6 B1/B2 汇总与 Holm 检验](p1_stage6_results.csv)
- [Stage 7 分医生/pooled 结果](p1_stage7_results.csv)
- [Stage 9 应用与基线指标](p1_stage9_results.csv)
- [Stage 9 配对差值与 p_holm](p1_stage9_contrasts.csv)
- [Stage 9 五批诊断](p1_stage9_batch_diagnostics.csv)
- [Stage 6–9 方法级 cost ledger](p1_stage6_9_costs.csv)
- [Stage 6–9 scheduler endpoint telemetry](p1_endpoint_router_telemetry.csv)
- [Dynamic Cheatsheet 截断/记忆走势](p1_dynamic_cheatsheet_truncation.csv)
- [8 种方法的 24 条记忆快照摘录](p1_memory_snapshot_excerpts.csv)

Windows 工作区分支 `research/rationale-induction`。使用 `python scripts/build_p1_full_stage9_report.py --summaries-only` 从汇总重建，复用补充检验表、归档对照表和记忆摘录。具备隔离 P1 产物时可加 `--paired` 重新生成补充检验，无需调用模型。

## 13. 数据访问路径审计与边界

本节区分物理读取、规范划分、下游样本选择和证据限制。启动时 runner 在 [`scripts/run_p1_experiment.py:3071–3078`](../scripts/run_p1_experiment.py#L3071) 调用 `HerbNormalizer.from_repo` 与 `load_gancao_emr`；后者逐份读取官方 train/valid/test Parquet，并把全部病例文本和处方标签组装成 `CaseInput`/`CaseGold`（[`src/rskill/data.py:369–410`](../src/rskill/data.py#L369)）。之后 `apply_saved_splits` 用已有 seed=42 清单按 ID 建立 train/val/test 对象（[`src/rskill/data.py:619–627`](../src/rskill/data.py#L619)）。所以冻结规范 test 的病例内容确实在 runner 启动时被物理读入并物化；不能表述为“从未读取”。

下游范围按静态调用点可见为：训练流由医生 manifest 的 train ID 截取前 500（Stage 9 前 100），评估流只由 val ID 取 100；Stage 6/7/8/9 的 `engine.run` 使用这些列表（例如 [`scripts/run_p1_experiment.py:1640–1641`](../scripts/run_p1_experiment.py#L1640)、[`2538–2542`](../scripts/run_p1_experiment.py#L2538)）。医生词表、核心药统计和全局活跃词表使用规范 train（`canon_train`），不是规范 test（例如 runner L1278–1284、L2544–2546）。`gc_golds` 则由全量 loader 返回并作为完整 `GoldStore` 映射传入；静态代码中未见将 test ID 列表传入训练、预测、Judge 或指标函数，但没有做逐请求运行时捕获，故此结论限于可见调用路径，不能扩成对所有间接路径的绝对保证。GroupSplit/manifest 依赖病例键与 split ID，规范拆分过程及 P1 train/val/test 互斥依据见本报告数据注记和 P0 报告。

另有一个独立于病例 Parquet 的词表路径：`HerbNormalizer.from_repo` 读取 `kb/herb_aliases.json`，并在文件存在时读取 `data/raw/PTM/data/herbs_contains.txt` 建立 `known_canon`（[`src/rskill/data.py:141–164`](../src/rskill/data.py#L141)）。历史工作区测试 `test_herb_normalizer_handles_sku_and_processing` 曾使用该 raw 词表。交付版单测仅使用仓库内的别名表（`ptm_herbs_path=None`），本次独立验收未读取 raw。该词表不是逐例病历或处方记录，但其词汇来源是否覆盖规范 test 才出现的药名未经原始数据访问审计，可能产生全局药名词汇可见性；历史测试使用过该词表，未读取 test Parquet 病例。

可见请求按选定 train/val 流构建，训练流提供记忆和案例检索。BGE 缓存覆盖 B2 的 600 条训练记忆和 300 条验证查询，其他条目来源未逐条核实。全量 gold 映射和分组信息均曾进入进程，[加载器](../src/rskill/data.py#L418)还对全库建立患者分组。未发现按规范 test 选样、拟合模型或评估的调用点。现有汇总无法证明请求正文、日志和历史缓存完全没有隐性影响。

本次补充分析使用 `--summaries-only --paired`，读取三医生专用的 `p1_single_doctor_splits.json`、对应的 P1 验证预测与 Judge 逐例输出，并用结果汇总交叉核对。逐例键和配对数据只在内存中使用，附表只写聚合统计。未访问原始病例、全库划分、全量金标准、冻结集或模型缓存。第 14 节的类型计数沿用上次专项核对。

后续运行建议：先离线导出并固定仅含规范 train/val 的 CaseInput/CaseGold 文件，再让 runner 只加载该隔离产物；将 test ID/标签从进程可见的 `GoldStore` 移除，把病历处理和评估配置设为 allowlist；药名规范词表改用与该评估数据独立、明确版本化的词表；在端点、日志、SQLite cache 和 embedding cache 的写入边界加 split 标签及运行时拒绝 test。当前结果未重算或改口径；本报告中的 GroupSplit 零交集说明的是规范划分关系，不否认 runner 曾物理读取其 test 内容。

交接记录注明旧进程以 `--max_stage 8` 启动，曾设置 SQLite 同名保护目录。保护目录若阻止客户端打开 SQLite，会在该客户端请求前报错。缺少该进程的退出码、固定事件及目录删除时间记录，无法确认是否触发此错误、是否在首笔新请求前停止或何时清理。最终产物和恢复窗口的零尝试只说明后续运行状态。收尾检查时未发现匹配的 runner、嵌入服务、隧道、18432 监听或保护目录。

## 14. Stage 9 药名解析聚合审计

按交付源码定位，`DiffSkillAgent` 的 d0 与 LLM application 使用共享 `parse_prescription_response`（[`src/rskill/methods/base.py:53–105`](../src/rskill/methods/base.py#L53)，调用点 [`src/rskill/methods/diffskill.py:1856`](../src/rskill/methods/diffskill.py#L1856)、[`2008–2017`](../src/rskill/methods/diffskill.py#L2008)）；`_extract_list` 将列表项转换成字符串后才交给 normalizer（[`src/rskill/baselines.py:310–315`](../src/rskill/baselines.py#L310)）。若某个 herbs 项是对象，当前代码会 `str(object)` 而不会读取嵌套的 `name`；programmatic 臂则对已缓存 d0 药名执行确定性操作，不解析 LLM herb 项（`diffskill.py:1928–1956`）。此前按清单匹配 Stage 9 使用的 train/val 输出，离线统计 `raw_response` 与规范化 `herbs` 字段，仅保留聚合计数：train d0 100/100 例，raw response 可解析 100，`herbs` 字段为 list 100，原始 list 元素 str/dict/other=`1779/0/0`，受影响例 0/100；val d0 100/100 例，raw 可解析 100，字段为 list 100，元素 `1769/0/0`，受影响例 0/100；DiffSkill LLM 臂最终输出 100/100 例（含 92 条沿用的 d0），raw 可解析 100，字段为 list 100，元素 `1771/0/0`，受影响例 0/100。三组 normalized 预测元素均为字符串，分别 1777、1764、1766 个，形似对象残片均为 0；raw response 缺失或不可解析均为 0。以上给出 d0 两组各 100 的分母及应用臂 100 的分母，未输出 prompt、标签、病例字段或 ID。该 Stage 9 实际输出未见先导实验所疑的对象项截断；解析器的一般对象输入边界仍存在，但不据此改动当前指标。历史实现与交付源码的差异见第 9 节。
