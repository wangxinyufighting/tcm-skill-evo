# 怎样复核这次研习

## 克隆后直接复算

从本分支仓库根目录执行。第一条命令只用 Python 标准库，无需下载数据或调用模型。后两条需要相应的测试和检查工具。

```powershell
python -S scripts/check_folio.py
python -m pytest -q tests/test_folio.py
python -m ruff check src/tcm_evo/folio scripts/*folio.py tests/test_folio.py
```

程序核验[首批封存](submission.json)、[复核](review_submission.json)、[自主选案](field_submission.json)与结果间的摘要关系，再将 [counts.csv](counts.csv) 与 [sources.json](sources.json) 对照，逐案重算 17 组方法在同一批 130 条主治上的指标。CSV 存放样本序号、症状组、参考长度、有效性和不同 K 下的命中数等计数。开放作答组另存整方长度及命中数。多参考口径按每个 K 分开记录入选参考方的长度和命中数。

这能独立复核汇总计算。仅凭计数不能检查原预测是否命中、重评 21 道术语题或判断模型的中医解释是否正确。公开材料不含完整输入库、逐案作答缓存及访问凭据。

## 准备原数据与冻结对照

完整重做建议使用 Python 3.11，在本分支安装 `python -m pip install -e ".[api,test,sdpr]"`。另准备同级目录 `../tcm-skill-evo-case-skills`，按[旧分支固定版本的准备说明](https://github.com/wangxinyufighting/tcm-skill-evo/blob/543b19c9123d707a5cb18e638afc0a3e309760d4/docs/case_skills.md)放入 [SDPR](https://github.com/ywjawmw/SDPR/tree/a778503f6e809e525650238cd1f79c0bf04bf342) 和 [PTM](https://github.com/yao8839836/PTM/tree/597cf09fece58c787093212c4063c3ca9aeea633)。以下命令仅在**对照目录**执行，已有同版产物可跳过。文本基线会调用模型。

```powershell
python scripts/align_sdpr.py --out runs/exp/inputs
python scripts/sdpr_llm.py --out runs/exp/text_llm --texts runs/exp/inputs --split valid --workers 3
python scripts/sdpr_controls.py --out runs/exp/controls --texts runs/exp/inputs
python scripts/sdpr_reference.py --out runs/exp/sdpr
python scripts/smgcn_reference.py --out runs/exp/smgcn
python scripts/smgcn_reference.py --out runs/exp/smgcn_bce --bce --threads 1
```

原文链接一次性使用症状和药味的精确联合签名。模型预测只读剥离标签的主治投影。评测再从 `runs/upstream/SDPR/data/Herb` 读取参考。对照沿用全验证集筛选的 SDPR 第二阶段第 90 轮、SMGCN 第 200 轮、BCE 变体第 120 轮。[评测脚本](../../scripts/report_folio.py)核验行序、完整投影摘要、模型标识与选择文件。新训练可能产生不同的权重或入选轮数，需单独报告，不能将其冒充原有结果。

## 新开一次研习

回到**本分支**根目录，使用新的输出目录以保留旧结果。Magpie 的本地接口为 `http://127.0.0.1:3425/v1`。客户端要求模型列表明确标出 `workbuddy-ai/deepseek-v4.1-flash` 免费，未获确认就退出。首次运行会下载并校验[《临证指南医案》转录](https://github.com/wanghaisheng/tcm-entity/tree/f9e6807f4f7d897ad752e78bdcb9902a25ac7bae)与 [TCMEval-SDT 的公开训练文件](https://github.com/zhuyan166/TCMEval/tree/main/evaluation/TCMEval-SDT/data)。古籍文件路径、SHA-256 与摘录位置见 [casebook.py](../../src/tcm_evo/folio/casebook.py)，题库摘要见 [concepts.py](../../src/tcm_evo/apprentice/concepts.py)。

```powershell
$shared = @('--source', '../tcm-skill-evo-case-skills/runs', '--out', 'runs/folio/example')
$publication = @('--reports', 'runs/folio/example/reports')
$book = 'runs/folio/sources/367-临证指南医案.txt'
python scripts/study_folio.py all @shared
python scripts/report_folio.py freeze @shared @publication
python scripts/report_folio.py score @shared @publication
python scripts/review_folio.py replicate @shared
python scripts/review_folio.py discussion @shared
python scripts/review_folio.py score @shared @publication
python scripts/field_folio.py practice @shared
python scripts/field_folio.py quiz @shared
python scripts/field_folio.py score @shared @publication
python scripts/audit_folio.py @shared @publication --ptm ../tcm-skill-evo-case-skills/data/raw/PTM/data
python scripts/check_folio.py @shared @publication --book $book
python -S scripts/check_folio.py @publication
```

首批六组在 [37047f1](https://github.com/wangxinyufighting/tcm-skill-evo/commit/37047f1f2a872f7b2eac9a91b5f7267047ea508c) 封存后评分。重复生成、主动查证与选案是看到首批结果后的追查。选案时只读训练主治，9 条初判落盘后才可读对应处方。校勘在选案版评分之后另存，未计入已报告成绩。每步成功后再执行下一步。重复请求即使在温度零也可能产生不同札记，若无法形成后续实验需要的对照，应记录失败条件。

## 已保留本机原始缓存时重放

这组命令沿用本次实际目录，需要保留完整响应缓存、对照产物、原始古籍、题库及本分支的 `data/raw/PTM/data`。也可给第四条 Python 命令追加上文的 `--ptm`。默认与 `docs/folio` 下的封存材料比对。重放不请求模型，缺失或不匹配的响应不能用零分补齐。

```powershell
$localRun = @('--source', '../tcm-skill-evo-case-skills/runs', '--out', 'runs/folio/first')
python scripts/study_folio.py replay @localRun
python scripts/review_folio.py replay @localRun
python scripts/field_folio.py score @localRun
python scripts/audit_folio.py @localRun --replay
python scripts/check_folio.py @localRun --book runs/folio/sources/367-临证指南医案.txt
```

首条重放使用 929 次已缓存回复重新生成原研习、提交和评分。后续命令分别复核追加实验、勘误和计数。详见[学习记录](lessons.md)与[结果及局限](README.md)。
