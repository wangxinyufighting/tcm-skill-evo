# 复核这次跨来源研究

## 只用发布的材料

在仓库根目录用 Python 3.10 以上版本运行以下两条命令。均不需要联网或安装第三方包。

```powershell
python -S scripts/check_clinic.py
python -S scripts/clinic_errors.py
```

第一条检查封存摘要、各组病例与分母是否一致，从 [247 案计数](exam/counts.csv)和 [1,162 行计数](ptm/counts.csv)重新计算均值和配对均值差。第二条计算两组都有效时的得失与多选。每行的 `n`、`ref`、`hit` 分别指预测数、参考数和交集大小。`sy` 是证型，`law` 是治法，`rx` 是药味，`group` 是同组药对。`q5` 和 `q10` 为单参考前缀命中数，`m5` 和 `m10` 是多个参考中的最大命中数，`n5` 和 `n10` 是对应的参考长度。平均只纳入该指标有参考的题。结构无效的预测在有参考时计零，缺少参考和作答错误分开。

这些计数支持复核指标和错误归因，无法从中重建原始病例、复核方解原意或验证模型原答。病例和逐案作答、模型缓存、密钥、对照权重均未上传。训练历史见 [learning.json](learning.json)，包括每轮的变化、拒绝原因和原稿摘要。[overlap.json](overlap.json) 保存了文字高度重叠的行号与比例。

## 从原始来源重做

本分支在 Python 3.12 上运行。执行 `python -m pip install -e ".[api,test]"`。按 [PTM 链接与基线准备](../folio/reproduce.md)说明准备相邻目录 `../tcm-skill-evo-case-skills/runs`，本分支在 `data/raw/PTM/data` 也需要固定版 [PTM](https://github.com/yao8839836/PTM/tree/597cf09fece58c787093212c4063c3ca9aeea633) 词表。没有原对照可先完成专家题，PTM 对照需要旧分支生成的全验证输入和预测。旧分支的训练不属于本次智能体的学习过程。

`fetch` 从两个公开仓库的固定提交下载已脱敏的数据文件，核对 SHA-256，详见 [corpus.py](../../src/tcm_evo/clinic/corpus.py)。所有模型调用要求本地 Magpie 在 `http://127.0.0.1:3425/v1/models` 明确标记 `workbuddy-ai/deepseek-v4.1-flash` 免费，模型客户端读取 `MAGPIE_API_KEY`。使用新的记录与报告目录避免覆盖本次结果。分阶段执行，每步成功再继续。

```powershell
$run = @('--out', 'runs/clinic/example')
$report = @('--reports', 'runs/clinic/example/public')
python scripts/study_clinic.py fetch
python scripts/study_clinic.py learn @run
python scripts/study_clinic.py readback @run
python scripts/study_clinic.py index @run
python scripts/study_clinic.py method @run
python scripts/study_clinic.py exam @run
python scripts/report_clinic.py freeze exam @run @report
python scripts/report_clinic.py score exam @run @report
python scripts/audit_clinic.py exam @run @report
python scripts/study_clinic.py ptm @run --arms blank indexed
python scripts/report_clinic.py freeze ptm @run @report
python scripts/report_clinic.py score ptm @run @report
python scripts/audit_clinic.py ptm @run @report
python -S scripts/check_clinic.py @report
```

原实验分别启动各组，考查的无技能组可在研习前执行。预先确定 PTM 的两组后也可并行生成。题目和主治的预测都只依赖冻结材料。接口中断时用相同目录与参数重跑，已落盘部分会核验。新模型调用即使温度零也可能产生不同判断。

## 本机缓存复核

本机原始记录保存在 `runs/clinic/v1`。以下命令从 SQLite 一致性副本在临时空目录重算，不访问推理服务。比较原始计划、提交、各轮知识、摘要、成绩、配对重采样和事后诊断，找不到原始请求即停止。未保留原缓存时只能重做新试验或使用上述公开计数复核。

```powershell
python scripts/replay_clinic.py --out runs/clinic/v1 --subject exam
python scripts/replay_clinic.py --out runs/clinic/v1 --subject ptm
python -m pytest -q tests/test_clinic.py
python -m ruff check src/tcm_evo/clinic scripts/*clinic*.py tests/test_clinic.py
```

第一次运行后，整理了校验函数和目录名，用相同回复逐项比对了十五轮的 60 份原卷、回执、更新及书稿，以及八次引证勘误。最终报告绑定的代码和模型材料以封存摘要为准。

## 一项复算器勘误

首次对 PTM 计分后，离线检查程序把多参考中每个方法自行选中的参考长度也当作各组共有字段。该断言不符合作者的评价规则。756 行在 K 为 5 时的入选参考长度不同，745 行在 K 为 10 时不同。已经修正为检查共同的行号、症状组及原始单参考长度。保留[专家题原始封存](exam/first_seal.json)和[PTM 原始封存](ptm/first_seal.json)。与更正后的 submission.json 逐字段对照，只有 `code.check_clinic.py` 指纹改变。两张 CSV 逐字节相同，所有均值、胜负数、区间和双有效差值不变。未重新请求模型。

最终在本机重放了 4,005 份考查答案及全部中间研习过程，程序从临时空目录生成的两套结果和事后核查均与发布版完全相同。可在本地使用 `python scripts/replay_clinic.py --out runs/clinic/v1` 同时验证两组。
