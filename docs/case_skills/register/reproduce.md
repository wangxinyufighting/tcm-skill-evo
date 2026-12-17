# 复算选择性换位

## 无数据检验

在项目根目录运行。第一条只依赖标准库，检查锁、代码、排名摘要、入选规则、配对差、频段分母和逐组加总，无法替代用逐例数据重算。第二条使用合成训练记录，无需联网。

```powershell
python scripts/check_case_reports.py
python -m pytest -q tests/test_case_register.py
```

## 从训练前缀复放

按[片段实验](../fragments/reproduce.md)和[补全实验](../fragments/coverage/reproduce.md)准备 PTM、SDPR、本地基线、旧实验训练轨迹和已封存的测试预测。分别需要 `runs/exp/fragments` 和 `runs/exp/fragments/completion` 下每个划分的 `shown` 目录。若使用独立回放路径，先将各自的完整目录放入上述位置。下列回放目录初始须为空。

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/register_evidence.py practice
python scripts/diagnose_register.py
python scripts/learn_register.py --replay runs/exp/register_replay
python scripts/lock_register.py --replay runs/exp/register_replay
python scripts/bench_register.py
python scripts/eval_register.py
```

事后诊断需要原生划分完整训练状态。若前面使用回放模式，在干净环境可按下列步骤复制回放的训练状态，已存在的在线状态保留原样。

```powershell
foreach ($seed in "42", "3407", "1234", "2024", "777") {
    foreach ($mode in "shown", "hidden") {
        $out = "runs/exp/register/$seed/$mode"
        if (-not (Test-Path -LiteralPath $out)) {
            Copy-Item -LiteralPath "runs/exp/register_replay/$seed/$mode" -Destination $out -Recurse
        }
    }
}
python scripts/credit_register.py
python scripts/plot_register.py
python scripts/check_case_reports.py
```

绘图可用 `--font` 指定中文字体。计分步骤只使用已提交排名，不因结果变化修改策略。先导中的局部分组重排沿用 scikit-learn 的默认词级切分，正式实验与先导中的单位置换位版本都使用显式字符级切分。

## 线上与锁定

本轮在线运行不带 `--replay` 的学习脚本和锁定脚本，检查 Magpie 免费标记。训练共调用 48 次提案接口，包含重试在内发出 33 次网络请求，21 次从缓存读取。训练后导出 27 个响应键。复放按原提示匹配缓存，不产生联网请求。新在线运行可能有不同返回，应另用独立工作目录保存该次实验的锁与结果。

两次返回在 `skills` 以外附带其他字段，解析时只读 `skills`。第二轮隐藏反馈返回中无合规提案，所有划分复用相同提示。保留这些原始结构供回放，未手改内容。合并 SDPR 共识排名时，作者代码外围的排序器返回列表，首轮写出遇到类型错误。计分前已转换为定长数组并保留无效行。提交 [7951b17](https://github.com/wangxinyufighting/tcm-skill-evo/commit/7951b17) 包含协议、训练复放锁、172 组排名摘要和评分程序。原始训练与测试数据、病例预测、SQLite 和密钥均不提交。
