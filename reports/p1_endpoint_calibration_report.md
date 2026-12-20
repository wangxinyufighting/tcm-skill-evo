# P1 端点口径校准实验报告：OpenCode Go (`deepseek-v4.1-flash`) vs Magpie WorkBuddy

> **最终门控判定**：✅ **EQUIVALENT (PASS)**（主检验 **6/6** 项达标；合并 `n=200` 检验 **PASS**）。
> **实验元数据**：生成时间 `2026-12-20T02:37:05.928826+00:00`；总实网调用 **`200`** 次（`zero_shot_llm` 100 例 + `case_rag_k5@step500` 100 例）；端点 `https://opencode.ai/zen/go/v1` / 模型 `deepseek-v4.1-flash`；`temperature=0.0`、`max_tokens=1024`、`reasoning_effort=none`；并行 Go Key 数 `2`；累计 HTTP 429 次数 **`0`**。
> **数据与合规边界**：严格仅使用 P1 固定 `val` 分层抽样 100 例（`108635`: 34、`124126`: 33、`182`: 33），`test` 集 5,000 例零触碰；现有 `runs/p1_full/` WorkBuddy 预测、快照与缓存零修改；Stage 1–9 尚未启动；`configs/default.yaml` 与 `src/tcmskill/mock.py` 相对 `research/hlffy-v6-opt` 0 字节差异。

---

## 1. 提示词对齐与推理字段核验（Pre-Check & Telemetry Audit）

- **离线提示词与邻例对齐核验**：`zero_shot_llm` 在既有 WorkBuddy 缓存命中 **`100/100`**，`case_rag_k5@500` 命中 **`100/100`**（合计 **`200/200`**）；`case_rag_k5@500` 检索到的 5 邻例 `neighbor_ids` 与 `runs/p1_full/preds/*/case_rag_k5_step500_val.jsonl` 逐例一致性为 **`100/100`**；缓存反序列化处方与已落盘 WorkBuddy JSONL 逐例一致性为 **`200/200`**。
- **`reasoning_effort="none"` 实测核验**：在全部 200 次 OpenCode Go 调用中，`reasoning_tokens` 总计 **`0`**（最大值 `0`，非零例数 **`0/200`**），隐藏推理字段 `reasoning_content/reasoning` 非空例数 **`0/200`**；模型响应实际返回 `model` 集合：`['deepseek-v4.1-flash']`。
- **性能、解析与限流实测**：OpenCode Go JSON 解析成功率 **`100.00%`**（WorkBuddy `100.00%`），`finish_reason=length` 截断率 **`0.00%`**（WorkBuddy `0.00%`），平均延迟 **`19.70s`**（中位 `19.60s`，P95 `23.97s`，最大 `40.41s`），总耗时 `666.5s`；平均 Prompt/Completion Tokens：`1331.1` / `128.6`（WorkBuddy `1331.1` / `142.4`）；全程触发 HTTP 429 **`0`** 次。

---

## 2. 核心口径校准总表（Agreement & Paired Metric Contrasts）

### 2.1 处方一致性与运行诊断（`zero_shot_llm`、`case_rag_k5@500`、合并 `n=200`）

| 范围 | 样本量 *(Clusters)* | Top-15 集合完全一致率 | Top-15 有序完全一致率 | 原始文本完全一致率 | Top-15 Jaccard 均值 *[95% CI]* | Jaccard 中位数 | Go JSON 成功率 | Go 截断率 | Go 均延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_shot_llm` | 100 *(100)* | **4.00%** (4/100) | **0.00%** (0/100) | 0.00% (0/100) | **0.6384** *[0.6072, 0.6691]* | 0.6667 | 100.00% | 0.00% | 19.78s |
| `case_rag_k5` (step=500) | 100 *(100)* | **5.00%** (5/100) | **1.00%** (1/100) | 0.00% (0/100) | **0.6724** *[0.6421, 0.7037]* | 0.6667 | 100.00% | 0.00% | 19.62s |
| **Combined (`n=200`)** | 200 *(100)* | **4.50%** (9/200) | **0.50%** (1/200) | 0.00% (0/200) | **0.6554** *[0.6332, 0.6780]* | 0.6667 | 100.00% | 0.00% | 19.70s |

### 2.2 三项核心指标绝对值、配对差值（`Go - WorkBuddy`）与严格等价门控（6 项主检验 + 合并检验）

> 门控标准：对 `zero_shot_llm` 与 `case_rag_k5` 各自的三项核心指标（`P@5`、`F1@15`、`NonCore_F1@15` ≥40%），全部 6 项必须同时满足 **`|Δ| <= 1.50pp`** 且 **95% Cluster Bootstrap CI 包含 0**（按 `text_key` 聚类，5,000 次重采样，`seed=42`）。

| 范围 | 指标 | WorkBuddy | OpenCode Go | Δ (`Go - WB`) | 95% Cluster Bootstrap CI | p-value | `|Δ|<=1.5pp` | `0 ∈ CI` | 门控结果 |
|---|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `zero_shot_llm` | `P@5` | 45.00% | 46.40% | **+1.40pp** | [-1.60pp, +4.60pp] | 0.4007 | YES | YES | **PASS** |
| `zero_shot_llm` | `F1@15` | 34.08% | 34.90% | **+0.81pp** | [-0.57pp, +2.20pp] | 0.2553 | YES | YES | **PASS** |
| `zero_shot_llm` | `NonCore_F1@15` (≥40%) | 23.59% | 24.45% | **+0.86pp** | [-0.72pp, +2.46pp] | 0.2835 | YES | YES | **PASS** |
| `case_rag_k5` | `P@5` | 62.80% | 63.40% | **+0.60pp** | [-2.60pp, +3.80pp] | 0.7654 | YES | YES | **PASS** |
| `case_rag_k5` | `F1@15` | 47.29% | 46.99% | **-0.30pp** | [-1.80pp, +1.19pp] | 0.6945 | YES | YES | **PASS** |
| `case_rag_k5` | `NonCore_F1@15` (≥40%) | 36.56% | 36.20% | **-0.36pp** | [-2.13pp, +1.27pp] | 0.6739 | YES | YES | **PASS** |
| **Combined (`n=200`)** | `P@5` | 53.90% | 54.90% | **+1.00pp** | [-1.20pp, +3.20pp] | 0.3997 | YES | YES | **PASS** |
| **Combined (`n=200`)** | `F1@15` | 40.69% | 40.94% | **+0.26pp** | [-0.60pp, +1.10pp] | 0.5567 | YES | YES | **PASS** |
| **Combined (`n=200`)** | `NonCore_F1@15` (≥40%) | 30.08% | 30.32% | **+0.25pp** | [-0.85pp, +1.31pp] | 0.6641 | YES | YES | **PASS** |

### 2.3 NonCore 阈值敏感性对照（核心药 `≥30%` 与 `≥50%`）

| 范围 | 指标 | WorkBuddy | OpenCode Go | Δ (`Go - WB`) | 95% Cluster Bootstrap CI | p-value |
|---|---|---:|---:|---:|---:|---:|
| `zero_shot_llm` | `NonCore_F1@15` (≥30% 敏感性) | 21.17% | 21.17% | -0.00pp | [-1.64pp, +1.59pp] | 0.9950 |
| `zero_shot_llm` | `NonCore_F1@15` (≥50% 敏感性) | 28.67% | 29.57% | +0.90pp | [-0.66pp, +2.45pp] | 0.2525 |
| `case_rag_k5` (step=500) | `NonCore_F1@15` (≥30% 敏感性) | 32.25% | 32.08% | -0.17pp | [-2.05pp, +1.66pp] | 0.8540 |
| `case_rag_k5` (step=500) | `NonCore_F1@15` (≥50% 敏感性) | 41.58% | 41.55% | -0.03pp | [-1.65pp, +1.54pp] | 0.9674 |
| **Combined (`n=200`)** | `NonCore_F1@15` (≥30% 敏感性) | 26.71% | 26.63% | -0.09pp | [-1.26pp, +1.07pp] | 0.8788 |
| **Combined (`n=200`)** | `NonCore_F1@15` (≥50% 敏感性) | 35.13% | 35.56% | +0.44pp | [-0.50pp, +1.37pp] | 0.3545 |

---

## 3. 逐医生分解（`108635`: 34 例 / `124126`: 33 例 / `182`: 33 例）

| 医生 | 方法 | 样本量 | Top-15 集合一致 | Top-15 有序一致 | Top-15 Jaccard 均值 | ΔP@5 *[95% CI]* | ΔF1@15 *[95% CI]* | ΔNonCore_F1@15 (≥40%) *[95% CI]* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `108635` | `zero_shot_llm` | 34 | 2.94% | 0.00% | 0.6425 | +1.76pp *[-3.53pp, +7.06pp]* | +1.59pp *[-1.13pp, +4.12pp]* | +2.09pp *[-0.44pp, +4.75pp]* |
| `108635` | `case_rag_k5` | 34 | 2.94% | 0.00% | 0.6661 | -4.12pp *[-10.00pp, +1.19pp]* | -2.06pp *[-4.80pp, +0.79pp]* | -2.68pp *[-5.43pp, -0.05pp]* |
| `108635` | **Combined** | 68 | 2.94% | 0.00% | 0.6543 | -1.18pp *[-4.71pp, +2.35pp]* | -0.23pp *[-1.84pp, +1.42pp]* | -0.29pp *[-2.06pp, +1.51pp]* |
| `124126` | `zero_shot_llm` | 33 | 3.03% | 0.00% | 0.6159 | -0.61pp *[-6.06pp, +4.85pp]* | +0.78pp *[-1.80pp, +3.40pp]* | +0.90pp *[-2.60pp, +4.38pp]* |
| `124126` | `case_rag_k5` | 33 | 9.09% | 0.00% | 0.7107 | -0.61pp *[-5.45pp, +4.85pp]* | -0.33pp *[-2.88pp, +2.10pp]* | -0.27pp *[-3.79pp, +3.20pp]* |
| `124126` | **Combined** | 66 | 6.06% | 0.00% | 0.6633 | -0.61pp *[-3.94pp, +3.33pp]* | +0.23pp *[-1.30pp, +1.71pp]* | +0.31pp *[-2.01pp, +2.56pp]* |
| `182` | `zero_shot_llm` | 33 | 6.06% | 0.00% | 0.6567 | +3.03pp *[-1.21pp, +7.88pp]* | +0.05pp *[-1.66pp, +1.86pp]* | -0.45pp *[-2.24pp, +1.39pp]* |
| `182` | `case_rag_k5` | 33 | 3.03% | 3.03% | 0.6406 | +6.67pp *[+1.21pp, +11.52pp]* | +1.54pp *[-0.83pp, +4.03pp]* | +1.93pp *[-0.35pp, +4.27pp]* |
| `182` | **Combined** | 66 | 4.55% | 1.52% | 0.6486 | +4.85pp *[+0.91pp, +8.79pp]* | +0.79pp *[-0.52pp, +2.10pp]* | +0.74pp *[-0.68pp, +2.17pp]* |

---

## 4. Token、截断与密钥池审计

| 范围 | WB Prompt均 | WB Comp均 | Go Prompt均 | Go Comp均 | Go Reasoning总计 | WB 均药味数 | Go 均药味数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zero_shot_llm` | 526.0 | 142.2 | 526.0 | 128.8 | 0 | 17.93 | 18.00 |
| `case_rag_k5` (step=500) | 2136.3 | 142.6 | 2136.3 | 128.3 | 0 | 18.26 | 18.44 |
| **Combined (`n=200`)** | 1331.1 | 142.4 | 1331.1 | 128.6 | 0 | 18.09 | 18.22 |

- **Go Key 池调用分布（无明文密钥）**：`{'n_keys': 2, 'usage_by_slot': {'key_0': 100, 'key_1': 99}, 'errors_by_slot': {'key_0': 0, 'key_1': 0}}`
- **落盘清单与结果文件**：
  - 抽样清单：`runs/p1_full/endpoint_calibration/calibration_manifest.json`
  - 校准结果 JSON：`runs/p1_full/endpoint_calibration/calibration_results.json`
  - Go 隔离缓存：`runs/p1_full/endpoint_calibration/go_calibration_cache.sqlite`
  - Go 预测明细：`runs/p1_full/endpoint_calibration/preds_go_zero_shot_llm.jsonl`、`runs/p1_full/endpoint_calibration/preds_go_case_rag_k5_step500.jsonl`

---

## 5. 结论与下一步门控建议

- **判定：`EQUIVALENT (PASS)`**。OpenCode Go (`deepseek-v4.1-flash`, `reasoning_effort="none"`) 与 Magpie WorkBuddy 在 `zero_shot_llm` 和 `case_rag_k5@500` 的全部 6 项核心指标检验中均满足 `|Δ| <= 1.50pp` 且 95% CI 包含 0，且无隐藏推理 token 泄漏（`reasoning_tokens=0`）。
- **建议**：待主控向研究设计方汇报本校准结论并获批后，方可按研究设计方案启动后续 Stage 1–9 续跑（本步骤未启动任何 Stage 1–9 任务）。
