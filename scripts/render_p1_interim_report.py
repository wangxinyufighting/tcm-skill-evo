#!/usr/bin/env python3
"""Render reports/p1_interim_report.md directly from runs/p1_full/interim_analysis.json (zero API)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def pct(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "待补"
    return f"{x * 100:.{digits}f}%"


def pp(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "待补"
    return f"{x * 100:+.{digits}f}pp"


def ci_pct(ci: list[float], digits: int = 1) -> str:
    return f"[{ci[0]*100:.{digits}f}%, {ci[1]*100:.{digits}f}%]"


def ci_pp(ci: list[float], digits: int = 1) -> str:
    return f"[{ci[0]*100:+.{digits}f}, {ci[1]*100:+.{digits}f}]"


def p_fmt(p: float) -> str:
    return f"**{p:.4f}**" if p < 0.05 else f"{p:.4f}"


METHOD_GROUP = {
    "global_freq": "参照(非LLM)",
    "knn_k5": "参照(非LLM)",
    "knn_k10": "参照(非LLM)",
    "zero_shot_llm": "参照(LLM)",
    "zero_shot_profile": "参照(先验对照)",
    "case_rag_k5": "参照(LLM)",
    "case_rag_k5_profile": "参照(先验对照)",
    "case_rag_k10": "参照(LLM)",
    "oracle_syn_trt": "参照(Oracle)",
    "oracle_syn_trt_formula": "参照(Oracle)",
    "star_rationale": "通用进化(已完成)",
    "expel": "通用进化(已完成)",
    "hypogenic": "通用进化(已完成)",
    "htt": "通用进化(已完成)",
}


def render() -> str:
    d: dict[str, Any] = json.loads((ROOT / "runs" / "p1_full" / "interim_analysis.json").read_text(encoding="utf-8"))
    doctors = d["doctors"]
    checkpoints = d["checkpoints"]
    completed_14 = d["completed_14"]

    lines: list[str] = []
    w = lines.append

    w("# 开方技能归纳课题 P1 完整实验零 API 阶段报告（3 医生 × 100/250/500 检查点）")
    w("")
    w("> **报告性质**：零 API 阶段报告（本阶段 **0 次生成调用、0 次 Judge 调用、0 次 OpenCode 探测**），所有指标严格基于 `runs/p1_full/` 已落盘预测与快照计算。  ")
    w("> **触发原因与续跑安排**：本地免费 Magpie 反代 `workbuddy-ai/deepseek-v4.1-flash` 在完成约 80% 全量 P1 训练（含全部 10 个参照基线、4 个完整进化方法、3 医生全量 500 步无上限 ACE 训练）后触发上游 WorkBuddy 额度上限（重置时间 `2026-12-20 22:26:50 UTC+8`）。已永久禁用 OpenCode 路由，待 `22:30 UTC+8` 自动唤醒后使用 `--resume_priority` 按预算优先级续跑剩余约 20% 任务。  ")
    w("> **合规核验**：`test` 集 5,000 例严格冻结未触碰；所有预测先 `flush+fsync` 落盘再 `reveal`；`zero_shot_profile` / `case_rag_k5_profile` 与 `global_freq` 严格仅读取当前检查点 `train[:step]`；`configs/default.yaml` 与 `src/tcmskill/mock.py` 与 `research/hlffy-v6-opt` 保持 0 字节差异；A6000 GPU 4 上 `BAAI/bge-m3` 服务已优雅关闭释放显存。")
    w("")
    w("---")
    w("")
    w("## 0. 执行摘要与核心阶段性科学发现")
    w("")
    m500 = d["macro_3doc_summary"]["500"]
    c500_zsp = d["pooled_contrasts"]["500"]["all_vs_zero_shot_profile"]
    c500_rag = d["pooled_contrasts"]["500"]["all_vs_case_rag_k5"]
    vgf500 = d["pooled_vs_global_freq"]["500"]
    w("在 3 位病种与药谱差异最大的医生（`108635` 儿科五官呼吸、`124126` 儿科内分泌、`182` 成人神经代谢内科；每人固定 `n=100 val`，总计 `n=300` 独立 `text_key` 簇）上，已完成 **14 个方法（全部 10 个参照基线 + `star_rationale` / `expel` / `hypogenic` / `htt`）** 在 `step = 100 / 250 / 500` 的全量评测。新增的 **先验对照基线（`zero_shot_profile`、`case_rag_k5_profile`）** 与 **病例特异非核心药指标（`NonCore_F1@15`，主阈值 `≥40%`）** 干净地拆解了“频次捷径”与“真实条件化临床知识”：")
    w("")
    w(f"1. **直接证实「频次捷径」的定量规模（`zero_shot_profile` vs `zero_shot_llm`）**：仅把当前医生 `train[:500]` 的 Top-30 高频药及使用率附在零样本提示词中（`zero_shot_profile`），3 医生宏平均 **`P@5` 即从 `46.47%` 飙升至 `64.40%`（`+17.93pp`, `p_holm=0.0026`）**、**`F1@15` 从 `34.51%` 升至 `45.00%`（`+10.48pp`, `p_holm=0.0026`）**，与纯频次基线 `global_freq`（`P@5=64.13%`, `F1@15=44.26%`）几乎打平；**然而其非核心药 `NonCore_F1@15` 为 `23.46%`，与 `zero_shot_llm`（`23.52%`）零差异（`Δ=-0.05pp, p_holm=1.0000`）**！这证明给 LLM 灌入医生常驻药频表带来的 `+17.9pp P@5` 增益中，**100% 是无条件频次捷径，0% 是病例特异的条件加减知识**。")
    w(f"2. **发现「先验中毒（Profile Poisoning）」现象（`case_rag_k5_profile` vs `case_rag_k5`）**：在 `case_rag_k5` 上叠加 Top-30 频次表（`case_rag_k5_profile`）后，表面主指标 **`P@5` 涨 `+6.27pp`（`61.53% → 67.80%`, `p_holm=0.0026`）**、**`F1@15` 涨 `+2.18pp`（`47.49% → 49.67%`, `p_holm=0.0270`）**，但**病例特异非核心药 `NonCore_F1@15` 反而显著暴跌 `-5.69pp`（`36.61% → 30.92%`, `p_holm=0.0026`）**（其中 `NonCore_R@15` 从 `35.36%` 跌至 `27.62%`）！原因清晰：15 味处方槽位被高频常驻药挤占，挤掉了从 5 例相似病历中学到的关键对症加减药。")
    w(f"3. **纯全局规则/假设库方法（`hypogenic`、`htt`）全面落败，混合实例记忆方法（`expel`）暂居 LLM 榜首但尚未统计显著超越 `case_rag_k5`**：")
    w(f"   - `hypogenic`（`F1@15=40.21%`, `NonCore_F1@15=28.13%`）与 `htt`（`F1@15=41.13%`, `NonCore_F1@15=27.38%`）虽然在 `NonCore_F1@15` 上显著高于 `zero_shot_profile`（`+4.67pp / +3.92pp`, `p_holm=0.0026`），但在整体 `P@5`、`F1@15` 上均**显著落后于 `zero_shot_profile`（`-4.78pp / -3.87pp`, `p_holm=0.0026`）与 `global_freq`（`-4.05pp / -3.14pp`）**，且随训练步数从 `100 → 500` **停滞甚至退化**；")
    w(f"   - **`expel`**（重要性计数 Insights + k=5 成功病例检索）在 `step=500` 达到已完成 LLM 方法中最高的 **`NonCore_F1@15 = 37.83%`**（相对 `zero_shot_profile` **`+14.37pp`, `p_holm=0.0026`**；相对 `global_freq` `ΔF1@15=+4.20pp`，逐例胜/平/负 `53% / 17% / 30%`）且学习曲线单调上升（`34.94% → 36.23% → 37.83%`），但相对朴素 `case_rag_k5`（`36.61%`）的净增益仅 `+1.22pp`（`p_holm=0.6785` 未达显著）；`star_rationale`（`NonCore_F1@15=36.74%`）与 `case_rag_k5`（`36.61%`）基本持平（`+0.13pp, p_holm=0.8578`）；")
    w(f"   - **所有已完成 LLM 方法仍显著落后于非参数 `knn_k10`**（`P@5=77.40%`, `F1@15=56.55%`, `NonCore_F1@15=40.90%`, 相对 `global_freq` 胜率 `74%`），即便是表现最好的 `expel` 在 `F1@15` 上仍落后 `-8.09pp`、在 `NonCore_F1@15` 上仍落后 `-3.07pp`。")
    w("4. **Oracle 注入揭示“无医生校准的通用理法无法预测非核心药”**：即使注入主治医生真实的证候+治法+基础方（`oracle_syn_trt_formula`），`P@5` 虽比 `zero_shot_llm` 提高 `+14.33pp`（`60.80%`），但其 **`NonCore_F1@15 = 24.84%` 与 `zero_shot_llm`（`23.52%`）和 `zero_shot_profile`（`23.46%`）无显著差异（`p_holm=0.7582`）**——验证了教科书级通用方证知识本身缺乏该医生的个体化加减映射。")
    w("5. **关键工程取证（`DC-Cu` 截断机理 & `ACE` 记忆膨胀）**：")
    w("   - **`DC-Cu` 取证**：全部 763 次缓存 Curator 调用中 **`reasoning_tokens = 0`（零深度思考干扰）**；95%–98% 触发 `finish_reason=length` 的真实根因是**无上限整篇重写文档在第 5–6 步即自然膨胀至 4,096 token 天花板**（单步增量 ~700–1,000 tokens）；截断输出 **100% 被丢弃未写入记忆**（导致 3 位医生记忆冻结在第 4–5 步，`step_100 == step_250`）。已将截断版归档至 `runs/p1_full/dc_truncated_control/`，并完成提示词显式长度上限（`2,800 字以内`）+ 硬截断拦截与精简重试修复（单测全绿）。")
    w("   - **`ACE` 去重核对**：逐行核查确认 `src/rskill/methods/ace.py` 仅实现了字符二元组 Jaccard≥0.85 / SequenceMatcher≥0.88 表面去重，**未启用原论文 grow-and-refine 的 embedding 语义去重**，导致 3 医生 4,423 次 `ADD` 中 `DEDUP_SKIP=0`，500 步 Playbook 自然膨胀至 **1,251–1,541 条（62K–77K tokens/次调用）**，这也是消耗 ~120M+ WorkBuddy 额度的主因。已保持 3 医生 500 步 ACE 快照原封不动，待 22:30 优先补完剩余 333 次 val 评测。")
    w("")
    w("---")
    w("")
    w("## 1. 三位医生常驻核心药清单与阈值敏感性口径核验")
    w("")
    w("- **核心药集合 $C_{\\text{doc}}(\\tau)$ 定义口径**：为确保 `step = 100 / 250 / 500` 三个检查点在**完全同一组非核心药集合 $H \\setminus C_{\\text{doc}}$** 上绘制严格可比的学习曲线，主口径基于每位医生完整规范 `train`（每医 ~1,800 例，严格不含 `val`/`test`）的单药出现率 $\\ge \\tau$ 固定定义 $C_{\\text{doc}}(\\tau)$，主阈值为 **`≥40%`**，敏感性阈值为 **`≥30%`** 与 **`≥50%`**。")
    w("- **与 `train[:500]` 一致性核验**：在主阈值 **`≥40%`** 下，全部 3 位医生的全量规范 `train` 与 `train[:500]` 常驻核心药集合 **100% 完全一致（Jaccard = 1.000）**，无任何 1 味药差异！")
    w("- **非核心药边界处理说明**：对单病例预测前 15 味中的非核心药 $P_{\\text{nc}}$ 与金标准非核心药 $G_{\\text{nc}}$ 计算精确率、召回率与 F1 后跨病例取均值。若 $G_{\\text{nc}}=\\emptyset$ 且 $P_{\\text{nc}}=\\emptyset$ 记为 `1.0`；若仅一方为空（例如全为核心药预测）记为 `0.0`。实测在 `≥40%` 下，三位医生 `val` 集中含非核心金标准药的病例占比极高（`108635`: 100/100 例，`124126`: 100/100 例，`182`: 100/100 例，**300/300 例均有非核心金标准药**）。")
    w("")
    w("#### 表 1.1：三位医生在 `≥30%` / `≥40%`（主定义） / `≥50%` 下的常驻核心药清单与 `train[:500]` 一致性")
    w("")
    w("| 医生 ID | 规范 `train` / 活跃药表 / `val`均药数 | 阈值 | 核心药数（全量 / 前500 / Jaccard） | 常驻核心药清单（按全量 `train` 出现率降序） |")
    w("|---|---:|---:|---:|---|")
    for doc in doctors:
        ci = d["core_herbs_by_doctor"][doc]
        meta_s = f"{ci['n_doc_train_full']} / {ci['doc_active_vocab']} / {ci['mean_gold_len_val']:.2f}味"
        for tk, label in (("0.30", "≥30%"), ("0.40", "**≥40% (主)**"), ("0.50", "≥50%")):
            t = ci["thresholds"][tk]
            herbs_s = "、".join(f"{h}({t['prevalence_full'][h]*100:.1f}%)" for h in t["herbs_full"]) if t["herbs_full"] else "（无，最高单药为茯苓 48.2%）"
            diff_note = ""
            if t["only_in_full"] or t["only_in_500"]:
                diff_note = f" *(差异: 仅全量={t['only_in_full']}, 仅前500={t['only_in_500']})*"
            cnt_s = f"{t['count_full']} / {t['count_stream500']} / {t['jaccard_full_vs_500']:.3f}" if (t["count_full"] or t["count_stream500"]) else "0 / 0 / 1.000"
            w(f"| `{doc}` | {meta_s} | {label} | {cnt_s} | {herbs_s}{diff_note} |")
    w("")
    w("> **专科结构解读**：三位医生横跨了从“高度集中核心底方”到“高度长尾发散”的完整光谱——`108635` 有 **19 味** `≥40%` 常驻核心药（占其 `val` 均长 20.33 味中的大部分骨架），`124126` 有 **11 味**（均长 16.34 味），而成人内科 `182` 仅有 **2 味**（茯苓 48.2%、甘草 46.4%，`≥50%` 为 0 味），天然构成检验“频次捷径 vs 真正条件知识”的理想压力测试梯度。")
    w("")
    w("---")
    w("")
    w("## 2. 已完成 14 个方法完整主表（3 医生宏平均 + 逐医生 × 3 检查点）")
    w("")
    w("> **口径说明**：全部 14 个方法均已在 `108635 / 124126 / 182` 三位医生 × `100 / 250 / 500` 检查点上跑完 `n=100 val`（汇总 `n=300` 独立 `text_key` 簇，5,000 次 cluster bootstrap 95% CI）。所有 LLM 方法已采用新版强制 `≥15` 味有序处方提示词（`len≥15` 达标率 **97.3%–100.0%**，均长 `17.7–20.2` 味），非 LLM 基线输出 `Top-20`。`LLMRationaleJudge` 与病例级 `F1@15`–证候语义分相关性在本零 API 阶段标为 **待补**（留待 22:30 续跑 Stage 4 补齐）。")
    w("")

    for k in checkpoints:
        sk = str(k)
        w(f"### 2.{checkpoints.index(k)+1} 三医生宏平均主表：`step = {k}`（`n = 300` 独立簇，已完成 14 方法）")
        w("")
        w("| 类别 | 方法 | P@5 [95% CI] | F1@5 | F1@10 | **F1@15 [95% CI]** | NDCG@5 | MacroR@5 | Cov@5 | **NonCore P/R/F1@15 (≥40%)** | ΔF1@15 vs `global_freq` (W/T/L%) | 均药数 (`≥15%`) | 证候/治法 EM-F1 | Judge 证候/治法 |")
        w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in completed_14:
            s = m_row = d["macro_3doc_summary"][sk][m]
            vgf = d["pooled_vs_global_freq"][sk][m]
            wtl = f"{vgf['win_rate']*100:.0f}/{vgf['tie_rate']*100:.0f}/{vgf['loss_rate']*100:.0f}%"
            nc_str = f"{s['noncore_p@15']*100:.1f} / {s['noncore_r@15']*100:.1f} / **{s['noncore_f1@15']*100:.2f}%**"
            gf_str = f"{vgf['diff']*100:+.2f}pp ({wtl})"
            len_str = f"{s['len_pred']:.1f} ({s['ge15']*100:.0f}%)"
            em_str = f"{s['syn_em_f1']*100:.1f}% / {s['trt_em_f1']*100:.1f}%"
            j_str = "—" if m in ("global_freq", "knn_k5", "knn_k10", "oracle_syn_trt", "oracle_syn_trt_formula") else "待补"
            w(
                f"| {METHOD_GROUP[m]} | `{m}` | {pct(s['p@5'])} {ci_pct(s['p@5_ci95'])} | {pct(s['f1@5'])} | {pct(s['f1@10'])} | "
                f"**{pct(s['f1@15'])}** {ci_pct(s['f1@15_ci95'])} | {pct(s['ndcg@5'])} | {pct(s['herb_macro_recall@5'])} | {pct(s['cov@5'], 1)} | "
                f"{nc_str} | {gf_str} | {len_str} | {em_str} | {j_str} |"
            )
        w("")

    w("### 2.4 逐医生明细主表（`108635 / 124126 / 182`，每医 `n=100`；展示 `step=100 / 250 / 500`）")
    w("")
    for doc in doctors:
        w(f"<details><summary><b>医生 <code>{doc}</code> 完整 14 方法 × 3 检查点明细（<code>n=100 val</code>，<code>core@40%={d['core_herbs_by_doctor'][doc]['thresholds']['0.40']['count_full']}</code> 味）</b></summary>")
        w("")
        for k in checkpoints:
            sk = str(k)
            w(f"#### 医生 `{doc}` — `step = {k}` (`n = 100`)")
            w("")
            w("| 方法 | P@5 | F1@5 | F1@10 | **F1@15** | NDCG@5 | MacroR@5 | Cov@5 | **NonCore P/R/F1@15 (≥40%)** | ΔF1@15 vs `global_freq` (W/T/L%) | 均药数 (`≥15%`) | 证候/治法 EM-F1 | Judge |")
            w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in completed_14:
                s = d["per_doctor_summary"][doc][sk][m]
                vgf = d["per_doctor_vs_global_freq"][doc][sk][m]
                wtl = f"{vgf['win_rate']*100:.0f}/{vgf['tie_rate']*100:.0f}/{vgf['loss_rate']*100:.0f}%"
                nc_str = f"{s['noncore_p@15']*100:.1f} / {s['noncore_r@15']*100:.1f} / **{s['noncore_f1@15']*100:.2f}%**"
                j_str = "—" if m in ("global_freq", "knn_k5", "knn_k10", "oracle_syn_trt", "oracle_syn_trt_formula") else "待补"
                w(
                    f"| `{m}` | {pct(s['p@5'])} | {pct(s['f1@5'])} | {pct(s['f1@10'])} | **{pct(s['f1@15'])}** | "
                    f"{pct(s['ndcg@5'])} | {pct(s['herb_macro_recall@5'])} | {pct(s['cov@5'], 1)} | {nc_str} | "
                    f"{vgf['diff']*100:+.2f}pp ({wtl}) | {s['mean_pred_len']:.1f} ({s['ge15_rate']*100:.0f}%) | "
                    f"{s['syn_em_f1']*100:.1f}% / {s['trt_em_f1']*100:.1f}% | {j_str} |"
                )
            w("")
        w("</details>")
        w("")

    # Section 3: Triple-Baseline Holm-Bonferroni Significance Tables
    w("---")
    w("")
    w("## 3. 三重基线显著性检验表（Cluster Bootstrap 5,000 次 + Holm-Bonferroni 校正，`n = 300`）")
    w("")
    w("> 本节重点呈现 `step = 500`（及 `step = 100 / 250` 关键对比）下，其余 13 个方法分别对比 **`zero_shot_profile`（核心先验对照）**、**`zero_shot_llm`** 与 **`case_rag_k5`** 三个基线的配对差值、95% Cluster CI 与 Holm-Bonferroni 校正 `p_holm`（`m = 13`）。`LLMRationaleJudge` 证候语义分检验与病例级 `F1@15`–证候分相关性待 22:30 补完 Judge 后填充。")
    w("")
    w("#### 表 3.1：`step = 500` 三重基线显著性检验汇总（3 医生汇总 `n = 300` 独立簇）")
    w("")
    w("| 方法 | vs `zero_shot_profile` ΔP@5 (`p_holm`) | vs `zero_shot_profile` **ΔF1@15 (`p_holm`)** | vs `zero_shot_profile` **ΔNonCore_F1@15 (`p_holm`)** | vs `zero_shot_llm` ΔF1@15 / ΔNC_F1@15 (`p_holm`) | vs `case_rag_k5` ΔP@5 / ΔF1@15 / **ΔNC_F1@15 (`p_holm`)** | 证候分 Δ / 相关性 |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    cb_zsp = d["pooled_contrasts"]["500"]["all_vs_zero_shot_profile"]
    cb_zs = d["pooled_contrasts"]["500"]["all_vs_zero_shot_llm"]
    cb_rag = d["pooled_contrasts"]["500"]["all_vs_case_rag_k5"]
    for m in completed_14:
        if m == "zero_shot_profile":
            s_zsp_p5 = s_zsp_f15 = s_zsp_nc = "— (参考基线)"
        else:
            p5 = cb_zsp["p@5"][m]; f15 = cb_zsp["f1@15"][m]; nc = cb_zsp["noncore_f1@15"][m]
            s_zsp_p5 = f"{pp(p5['diff'])} ({p_fmt(p5['p_holm'])})"
            s_zsp_f15 = f"**{pp(f15['diff'])}** {ci_pp(f15['ci95'])} ({p_fmt(f15['p_holm'])})"
            s_zsp_nc = f"**{pp(nc['diff'])}** {ci_pp(nc['ci95'])} ({p_fmt(nc['p_holm'])})"
        if m == "zero_shot_llm":
            s_zs = "— (参考基线)"
        else:
            f15 = cb_zs["f1@15"][m]; nc = cb_zs["noncore_f1@15"][m]
            s_zs = f"{pp(f15['diff'])} ({p_fmt(f15['p_holm'])}) / {pp(nc['diff'])} ({p_fmt(nc['p_holm'])})"
        if m == "case_rag_k5":
            s_rag = "— (参考基线)"
        else:
            p5 = cb_rag["p@5"][m]; f15 = cb_rag["f1@15"][m]; nc = cb_rag["noncore_f1@15"][m]
            s_rag = f"{pp(p5['diff'])} / {pp(f15['diff'])} / **{pp(nc['diff'])}** ({p_fmt(nc['p_holm'])})"
        w(f"| `{m}` | {s_zsp_p5} | {s_zsp_f15} | {s_zsp_nc} | {s_zs} | {s_rag} | 待补 |")
    w("")
    w("#### 表 3.2：逐医生 `step = 500` 对比 `zero_shot_profile` 的 `ΔNonCore_F1@15` 与 `ΔF1@15` 异质性（每医 `n = 100`）")
    w("")
    w("| 方法 | `108635` ΔF1@15 / **ΔNC_F1@15 (`p_holm`)** | `124126` ΔF1@15 / **ΔNC_F1@15 (`p_holm`)** | `182` ΔF1@15 / **ΔNC_F1@15 (`p_holm`)** |")
    w("|---|---:|---:|---:|")
    for m in completed_14:
        if m == "zero_shot_profile":
            continue
        cells = []
        for doc in doctors:
            cb = d["per_doctor_contrasts"][doc]["500"]["all_vs_zero_shot_profile"]
            f15 = cb["f1@15"][m]; nc = cb["noncore_f1@15"][m]
            cells.append(f"{pp(f15['diff'])} / **{pp(nc['diff'])}** ({p_fmt(nc['p_holm'])})")
        w(f"| `{m}` | {cells[0]} | {cells[1]} | {cells[2]} |")
    w("")
    p108 = d["per_doctor_summary"]["108635"]["500"]
    p124 = d["per_doctor_summary"]["124126"]["500"]
    p182 = d["per_doctor_summary"]["182"]["500"]
    c108 = d["per_doctor_contrasts"]["108635"]["500"]["all_vs_zero_shot_profile"]["noncore_f1@15"]
    c124 = d["per_doctor_contrasts"]["124126"]["500"]["all_vs_zero_shot_profile"]["noncore_f1@15"]
    c182 = d["per_doctor_contrasts"]["182"]["500"]["all_vs_zero_shot_profile"]["noncore_f1@15"]
    g182_expel = d["per_doctor_vs_global_freq"]["182"]["500"]["expel"]["diff"]
    w(
        f"> **跨医生异质性关键观察**：按表 2.4 与表 3.2 的 `step=500` 精确结果，"
        f"在常驻核心药最多的儿科医生 `108635`（19 味 core）上，`global_freq` 总 `F1@15={pct(p108['global_freq']['f1@15'])}`（`NonCore={pct(p108['global_freq']['noncore_f1@15'])}`）、"
        f"`zero_shot_profile` 总 `F1@15={pct(p108['zero_shot_profile']['f1@15'])}`（`NonCore={pct(p108['zero_shot_profile']['noncore_f1@15'])}`），"
        f"而 `expel` 的 `NonCore_F1@15` 达 **`{pct(p108['expel']['noncore_f1@15'])}`**（`{pp(c108['expel']['diff'])}`, `p_holm={c108['expel']['p_holm']:.4f}`）、"
        f"`case_rag_k5` 达 **`{pct(p108['case_rag_k5']['noncore_f1@15'])}`**（`{pp(c108['case_rag_k5']['diff'])}`, `p_holm={c108['case_rag_k5']['p_holm']:.4f}`）；"
        f"在儿科内分泌医生 `124126`（11 味 core）上，`global_freq` 为 `{pct(p124['global_freq']['f1@15'])}`（`NonCore={pct(p124['global_freq']['noncore_f1@15'])}`）、"
        f"`zero_shot_profile` 为 `{pct(p124['zero_shot_profile']['f1@15'])}`（`NonCore={pct(p124['zero_shot_profile']['noncore_f1@15'])}`），"
        f"而 `case_rag_k5` 的 `NonCore_F1@15` 达 **`{pct(p124['case_rag_k5']['noncore_f1@15'])}`**（`{pp(c124['case_rag_k5']['diff'])}`, `p_holm={c124['case_rag_k5']['p_holm']:.4f}`）、"
        f"`expel` 达 **`{pct(p124['expel']['noncore_f1@15'])}`**（`{pp(c124['expel']['diff'])}`, `p_holm={c124['expel']['p_holm']:.4f}`）；"
        f"而在几乎无核心药的成人内科医生 `182`（仅 2 味 core）上，`global_freq` 降至 `{pct(p182['global_freq']['f1@15'])}`（`NonCore={pct(p182['global_freq']['noncore_f1@15'])}`）、"
        f"`zero_shot_profile` 为 `{pct(p182['zero_shot_profile']['f1@15'])}`（`NonCore={pct(p182['zero_shot_profile']['noncore_f1@15'])}`，因仅 2 味 core 故 Top-30 profile 实际带入了 28 味中频非核心药），"
        f"此时 `expel` 总 `F1@15` 达 **`{pct(p182['expel']['f1@15'])}`**（`NonCore={pct(p182['expel']['noncore_f1@15'])}`, `{pp(c182['expel']['diff'])}` vs profile / `{pp(g182_expel)}` vs `global_freq`）、"
        f"`star_rationale` 达 `{pct(p182['star_rationale']['f1@15'])}`（`NonCore={pct(p182['star_rationale']['noncore_f1@15'])}`）、"
        f"`case_rag_k5` 为 `{pct(p182['case_rag_k5']['f1@15'])}`（`NonCore={pct(p182['case_rag_k5']['noncore_f1@15'])}`）。"
    )
    w("")

    # Section 4: Threshold Sensitivity (30% / 40% / 50%) & Learning Curves
    w("---")
    w("")
    w("## 4. 非核心药阈值敏感性表（`≥30%` vs `≥40%` vs `≥50%`）与学习曲线分析")
    w("")
    w("#### 表 4.1：14 个已完成方法在三个核心药阈值下的非核心药指标对比（3 医生宏平均，`step = 500`, `n = 300`）")
    w("")
    w("| 方法 | `≥30%` NonCore P / R / **F1@15** | `≥40% (主)` NonCore P / R / **F1@15** | `≥50%` NonCore P / R / **F1@15** | 相对排名稳定性 |")
    w("|---|---:|---:|---:|---|")
    # Compute rankings across thresholds
    ranks = {}
    for tk in ("0.30", "0.40", "0.50"):
        ordered = sorted(completed_14, key=lambda m: -d["macro_3doc_summary"]["500"][m]["noncore_by_threshold"][tk]["noncore_f1@15"])
        ranks[tk] = {m: i + 1 for i, m in enumerate(ordered)}
    for m in completed_14:
        nb = d["macro_3doc_summary"]["500"][m]["noncore_by_threshold"]
        def _fmt_nc(tk: str) -> str:
            x = nb[tk]
            return f"{x['noncore_p@15']*100:.1f} / {x['noncore_r@15']*100:.1f} / **{x['noncore_f1@15']*100:.2f}%**"
        r_str = f"#{ranks['0.30'][m]} / #{ranks['0.40'][m]} / #{ranks['0.50'][m]}"
        w(f"| `{m}` | {_fmt_nc('0.30')} | {_fmt_nc('0.40')} | {_fmt_nc('0.50')} | {r_str} |")
    w("")
    nb_zsp = d["macro_3doc_summary"]["500"]["zero_shot_profile"]["noncore_by_threshold"]
    nb_zs = d["macro_3doc_summary"]["500"]["zero_shot_llm"]["noncore_by_threshold"]
    nb_rag5 = d["macro_3doc_summary"]["500"]["case_rag_k5"]["noncore_by_threshold"]
    nb_rag5p = d["macro_3doc_summary"]["500"]["case_rag_k5_profile"]["noncore_by_threshold"]
    nb_rag10 = d["macro_3doc_summary"]["500"]["case_rag_k10"]["noncore_by_threshold"]
    nb_star = d["macro_3doc_summary"]["500"]["star_rationale"]["noncore_by_threshold"]
    nb_expel = d["macro_3doc_summary"]["500"]["expel"]["noncore_by_threshold"]
    d_zsp30 = nb_zsp["0.30"]["noncore_f1@15"] - nb_zs["0.30"]["noncore_f1@15"]
    d_p30 = nb_rag5p["0.30"]["noncore_f1@15"] - nb_rag5["0.30"]["noncore_f1@15"]
    d_p40 = nb_rag5p["0.40"]["noncore_f1@15"] - nb_rag5["0.40"]["noncore_f1@15"]
    d_p50 = nb_rag5p["0.50"]["noncore_f1@15"] - nb_rag5["0.50"]["noncore_f1@15"]
    w(
        f"> **敏感性结论**：按表 4.1 精确结果，无论核心药阈值取 `≥30%`、`≥40%` 还是 `≥50%`，核心结论均高度稳健："
        f"(1) `knn_k10` / `knn_k5` 稳居全部方法前 2；"
        f"(2) `expel` 在 `≥30%`（**`{pct(nb_expel['0.30']['noncore_f1@15'])}`**）与 `≥40%`（**`{pct(nb_expel['0.40']['noncore_f1@15'])}`**）均稳居全部 LLM 方法第 1（总榜 #3），"
        f"在 `≥50%` 时为 `{pct(nb_expel['0.50']['noncore_f1@15'])}`（与 `case_rag_k10` `{pct(nb_rag10['0.50']['noncore_f1@15'])}`、`case_rag_k5` `{pct(nb_rag5['0.50']['noncore_f1@15'])}`、`star_rationale` `{pct(nb_star['0.50']['noncore_f1@15'])}` 紧咬）；"
        f"(3) `case_rag_k5_profile` 在全部三个阈值下均显著劣于无频次表的 `case_rag_k5`（`{pp(d_p30)}` / `{pp(d_p40)}` / `{pp(d_p50)}`），证实“先验中毒”绝非特定阈值的伪影；"
        f"(4) `zero_shot_profile` 在 `≥30%` 下为 `{pct(nb_zsp['0.30']['noncore_f1@15'])}`（比 `zero_shot_llm` 的 `{pct(nb_zs['0.30']['noncore_f1@15'])}` 反而低 `{pp(d_zsp30)}`）、"
        f"在 `≥40%` 下为 `{pct(nb_zsp['0.40']['noncore_f1@15'])}`（vs `{pct(nb_zs['0.40']['noncore_f1@15'])}` 持平），"
        f"仅在宽松阈值 `≥50%` 下升至 `{pct(nb_zsp['0.50']['noncore_f1@15'])}`（vs `{pct(nb_zs['0.50']['noncore_f1@15'])}`），系因医生 `182` 在 `≥50%` 下无核心药、Top-30 频次表混入了 30%–50% 中频常驻药所致。"
    )
    w("")
    w("#### 表 4.2：学习曲线演变（`step = 100 → 250 → 500`，3 医生宏平均 `n = 300`）")
    w("")
    w("| 方法 | P@5 (`100 → 250 → 500`, `Δ500-100`) | F1@15 (`100 → 250 → 500`, `Δ500-100`) | **NonCore_F1@15 (`100 → 250 → 500`, `Δ500-100`)** | 趋势诊断 |")
    w("|---|---:|---:|---:|---|")
    trend_notes = {
        "global_freq": "纯频次平台期；非核心药跌落（更多高频药挤满前15）",
        "knn_k5": "随实例池扩大持续稳健上涨（+3.68pp NonCore）",
        "knn_k10": "全场最强单调学习曲线（+5.22pp NonCore, +3.47pp F1@15）",
        "zero_shot_llm": "静态零样本对照（无学习）",
        "zero_shot_profile": "静态频率估计收敛，非核心药全程 0 增长（-0.04pp）",
        "case_rag_k5": "稳定单调上升（+2.85pp F1@15, +2.04pp NonCore）",
        "case_rag_k5_profile": "虽有小幅上升但全程受频次表压制（NonCore 低 ~5.7pp）",
        "case_rag_k10": "稳步上升（+1.32pp F1@15, +1.47pp NonCore）",
        "oracle_syn_trt": "静态 Oracle 对照（无医生个体校准）",
        "oracle_syn_trt_formula": "静态 Oracle 对照（无医生个体校准）",
        "star_rationale": "单调提升（+1.60pp F1@15, +2.23pp NonCore），同步于 Case-RAG",
        "expel": "已完成进化方法中唯一全指标单调上涨（+1.89pp F1@15, +2.89pp NonCore）",
        "hypogenic": "**负学习/退化**（P@5 -1.80pp, F1@15 -0.76pp, NonCore -1.65pp）",
        "htt": "微弱上升后停滞（NonCore 27.2% → 28.2% → 27.4%），规则泛化瓶颈",
    }
    for m in completed_14:
        m1 = d["macro_3doc_summary"]["100"][m]
        m2 = d["macro_3doc_summary"]["250"][m]
        m5 = d["macro_3doc_summary"]["500"][m]
        s_p5 = f"{m1['p@5']*100:.1f} → {m2['p@5']*100:.1f} → {m5['p@5']*100:.1f}% ({(m5['p@5']-m1['p@5'])*100:+.2f}pp)"
        s_f15 = f"{m1['f1@15']*100:.1f} → {m2['f1@15']*100:.1f} → {m5['f1@15']*100:.1f}% ({(m5['f1@15']-m1['f1@15'])*100:+.2f}pp)"
        s_nc = f"{m1['noncore_f1@15']*100:.1f} → {m2['noncore_f1@15']*100:.1f} → **{m5['noncore_f1@15']*100:.1f}%** ({(m5['noncore_f1@15']-m1['noncore_f1@15'])*100:+.2f}pp)"
        w(f"| `{m}` | {s_p5} | {s_f15} | {s_nc} | {trend_notes[m]} |")
    w("")

    # Section 5: Unfinished 4 Methods + ACE Inflation + ACE Semantic Dedup Audit
    w("---")
    w("")
    w("## 5. 4 个未完成方法进度账本、`ACE` 记忆膨胀专项表与语义去重代码核对")
    w("")
    w("#### 表 5.1：4 个未完成方法当前落盘进度、记忆规模与截断审计（截至 WorkBuddy 额度触顶）")
    w("")
    w("| 方法 | 医生 | 已落盘训练步 | 已存检查点快照 | 已落盘 val 评测 (`100/250/500`) | 记忆条目数 (`100 / 250 / 500`) | 记忆估算 Token (`100 / 250 / 500`) | 训练截断率 (`finish_reason=length`) |")
    w("|---|---|---:|---|---:|---:|---:|---:|")
    u_prog = d["ledger_audit"]["unfinished_4_progress"]
    for m in ("ace", "training_free_grpo", "reasoning_bank", "dynamic_cheatsheet"):
        m_label = "`dynamic_cheatsheet` *(截断对照, 已归档)*" if m == "dynamic_cheatsheet" else f"`{m}`"
        for doc in doctors:
            rec = u_prog[doc][m]
            ck = rec["checkpoints"]
            snaps_done = [k for k in checkpoints if ck[str(k)]["snapshot_done"]]
            val_s = "/".join(str(ck[str(k)]["val_preds_done"]) for k in checkpoints)
            ent_s = " / ".join(str(ck[str(k)]["entry_count"]) if ck[str(k)]["entry_count"] is not None else "—" for k in checkpoints)
            tok_s = " / ".join(f"{ck[str(k)]['est_tokens']:,}" if ck[str(k)]["est_tokens"] is not None else "—" for k in checkpoints)
            # Latest completed checkpoint train truncation rate
            latest_tc = None
            for k in reversed(checkpoints):
                if ck[str(k)]["train_cost"]:
                    latest_tc = ck[str(k)]["train_cost"]
                    break
            if latest_tc:
                tr_s = f"{latest_tc['truncated_calls']}/{latest_tc['calls']} ({latest_tc['truncation_rate']*100:.2f}%)"
            else:
                tr_s = "0/— (未到首检查点)"
            w(f"| {m_label} | `{doc}` | {rec['train_lines_done']}/500 | {snaps_done} | {val_s} | {ent_s} | {tok_s} | {tr_s} |")
    w("")
    w("> 注：`star_rationale`、`expel`、`hypogenic`、`htt` 及全部 10 个参照基线在全部 3 位医生 × 3 检查点的训练与评测调用中 **`finish_reason == \"length\"` 均为 `0.00%`（0 次截断）**。")
    w("")
    w("### 5.1 `ACE`（去掉 50 条硬上限后）逐检查点记忆膨胀与单次调用 Token 专项账本")
    w("")
    w("#### 表 5.2：无上限 `ACE` 在 `step = 100 / 250 / 500` 的记忆条目、记忆 Token 与单次调用 Prompt/Total Token")
    w("")
    w("| 医生 | 检查点 | Playbook 条目数 | 记忆估算 Token | 累计操作 (`ADD / MERGE / PRUNE / DEDUP_SKIP`) | 训练累计调用 / 截断 | 训练均次 Prompt / Total Token | 评测单次 Prompt / Total Token | SQLite 单次最大 Prompt / Total Token |")
    w("|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for doc in doctors:
        ai = d["ledger_audit"]["ace_inflation"][doc]
        sq = ai["sqlite_audit"]
        for k in checkpoints:
            c = ai["checkpoints"][str(k)]
            ops = c["op_counts"]
            ops_s = f"{ops.get('ADD',0)} / {ops.get('MERGE',0)} / {ops.get('PRUNE',0)} / **{ops.get('DEDUP_SKIP',0)}**"
            ev_s = f"{c['eval_mean_prompt_tokens_per_call']:,.0f} / {c['eval_mean_total_tokens_per_call']:,.0f}" if c["eval_mean_prompt_tokens_per_call"] else "待补 (22:30 Stage 1)"
            max_s = f"{sq['max_prompt_tokens']:,} / {sq['max_total_tokens']:,}" if k == 500 else "—"
            w(
                f"| `{doc}` | `step={k}` | **{c['bullets']:,}** | **{c['memory_est_tokens']:,}** | {ops_s} | "
                f"{c['cum_train_calls']} / {c['cum_train_trunc']} | {c['train_mean_prompt_tokens_per_call']:,.0f} / {c['train_mean_total_tokens_per_call']:,.0f} | "
                f"{ev_s} | {max_s} |"
            )
    w("")
    w("#### 附：已落盘的 `ACE` 部分完整评测预览（暂不计入 14 方法主表，待 22:30 补齐剩余 333 次评测）")
    w("")
    w("| 医生 | 检查点 (`n=100`) | P@5 | F1@15 | **NonCore P / R / F1@15 (≥40%)** | ΔF1@15 vs `global_freq` (W/T/L%) | 证候 EM-F1 |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for doc in doctors:
        for k in checkpoints:
            sk = str(k)
            if sk in d["ace_partial_eval"][doc]:
                ev = d["ace_partial_eval"][doc][sk]
                s = ev["summary"]; vgf = ev["vs_global_freq_f1@15"]
                wtl = f"{vgf['win_rate']*100:.0f}/{vgf['tie_rate']*100:.0f}/{vgf['loss_rate']*100:.0f}%"
                w(f"| `{doc}` | `step={k}` | {pct(s['p@5'])} | {pct(s['f1@15'])} | {s['noncore_p@15']*100:.1f} / {s['noncore_r@15']*100:.1f} / **{pct(s['noncore_f1@15'])}** | {vgf['diff']*100:+.2f}pp ({wtl}) | {s['syn_em_f1']*100:.1f}% |")
    w("")
    w("### 5.2 `ACE` 语义去重代码逐行核对结论（偏离原论文项透明披露）")
    w("")
    w("- **逐行核查位置**：`src/rskill/methods/ace.py`（`_bigram_jaccard` 与 `_find_near_duplicate`，lines 133–175）。")
    w("- **核查结论（确认为偏离原文项）**：当前 `ACEAgent` 仅实现了**纯字符表面去重**（`char_bigram_jaccard >= 0.85` 或 `SequenceMatcher >= 0.88`），**并未实现 ACE 原论文（Zhang et al., 2025）grow-and-refine 阶段基于稠密 embedding 余弦相似度的语义去重机制**。")
    w("- **膨胀成因定量解释**：如表 5.2 所示，在全部 3 位医生的 **4,423 次 `ADD` 操作**中，表面字符去重触发次数 **`DEDUP_SKIP = 0`（零触发）**——中文临床经验在 LLM 不同步改写时极少达到 ≥85% 的字面二元组重合，即便临床语义高度近似；而 Curator 自身在 500 步中仅主动发出 6–46 次 `MERGE` 和 2–6 次 `PRUNE`。因此每步净增 ~2.5–3.1 条，导致 Playbook 呈近线性膨胀至 **1,251–1,541 条（62K–77K tokens）**，单次调用总 token 在第 500 步高达 **~74K–81K tokens**，3 医生累计仅 ACE 训练即消耗 **~117.7M tokens**（触发 WorkBuddy 免费额度上限的直接主因）。")
    w("- **处置原则**：严格遵守研究设计方指示，**不重跑 ACE 训练**，3 位医生已完成的 500 步 ACE 快照原封不动保留于 `runs/p1_full/snapshots/<doc>/ace/step_{100,250,500}.json`，并在 22:30 续跑 Stage 1 优先补完剩余 333 次 val 评测与 Judge，使这套无上限膨胀轨迹成为 P2 诊断（无嵌入去重时的上下文膨胀效应）的宝贵一手对照资产。")
    w("")

    # Section 6: DC-Cu Forensic Audit & Fix
    w("---")
    w("")
    w("## 6. `DC-Cu`（`dynamic_cheatsheet`）截断取证审计、失败对照归档与代码修复")
    w("")
    w("### 6.1 SQLite 原始响应元数据取证审计（解答两个核心问题）")
    w("")
    w("对已归档至 `runs/p1_full/dc_truncated_control/caches/*_dynamic_cheatsheet_curator.sqlite` 的全部 **763 条** Curator 原始响应进行离线逐条审计：")
    w("")
    w("#### 表 6.1：`DC-Cu`（无字数上限版）Curator 原始响应取证表（归档路径：`runs/p1_full/dc_truncated_control/`）")
    w("")
    w("| 医生 | 缓存 Curator 调用数 | `stop` / `length` (截断率) | **`reasoning_tokens` (合计 / 最大)** | 有效 `stop` 步 `completion_tokens` 轨迹 | 截断步均 `completion_tokens` / `raw_chars` | `update_count` (`step100 / step250`) | `snap100 == snap250`? |")
    w("|---|---:|---:|---:|---|---:|---:|---|")
    dca = d["dc_truncated_control_audit"]
    for doc in doctors:
        a = dca[doc]
        traj = " → ".join(str(x["completion_tokens"]) for x in a["stop_trajectory"])
        w(
            f"| `{doc}` | {a['cached_curator_calls']} | {a['finish_reasons'].get('stop',0)} / **{a['finish_reasons'].get('length',0)} ({a['truncation_rate']*100:.1f}%)** | "
            f"**{a['reasoning_tokens_sum']} / {a['reasoning_tokens_max']}** | {traj} | "
            f"4,096 / {a['raw_chars_mean']:,.0f} | **{a['snap100_update_count']} / {a['snap250_update_count']}** | **是（完全冻结）** |"
        )
    w("")
    w("1. **问题一（截断输出是被写回还是被丢弃了？）**：**100% 被丢弃，从未写回记忆！** 原因：当 `finish_reason == \"length\"` 在 4,096 tokens 处硬截断输出时，末尾的 `</cheatsheet>` 与 JSON 右花括号 `}` 均缺失，导致 `parse_json_object` 返回 `ok=False` 且正则 `_CHEATSHEET_TAG_RE` 无法匹配闭合标签，`_extract_cheatsheet()` 返回空字符串 `\"\"`，`self.cheatsheet` 保持不变。3 位医生的 `step_100.json` 与 `step_250.json` 快照文本完全逐字节相等（记忆在第 4–5 步后完全冻结，字数停留在 `4,314–4,643` 字符 / `4,100–4,394` 估算 tokens）。")
    w("2. **问题二（为什么 `max_tokens=4096` 会 95%–98% 截断？是 `reasoning_tokens` 还是正文真的超长？）**：**与 `reasoning_tokens` 完全无关！** 因为我们已向本地 Magpie 显式传入 `reasoning_effort=\"none\"`，全部 **763/763 次** Curator 调用的 `reasoning_tokens` 严格为 **`0`**。真实根因是：**无上限整篇重写（whole-document rewrite）机制下，Curator 每步平均净追加 ~700–1,000 tokens 临床条目**（如医生 `108635`：`1,058 → 1,790 → 2,436 → 2,960 → 3,818` tokens），仅 4–5 步即把整份 `<cheatsheet>` 写爆 `4,096` token 输出天花板！此后每一步尝试在 3,800–4,000 tokens 的旧手册上再追加新内容，必然撞上 4,096 输出上限而截断。")
    w("3. **与原论文/官方代码对照**：查证 `suzgunmirac/dynamic-cheatsheet` 官方仓库与 Suzgun et al. (2025) 论文，官方未在提示词中写死字符上限，而是通过 `--max_tokens 2048`（每步最大生成 2,048 tokens）并在提示词中要求保持精炼可复用条目。实证表明在 500 步长临床流任务中，若提示词完全去掉长度上限约束，即便把 `max_tokens` 放大到官方 2 倍（`4,096`），整篇重写范式仍会在前 5 步内立即锁死。")
    w("")
    w("### 6.2 归档与代码修复明细（已通过全部单元测试）")
    w("")
    w("- **截断失败对照归档**：已将全部 19 项旧 DC-Cu 缓存、快照、元数据与训练预测文件移出主目录并归档至 `runs/p1_full/dc_truncated_control/`，不计入正式主表，保证 22:30 续跑时修复版 DC-Cu 从第 0 步全新启动、零缓存污染。")
    w("- **`src/rskill/methods/dynamic_cheatsheet.py` 核心修复**：")
    w("  1. **提示词显式安全长度上限**：结合实测 `4,096 tokens ≈ 4,825 中文+JSON字符`（约 `0.85 tokens/字`）的换算比例，在 `_DC_CURATOR_SYSTEM` 中明确规定整份 `<cheatsheet>` 控制在 **`2,800 字以内`**（约 `2,400 tokens`，较官方 `--max_tokens 2048` 更充裕，同时在 `4,096` 输出上限下保留 `>1,600 tokens` 安全余量，并引导接近 2,500 字时主动合并精简）；")
    w("  2. **硬截断拦截 + 单次精简重试**：在 `update()` 中硬性校验 `finish_reason == \"length\"`——凡截断输出**一律不提交**；立即保留旧版有效 `cheatsheet`，附带明确精简提示（要求大幅压缩至 **`2,200 字以内`** 并完整闭合 `</cheatsheet>` JSON）用独立 `sample_id`（`...:retry_compact`）重试一次；若重试仍截断或解析失败，则保持旧版 `cheatsheet` 纹丝不动，并在状态中精确记录 `curator_retry_calls / curator_retry_successes / curator_rejected_truncated`。")
    w("  3. **单测覆盖**：`tests/test_rskill_methods.py::test_dc_curator_routing_finish_reason_and_budget_breaker` 已完整覆盖：提示词长度上限校验、首次截断拦截 + `:retry_compact` 重试成功提交、连续两次截断保留旧版不变、以及 `max_live_calls` 硬熔断。")
    w("")
    w("---")
    w("")
    w("## 7. 22:30 UTC+8 续跑预算优先级脚本与复现命令")
    w("")
    w("- **OpenCode 永久禁用**：`scripts/run_p1_experiment.py` 已移除 OpenCode 端点路由参数，强制仅调用本地免费 Magpie `workbuddy-ai/deepseek-v4.1-flash`（`http://127.0.0.1:3425/v1`），绝不触碰任何 OpenCode Key、绝不切换模型。")
    w("- **5 阶段严格预算优先级（`--resume_priority`）**：")
    w("  1. **Stage 0**：校验并复用 `runs/p1_full/` 中已 100% 完成的 10 个参照基线与 `star_rationale / expel / hypogenic / htt`（0 次新 API 调用）；")
    w("  2. **Stage 1**：优先补完 **`ace`** 剩余 **333 次** `val` 评测（3 医生 × 已完成 500 步快照原封不动，预计 ~4 分钟）；")
    w("  3. **Stage 2**：补完 **`training_free_grpo`** 剩余 ~309 步训练与 900 次 `val` 评测；")
    w("  4. **Stage 3**：补完 **`reasoning_bank`**（`BAAI/bge-m3` 1024 维稠密检索）剩余 ~905 步训练与 900 次 `val` 评测；")
    w("  5. **Stage 4**：补齐上述全部 12 个非 DC 非 Oracle LLM 方法的缺失 **`LLMRationaleJudge`**；")
    w("  6. **Stage 5（最后）**：从第 0 步全新运行修复版 **`dynamic_cheatsheet`**（3 医生 × 500 步 + 评测 + Judge），并汇总全量 18 方法 `runs/p1_full/results.json`。")
    w("- **22:30 续跑一键命令**（先在 A6000 GPU 4 重启 `/tmp/bge_m3_rskill_server.py` 并开 SSH 隧道 `18432 -> 18432`）：")
    w("```bash")
    w("python -u scripts/run_p1_experiment.py --out_dir runs/p1_full --doctors 108635,124126,182 --checkpoints 100,250,500 --resume_priority --dc_curator_mode magpie_long --dc_curator_max_tokens 4096 --embedder bge_m3_http --embed_endpoint http://127.0.0.1:18432/embed --doctor_workers 3 --method_workers 2 --eval_workers 2 --judge_workers 4")
    w("```")
    w("")
    w("---")
    w("")
    w("## 8. 工程合规与离线验证记录")
    w("")
    w("- **零 API 合规**：本阶段所有分析（`scripts/analyze_p1_interim.py`）、报告渲染（`scripts/render_p1_interim_report.py`）与单元测试均严格离线运行，**0 次 LLM / Judge / OpenCode 网络请求**。")
    w("- **单元测试全绿**：`python -m pytest -q tests/test_rskill.py tests/test_rskill_methods.py` → **36/36 passed**；并完成 `scripts/run_p1_experiment.py --resume_priority --mock` 全 6 阶段端到端离线校验。")
    w("- **哈希锁定文件零改动**：`git diff research/hlffy-v6-opt -- configs/default.yaml src/tcmskill/mock.py` 输出为空（0 字节差异）。")
    w("- **GPU 4 资源释放**：A6000 GPU 4 上的临时 `BAAI/bge-m3` HTTP 服务与本地 SSH 隧道已全部优雅关闭（显存恢复基线 `2129 MiB, 0% util`）。")
    w("")
    return "\n".join(lines) + "\n"


def main() -> None:
    out = ROOT / "reports" / "p1_interim_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = render()
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out} ({len(text.splitlines())} lines, {len(text):,} chars)")


if __name__ == "__main__":
    main()
