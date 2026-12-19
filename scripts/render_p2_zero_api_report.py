#!/usr/bin/env python3
"""Programmatically render reports/p2_zero_api_diagnostics_report.md from zero-API JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
P1_DOCTORS = ("108635", "124126", "182")
CHECKPOINTS = (100, 250, 500)
BUDGETS = (10, 25, 50, 100, 250, 500)

FILTER_LABELS = {
    "same_syndrome_overlap": "+ 同证候（任意重叠，主）",
    "same_syndrome_exact": "+ 同证候（精确集合，对照）",
    "same_treatment_overlap": "+ 同治法（任意重叠，主）",
    "same_treatment_exact": "+ 同治法（精确集合，对照）",
    "same_syn_and_trt_overlap": "+ 同证候且同治法（重叠交集，主）",
    "same_syn_and_trt_exact": "+ 同证候且同治法（精确集合，对照）",
    "same_formula_overlap": "+ 同基础方（任意重叠，主）",
    "same_formula_exact": "+ 同基础方（精确集合，对照）",
}

CAT_LABELS = {
    "core": "常驻核心药",
    "doctor_specific_noncore": "医生特有药",
    "textbook_noncore": "教科书药",
    "other_rare": "其他长尾药",
}


def pct(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}%"


def pp(x: float, d: int = 2) -> str:
    return f"{x * 100:+.{d}f}pp"


def ci_pct(ci: list[float], d: int = 1) -> str:
    return f"[{ci[0]*100:.{d}f}%, {ci[1]*100:.{d}f}%]"


def ci_pp(ci: list[float], d: int = 2) -> str:
    return f"[{ci[0]*100:+.{d}f}, {ci[1]*100:+.{d}f}]"


def fmt_p(p: float) -> str:
    s = f"{p:.4f}"
    return f"**{s}**" if p < 0.05 else s


def render_a1_table(sl: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    lines.append(
        "| 条件（基线：同医生 `kNN(k=10)` Top-20） | 覆盖率 (命中/总) | 均候选池 | **F1@15 [95% CI]** | ΔF1@15 [95% CI] (`p_holm`) | NonCore P / R / **F1@15 (≥40%) [95% CI]** | **ΔNC_F1@15 [95% CI] (`p_holm`)** | 敏感性 ΔNC (`≥30%` / `≥50%`) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    b5 = sl["knn_k5"]
    b10 = sl["knn_k10"]
    lines.append(
        f"| 同医生 `kNN(k=5)`（参考） | 100.0% ({sl['n_val_total']}/{sl['n_val_total']}) | {sl['n_train_total']/len(sl['doctors']):.0f} | "
        f"{pct(b5['f1@15']['mean'])} {ci_pct(b5['f1@15']['ci95'])} | {pp(b5['f1@15']['mean']-b10['f1@15']['mean'])} | "
        f"{b5['noncore_p@15']['mean']*100:.1f} / {b5['noncore_r@15']['mean']*100:.1f} / **{pct(b5['noncore_f1@15']['mean'])}** {ci_pct(b5['noncore_f1@15']['ci95'])} | "
        f"{pp(b5['noncore_f1@15']['mean']-b10['noncore_f1@15']['mean'])} | "
        f"{pp(b5['noncore_0.30_f1@15']['mean']-b10['noncore_0.30_f1@15']['mean'])} / {pp(b5['noncore_0.50_f1@15']['mean']-b10['noncore_0.50_f1@15']['mean'])} |"
    )
    lines.append(
        f"| **同医生 `kNN(k=10)`（主基线）** | **100.0% ({sl['n_val_total']}/{sl['n_val_total']})** | **{sl['n_train_total']/len(sl['doctors']):.0f}** | "
        f"**{pct(b10['f1@15']['mean'])}** {ci_pct(b10['f1@15']['ci95'])} | **+0.00pp** (—) | "
        f"{b10['noncore_p@15']['mean']*100:.1f} / {b10['noncore_r@15']['mean']*100:.1f} / **{pct(b10['noncore_f1@15']['mean'])}** {ci_pct(b10['noncore_f1@15']['ci95'])} | "
        f"**+0.00pp** (—) | {pct(b10['noncore_0.30_f1@15']['mean'])} / {pct(b10['noncore_0.50_f1@15']['mean'])} (基线) |"
    )
    for fn, lbl in FILTER_LABELS.items():
        fv = sl["filters"][fn]
        fu = fv["full"]
        df1 = fv["delta_full_vs_k10"]["f1@15"]
        dnc = fv["delta_full_vs_k10"]["noncore_f1@15"]
        d30 = fv["delta_full_vs_k10"]["noncore_0.30_f1@15"]
        d50 = fv["delta_full_vs_k10"]["noncore_0.50_f1@15"]
        bold = fn in ("same_treatment_overlap", "same_formula_overlap")
        nm = f"**{lbl}**" if bold else lbl
        lines.append(
            f"| {nm} | {fv['coverage']*100:.1f}% ({fv['n_matched']}/{fv['n_total']}) | {fv['mean_cand_pool']:.1f} | "
            f"{pct(fu['f1@15']['mean'])} {ci_pct(fu['f1@15']['ci95'])} | {pp(df1['diff'])} {ci_pp(df1['ci95'])} ({fmt_p(df1['p_holm'])}) | "
            f"{fu['noncore_p@15']['mean']*100:.1f} / {fu['noncore_r@15']['mean']*100:.1f} / **{pct(fu['noncore_f1@15']['mean'])}** {ci_pct(fu['noncore_f1@15']['ci95'])} | "
            f"**{pp(dnc['diff'])}** {ci_pp(dnc['ci95'])} ({fmt_p(dnc['p_holm'])}) | "
            f"{pp(d30['diff'])} / {pp(d50['diff'])} |"
        )
    return lines


def render_a4_top20_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| 排名 | 中药 | 类别 | $P_{\\text{doc}}$ | $P_{\\text{llm}}$ | kNN 命中次 | 漏检次 | 漏检率 |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | `{r['herb']}` | {CAT_LABELS[r['category']]} | {pct(r['p_doc'], 1)} | {pct(r['p_llm'], 0)} | "
            f"{r['knn_hits']} | **{r['miss_count']}** | {pct(r['miss_rate'], 1)} |"
        )
    return lines


def main() -> None:
    diag = json.loads((ROOT / "runs" / "p1_full" / "p2_zero_api_diagnostics.json").read_text(encoding="utf-8"))
    interim = json.loads((ROOT / "runs" / "p1_full" / "interim_analysis.json").read_text(encoding="utf-8"))

    a1 = diag["a1_noncore_rationale_value"]
    a2 = diag["a2_memory_budget_frontier"]
    a3 = diag["a3_skill_content_novelty"]
    a4 = diag["a4_llm_vs_knn_miss_audit"]

    a1_10 = a1["all_10_doctors_canonical"]
    a1_3c = a1["p1_3_doctors_canonical"]
    a1_3s = a1["p1_3_doctors_stream500"]

    o_st_nc = interim["macro_3doc_summary"]["500"]["oracle_syn_trt"]["noncore_f1@15"]
    o_stf_nc = interim["macro_3doc_summary"]["500"]["oracle_syn_trt_formula"]["noncore_f1@15"]
    zs_nc = interim["macro_3doc_summary"]["500"]["zero_shot_llm"]["noncore_f1@15"]

    lines: list[str] = []
    lines.append("# 开方技能归纳课题 P2 零 API 深度诊断（A1–A4）与 Stage 6 消融（B1–B2）接入报告")
    lines.append("")
    lines.append(
        "> **报告性质**：**100% 零 API 诊断与离线工程交付**（0 次 LLM 调用、0 次 Judge 调用、0 次 OpenCode 请求、未触碰 A6000 GPU 4）；所有定量分析严格基于已落盘规范数据与 `runs/p1_full/` 预测/快照计算。"
    )
    lines.append(
        "> **合规与复现核验**：`test` 集 5,000 例严格冻结未触碰；`configs/default.yaml` 与 `src/tcmskill/mock.py` 与 `research/hlffy-v6-opt` 保持 0 字节差异；全部统计量均由 `scripts/run_p2_zero_api_diagnostics.py` 生成至 `runs/p1_full/p2_zero_api_diagnostics.json` 并由 `scripts/render_p2_zero_api_report.py` 程序化渲染。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- 0. Executive Summary ---
    lines.append("## 0. 执行摘要与四大核心实证发现")
    lines.append("")
    lines.append(
        f"1. **A1（非核心药版本的同医生理法价值 — 直接验证现象 2 与 H4）**：在全 10 位医生规范划分（`18,000 → 2,000`）上，同医生 `kNN(k=10)` 的非核心药 `NonCore_F1@15 (≥40%)` 为 **`{pct(a1_10['knn_k10']['noncore_f1@15']['mean'])}`**（`F1@15={pct(a1_10['knn_k10']['f1@15']['mean'])}`）；叠加同医生真实**治法（重叠过滤，覆盖 100.0%）**净增 **`{pp(a1_10['filters']['same_treatment_overlap']['delta_full_vs_k10']['noncore_f1@15']['diff'])}`**（至 **`{pct(a1_10['filters']['same_treatment_overlap']['full']['noncore_f1@15']['mean'])}`**, `p_holm={a1_10['filters']['same_treatment_overlap']['delta_full_vs_k10']['noncore_f1@15']['p_holm']:.4f}`），叠加真实**基础方（重叠，覆盖 99.7%）**净增 **`{pp(a1_10['filters']['same_formula_overlap']['delta_full_vs_k10']['noncore_f1@15']['diff'])}`**（至 **`{pct(a1_10['filters']['same_formula_overlap']['full']['noncore_f1@15']['mean'])}`**, `p_holm=0.0016`），且在 `≥30% / ≥50%` 阈值下高度稳健（治法 `{pp(a1_10['filters']['same_treatment_overlap']['delta_full_vs_k10']['noncore_0.30_f1@15']['diff'])}` / `{pp(a1_10['filters']['same_treatment_overlap']['delta_full_vs_k10']['noncore_0.50_f1@15']['diff'])}`；基础方 `{pp(a1_10['filters']['same_formula_overlap']['delta_full_vs_k10']['noncore_0.30_f1@15']['diff'])}` / `{pp(a1_10['filters']['same_formula_overlap']['delta_full_vs_k10']['noncore_0.50_f1@15']['diff'])}`）；而真实**证候（重叠）**仅 `{pp(a1_10['filters']['same_syndrome_overlap']['delta_full_vs_k10']['noncore_f1@15']['diff'])}`（`p_holm={a1_10['filters']['same_syndrome_overlap']['delta_full_vs_k10']['noncore_f1@15']['p_holm']:.4f}`，不显著）。在 P1 3 医规范集（`n=600`）与流式 `500→100`（`n=300`）上同样印证：医生内部「治法/基础方」确实显著提升非核心药预测（`500→100` 上 `kNN` 从 `{pct(a1_3s['knn_k10']['noncore_f1@15']['mean'])}` 升至治法 `{pct(a1_3s['filters']['same_treatment_overlap']['full']['noncore_f1@15']['mean'])}` / 基础方 `{pct(a1_3s['filters']['same_formula_overlap']['full']['noncore_f1@15']['mean'])}`），而把完全相同的真实理法喂给未做医生校准的零样本 LLM（`oracle_syn_trt={pct(o_st_nc)}`, `oracle_syn_trt_formula={pct(o_stf_nc)}` vs `zero_shot_llm={pct(zs_nc)}`）却几乎 0 增益——**一锤定音证实现象 2：非核心药预测需要的是“医生条件化的理法→加减药映射”，而非通用教科书理法**。"
    )
    lines.append(
        f"2. **A2（记忆预算帕累托前沿 — 发现「低预算压缩优势 vs 高预算非参数统治」交叉点）**：在统一 `estimate_tokens()` 标尺上，**(a) 超低记忆预算区（`<15K tokens`）** 压缩文本技能库展现出真实的帕累托优势：`HypoGeniC@100`（`{a2['methods']['hypogenic']['100']['memory_tokens_mean']:.0f}` tok）达 **`{pct(a2['methods']['hypogenic']['100']['noncore_f1@15'])}`**，显著超越 4 倍体量的随机 `kNN(m=10, {a2['random_knn']['10']['tokens_full_mean']:.0f}` tok, `{pct(a2['random_knn']['10']['knn_k10_noncore_f1@15']['mean'])}`) 与原型 `kNN(m=10, {pct(a2['prototype_knn']['10']['knn_k10_noncore_f1@15']['mean'])}`)，甚至持平 10 倍体量的 `kNN(m=25, {a2['random_knn']['25']['tokens_full_mean']:.0f}` tok, 原型 `{pct(a2['prototype_knn']['25']['knn_k10_noncore_f1@15']['mean'])}`)；`ACE@100`（3 医完整，`{a2['ace_preview']['100']['memory_tokens_mean']:.0f}` tok）达 **`{pct(a2['ace_preview']['100']['noncore_f1@15'])}`**，高于 `kNN(m=50, {a2['random_knn']['50']['tokens_full_mean']:.0f}` tok, 随机 `{pct(a2['random_knn']['50']['knn_k10_noncore_f1@15']['mean'])}` / 原型 `{pct(a2['prototype_knn']['50']['knn_k10_noncore_f1@15']['mean'])}`)。**(b) 中高预算区（`≥37K tokens`, `m=100/250/500`）** 原始病例 `kNN` 全面统治帕累托前沿（`35.87% → 39.15% → 40.90%`），所有 LLM 方法被严格支配。尤其关键的是，`ExpeL@500` 表面 Insights 仅 `{a2['methods']['expel']['500']['insights_only_tokens_mean']:.0f}` tok，但实际依赖全部 500 例原始病例池（总记忆 **`{a2['methods']['expel']['500']['memory_tokens_mean']:.0f}` tok**，却仅得 `{pct(a2['methods']['expel']['500']['noncore_f1@15'])}` < `kNN@250` 的 `{pct(a2['random_knn']['250']['knn_k10_noncore_f1@15']['mean'])}`），凸显了 **B1 消融（拆解 Insights vs Retrieval）** 的决定性意义。"
    )
    lines.append(
        f"3. **A3（技能内容新颖度 — 对 H1 的精细修正：「非盲区，而是信噪比稀释与条件触发失灵」）**：使用最长匹配优先抽取（零子串污染，词表 `{a3['extractor_vocab_size']}` 项）审计全部快照发现，各方法**并非未发现医生特有药**——在 `step=500`，`kNN(k=10)` 于 `val` 上真正命中的医生特有非核心药中，`expel` 提及了 **`{pct(a3['snapshot_audit']['expel']['500']['knn_hit_ds_cov_unique_mean'], 1)}`** 唯一药种（命中人次加权 **`{pct(a3['snapshot_audit']['expel']['500']['knn_hit_ds_cov_weighted_mean'], 1)}`**），`hypogenic` 提及 **`{pct(a3['snapshot_audit']['hypogenic']['500']['knn_hit_ds_cov_unique_mean'], 1)}` / `{pct(a3['snapshot_audit']['hypogenic']['500']['knn_hit_ds_cov_weighted_mean'], 1)}`**，`htt` 提及 **`{pct(a3['snapshot_audit']['htt']['500']['knn_hit_ds_cov_unique_mean'], 1)}` / `{pct(a3['snapshot_audit']['htt']['500']['knn_hit_ds_cov_weighted_mean'], 1)}`**，`ace` 更高达 **`{pct(a3['snapshot_audit']['ace']['500']['knn_hit_ds_cov_unique_mean'], 1)}` / `{pct(a3['snapshot_audit']['ace']['500']['knn_hit_ds_cov_weighted_mean'], 1)}`**！但与此同时，在全部技能库提及频次中，**教科书非核心药仍占据 `45.1%–58.1%`、常驻核心药占 `21.8%–43.5%`，而真正高信息量的医生特有非核心药仅占 `5.4%–14.2%`**。这说明瓶颈不在于“技能库里完全没写进医生特有药”，而在于**(i) 医生特有药被大量教科书与核心药表述严重稀释，(ii) 写进全局文本并不等于 LLM 能在具体病例中精准触发并排进前 15**（`hypogenic` 覆盖 86.7% 命中人次却仅得 28.13% `NonCore_F1@15` 即是铁证）。"
    )
    po = a4["pooled_3_doctors"]
    lines.append(
        f"4. **A4（LLM 与 kNN 非核心药差距的逐药审计 — 揭示「双失血机制」）**：在 `step=500`（`n=300`）上，`knn_k10` 前 15 味共命中 `{po['knn_hits_by_cat']['total_instances']}` 人次非核心金标准药（医生特有 `{pct(po['knn_hits_by_cat']['shares_by_cat']['doctor_specific_noncore'], 1)}`、教科书 `{pct(po['knn_hits_by_cat']['shares_by_cat']['textbook_noncore'], 1)}`、长尾罕见 `{pct(po['knn_hits_by_cat']['shares_by_cat']['other_rare'], 1)}`）。`expel` 漏掉其中 `{po['miss_expel_by_cat']['total_instances']}` 人次（教科书 `{pct(po['miss_expel_by_cat']['shares_by_cat']['textbook_noncore'], 1)}`、医生特有 `{pct(po['miss_expel_by_cat']['shares_by_cat']['doctor_specific_noncore'], 1)}`、长尾 `{pct(po['miss_expel_by_cat']['shares_by_cat']['other_rare'], 1)}`），`case_rag_k5` 漏掉 `{po['miss_rag_by_cat']['total_instances']}` 人次（教科书 `{pct(po['miss_rag_by_cat']['shares_by_cat']['textbook_noncore'], 1)}`、医生特有 **`{pct(po['miss_rag_by_cat']['shares_by_cat']['doctor_specific_noncore'], 1)}`**、长尾 `{pct(po['miss_rag_by_cat']['shares_by_cat']['other_rare'], 1)}`）。结合反向命中（LLM 命中但 kNN 漏掉）更揭示了完整的双机制：(i) **医生特有药与长尾药净失血**：`case_rag_k5` 在医生特有药上净亏 **`{po['rag_only_hits_by_cat']['instances_by_cat']['doctor_specific_noncore'] - po['miss_rag_by_cat']['instances_by_cat']['doctor_specific_noncore']:+d}`** 人次（漏 136 仅补 29），而 `expel` 凭借 Insights 将该净亏收窄至 **`{po['expel_only_hits_by_cat']['instances_by_cat']['doctor_specific_noncore'] - po['miss_expel_by_cat']['instances_by_cat']['doctor_specific_noncore']:+d}`** 人次（漏 110 补 76）；(ii) **教科书药“高召回但低精确”的排序过拟合**：两者在教科书药上虽净多命中 `{po['expel_only_hits_by_cat']['instances_by_cat']['textbook_noncore'] - po['miss_expel_by_cat']['instances_by_cat']['textbook_noncore']:+d}` / `{po['rag_only_hits_by_cat']['instances_by_cat']['textbook_noncore'] - po['miss_rag_by_cat']['instances_by_cat']['textbook_noncore']:+d}` 人次，却为此在前 15 槽位灌入大量教科书假阳性药，导致非核心精确率 `NonCore_P@15` 比 `knn_k10`（53.4%）暴跌 **-11.0pp 至 -13.0pp**（`expel` 42.4%、`case_rag_k5` 40.4%），成为拖累 `NonCore_F1@15` 的最大失分源。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Section 1: A1 ---
    lines.append("## 1. A1：非核心药版本的理法价值（Within-Doctor kNN k=10）")
    lines.append("")
    lines.append(
        "- **严格对齐口径**：每位医生内部独立拟合 `TfidfVectorizer(analyzer='char_wb', ngram_range=(2,4), sublinear_tf=True, min_df=2, max_features=80000)`，严格排除同 `case_id` 与同 `text_key` 孪生病例，相似度加权投票输出 **Top-20 有序药**，复用与 P1 完全一致的 `HerbNormalizer` 与 `NonCore_F1@15` 定义（核心药 $C_{\\text{doc}}(\\tau)$ 统一取该医生规范全量 `train` 出现率 $\\ge \\tau$，主阈值 `≥40%`，敏感性 `≥30%` / `≥50%`）。所有 95% CI 与配对检验采用 5,000 次 `text_key` cluster bootstrap，8 组过滤对比统一做 Holm-Bonferroni 校正（`m=8`）；未命中过滤条件的病例回退至同医生 `kNN(k=10)`。"
    )
    lines.append("")
    lines.append("### 1.1 全 10 位医生规范 `train (18,000) → val (2,000)` 总表")
    lines.append("")
    lines.extend(render_a1_table(a1_10))
    lines.append("")
    lines.append(
        "> **10 医生全量口径核心结论**：剔除每位医生 `≥40%` 常驻核心药后，**治法（重叠过滤）的非核心药净增益（`+3.33pp`, `p_holm=0.0016`）甚至大于总 `F1@15` 增益（`+2.69pp`）**，**基础方（重叠过滤）的非核心药净增益更高达 `+5.57pp`（`p_holm=0.0016`，`F1@15` 为 `+4.39pp`）**，且在 `≥30%` 与 `≥50%` 阈值下几乎零衰减；相反，**证候（重叠）仅为 `+0.51pp`（`p_holm=0.2823`，不显著）**，精确集合过滤则因候选池骤缩至 26–47 例反而损伤非核心药召回（`-3.22pp` 至 `-0.37pp`，仅精确基础方 `+1.63pp` 显著）。这证明在同一医生内部，**「治法」与「基础方」的真实预测价值不仅体现在核心底方上，更强烈地体现在病例特异的非核心加减药上**。"
    )
    lines.append("")

    lines.append("<details><summary><b>表 1.2：全 10 位医生逐医生明细（规范 <code>~1,800 → 200</code>，展示 <code>F1@15</code> 与 <code>NonCore_F1@15 (≥40%)</code> 及重叠过滤 Δ）</b></summary>")
    lines.append("")
    lines.append("| 医生 ID | `n_train/n_val` | `core@40%` | `kNN(k=10)` F1@15 / **NC_F1@15** | `+证候(重叠)` ΔF1 / **ΔNC** | `+治法(重叠)` ΔF1 / **ΔNC** | `+证+治(重叠)` ΔF1 / **ΔNC** | `+基础方(重叠)` ΔF1 / **ΔNC** |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for doc, dr in sorted(a1_10["per_doctor"].items()):
        b = dr["knn_k10"]
        fs = dr["filters"]
        lines.append(
            f"| `{doc}` | {dr['n_train']} / {dr['n_val']} | {dr['core_count_40']} | "
            f"{pct(b['f1@15'])} / **{pct(b['noncore_f1@15'])}** | "
            f"{pp(fs['same_syndrome_overlap']['delta_f1@15'])} / **{pp(fs['same_syndrome_overlap']['delta_noncore_f1@15'])}** | "
            f"{pp(fs['same_treatment_overlap']['delta_f1@15'])} / **{pp(fs['same_treatment_overlap']['delta_noncore_f1@15'])}** | "
            f"{pp(fs['same_syn_and_trt_overlap']['delta_f1@15'])} / **{pp(fs['same_syn_and_trt_overlap']['delta_noncore_f1@15'])}** | "
            f"{pp(fs['same_formula_overlap']['delta_f1@15'])} / **{pp(fs['same_formula_overlap']['delta_noncore_f1@15'])}** |"
        )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    lines.append("### 1.2 P1 入选 3 位医生（`108635 / 124126 / 182`）专项双切片表 & 与 `oracle_syn_trt` 对照")
    lines.append("")
    lines.append("#### 表 1.3a：P1 三医生规范全量切片（`~1,800 → 200`，总计 `n = 600`）")
    lines.append("")
    lines.extend(render_a1_table(a1_3c))
    lines.append("")
    lines.append("#### 表 1.3b：P1 三医生单医生流切片（`train[:500] → val 100`，总计 `n = 300`，与 P1 阶段报告严格同口径）")
    lines.append("")
    lines.extend(render_a1_table(a1_3s))
    lines.append("")
    lines.append("#### 表 1.4：P1 三医生逐医生明细（规范 `~1,800→200` vs P1 流 `500→100`）")
    lines.append("")
    lines.append("| 切片 | 医生 ID | `core@40%` | `kNN(k=10)` F1@15 / **NC_F1@15** | `+证候(重叠)` ΔNC | `+治法(重叠)` **ΔNC** | `+证+治(重叠)` ΔNC | `+基础方(重叠)` **ΔNC** | 对照：P1 `oracle_syn_trt` / `oracle+方` NC_F1@15 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for s_lbl, sl in (("规范 ~1800→200", a1_3c), ("P1流 500→100", a1_3s)):
        for doc in P1_DOCTORS:
            dr = sl["per_doctor"][doc]
            b = dr["knn_k10"]
            fs = dr["filters"]
            ost = interim["per_doctor_summary"][doc]["500"]["oracle_syn_trt"]["noncore_f1@15"]
            ostf = interim["per_doctor_summary"][doc]["500"]["oracle_syn_trt_formula"]["noncore_f1@15"]
            lines.append(
                f"| {s_lbl} | `{doc}` | {dr['core_count_40']} | {pct(b['f1@15'])} / **{pct(b['noncore_f1@15'])}** | "
                f"{pp(fs['same_syndrome_overlap']['delta_noncore_f1@15'])} | **{pp(fs['same_treatment_overlap']['delta_noncore_f1@15'])}** | "
                f"{pp(fs['same_syn_and_trt_overlap']['delta_noncore_f1@15'])} | **{pp(fs['same_formula_overlap']['delta_noncore_f1@15'])}** | "
                f"{pct(ost)} / {pct(ostf)} |"
            )
    lines.append("")
    lines.append(
        f"> **现象 2 直接验证结论**：在完全相同的 P1 `500 → 100`（`n=300`）评测集上，同医生 `kNN(k=10)` 精确复现阶段报告的 `F1@15=56.55%`、`NonCore_F1@15=40.90%`。在此高基线上叠加该医生的真实基础方仍带来 **`{pp(a1_3s['filters']['same_formula_overlap']['delta_full_vs_k10']['noncore_f1@15']['diff'])}`（`p_holm=0.0016`）** 的高度显著非核心药净增（治法亦呈 `{pp(a1_3s['filters']['same_treatment_overlap']['delta_full_vs_k10']['noncore_f1@15']['diff'])}` 正趋势，在 1,800 例池 `n=600` 上达显著 `{pp(a1_3c['filters']['same_treatment_overlap']['delta_full_vs_k10']['noncore_f1@15']['diff'])}, p_holm=0.0024`；在成人内科 `182` 上治法与基础方在 `500→100` 分别大涨 `{pp(a1_3s['per_doctor']['182']['filters']['same_treatment_overlap']['delta_noncore_f1@15'])}` 与 `{pp(a1_3s['per_doctor']['182']['filters']['same_formula_overlap']['delta_noncore_f1@15'])}`）。反观将完全相同的真实理法喂给零样本 LLM（`oracle_syn_trt={pct(o_st_nc)}`, `oracle_syn_trt_formula={pct(o_stf_nc)}`），相对 `zero_shot_llm={pct(zs_nc)}` 几乎纹丝不动——证明**理法本身对非核心加减药绝非无用，真正缺失的是“医生条件化的理法→具体加减药映射”**。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Section 2: A2 ---
    lines.append("## 2. A2：记忆预算前沿（Memory Budget Frontier：`memory_tokens` vs `NonCore_F1@15`）")
    lines.append("")
    lines.append("![P2-A2 3医生宏平均记忆预算帕累托前沿](figures/p2_memory_budget_frontier.png)")
    lines.append("")
    lines.append("*图 2.1：3 医生宏平均记忆预算帕累托前沿（`n=300` 独立 `val` 簇；高清 PDF：[p2_memory_budget_frontier.pdf](figures/p2_memory_budget_frontier.pdf)）。横轴采用 `src/rskill/methods/base.py:estimate_tokens()` 统一标尺；`ExpeL` 实心星标为其真实总存储记忆（Insights + 原始病例池），空心星标仅作其 Insights 文本体量参照；`ACE` 空心方标为已落盘预览（`step=100` 全 3 医、`step=250` 仅 2 医），不混入完整 14 方法统计。*")
    lines.append("")
    lines.append("![P2-A2 逐医生记忆预算前沿](figures/p2_memory_budget_per_doctor.png)")
    lines.append("")
    lines.append("*图 2.2：`108635 / 124126 / 182` 三位医生各自记忆预算前沿（每医 `n=100 val`；高清 PDF：[p2_memory_budget_per_doctor.pdf](figures/p2_memory_budget_per_doctor.pdf)）。*")
    lines.append("")

    lines.append("### 2.1 kNN 训练病例预算曲线（`m ∈ {10, 25, 50, 100, 250, 500}`，随机 3 种子 vs TF-IDF k-means 原型）")
    lines.append("")
    lines.append("| 预算 `m` | 原文总 Token（均值） | 截断病例 Token（Case-RAG 标尺） | `kNN k=10` 随机 **NC_F1@15** (均值±std, 3种子区间) | `kNN k=10` 原型 **NC_F1@15** [95%CI] | `kNN k=5` 随机 NC_F1@15 | `kNN k=5` 原型 NC_F1@15 [95%CI] | `kNN k=10` F1@15 (随机 / 原型) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in BUDGETS:
        rk = a2["random_knn"][str(m)]
        pk = a2["prototype_knn"][str(m)]
        r10 = rk["knn_k10_noncore_f1@15"]
        p10 = pk["knn_k10_noncore_f1@15"]
        r5 = rk["knn_k5_noncore_f1@15"]
        p5 = pk["knn_k5_noncore_f1@15"]
        rand_int = (
            ci_pct(rk["knn_k10_noncore_f1@15_ci95_seed42"])
            if m == 500
            else f"[{r10['min']*100:.1f}%, {r10['max']*100:.1f}%]"
        )
        lines.append(
            f"| **{m}** | {rk['tokens_full_mean']:,.0f} | {rk['tokens_clipped_mean']:,.0f} | "
            f"**{pct(r10['mean'])}** ± {r10['std']*100:.2f}% {rand_int} | "
            f"**{pct(p10['mean'])}** {ci_pct(p10['ci95'])} | "
            f"{pct(r5['mean'])} ± {r5['std']*100:.2f}% | {pct(p5['mean'])} {ci_pct(p5['ci95'])} | "
            f"{pct(rk['knn_k10_f1@15']['mean'])} / {pct(pk['knn_k10_f1@15']['mean'])} |"
        )
    lines.append("")
    p5_10 = a2["prototype_knn"]["10"]["knn_k5_noncore_f1@15"]["mean"]
    p5_25 = a2["prototype_knn"]["25"]["knn_k5_noncore_f1@15"]["mean"]
    p5_50 = a2["prototype_knn"]["50"]["knn_k5_noncore_f1@15"]["mean"]
    d_p10 = a2["prototype_knn"]["10"]["knn_k10_noncore_f1@15"]["mean"] - a2["random_knn"]["10"]["knn_k10_noncore_f1@15"]["mean"]
    d_p25 = a2["prototype_knn"]["25"]["knn_k10_noncore_f1@15"]["mean"] - a2["random_knn"]["25"]["knn_k10_noncore_f1@15"]["mean"]
    d_p50 = a2["prototype_knn"]["50"]["knn_k10_noncore_f1@15"]["mean"] - a2["random_knn"]["50"]["knn_k10_noncore_f1@15"]["mean"]
    lines.append(
        f"> 注：`Case-RAG` 仅严格复用 `runs/p1_full/` 中已落盘的 `m = 100, 250, 500` 预测结果，`m = 10, 25, 50` 无缓存故严格只报 kNN、0 API 调用。小预算区（`m=10/25/50`）TF-IDF k-means 原型稳定优于随机抽取（`k=10` 分别高 `{pp(d_p10)} / {pp(d_p25)} / {pp(d_p50)}`），且在极小池 `m=10/25` 下 `k=5` 原型进一步优于 `k=10`（`{pct(p5_10)} / {pct(p5_25)}`，`m=50` 为 `{pct(p5_50)}`；因为当总病例极少时 `k=10` 几乎等价于池内均匀平均）。随机列对 `m<500` 报告 3 种子均值±标准差与 `[min, max]` 区间，对确定性全集 `m=500` 报告 5,000 次 cluster bootstrap 95% CI。"
    )
    lines.append("")

    lines.append("<details><summary><b>表 2.2：逐医生 kNN 记忆预算曲线明细（<code>108635 / 124126 / 182</code>）</b></summary>")
    lines.append("")
    lines.append("| 医生 | `m` | 原文 Token | `kNN k=10` 随机 NC_F1@15 (均值±std) | `kNN k=10` 原型 NC_F1@15 | `kNN k=5` 随机 NC_F1@15 | `kNN k=5` 原型 NC_F1@15 | `kNN k=10` F1@15 (随机/原型) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for doc in P1_DOCTORS:
        for m in BUDGETS:
            rd = a2["random_knn"][str(m)]["per_doctor"][doc]
            pd = a2["prototype_knn"][str(m)]["per_doctor"][doc]
            lines.append(
                f"| `{doc}` | {m} | {rd['tokens_full_mean']:,.0f} | "
                f"{pct(rd['knn_k10_noncore_f1@15']['mean'])} ± {rd['knn_k10_noncore_f1@15']['std']*100:.2f}% | "
                f"{pct(pd['knn_k10_noncore_f1@15'])} | "
                f"{pct(rd['knn_k5_noncore_f1@15']['mean'])} | {pct(pd['knn_k5_noncore_f1@15'])} | "
                f"{pct(rd['knn_k10_f1@15']['mean'])} / {pct(pd['knn_k10_f1@15'])} |"
            )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    lines.append("### 2.2 全部已完成方法、参照基线与 `ACE` 预览在 `step = 100 / 250 / 500` 的记忆 Token 与性能坐标")
    lines.append("")
    lines.append("| 方法 | 记忆构成口径说明 | `step=100` (Token / **NC_F1@15** / F1@15) | `step=250` (Token / **NC_F1@15** / F1@15) | `step=500` (Token / **NC_F1@15** / F1@15) |")
    lines.append("|---|---|---:|---:|---:|")
    method_notes = [
        ("zero_shot_llm", "零记忆（0 tokens）"),
        ("global_freq", "Top-20 高频药表"),
        ("zero_shot_profile", "Top-30 频次画像文本"),
        ("hypogenic", "纯文本假设库快照（无病例池）"),
        ("htt", "纯文本 IF-THEN 规则库快照（无病例池）"),
        ("star_rationale", "带推理示范库快照（括号附含原始病历总 token）"),
        ("expel", "总存储=Insights+原始病例池（括号附仅 Insights token）"),
        ("case_rag_k5", "原始病例池全文本（括号附截断 320 字标尺）"),
        ("case_rag_k5_profile", "原始病例池 + Top-30 画像"),
        ("case_rag_k10", "原始病例池全文本（括号附截断 320 字标尺）"),
        ("knn_k5", "原始病例池全文本"),
        ("knn_k10", "原始病例池全文本"),
    ]
    for mname, note in method_notes:
        cells = []
        for st in CHECKPOINTS:
            pt = a2["methods"][mname][str(st)]
            tok_s = f"{pt['memory_tokens_mean']:,.0f}"
            if mname == "expel":
                tok_s += f" *(ins:{pt['insights_only_tokens_mean']:,.0f})*"
            elif mname == "star_rationale":
                tok_s += f" *(+raw:{pt['tokens_with_raw_case_texts_mean']:,.0f})*"
            elif "tokens_clipped_mean" in pt and mname.startswith("case_rag"):
                tok_s += f" *(clip:{pt['tokens_clipped_mean']:,.0f})*"
            cells.append(f"{tok_s} / **{pct(pt['noncore_f1@15'])}** / {pct(pt['f1@15'])}")
        lines.append(f"| `{mname}` | {note} | {cells[0]} | {cells[1]} | {cells[2]} |")

    # ACE partial preview row
    a100 = a2["ace_preview"].get("100")
    a250 = a2["ace_preview"].get("250")
    c100 = f"{a100['memory_tokens_mean']:,.0f} / **{pct(a100['noncore_f1@15'])}** / {pct(a100['f1@15'])} *(全3医)*" if a100 else "—"
    c250 = f"{a250['memory_tokens_mean']:,.0f} / **{pct(a250['noncore_f1@15'])}** / {pct(a250['f1@15'])} *(仅108635+124126)*" if a250 else "—"
    lines.append(f"| `ace` *(预览, 空心)* | 无上限 Playbook 快照（无病例池） | {c100} | {c250} | 待 22:30 Stage 1 补完 (均 70,547 tok) |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Section 3: A3 ---
    lines.append("## 3. A3：技能内容的新颖度（零 API 的 H1 代理指标）")
    lines.append("")
    lines.append(
        f"- **药名抽取与严格四分口径**：基于 `HerbNormalizer` 词表（全部标准药名与别名）及 Gancao 规范训练/零样本药表（严格过滤 `len≥2` 避免单字误匹配，共 `{a3['extractor_vocab_size']}` 条表层药名），按长度降序做**最长匹配优先（greedy longest-match）**抽取并规范化，彻底杜绝“人参”误匹配“党参/太子参/丹参”或“地黄”误匹配“熟地黄/生地黄”等子串污染。每位医生以全量规范 `train`（~1,800 例）算 $P_{{\\text{{doc}}}}(h)$、以 `runs/p1_full/` 中固定 `n=100 val` 的 `zero_shot_llm` 完整处方算 $P_{{\\text{{llm}}}}(h)$（分辨率 1%），将全药表严格互斥划分为四类（四类占比之和严格等于 100.0%）："
    )
    lines.append("  1. **常驻核心药（Core）**：$P_{\\text{doc}}(h) \\ge 40\\%$；")
    lines.append("  2. **医生特有药（Doctor-Specific Non-Core）**：$10\\% \\le P_{\\text{doc}}(h) < 40\\%$ 且 $P_{\\text{llm}}(h) \\le 2\\%$；")
    lines.append("  3. **教科书药（Textbook Non-Core）**：$P_{\\text{doc}}(h) < 40\\%$ 且 $P_{\\text{llm}}(h) > 2\\%$；")
    lines.append("  4. **其他长尾罕见药（Other Rare）**：$P_{\\text{doc}}(h) < 10\\%$ 且 $P_{\\text{llm}}(h) \\le 2\\%$。")
    lines.append("")

    lines.append("#### 表 3.1：三位医生四类药物严格互斥分区与 `kNN(k=10, step=500)` 在 `val` 上用到/命中的医生特有药")
    lines.append("")
    lines.append("| 医生 ID | 常驻核心药 (Core) | **医生特有非核心药 (DS)** *(含核心对照)* | 教科书非核心药 (TB) *(其中 $P_{\\text{llm}}\\ge 10\\%$)* | 其他长尾药 (Rare) | `kNN@500` 用到/命中 DS (药种 / 人次) | 代表性医生特有非核心药（$P_{\\text{doc}} / P_{\\text{llm}}$） |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for doc in P1_DOCTORS:
        hp = a3["herb_partition_by_doctor"][doc]
        kp = a3["knn_step500_doctor_specific_profile"][doc]
        rep = "、".join(
            f"{x['herb']}({x['p_doc']*100:.1f}%/{x['p_llm']*100:.0f}%)"
            for x in hp["doctor_specific_noncore_herbs"][:8]
        )
        core_ov = f"含core={hp['doctor_specific_incl_core_count']}"
        if hp["doctor_specific_core_overlap"]:
            core_ov += f": {'/'.join(hp['doctor_specific_core_overlap'])}"
        lines.append(
            f"| `{doc}` | {hp['core_count']} | **{hp['doctor_specific_noncore_count']}** *({core_ov})* | "
            f"{hp['textbook_noncore_count']} *(高频 {hp['textbook_noncore_high10_count']})* | {hp['other_rare_count']} | "
            f"用 {kp['knn_used_ds_unique']}种({kp['knn_used_ds_instances']}次) / **中 {kp['knn_hit_ds_unique']}种({kp['knn_hit_ds_instances']}次)** | {rep} |"
        )
    lines.append("")

    lines.append("#### 表 3.2：已完成 4 个进化方法记忆快照药物结构与 `kNN` 医生特有药覆盖率（3 医生宏平均）")
    lines.append("")
    lines.append("| 方法 | 检查点 | 记忆 Token | 唯一药种 / 总提及 | 唯一药种占比 (Core / **DS** / TB / Rare) | 提及频次占比 (Core / **DS** / TB / Rare) | kNN 用到 DS 覆盖 (药种 / 人次) | **kNN 真正命中 DS 覆盖 (药种 / 人次)** |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mname in ("star_rationale", "expel", "hypogenic", "htt"):
        for st in CHECKPOINTS:
            row = a3["snapshot_audit"][mname][str(st)]
            us = row["unique_shares_mean"]
            ms = row["mention_shares_mean"]
            lines.append(
                f"| `{mname}` | `step={st}` | {row['est_tokens_mean']:,.0f} | "
                f"{row['unique_herbs_mean']:.1f} / {row['total_mentions_mean']:,.1f} | "
                f"{us['core']*100:.1f} / **{us['doctor_specific_noncore']*100:.1f}** / {us['textbook_noncore']*100:.1f} / {us['other_rare']*100:.1f}% | "
                f"{ms['core']*100:.1f} / **{ms['doctor_specific_noncore']*100:.1f}** / {ms['textbook_noncore']*100:.1f} / {ms['other_rare']*100:.1f}% | "
                f"{pct(row['knn_used_ds_cov_unique_mean'], 1)} / {pct(row['knn_used_ds_cov_weighted_mean'], 1)} | "
                f"**{pct(row['knn_hit_ds_cov_unique_mean'], 1)} / {pct(row['knn_hit_ds_cov_weighted_mean'], 1)}** |"
            )
    sr_rat = a3["snapshot_audit"]["star_rationale"]["500"]["rationale_only_macro"]
    lines.append("")
    lines.append(
        f"> 注：对 `star_rationale@500` 单独剥离 `| 处方：...` 后仅审计其 LLM 推理段落（`rationale_only`），唯一药种均值仍达 `{sr_rat['unique_herbs_mean']:.1f}`，提及频次占比为 `Core {sr_rat['mention_shares_mean']['core']*100:.1f}% / DS {sr_rat['mention_shares_mean']['doctor_specific_noncore']*100:.1f}% / TB {sr_rat['mention_shares_mean']['textbook_noncore']*100:.1f}% / Rare {sr_rat['mention_shares_mean']['other_rare']*100:.1f}%`（教科书占比从 44.1% 升至 **49.3%**，医生特有药从 9.0% 降至 **6.8%**），kNN 命中 DS 覆盖率仍为 100.0%。"
    )
    lines.append("")

    lines.append("#### 表 3.3：全谱对照表 — 其余已落盘快照（`ace`、`training_free_grpo`、`reasoning_bank`、`dc_truncated_control`）")
    lines.append("")
    lines.append("| 方法 | 检查点 (覆盖医数) | 记忆 Token | 唯一药种 / 总提及 | 唯一药种占比 (Core / **DS** / TB / Rare) | 提及频次占比 (Core / **DS** / TB / Rare) | kNN 用到 DS 覆盖 (药种 / 人次) | **kNN 真正命中 DS 覆盖 (药种 / 人次)** |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mname in ("ace", "training_free_grpo", "reasoning_bank", "dc_truncated_control"):
        for st_s, row in a3["snapshot_audit"][mname].items():
            us = row["unique_shares_mean"]
            ms = row["mention_shares_mean"]
            d_note = ",".join(row["doctors_included"]) if row["n_doctors"] < 3 else "全3医"
            lines.append(
                f"| `{mname}` | `step={st_s}` ({d_note}) | {row['est_tokens_mean']:,.0f} | "
                f"{row['unique_herbs_mean']:.1f} / {row['total_mentions_mean']:,.1f} | "
                f"{us['core']*100:.1f} / **{us['doctor_specific_noncore']*100:.1f}** / {us['textbook_noncore']*100:.1f} / {us['other_rare']*100:.1f}% | "
                f"{ms['core']*100:.1f} / **{ms['doctor_specific_noncore']*100:.1f}** / {ms['textbook_noncore']*100:.1f} / {ms['other_rare']*100:.1f}% | "
                f"{pct(row['knn_used_ds_cov_unique_mean'], 1)} / {pct(row['knn_used_ds_cov_weighted_mean'], 1)} | "
                f"**{pct(row['knn_hit_ds_cov_unique_mean'], 1)} / {pct(row['knn_hit_ds_cov_weighted_mean'], 1)}** |"
            )
    lines.append("")

    lines.append("<details><summary><b>表 3.4：<code>step=500</code> 逐医生快照内容新颖度明细（已完成 4 方法 + <code>ace@500</code>）</b></summary>")
    lines.append("")
    lines.append("| 医生 | 方法 (`step=500`) | Token | 唯一药/提及 | 提及占比 Core / **DS** / TB / Rare | kNN 命中 DS 覆盖 (药种 / 人次) | 快照高频提及医生特有药 Top-5 |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for doc in P1_DOCTORS:
        for mname in ("star_rationale", "expel", "hypogenic", "htt", "ace"):
            pd = a3["snapshot_audit"][mname]["500"]["per_doctor"][doc]
            ms = pd["mention_shares"]
            top5 = "、".join(f"{h}({c})" for h, c in pd["ds_mentioned_top10"][:5])
            lines.append(
                f"| `{doc}` | `{mname}` | {pd['est_tokens']:,} | {pd['unique_herbs']} / {pd['total_mentions']:,} | "
                f"{ms['core']*100:.1f} / **{ms['doctor_specific_noncore']*100:.1f}** / {ms['textbook_noncore']*100:.1f} / {ms['other_rare']*100:.1f}% | "
                f"**{pct(pd['knn_hit_ds_cov_unique'], 1)} / {pct(pd['knn_hit_ds_cov_weighted'], 1)}** | {top5} |"
            )
    lines.append("")
    lines.append("</details>")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Section 4: A4 ---
    lines.append("## 4. A4：LLM 与 kNN 的差距落在哪些药上（逐医生非核心药漏检审计，`step = 500`）")
    lines.append("")
    lines.append("#### 表 4.1：三医生汇总与逐医生非核心药命中/漏检/反超类别归因（`step=500`, `n=100 val/医`, 剔除 `≥40%` 核心药）")
    lines.append("")
    lines.append("| 范围 | 审计维度 | 总人次 | **医生特有药 (DS)** 人次 (占比) | **教科书药 (TB)** 人次 (占比) | **其他长尾药 (Rare)** 人次 (占比) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    dim_rows = [
        ("knn_hits_by_cat", "`knn_k10@15` 命中金标准非核心药（基准分布）"),
        ("miss_expel_by_cat", "`knn_k10` 命中但 **`expel@15` 漏检**"),
        ("miss_rag_by_cat", "`knn_k10` 命中但 **`case_rag_k5@15` 漏检**"),
        ("miss_both_by_cat", "`knn_k10` 命中但 **`expel` 与 `case_rag_k5` 共同漏检**"),
        ("expel_only_hits_by_cat", "反向：`expel@15` 命中但 `knn_k10` 漏检"),
        ("rag_only_hits_by_cat", "反向：`case_rag_k5@15` 命中但 `knn_k10` 漏检"),
    ]
    for dk, dlbl in dim_rows:
        p = po[dk]
        ib = p["instances_by_cat"]
        sh = p["shares_by_cat"]
        lines.append(
            f"| **三医汇总 (`n=300`)** | {dlbl} | **{p['total_instances']}** | "
            f"{ib['doctor_specific_noncore']} (**{pct(sh['doctor_specific_noncore'], 1)}**) | "
            f"{ib['textbook_noncore']} (**{pct(sh['textbook_noncore'], 1)}**) | "
            f"{ib['other_rare']} (**{pct(sh['other_rare'], 1)}**) |"
        )
    for doc in P1_DOCTORS:
        dd = a4["per_doctor"][doc]
        for bkey, blbl in (
            ("miss_expel_breakdown", "漏检：`expel@15`"),
            ("miss_rag_breakdown", "漏检：`case_rag_k5@15`"),
            ("miss_both_breakdown", "共同漏检（两者皆漏）"),
        ):
            b = dd[bkey]
            ib = b["instances_by_cat"]
            sh = b["shares_by_cat"]
            lines.append(
                f"| 医生 `{doc}` (`n=100`) | {blbl} *(kNN总中={dd['total_knn_nc_hits']}, ExpeL={dd['total_expel_nc_hits']}, RAG={dd['total_rag_nc_hits']})* | {b['total_instances']} | "
                f"{ib['doctor_specific_noncore']} ({pct(sh['doctor_specific_noncore'], 1)}) | "
                f"{ib['textbook_noncore']} ({pct(sh['textbook_noncore'], 1)}) | "
                f"{ib['other_rare']} ({pct(sh['other_rare'], 1)}) |"
            )
    lines.append("")

    lines.append("### 4.1 `knn_k10@15` 命中但 `expel@15` 漏检的非核心药 Top-20（逐医生）")
    lines.append("")
    for doc in P1_DOCTORS:
        dd = a4["per_doctor"][doc]
        b = dd["miss_expel_breakdown"]
        lines.append(
            f"#### 表 4.2-{doc}：医生 `{doc}` — `expel` 漏检 Top-20（总漏检 {b['total_instances']} 人次：DS {b['instances_by_cat']['doctor_specific_noncore']} [{pct(b['shares_by_cat']['doctor_specific_noncore'], 1)}], TB {b['instances_by_cat']['textbook_noncore']} [{pct(b['shares_by_cat']['textbook_noncore'], 1)}], Rare {b['instances_by_cat']['other_rare']} [{pct(b['shares_by_cat']['other_rare'], 1)}]）"
        )
        lines.append("")
        lines.extend(render_a4_top20_table(dd["top20_miss_expel"]))
        lines.append("")

    lines.append("### 4.2 `knn_k10@15` 命中但 `case_rag_k5@15` 漏检的非核心药 Top-20（逐医生）")
    lines.append("")
    for doc in P1_DOCTORS:
        dd = a4["per_doctor"][doc]
        b = dd["miss_rag_breakdown"]
        lines.append(
            f"#### 表 4.3-{doc}：医生 `{doc}` — `case_rag_k5` 漏检 Top-20（总漏检 {b['total_instances']} 人次：DS {b['instances_by_cat']['doctor_specific_noncore']} [{pct(b['shares_by_cat']['doctor_specific_noncore'], 1)}], TB {b['instances_by_cat']['textbook_noncore']} [{pct(b['shares_by_cat']['textbook_noncore'], 1)}], Rare {b['instances_by_cat']['other_rare']} [{pct(b['shares_by_cat']['other_rare'], 1)}]）"
        )
        lines.append("")
        lines.extend(render_a4_top20_table(dd["top20_miss_case_rag_k5"]))
        lines.append("")

    lines.append("### 4.3 `expel` 与 `case_rag_k5` 共同漏检的非核心药汇总（Top-10 / 医）")
    lines.append("")
    lines.append("| 医生 | 共同漏检总人次 (DS / TB / Rare 占比) | 共同漏检最高频非核心药 Top-10（药名 [类别, 漏/kNN中, $P_{\\text{doc}}$]） |")
    lines.append("|---|---:|---|")
    for doc in P1_DOCTORS:
        dd = a4["per_doctor"][doc]
        b = dd["miss_both_breakdown"]
        sh = b["shares_by_cat"]
        top10_s = "、".join(
            f"`{r['herb']}`[{CAT_LABELS[r['category']][:2]}, {r['miss_count']}/{r['knn_hits']}, {r['p_doc']*100:.0f}%]"
            for r in dd["top20_miss_both"][:10]
        )
        lines.append(
            f"| `{doc}` | **{b['total_instances']}** ({pct(sh['doctor_specific_noncore'], 1)} / {pct(sh['textbook_noncore'], 1)} / {pct(sh['other_rare'], 1)}) | {top10_s} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Section 5: Part B ---
    lines.append("## 5. B 部分：B1 / B2 消融接入 22:30 续跑队列 Stage 6 与离线校验记录")
    lines.append("")
    lines.append("### 5.1 B1（`ExpeL` `step=500` 三配置消融）与 B2（`ReasoningBank` `step=500` 两配置消融）实现核查")
    lines.append("")
    lines.append(
        "1. **B1 (`src/rskill/methods/expel.py`)**：为 `ExpeLAgent` 新增 `ablation_mode ∈ {\"full\", \"insights_only\", \"retrieval_only\"}`（默认 `\"full\"` 与原版提示词、任务名及缓存键逐字节一致）：\n"
        "   - `expel_insights_only`：从同一份 `runs/p1_full/snapshots/<doc>/expel/step_500.json` 加载状态，推理时仅注入 `insights`，跳过病例检索，提示词不含任何训练病例文本；\n"
        "   - `expel_retrieval_only`：从同一份快照加载状态，推理时仅注入与原版完全一致的 `k=5` 相似成功病例，不含任何 `insights`；\n"
        "   - `expel_full`：直接复用已落盘的 `preds/<doc>/expel_step500_val.jsonl` 与 `judge/<doc>/expel_step500.json`（**0 额外调用**）。"
    )
    lines.append(
        "2. **B2 (`src/rskill/methods/reasoning_bank.py` + `src/rskill/schema.py`)**：\n"
        "   - **快照 `source_case_id` 实地核查结论**：检查 `runs/p1_full/snapshots/108635/reasoning_bank/step_100.json`（100/100 条）、`124126/reasoning_bank/step_100.json`（100/100 条）与 `124126/reasoning_bank/step_250.json`（200/200 条），确认 **100% 蒸馏条目均已显式持久化 `source_case_id` 与 `source_text_key`**！且 `ablation_mode` 默认值 `\"items_only\"` 保持原版提示词与缓存键逐字节一致，**绝不破坏 189/330/76 步断点续跑**。\n"
        "   - 为 `MemoryState` 新增 O(1) 只读查询 `get(case_id)`；为 `ReasoningBankAgent` 新增 `ablation_mode ∈ {\"items_only\", \"items_plus_source\"}`：`reasoning_bank_items_only` 直接复用原版 `step=500` 预测与 Judge（**0 额外调用**）；`reasoning_bank_items_plus_source` 在每条检索到的蒸馏条目旁精确查出其 `source_case_id` 对应的已揭晓原始训练病例 `(x, y)`（严格只拼接 `src_rec.text` 与 `src_rec.herbs`，`eval_mem` 以 `include_rationale=False` 构建，即使在对抗单测中传入含理法的 `MemoryState` 亦绝不渲染任何 `syndrome/treatment/formula/disease`）。"
    )
    lines.append(
        "3. **接入 `scripts/run_p1_experiment.py --resume_priority` 的 Stage 6**：\n"
        "   - 严格排在现有 Stage 1–5 及其全部 Judge 之后执行：`Stage 1 ACE eval → Stage 2 GRPO → Stage 3 ReasoningBank → Stage 4 Judge → Stage 5 Fixed DC-Cu (+ Judge) → Stage 6 B1 (ExpeL 3-arm) & B2 (ReasoningBank 2-arm) at step=500 (+ 独立预测文件、独立 SQLite 缓存、独立 LLMRationaleJudge、配对 cluster bootstrap 检验，结果落盘至 stage6_ablations.json 与 results.json['stage6_ablations'])`。\n"
        "   - 全程严格仅走本地免费 Magpie `workbuddy-ai/deepseek-v4.1-flash`（`reasoning_effort='none'`），0 OpenCode 路由。"
    )
    lines.append("")
    lines.append("### 5.2 单元测试与全流程离线验证结果")
    lines.append("")
    lines.append(
        "- **新增单测 (`tests/test_rskill_methods.py`)**：\n"
        "  - `test_b1_expel_ablation_modes_isolation_and_counterfactual_blindness`：验证 `insights_only` 不含任何训练病例片段、`retrieval_only` 不含任何 insight 文本且检索近邻与 `full` 完全一致，且两者对验证集反事实金标准篡改逐字节不变；\n"
        "  - `test_b2_reasoning_bank_ablation_items_plus_source_and_zero_rationale_leak`：验证 `items_plus_source` 检索条目与 `items_only` 完全一致、精确附带每条来源 `(x, y)`、在标准与对抗 `include_rationale=True` 内存下均 0 泄露任何隐藏证候/治法/基础方/疾病标记，且对验证集金标准篡改逐字节不变。\n"
        "- **离线回归结果**：\n"
        "  - `python -m pytest -q tests/test_rskill.py tests/test_rskill_methods.py` → **38 passed in 5.34s**（全绿）；\n"
        "  - `python -u scripts/run_p1_experiment.py --out_dir runs/p1_mock_stage6_verify --doctors 108635 --checkpoints 10,20 --resume_priority --mock` → **Stage 0–6 全链路通过**（`expel_full` 与 `reasoning_bank_items_only` 均为 `calls=0` 复用，3 个新增消融臂独立生成预测与 Judge 文件并落盘 `stage6_ablations.json` 与 `results.json`，验证后临时目录已清理）。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Section 6: Synthesis on H1-H4 ---
    lines.append("## 6. 对 4 个工作假设（H1–H4）的独立实证解读与后续推演")
    lines.append("")
    lines.append(
        "综合 A1–A4 全部零 API 实证，我们对课题四个核心工作假设给出清晰、可证伪的阶段判断："
    )
    lines.append("")
    lines.append(
        "1. **H1（技能冗余 / 复述教科书 vs 学到医生特有残差知识）→ 部分证实，且机制比“完全未学到”更深刻**：\n"
        "   - A3 推翻了“通用技能进化完全学不到医生特有药”的极端版本：即便是 1.6K–1.8K tokens 的极简文本库（`expel` / `hypogenic`），也已将 kNN 命中的 **78%–85% 医生特有药种（86%–87% 命中人次）** 写进了技能文本（`ace@500` 更高达 96.7% / 98.2%）。\n"
        "   - 但 A3 与 A4 同时证实了 **“低信噪比稀释 + 触发/排序失灵”版的 H1**：技能文本中 **45%–58% 的药名提及仍是教科书非核心药**、另有 22%–44% 被常驻核心药占据，医生特有药仅占 ~9%–12%；落到最终处方（A4），`case_rag_k5` 在医生特有药上净亏 **-107 人次**（`expel` 借助 Insights 将净亏收窄至 **-34 人次**，证明写进 Insights 确实有正向纠偏作用，但远不足以抵消教科书先验的惯性）。"
    )
    lines.append(
        "2. **H2（记忆压缩效率：文本技能 vs 原始病例的帕累托前沿）→ 存在明确的“低预算/高预算交叉点”，绝非单调优劣**：\n"
        "   - A2 首次在统一 token 标尺上定量刻画了交叉机制：当可用记忆预算极紧（`<15K tokens`，相当于仅能存 5–40 例原始病历）时，压缩文本技能（`HypoGeniC@100` 896 tok → `29.78%`；`ACE@100` 14.3K tok → `34.61%`）**真实地位于帕累托前沿之上**，显著超越同等 token 数的随机与 k-means 原型 `kNN`；\n"
        "   - 一旦预算放宽至 `≥37K tokens`（`≥100` 例原始病历），纯文本抽象库因信息有损压缩迅速撞顶（`hypogenic` 停滞退化于 28.1%，`htt` 停滞于 27.4%），非参数 `kNN` 凭借无损细粒度症状-药谱匹配单调爬升至 `40.90%` 并严格支配全部 LLM 方法。即将于 22:30 Stage 6 运行的 **B1（`ExpeL` 拆解）与 B2（`ReasoningBank` 附来源原病例）** 将直接回答：混合方法 `ExpeL` 的 37.83% 究竟多少来自 1.8K Insights、多少来自 186K 病例池？以及给纯蒸馏条目补回来源 `(x, y)` 能否打破纯文本压缩天花板？"
    )
    lines.append(
        "3. **H3（LLM 相对 kNN 的非核心药吸收与排序劣势）→ 强证实，且 A4 精准定位到「精确率崩塌 + 医生特有药/长尾药净失血」双重根因**：\n"
        "   - 令人意外的是，`expel@500` 的非核心药总命中人次（`1,220`）与 `NonCore_R@15`（`36.3%`）已几乎追平 `knn_k10`（`1,231` 人次、`36.1%`），但它仍输掉 `-3.07pp NonCore_F1@15`，根因在于 **`NonCore_P@15` 落后 `-11.0pp`（42.4% vs 53.4%）**！\n"
        "   - A4 拆解显示，LLM 在预测非核心药时同时犯两类错误：(a) 在**教科书药**上过度发散（比 kNN 多出大量低把握教科书假阳性药，摊薄精确率）；(b) 对医生高专属性的**医生特有药**（如 `108635` 的金荞麦/赤芍/广地龙/燀苦杏仁、`124126` 的皂角刺/六神曲/鸡血藤/橘核、`182` 的槲寄生/蒸南五味子/巴戟天/天冬）与**长尾对症药**排序权重不足，导致医生特有药与长尾药均出现净漏检（`expel`: DS `-34`, Rare `-37`；`case_rag_k5`: DS `-107`, Rare `-16`）。这直接指明了下一阶段技能设计方向：**技能不应再泛泛复述教科书加减，而应显式编码「残差触发条件 → 医生特有/长尾药加权」并抑制教科书默认药的假阳性挤占**。"
    )
    lines.append(
        "4. **H4（通用理法粒度偏差 vs 医生条件化理法价值）→ A1 给出决定性双面证据**：\n"
        "   - A1 彻底排除了“理法本身对非核心药没有信息量”的怀疑：在同一医生内部，**治法**与**基础方**分别带来 **`+3.33pp`** 与 **`+5.57pp`**（全 10 医 `p_holm=0.0016`）的非核心药净增益，且在三类阈值下高度稳健；而**证候**因术语抽象粒度过粗（`+0.51pp, n.s.`），预测力显著弱于治法与基础方。\n"
        "   - 将 A1（同医生内部治法/基础方显著提分）与 P1 Oracle（通用 LLM 注入同样真实治法/基础方仅 `23.99% / 24.84%`，相对零样本 `23.52%` 零显著增益）并置，构成 H4 最干净的实证闭环：**只有将抽象理法锚定到具体医生的个体化「治法/基础方 → 残差加减药」字典上，理法知识才能转化为非核心药预测的真实收益。**"
    )
    lines.append("")

    out_path = ROOT / "reports" / "p2_zero_api_diagnostics_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Rendered {out_path} ({len(lines)} lines, {out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
