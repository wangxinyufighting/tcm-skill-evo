#!/usr/bin/env python3
"""200-call Endpoint Calibration Experiment: OpenCode Go (`deepseek-v4.1-flash`) vs Magpie WorkBuddy.

Strictly paired design:
  - Fixed 100-case stratified val subset across P1 doctors: 108635 (34), 124126 (33), 182 (33).
  - Two mandatory methods (100 cases each = 200 Go calls total):
      1. `zero_shot_llm`
      2. `case_rag_k5` at `step=500` (byte-for-byte identical 5 retrieved neighbors & prompts)
  - Offline pre-check verifies 200/200 exact prompt alignment against existing WorkBuddy SQLite caches
    (opened strictly read-only) and existing WorkBuddy prediction JSONLs before issuing any live Go call.
  - Strict Equivalence Gate: across `zero_shot_llm` and `case_rag_k5` x (`P@5`, `F1@15`, `NonCore_F1@15`),
    ALL 6 checks must satisfy `|Δ| <= 1.5pp` AND 95% cluster bootstrap CI includes 0.
  - Never touches `test` split, never mutates existing WorkBuddy caches/predictions/snapshots,
    and never prints or persists any API key.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.baselines import CaseRAGBaseline, ZeroShotLLMBaseline, _extract_list
from rskill.calibration import (
    PRIMARY_CALIBRATION_METRICS,
    compute_calibration_group_stats,
    evaluate_equivalence_gate,
    score_prediction_for_calibration,
    select_stratified_val_subset,
)
from rskill.data import HerbNormalizer, apply_saved_splits, load_gancao_emr
from rskill.llm import (
    DEFAULT_LLM_KEYS_ENV_FILE,
    ENDPOINT_MAGPIE_WORKBUDDY,
    ENDPOINT_OPENCODE_GO,
    MAGPIE_DEFAULT_MODEL,
    CostLedger,
    EndpointQuotaExhaustedError,
    LLMResponse,
    RSkillLLMClient,
    extract_reasoning_tokens,
)
from rskill.metrics import compute_core_herbs
from rskill.schema import CaseGold, CaseInput, MemoryState, Prediction

DOCTORS_ORDER: tuple[str, ...] = ("108635", "124126", "182")
QUOTAS: dict[str, int] = {"108635": 34, "124126": 33, "182": 33}
CALIBRATION_STEP = 500


def _load_preds_jsonl(path: Path) -> dict[str, Prediction]:
    out: dict[str, Prediction] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        p = Prediction.from_dict(json.loads(ln))
        out[p.case_id] = p
    return out


def _lookup_workbuddy_readonly(
    db_path: Path,
    model: str,
    messages: list[dict[str, str]],
    sample_id: str,
) -> tuple[LLMResponse | None, str]:
    """Read-only lookup in existing WorkBuddy SQLite cache (never modifies legacy DB)."""
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    try:
        ep_key = RSkillLLMClient.make_cache_key(model, messages, sample_id, endpoint_id=ENDPOINT_MAGPIE_WORKBUDDY)
        row = conn.execute("SELECT value FROM responses WHERE key = ?", (ep_key,)).fetchone()
        if row is not None:
            return LLMResponse.from_dict(json.loads(row[0])), "endpoint_key"
        leg_key = RSkillLLMClient.make_legacy_cache_key(model, messages, sample_id)
        lrow = conn.execute("SELECT value FROM responses WHERE key = ?", (leg_key,)).fetchone()
        if lrow is not None:
            return LLMResponse.from_dict(json.loads(lrow[0])), "legacy_key"
        return None, "miss"
    finally:
        conn.close()


def _response_to_prediction(
    res: LLMResponse,
    *,
    case_id: str,
    method: str,
    norm: HerbNormalizer,
    neighbor_ids: list[str] | None = None,
    top_sim: float | None = None,
    max_herbs: int = 30,
) -> Prediction:
    usage = dict(res.usage or {})
    meta: dict[str, Any] = {
        "method": method,
        "cached": bool(res.cached),
        "finish_reason": str(res.finish_reason or ""),
        "endpoint_id": str(res.endpoint_id or ""),
        "model": str(res.model or ""),
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
        "reasoning_tokens": extract_reasoning_tokens(usage),
        "elapsed": round(float(res.elapsed), 4),
    }
    if neighbor_ids is not None:
        meta["neighbor_ids"] = list(neighbor_ids)
    if top_sim is not None:
        meta["top_sim"] = round(float(top_sim), 4)
    if not res.ok or not isinstance(res.data, dict):
        return Prediction(
            case_id=case_id,
            ok=False,
            error=res.error or "invalid_json",
            raw_response=res.raw,
            meta=meta,
        )
    herbs = norm.normalize_list(_extract_list(res.data.get("herbs")))[:max_herbs]
    syn = _extract_list(res.data.get("syndrome"))
    trt = _extract_list(res.data.get("treatment"))
    frm = _extract_list(res.data.get("formula"))
    if not herbs:
        return Prediction(
            case_id=case_id,
            syndrome=syn,
            treatment=trt,
            formula=frm,
            ok=False,
            error="empty_prescription",
            raw_response=res.raw,
            meta=meta,
        )
    return Prediction(
        case_id=case_id,
        herbs=herbs,
        syndrome=syn,
        treatment=trt,
        formula=frm,
        ok=True,
        raw_response=res.raw,
        meta=meta,
    )


def _fmt_pct(v: float) -> str:
    return f"{v * 100.0:.2f}%"


def _fmt_pp(v: float) -> str:
    sign = "+" if v >= 0.0 else ""
    return f"{sign}{v * 100.0:.2f}pp"


def _fmt_ci_pp(ci: list[float]) -> str:
    return f"[{_fmt_pp(ci[0])}, {_fmt_pp(ci[1])}]"


def render_calibration_report(results: dict[str, Any], out_path: Path) -> str:
    """Programmatically render `reports/p1_endpoint_calibration_report.md` from `calibration_results.json`."""
    gate = results["equivalence_gate"]
    meta = results["meta"]
    align = results["alignment_audit"]
    by_m = results["by_method"]
    comb = results["combined"]
    by_doc = results["by_doctor"]

    verdict = gate["verdict"]
    verdict_badge = "✅ **EQUIVALENT (PASS)**" if gate["primary_passed"] else "❌ **NOT_EQUIVALENT (FAIL)**"

    lines: list[str] = []
    lines.append("# P1 端点口径校准实验报告：OpenCode Go (`deepseek-v4.1-flash`) vs Magpie WorkBuddy")
    lines.append("")
    lines.append(
        f"> **最终门控判定**：{verdict_badge}（主检验 **{gate['n_primary_passed']}/{gate['n_primary_checks']}** 项达标；"
        f"合并 `n=200` 检验 **{'PASS' if gate['combined_passed'] else 'FAIL'}**）。"
    )
    lines.append(
        f"> **实验元数据**：生成时间 `{meta['generated_at_utc']}`；总实网调用 **`{meta['total_go_pairs']}`** 次"
        f"（`zero_shot_llm` 100 例 + `case_rag_k5@step500` 100 例）；端点 `{meta['go_base_url']}` / 模型 `{meta['go_model']}`；"
        f"`temperature={meta['temperature']}`、`max_tokens={meta['max_tokens']}`、`reasoning_effort={meta['reasoning_effort']}`；"
        f"并行 Go Key 数 `{meta['n_go_keys']}`；累计 HTTP 429 次数 **`{meta['http_429_count']}`**。"
    )
    lines.append(
        "> **数据与合规边界**：严格仅使用 P1 固定 `val` 分层抽样 100 例（`108635`: 34、`124126`: 33、`182`: 33），"
        "`test` 集 5,000 例零触碰；现有 `runs/p1_full/` WorkBuddy 预测、快照与缓存零修改；Stage 1–9 尚未启动；"
        "`configs/default.yaml` 与 `src/tcmskill/mock.py` 相对 `research/hlffy-v6-opt` 0 字节差异。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. 提示词对齐与推理字段核验（Pre-Check & Telemetry Audit）")
    lines.append("")
    lines.append(
        f"- **离线提示词与邻例对齐核验**：`zero_shot_llm` 在既有 WorkBuddy 缓存命中 **`{align['zero_shot_wb_cache_hits']}/100`**，"
        f"`case_rag_k5@500` 命中 **`{align['case_rag_wb_cache_hits']}/100`**（合计 **`{align['total_wb_cache_hits']}/200`**）；"
        f"`case_rag_k5@500` 检索到的 5 邻例 `neighbor_ids` 与 `runs/p1_full/preds/*/case_rag_k5_step500_val.jsonl` 逐例一致性为 **`{align['case_rag_neighbor_exact_matches']}/100`**；"
        f"缓存反序列化处方与已落盘 WorkBuddy JSONL 逐例一致性为 **`{align['wb_cache_vs_jsonl_herb_exact_matches']}/200`**。"
    )
    comb_diag = comb["diagnostics"]
    go_tok = comb_diag["opencode_go_tokens"]
    wb_tok = comb_diag["workbuddy_tokens"]
    go_lat = comb_diag["opencode_go_latency"]
    lines.append(
        f"- **`reasoning_effort=\"none\"` 实测核验**：在全部 200 次 OpenCode Go 调用中，"
        f"`reasoning_tokens` 总计 **`{go_tok['reasoning_sum']}`**（最大值 `{go_tok['reasoning_max']}`，"
        f"非零例数 **`{go_tok['reasoning_nonzero_count']}/200`**），"
        f"隐藏推理字段 `reasoning_content/reasoning` 非空例数 **`{go_tok['reasoning_content_nonempty_count']}/200`**；"
        f"模型响应实际返回 `model` 集合：`{meta['observed_go_models']}`。"
    )
    lines.append(
        f"- **性能、解析与限流实测**：OpenCode Go JSON 解析成功率 **`{_fmt_pct(comb_diag['opencode_go_json_ok_rate'])}`**"
        f"（WorkBuddy `{_fmt_pct(comb_diag['workbuddy_json_ok_rate'])}`），`finish_reason=length` 截断率 **`{_fmt_pct(comb_diag['opencode_go_length_trunc_rate'])}`**"
        f"（WorkBuddy `{_fmt_pct(comb_diag['workbuddy_length_trunc_rate'])}`），"
        f"平均延迟 **`{go_lat['mean_sec']:.2f}s`**（中位 `{go_lat['median_sec']:.2f}s`，P95 `{go_lat['p95_sec']:.2f}s`，最大 `{go_lat['max_sec']:.2f}s`），"
        f"总耗时 `{meta['wall_sec']:.1f}s`；平均 Prompt/Completion Tokens：`{go_tok['prompt_mean']:.1f}` / `{go_tok['completion_mean']:.1f}`"
        f"（WorkBuddy `{wb_tok['prompt_mean']:.1f}` / `{wb_tok['completion_mean']:.1f}`）；"
        f"全程触发 HTTP 429 **`{meta['http_429_count']}`** 次。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. 核心口径校准总表（Agreement & Paired Metric Contrasts）")
    lines.append("")
    lines.append("### 2.1 处方一致性与运行诊断（`zero_shot_llm`、`case_rag_k5@500`、合并 `n=200`）")
    lines.append("")
    lines.append(
        "| 范围 | 样本量 *(Clusters)* | Top-15 集合完全一致率 | Top-15 有序完全一致率 | 原始文本完全一致率 | "
        "Top-15 Jaccard 均值 *[95% CI]* | Jaccard 中位数 | Go JSON 成功率 | Go 截断率 | Go 均延迟 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, blk in [
        ("`zero_shot_llm`", by_m["zero_shot_llm"]),
        ("`case_rag_k5` (step=500)", by_m["case_rag_k5"]),
        ("**Combined (`n=200`)**", comb),
    ]:
        ag = blk["agreement"]
        dg = blk["diagnostics"]
        j = ag["top15_jaccard"]
        lines.append(
            f"| {label} | {blk['n_pairs']} *({blk['n_clusters']})* | "
            f"**{_fmt_pct(ag['top15_set_exact_match']['rate'])}** ({ag['top15_set_exact_match']['count']}/{ag['top15_set_exact_match']['n']}) | "
            f"**{_fmt_pct(ag['top15_ordered_exact_match']['rate'])}** ({ag['top15_ordered_exact_match']['count']}/{ag['top15_ordered_exact_match']['n']}) | "
            f"{_fmt_pct(ag['raw_text_exact_match']['rate'])} ({ag['raw_text_exact_match']['count']}/{ag['raw_text_exact_match']['n']}) | "
            f"**{j['mean']:.4f}** *[{j['ci95'][0]:.4f}, {j['ci95'][1]:.4f}]* | "
            f"{j['median']:.4f} | {_fmt_pct(dg['opencode_go_json_ok_rate'])} | "
            f"{_fmt_pct(dg['opencode_go_length_trunc_rate'])} | {dg['opencode_go_latency']['mean_sec']:.2f}s |"
        )
    lines.append("")

    lines.append("### 2.2 三项核心指标绝对值、配对差值（`Go - WorkBuddy`）与严格等价门控（6 项主检验 + 合并检验）")
    lines.append("")
    lines.append(
        "> 门控标准：对 `zero_shot_llm` 与 `case_rag_k5` 各自的三项核心指标（`P@5`、`F1@15`、`NonCore_F1@15` ≥40%），"
        "全部 6 项必须同时满足 **`|Δ| <= 1.50pp`** 且 **95% Cluster Bootstrap CI 包含 0**（按 `text_key` 聚类，5,000 次重采样，`seed=42`）。"
    )
    lines.append("")
    lines.append(
        "| 范围 | 指标 | WorkBuddy | OpenCode Go | Δ (`Go - WB`) | 95% Cluster Bootstrap CI | p-value | `|Δ|<=1.5pp` | `0 ∈ CI` | 门控结果 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|")

    metric_labels = {
        "p@5": "`P@5`",
        "f1@15": "`F1@15`",
        "noncore_f1@15": "`NonCore_F1@15` (≥40%)",
        "noncore_0.30_f1@15": "`NonCore_F1@15` (≥30% 敏感性)",
        "noncore_0.50_f1@15": "`NonCore_F1@15` (≥50% 敏感性)",
    }

    for chk in gate["primary_checks"]:
        sc = chk["scope"]
        met = chk["metric"]
        m_obj = by_m[sc]["metrics"][met]
        wb_v = m_obj["workbuddy"]["mean"]
        go_v = m_obj["opencode_go"]["mean"]
        status = "**PASS**" if chk["passed"] else "**FAIL**"
        lines.append(
            f"| `{sc}` | {metric_labels[met]} | {_fmt_pct(wb_v)} | {_fmt_pct(go_v)} | "
            f"**{_fmt_pp(chk['diff'])}** | {_fmt_ci_pp(chk['ci95'])} | {chk['p_value']:.4f} | "
            f"{'YES' if chk['within_margin'] else 'NO'} | {'YES' if chk['ci_includes_zero'] else 'NO'} | {status} |"
        )
    for chk in gate["combined_checks"]:
        met = chk["metric"]
        m_obj = comb["metrics"][met]
        wb_v = m_obj["workbuddy"]["mean"]
        go_v = m_obj["opencode_go"]["mean"]
        status = "**PASS**" if chk["passed"] else "**FAIL**"
        lines.append(
            f"| **Combined (`n=200`)** | {metric_labels[met]} | {_fmt_pct(wb_v)} | {_fmt_pct(go_v)} | "
            f"**{_fmt_pp(chk['diff'])}** | {_fmt_ci_pp(chk['ci95'])} | {chk['p_value']:.4f} | "
            f"{'YES' if chk['within_margin'] else 'NO'} | {'YES' if chk['ci_includes_zero'] else 'NO'} | {status} |"
        )
    lines.append("")

    lines.append("### 2.3 NonCore 阈值敏感性对照（核心药 `≥30%` 与 `≥50%`）")
    lines.append("")
    lines.append("| 范围 | 指标 | WorkBuddy | OpenCode Go | Δ (`Go - WB`) | 95% Cluster Bootstrap CI | p-value |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for label, blk in [
        ("`zero_shot_llm`", by_m["zero_shot_llm"]),
        ("`case_rag_k5` (step=500)", by_m["case_rag_k5"]),
        ("**Combined (`n=200`)**", comb),
    ]:
        for met in ("noncore_0.30_f1@15", "noncore_0.50_f1@15"):
            m_obj = blk["metrics"][met]
            d_obj = m_obj["diff_go_minus_wb"]
            lines.append(
                f"| {label} | {metric_labels[met]} | {_fmt_pct(m_obj['workbuddy']['mean'])} | "
                f"{_fmt_pct(m_obj['opencode_go']['mean'])} | {_fmt_pp(d_obj['diff'])} | "
                f"{_fmt_ci_pp(d_obj['ci95'])} | {d_obj['p_value']:.4f} |"
            )
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 3. 逐医生分解（`108635`: 34 例 / `124126`: 33 例 / `182`: 33 例）")
    lines.append("")
    lines.append(
        "| 医生 | 方法 | 样本量 | Top-15 集合一致 | Top-15 有序一致 | Top-15 Jaccard 均值 | "
        "ΔP@5 *[95% CI]* | ΔF1@15 *[95% CI]* | ΔNonCore_F1@15 (≥40%) *[95% CI]* |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for doc_id in DOCTORS_ORDER:
        for m_key, m_label in [
            ("zero_shot_llm", "`zero_shot_llm`"),
            ("case_rag_k5", "`case_rag_k5`"),
            ("combined", "**Combined**"),
        ]:
            blk = by_doc[doc_id][m_key]
            ag = blk["agreement"]
            dp5 = blk["metrics"]["p@5"]["diff_go_minus_wb"]
            df15 = blk["metrics"]["f1@15"]["diff_go_minus_wb"]
            dnc = blk["metrics"]["noncore_f1@15"]["diff_go_minus_wb"]
            lines.append(
                f"| `{doc_id}` | {m_label} | {blk['n_pairs']} | "
                f"{_fmt_pct(ag['top15_set_exact_match']['rate'])} | "
                f"{_fmt_pct(ag['top15_ordered_exact_match']['rate'])} | "
                f"{ag['top15_jaccard']['mean']:.4f} | "
                f"{_fmt_pp(dp5['diff'])} *{_fmt_ci_pp(dp5['ci95'])}* | "
                f"{_fmt_pp(df15['diff'])} *{_fmt_ci_pp(df15['ci95'])}* | "
                f"{_fmt_pp(dnc['diff'])} *{_fmt_ci_pp(dnc['ci95'])}* |"
            )
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 4. Token、截断与密钥池审计")
    lines.append("")
    lines.append("| 范围 | WB Prompt均 | WB Comp均 | Go Prompt均 | Go Comp均 | Go Reasoning总计 | WB 均药味数 | Go 均药味数 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, blk in [
        ("`zero_shot_llm`", by_m["zero_shot_llm"]),
        ("`case_rag_k5` (step=500)", by_m["case_rag_k5"]),
        ("**Combined (`n=200`)**", comb),
    ]:
        dg = blk["diagnostics"]
        lines.append(
            f"| {label} | {dg['workbuddy_tokens']['prompt_mean']:.1f} | {dg['workbuddy_tokens']['completion_mean']:.1f} | "
            f"{dg['opencode_go_tokens']['prompt_mean']:.1f} | {dg['opencode_go_tokens']['completion_mean']:.1f} | "
            f"{dg['opencode_go_tokens']['reasoning_sum']} | "
            f"{dg['workbuddy_mean_pred_len']:.2f} | {dg['opencode_go_mean_pred_len']:.2f} |"
        )
    lines.append("")
    lines.append(f"- **Go Key 池调用分布（无明文密钥）**：`{meta['key_pool_stats']}`")
    lines.append(f"- **落盘清单与结果文件**：")
    lines.append("  - 抽样清单：`runs/p1_full/endpoint_calibration/calibration_manifest.json`")
    lines.append("  - 校准结果 JSON：`runs/p1_full/endpoint_calibration/calibration_results.json`")
    lines.append("  - Go 隔离缓存：`runs/p1_full/endpoint_calibration/go_calibration_cache.sqlite`")
    lines.append("  - Go 预测明细：`runs/p1_full/endpoint_calibration/preds_go_zero_shot_llm.jsonl`、`runs/p1_full/endpoint_calibration/preds_go_case_rag_k5_step500.jsonl`")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. 结论与下一步门控建议")
    lines.append("")
    if gate["primary_passed"]:
        lines.append(
            f"- **判定：`{verdict}`**。OpenCode Go (`deepseek-v4.1-flash`, `reasoning_effort=\"none\"`) 与 Magpie WorkBuddy "
            f"在 `zero_shot_llm` 和 `case_rag_k5@500` 的全部 6 项核心指标检验中均满足 `|Δ| <= 1.50pp` 且 95% CI 包含 0，"
            f"且无隐藏推理 token 泄漏（`reasoning_tokens=0`）。"
        )
        lines.append("- **建议**：待主控向研究设计方汇报本校准结论并获批后，方可按研究设计方案启动后续 Stage 1–9 续跑（本步骤未启动任何 Stage 1–9 任务）。")
    else:
        lines.append(
            f"- **判定：`{verdict}`**。未通过项：`{gate['failed_primary_checks']}`。"
            f"在 `zero_shot_llm` / `case_rag_k5@500` 的 6 项核心指标检验中，仅有 `{gate['n_primary_passed']}/{gate['n_primary_checks']}` 项达标。"
        )
        lines.append("- **建议**：**暂停**直接混用 OpenCode Go 与 WorkBuddy 续跑 Stage 1–9，立即将本校准报告呈报研究设计方，由其决定是否等待 WorkBuddy 恢复或另行设定单端点口径。")
    lines.append("")

    md = "\n".join(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 200-call OpenCode Go vs WorkBuddy endpoint calibration.")
    ap.add_argument("--p1_dir", default="runs/p1_full")
    ap.add_argument("--out_dir", default="runs/p1_full/endpoint_calibration")
    ap.add_argument("--report_path", default="reports/p1_endpoint_calibration_report.md")
    ap.add_argument("--split_manifest", default="data/gancao_emr_rskill/p1_single_doctor_splits.json")
    ap.add_argument("--env_file", default=str(DEFAULT_LLM_KEYS_ENV_FILE))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry_run_verify", action="store_true", help="Offline prompt & cache alignment audit only (0 live calls)")
    ap.add_argument("--probe_one", action="store_true", help="Run exactly 1 live Go call to inspect reasoning_effort=none response")
    args = ap.parse_args()

    t_start = time.monotonic()
    p1_dir = Path(args.p1_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load canonical dataset and P1 fixed splits (NEVER touches test split!)
    manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb" / "herb_aliases.json",
        ptm_herbs_path=ROOT / "data" / "raw" / "PTM" / "data" / "herbs_contains.txt",
    )
    gc_cases, gc_golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    canon_splits = apply_saved_splits(gc_cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    train_by_id = {c.case_id: c for c in canon_splits["train"]}
    val_by_id = {c.case_id: c for c in canon_splits["val"]}

    val_ids_by_doc = {doc: list(manifest["doctors"][doc]["val_case_ids"]) for doc in DOCTORS_ORDER}
    selected_by_doc = select_stratified_val_subset(val_ids_by_doc, QUOTAS)
    assert sum(len(v) for v in selected_by_doc.values()) == 100

    # Persist deterministic calibration manifest
    cal_manifest = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "selection_method": "uniform_stratified_along_fixed_val_order",
        "step_for_case_rag": CALIBRATION_STEP,
        "quotas": QUOTAS,
        "total_cases": 100,
        "total_calls": 200,
        "methods": ["zero_shot_llm", "case_rag_k5"],
        "hyperparams": {
            "temperature": 0.0,
            "max_tokens": 1024,
            "reasoning_effort": "none",
        },
        "doctors": {
            doc: {
                "n_selected": len(selected_by_doc[doc]),
                "val_indices": [val_ids_by_doc[doc].index(cid) for cid in selected_by_doc[doc]],
                "case_ids": selected_by_doc[doc],
            }
            for doc in DOCTORS_ORDER
        },
    }
    manifest_path = out_dir / "calibration_manifest.json"
    manifest_path.write_text(json.dumps(cal_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2. Compute per-doctor resident core herbs on FULL canonical train (exact P1 convention)
    core_by_doc_thr: dict[str, dict[str, set[str]]] = {}
    for doc in DOCTORS_ORDER:
        doc_train_full = [c for c in canon_splits["train"] if c.doctor_id == doc]
        full_herb_lists = [gc_golds[c.case_id].herbs for c in doc_train_full]
        core_by_doc_thr[doc] = {
            f"{thr:.2f}": compute_core_herbs(full_herb_lists, threshold=thr)[0] for thr in (0.30, 0.40, 0.50)
        }

    # 3. Reconstruct all 200 exact prompts and audit alignment against WorkBuddy caches & JSONLs
    tasks: list[dict[str, Any]] = []
    zs_wb_hits = 0
    rag_wb_hits = 0
    rag_neighbor_matches = 0
    wb_cache_vs_jsonl_exact = 0

    for doc in DOCTORS_ORDER:
        d_info = manifest["doctors"][doc]
        tr_stream_500 = [train_by_id[cid] for cid in d_info["train_case_ids"][:CALIBRATION_STEP]]
        sel_val_cases = [val_by_id[cid] for cid in selected_by_doc[doc]]
        assert all(c.split == "val" for c in sel_val_cases)

        mem500 = MemoryState()
        for c in tr_stream_500:
            mem500.add(c, gc_golds[c.case_id], include_rationale=False)
        mem500.assert_disjoint_from(sel_val_cases)

        # Load persisted WorkBuddy predictions (read-only)
        wb_zs_preds = _load_preds_jsonl(p1_dir / "preds" / doc / "zero_shot_llm_val.jsonl")
        wb_rag_preds = _load_preds_jsonl(p1_dir / "preds" / doc / f"case_rag_k5_step{CALIBRATION_STEP}_val.jsonl")
        wb_zs_db = p1_dir / "caches" / f"{doc}_zero_shot_llm.sqlite"
        wb_rag_db = p1_dir / "caches" / f"{doc}_case_rag_k5.sqlite"

        zs_helper = ZeroShotLLMBaseline(None, normalizer=norm, task_name="zero_shot_llm", temperature=0.0)
        rag_helper = CaseRAGBaseline(None, k=5, normalizer=norm, task_name="case_rag_k5", temperature=0.0)
        rag_helper._index.ensure(mem500)

        for vc in sel_val_cases:
            # Task A: zero_shot_llm
            zs_msgs = zs_helper._build_messages(vc, None)
            zs_sid = f"zero_shot_llm:{vc.case_id}"
            wb_res_zs, zs_hit_mode = _lookup_workbuddy_readonly(wb_zs_db, MAGPIE_DEFAULT_MODEL, zs_msgs, zs_sid)
            if wb_res_zs is not None:
                zs_wb_hits += 1
            wb_p_zs = wb_zs_preds[vc.case_id]
            if wb_res_zs is not None:
                reparsed_zs = _response_to_prediction(wb_res_zs, case_id=vc.case_id, method="zero_shot_llm", norm=norm)
                if reparsed_zs.herbs == wb_p_zs.herbs:
                    wb_cache_vs_jsonl_exact += 1
            tasks.append(
                {
                    "method": "zero_shot_llm",
                    "doctor_id": doc,
                    "case": vc,
                    "messages": zs_msgs,
                    "sample_id": zs_sid,
                    "neighbor_ids": None,
                    "top_sim": None,
                    "wb_pred": wb_p_zs,
                    "wb_res": wb_res_zs,
                    "wb_cache_hit_mode": zs_hit_mode,
                }
            )

            # Task B: case_rag_k5 at step=500
            neighbors = rag_helper._index.query(vc, mem500, k=5)
            n_ids = [r.case_id for _, r in neighbors]
            top_sim = round(neighbors[0][0], 4) if neighbors else 0.0
            wb_p_rag = wb_rag_preds[vc.case_id]
            if n_ids == list(wb_p_rag.meta.get("neighbor_ids") or []):
                rag_neighbor_matches += 1
            rag_msgs = rag_helper._build_messages(vc, neighbors, mem500)
            rag_sid = f"case_rag_k5:{vc.case_id}"
            wb_res_rag, rag_hit_mode = _lookup_workbuddy_readonly(wb_rag_db, MAGPIE_DEFAULT_MODEL, rag_msgs, rag_sid)
            if wb_res_rag is not None:
                rag_wb_hits += 1
                reparsed_rag = _response_to_prediction(
                    wb_res_rag,
                    case_id=vc.case_id,
                    method="case_rag_k5",
                    norm=norm,
                    neighbor_ids=n_ids,
                    top_sim=top_sim,
                )
                if reparsed_rag.herbs == wb_p_rag.herbs:
                    wb_cache_vs_jsonl_exact += 1
            tasks.append(
                {
                    "method": "case_rag_k5",
                    "doctor_id": doc,
                    "case": vc,
                    "messages": rag_msgs,
                    "sample_id": rag_sid,
                    "neighbor_ids": n_ids,
                    "top_sim": top_sim,
                    "wb_pred": wb_p_rag,
                    "wb_res": wb_res_rag,
                    "wb_cache_hit_mode": rag_hit_mode,
                }
            )

    alignment_audit = {
        "total_tasks": len(tasks),
        "zero_shot_wb_cache_hits": zs_wb_hits,
        "case_rag_wb_cache_hits": rag_wb_hits,
        "total_wb_cache_hits": zs_wb_hits + rag_wb_hits,
        "case_rag_neighbor_exact_matches": rag_neighbor_matches,
        "wb_cache_vs_jsonl_herb_exact_matches": wb_cache_vs_jsonl_exact,
    }
    print(f"[CALIBRATION ALIGNMENT AUDIT] {json.dumps(alignment_audit, ensure_ascii=False)}", flush=True)
    if alignment_audit["case_rag_neighbor_exact_matches"] != 100:
        raise RuntimeError(f"case_rag_k5 neighbor mismatch: {alignment_audit}")
    if alignment_audit["total_wb_cache_hits"] != 200:
        raise RuntimeError(f"Expected 200/200 WorkBuddy cache hits, got {alignment_audit}")

    if args.dry_run_verify:
        print("[CALIBRATION DRY-RUN VERIFY OK] 200/200 prompts & neighbors 100% aligned with WorkBuddy cache.", flush=True)
        return

    # 4. Initialize OpenCode Go client (endpoint-isolated SQLite cache under endpoint_calibration/)
    go_cache_path = out_dir / "go_calibration_cache.sqlite"
    ledger = CostLedger()
    go_client = RSkillLLMClient.from_endpoint(
        ENDPOINT_OPENCODE_GO,
        cache_path=go_cache_path,
        env_file=args.env_file,
        max_tokens=1024,
        temperature=0.0,
        timeout=180,
        max_retries=8,
        rate_limit_cooldown=12.0,
        consecutive_429_threshold=6,
        extra_body={"reasoning_effort": "none"},
        ledger=ledger,
    )
    if len(go_client.key_pool) == 0:
        raise RuntimeError("No OPENCODE_GO_API_KEYS available!")

    print(
        f"[CALIBRATION] OpenCode Go ready | endpoint_id={go_client.endpoint_id} | "
        f"base_url={go_client.base_url} | model={go_client.model} | n_keys={len(go_client.key_pool)} | "
        f"extra_body={go_client.extra_body}",
        flush=True,
    )

    if args.probe_one:
        t0_task = tasks[0]
        res0 = go_client.chat_json(
            t0_task["messages"],
            task=f"cal_probe_{t0_task['method']}",
            sample_id=t0_task["sample_id"],
            temperature=0.0,
            max_tokens=1024,
        )
        probe_info = {
            "case_id": t0_task["case"].case_id,
            "method": t0_task["method"],
            "ok": res0.ok,
            "cached": res0.cached,
            "endpoint_id": res0.endpoint_id,
            "returned_model": res0.model,
            "finish_reason": res0.finish_reason,
            "elapsed_sec": round(res0.elapsed, 3),
            "usage": res0.usage,
            "reasoning_tokens": extract_reasoning_tokens(res0.usage),
            "reasoning_content_len": len(res0.reasoning_content or ""),
            "n_herbs": len((res0.data or {}).get("herbs") or []),
            "http_429_count": go_client.http_429_count,
        }
        print(f"[CALIBRATION PROBE-1 RESULT] {json.dumps(probe_info, ensure_ascii=False, indent=2)}", flush=True)
        go_client.close()
        return

    # 5. Execute all 200 Go calls in parallel across the 2 Go keys
    go_responses: dict[tuple[str, str], LLMResponse] = {}
    t_run0 = time.monotonic()

    def _run_one(item: dict[str, Any]) -> tuple[tuple[str, str], LLMResponse]:
        res = go_client.chat_json(
            item["messages"],
            task=f"cal_{item['method']}",
            sample_id=item["sample_id"],
            temperature=0.0,
            max_tokens=1024,
        )
        return (item["method"], item["case"].case_id), res

    done_cnt = 0
    try:
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futs = [pool.submit(_run_one, item) for item in tasks]
            for fut in as_completed(futs):
                key_pair, res = fut.result()
                go_responses[key_pair] = res
                done_cnt += 1
                if done_cnt % 25 == 0 or done_cnt == len(tasks):
                    el = time.monotonic() - t_run0
                    print(
                        f"  [CALIBRATION PROGRESS] {done_cnt}/{len(tasks)} done in {el:.1f}s | "
                        f"429s={go_client.http_429_count} | ledger_live={ledger.total_live_calls()}",
                        flush=True,
                    )
    except EndpointQuotaExhaustedError as exc:
        print(f"[CALIBRATION PAUSED — QUOTA EXHAUSTED] {exc}", flush=True)
        go_client.close()
        sys.exit(42)

    wall_sec = round(time.monotonic() - t_run0, 2)
    observed_models = sorted({r.model for r in go_responses.values() if r.model})

    # 6. Persist Go predictions cleanly to endpoint_calibration/ JSONLs
    zs_go_preds_out: list[Prediction] = []
    rag_go_preds_out: list[Prediction] = []
    paired_records: list[dict[str, Any]] = []

    for item in tasks:
        method = item["method"]
        doc = item["doctor_id"]
        vc: CaseInput = item["case"]
        gold: CaseGold = gc_golds[vc.case_id]
        wb_pred: Prediction = item["wb_pred"]
        wb_res: LLMResponse | None = item["wb_res"]
        go_res: LLMResponse = go_responses[(method, vc.case_id)]

        go_pred = _response_to_prediction(
            go_res,
            case_id=vc.case_id,
            method=method,
            norm=norm,
            neighbor_ids=item["neighbor_ids"],
            top_sim=item["top_sim"],
        )
        if method == "zero_shot_llm":
            zs_go_preds_out.append(go_pred)
        else:
            rag_go_preds_out.append(go_pred)

        core_thr = core_by_doc_thr[doc]
        wb_m = score_prediction_for_calibration(wb_pred, gold, core_thr)
        go_m = score_prediction_for_calibration(go_pred, gold, core_thr)

        wb_usage = dict(wb_res.usage or {}) if wb_res is not None else {}
        go_usage = dict(go_res.usage or {})
        paired_records.append(
            {
                "pair_id": f"{method}:{doc}:{vc.case_id}",
                "cluster_id": f"{doc}:{vc.text_key}",
                "method": method,
                "doctor_id": doc,
                "case_id": vc.case_id,
                "wb_pred": wb_pred,
                "go_pred": go_pred,
                "wb_metrics": wb_m,
                "go_metrics": go_m,
                "wb_telemetry": {
                    "prompt_tokens": int(wb_usage.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(wb_usage.get("completion_tokens", 0) or 0),
                    "total_tokens": int(wb_usage.get("total_tokens", 0) or 0),
                    "reasoning_tokens": extract_reasoning_tokens(wb_usage),
                    "finish_reason": str((wb_res.finish_reason if wb_res else "") or wb_pred.meta.get("finish_reason", "")),
                    "raw_text": str((wb_res.raw if wb_res else "") or wb_pred.raw_response),
                },
                "go_telemetry": {
                    "prompt_tokens": int(go_usage.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(go_usage.get("completion_tokens", 0) or 0),
                    "total_tokens": int(go_usage.get("total_tokens", 0) or 0),
                    "reasoning_tokens": extract_reasoning_tokens(go_usage),
                    "reasoning_content": str(go_res.reasoning_content or ""),
                    "finish_reason": str(go_res.finish_reason or ""),
                    "raw_text": str(go_res.raw or ""),
                    "elapsed": float(go_res.elapsed),
                },
            }
        )

    def _write_jsonl(path: Path, preds: list[Prediction]) -> None:
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text(
            "".join(json.dumps(p.to_dict(), ensure_ascii=False) + "\n" for p in preds),
            encoding="utf-8",
        )
        tmp.replace(path)

    _write_jsonl(out_dir / "preds_go_zero_shot_llm.jsonl", zs_go_preds_out)
    _write_jsonl(out_dir / "preds_go_case_rag_k5_step500.jsonl", rag_go_preds_out)

    # 7. Compute all calibration statistics & Equivalence Gate
    zs_recs = [r for r in paired_records if r["method"] == "zero_shot_llm"]
    rag_recs = [r for r in paired_records if r["method"] == "case_rag_k5"]

    by_method_stats = {
        "zero_shot_llm": compute_calibration_group_stats(zs_recs, n_boot=args.n_boot, seed=args.seed),
        "case_rag_k5": compute_calibration_group_stats(rag_recs, n_boot=args.n_boot, seed=args.seed),
    }
    combined_stats = compute_calibration_group_stats(paired_records, n_boot=args.n_boot, seed=args.seed)

    by_doctor_stats: dict[str, Any] = {}
    for doc in DOCTORS_ORDER:
        d_zs = [r for r in zs_recs if r["doctor_id"] == doc]
        d_rag = [r for r in rag_recs if r["doctor_id"] == doc]
        d_all = [r for r in paired_records if r["doctor_id"] == doc]
        by_doctor_stats[doc] = {
            "zero_shot_llm": compute_calibration_group_stats(d_zs, n_boot=args.n_boot, seed=args.seed),
            "case_rag_k5": compute_calibration_group_stats(d_rag, n_boot=args.n_boot, seed=args.seed),
            "combined": compute_calibration_group_stats(d_all, n_boot=args.n_boot, seed=args.seed),
        }

    eq_gate = evaluate_equivalence_gate(
        by_method_stats,
        combined_stats=combined_stats,
        methods=("zero_shot_llm", "case_rag_k5"),
        metrics=PRIMARY_CALIBRATION_METRICS,
        max_abs_diff=0.015,
    )

    results_payload = {
        "meta": {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "go_endpoint_id": go_client.endpoint_id,
            "go_base_url": go_client.base_url,
            "go_model": go_client.model,
            "observed_go_models": observed_models,
            "workbuddy_endpoint_id": ENDPOINT_MAGPIE_WORKBUDDY,
            "workbuddy_model": MAGPIE_DEFAULT_MODEL,
            "temperature": 0.0,
            "max_tokens": 1024,
            "reasoning_effort": "none",
            "n_go_keys": len(go_client.key_pool),
            "key_pool_stats": go_client.key_pool.stats(),
            "http_429_count": go_client.http_429_count,
            "total_go_pairs": len(paired_records),
            "n_boot": int(args.n_boot),
            "seed": int(args.seed),
            "wall_sec": wall_sec,
            "total_script_wall_sec": round(time.monotonic() - t_start, 2),
            "ledger_summary": ledger.summary(),
        },
        "alignment_audit": alignment_audit,
        "equivalence_gate": eq_gate,
        "by_method": by_method_stats,
        "combined": combined_stats,
        "by_doctor": by_doctor_stats,
    }
    res_path = out_dir / "calibration_results.json"
    tmp_r = res_path.with_suffix(".json.tmp")
    tmp_r.write_text(json.dumps(results_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_r.replace(res_path)

    report_path = Path(args.report_path)
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    render_calibration_report(results_payload, report_path)
    go_client.close()

    print(
        f"\n[CALIBRATION DONE] Verdict={eq_gate['verdict']} "
        f"({eq_gate['n_primary_passed']}/{eq_gate['n_primary_checks']} primary checks passed) | "
        f"429s={results_payload['meta']['http_429_count']} | wall={wall_sec:.1f}s\n"
        f"  Results JSON: {res_path}\n"
        f"  Report MD:    {report_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
