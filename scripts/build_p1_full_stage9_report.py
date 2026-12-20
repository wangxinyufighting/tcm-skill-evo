from __future__ import annotations

"""Build the offline P1 Stage 4–9 report from existing aggregate artifacts.

Use --summaries-only to reuse the existing redacted excerpts, archived
control table and aggregate inference supplement. Add --paired to rebuild
that supplement from isolated P1 validation artifacts only.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "p1_full"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
RESULTS_PATH = RUN / "results.json"
DOCS = ("108635", "124126", "182")
CHECKPOINTS = (100, 250, 500)
METHODS = (
    "global_freq",
    "knn_k5",
    "knn_k10",
    "zero_shot_llm",
    "zero_shot_profile",
    "case_rag_k5",
    "case_rag_k5_profile",
    "case_rag_k10",
    "oracle_syn_trt",
    "oracle_syn_trt_formula",
    "star_rationale",
    "expel",
    "dynamic_cheatsheet",
    "ace",
    "hypogenic",
    "htt",
    "training_free_grpo",
    "reasoning_bank",
)
EVOLVING_METHODS = (
    "star_rationale",
    "expel",
    "dynamic_cheatsheet",
    "ace",
    "hypogenic",
    "htt",
    "training_free_grpo",
    "reasoning_bank",
)
STAGE7_ARMS = (
    "casebook_10",
    "casebook_25",
    "casebook_50",
    "case_rag_k5_pool_10",
    "case_rag_k5_pool_25",
    "case_rag_k5_pool_50",
)
BASELINES = ("zero_shot_llm", "case_rag_k5", "zero_shot_profile")
DISPLAY = {
    "global_freq": "Global frequency",
    "knn_k5": "kNN k=5",
    "knn_k10": "kNN k=10",
    "zero_shot_llm": "Zero-shot LLM",
    "zero_shot_profile": "Zero-shot profile",
    "case_rag_k5": "Case RAG k=5",
    "case_rag_k5_profile": "Case RAG k=5 + profile",
    "case_rag_k10": "Case RAG k=10",
    "oracle_syn_trt": "Oracle syndrome+treatment",
    "oracle_syn_trt_formula": "Oracle + formula",
    "star_rationale": "STaR rationale",
    "expel": "ExpeL full",
    "dynamic_cheatsheet": "Dynamic cheatsheet",
    "ace": "ACE",
    "hypogenic": "HypoGeniC",
    "htt": "HtT",
    "training_free_grpo": "Training-free GRPO",
    "reasoning_bank": "ReasoningBank",
    "casebook_10": "Casebook 10",
    "casebook_25": "Casebook 25",
    "casebook_50": "Casebook 50",
    "case_rag_k5_pool_10": "Case RAG pool 10",
    "case_rag_k5_pool_25": "Case RAG pool 25",
    "case_rag_k5_pool_50": "Case RAG pool 50",
}

METRIC_FIELDS = (
    ("p@5", "P@5"),
    ("f1@10", "F1@10"),
    ("f1@15", "F1@15"),
    ("ndcg@5", "NDCG@5"),
    ("herb_macro_recall@5", "MacroR@5"),
    ("cov@5", "Cov@5"),
    ("noncore_0.30_f1@15", "NonCore F1@15 (30%)"),
    ("noncore_f1@15", "NonCore F1@15 (40%)"),
    ("noncore_0.50_f1@15", "NonCore F1@15 (50%)"),
)
JUDGE_FIELDS = (
    ("syndrome_equiv_rate", "证候等价率"),
    ("syndrome_score", "证候语义分"),
    ("treatment_equiv_rate", "治法等价率"),
    ("treatment_score", "治法语义分"),
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not fieldnames:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def metric_value(summary: dict[str, Any], key: str) -> float | None:
    if key == "noncore_0.30_f1@15":
        return summary.get("noncore_by_threshold", {}).get("0.30", {}).get("noncore_f1@15")
    if key == "noncore_0.50_f1@15":
        return summary.get("noncore_by_threshold", {}).get("0.50", {}).get("noncore_f1@15")
    return summary.get(key)


def judge_value(judge: dict[str, Any] | None, key: str) -> float | None:
    if not judge or not isinstance(judge.get(key), dict):
        return None
    return judge[key].get("mean")


def fmt_pct(value: float | None, digits: int = 1) -> str:
    return "N/A" if value is None else f"{100 * value:.{digits}f}%"


def fmt_num(value: float | None, digits: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def fmt_p(value: float | None) -> str:
    if value is None:
        return "N/A"
    if value < 0.00005:
        return "<0.0001"
    return f"{value:.4f}"


def dump(value: Any) -> str:
    return json.dumps(value if value is not None else {}, ensure_ascii=False, sort_keys=True)


def write_memory_and_control_tables(data: dict[str, Any]) -> None:
    # Snapshot excerpts are a redacted, bounded selection from existing P1 memories.
    # Only train-stream memory snapshots are read, and source case tokens are removed.
    memory_rows: list[dict[str, Any]] = []
    for method in EVOLVING_METHODS:
        for step in CHECKPOINTS:
            path = RUN / "snapshots" / "108635" / method / f"step_{step}.json"
            snap = load_json(path)
            text = snap.get("memory_text") or ""
            text = re.sub(r"gc_(?:train|valid|test)_\d+", "[训练样本来源已隐去]", text)
            text = re.sub(r"\b\d{18}\b|\b1\d{10}\b", "[数字标识已隐去]", text)
            text = re.sub(r"(?<!\d)(?:[1-9]\d?)\s*岁", "[年龄已隐去]", text)
            text = re.sub(r"\b\d{4}[-年/]\d{1,2}[-月/]\d{1,2}日?\b", "[日期已隐去]", text)
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            candidates = [line for line in lines if not line.startswith("#") and not line.startswith("##")]
            excerpt = (candidates[0] if candidates else (lines[-1] if lines else ""))
            # STaR's first record is an example; retain its abstract rationale only.
            if method == "star_rationale":
                if "推理：" in excerpt:
                    excerpt = excerpt.split("推理：", 1)[1]
                if "患儿" in excerpt:
                    excerpt = excerpt.split("患儿", 1)[0]
                if "患者" in excerpt:
                    excerpt = excerpt.split("患者", 1)[0]
            # If a skillbook line is a heading rather than a memory entry, retain
            # the first following non-heading rule line.
            if method == "ace" and (excerpt.startswith("##") or excerpt.startswith("#")):
                excerpt = next((x for x in lines if x != excerpt and not x.startswith("#")), excerpt)
            excerpt = excerpt.replace("\t", " ").strip()
            if len(excerpt) > 360:
                excerpt = excerpt[:357].rstrip() + "…"
            memory_rows.append(
                {
                    "method": method,
                    "checkpoint": step,
                    "snapshot": f"runs/p1_full/snapshots/108635/{method}/step_{step}.json",
                    "selection": "doctor 108635; one first retained non-heading memory entry at each checkpoint; abstract rationale only for STaR",
                    "entry_count": snap.get("entry_count"),
                    "memory_est_tokens": snap.get("est_tokens"),
                    "excerpt_redacted": excerpt,
                }
            )
    write_csv(REPORTS / "p1_memory_snapshot_excerpts.csv", memory_rows)

    # Archived truncated-control aggregate audit and repaired DC memory curve.
    interim = load_json(RUN / "interim_analysis.json")
    control = interim["dc_truncated_control_audit"]
    dc_rows: list[dict[str, Any]] = []
    for doc in DOCS:
        for step in CHECKPOINTS:
            dc = data["doctors"][doc]["checkpoints"][str(step)]["methods"]["dynamic_cheatsheet"]
            tm = dc.get("train_meta", {})
            cc = tm.get("curator_train_cost", {})
            dc_rows.append(
                {
                    "version": "repaired_dynamic_cheatsheet",
                    "doctor": doc,
                    "checkpoint": step,
                    "memory_entries": tm.get("memory_entry_count"),
                    "memory_chars": tm.get("memory_char_count"),
                    "memory_est_tokens": tm.get("memory_est_tokens"),
                    "curator_calls_cumulative": cc.get("calls"),
                    "curator_truncated_cumulative": cc.get("truncated_calls"),
                    "curator_truncation_rate": cc.get("truncation_rate"),
                    "p@5": dc.get("metrics", {}).get("p@5"),
                    "f1@15": dc.get("metrics", {}).get("f1@15"),
                    "noncore_f1@15": dc.get("metrics", {}).get("noncore_f1@15"),
                    "syndrome_equiv": judge_value(dc.get("judge"), "syndrome_equiv_rate"),
                    "syndrome_score": judge_value(dc.get("judge"), "syndrome_score"),
                    "treatment_equiv": judge_value(dc.get("judge"), "treatment_equiv_rate"),
                    "treatment_score": judge_value(dc.get("judge"), "treatment_score"),
                }
            )
        old = control[doc]
        for step in (100, 250):
            dc_rows.append(
                {
                    "version": "archived_dc_truncated_control",
                    "doctor": doc,
                    "checkpoint": step,
                    "memory_entries": old.get("snap100_entries"),
                    "memory_chars": old.get("snap100_chars"),
                    "memory_est_tokens": old.get("snap100_est_tokens"),
                    "curator_calls_cumulative": old.get("cached_curator_calls"),
                    "curator_truncated_cumulative": old.get("finish_reasons", {}).get("length"),
                    "curator_truncation_rate": old.get("truncation_rate"),
                    "control_snap100_equals_snap250": old.get("snap100_equals_snap250"),
                    "control_update_count_at_100": old.get("snap100_update_count"),
                    "control_update_count_at_250": old.get("snap250_update_count"),
                    "p@5": None,
                    "f1@15": None,
                    "noncore_f1@15": None,
                    "syndrome_equiv": None,
                    "syndrome_score": None,
                    "treatment_equiv": None,
                    "treatment_score": None,
                }
            )
    write_csv(REPORTS / "p1_dynamic_cheatsheet_truncation.csv", dc_rows)


def main(*, summaries_only: bool = False, paired: bool = False) -> None:
    data = load_json(RESULTS_PATH)
    supplement_path = REPORTS / "p1_full_paired_supplement.csv"
    if paired:
        from p1_paired_inference import supplement

        summaries_only = True
        try:
            extra = supplement(data, DOCS, CHECKPOINTS, METHODS, BASELINES, EVOLVING_METHODS)
        except Exception as exc:
            # Avoid including a case ID, path or prediction in parse/alignment errors.
            raise ValueError(f"P1 paired validation failed ({type(exc).__name__})") from None
    else:
        with supplement_path.open(encoding="utf-8-sig", newline="") as f:
            extra = list(csv.DictReader(f))
    macro_tests = {
        (int(t["checkpoint"]), t["contrast_family"], t["method"], t["metric"]): t
        for t in extra if t["scope"] == "macro"
    }
    if len(extra) != 2592 or len(macro_tests) != 945:
        raise ValueError("Incomplete P1 supplement")
    if summaries_only:
        for name in ("p1_memory_snapshot_excerpts.csv", "p1_dynamic_cheatsheet_truncation.csv"):
            if not (REPORTS / name).is_file():
                raise FileNotFoundError(name)
    else:
        write_memory_and_control_tables(data)
    out_rows: list[dict[str, Any]] = []
    all_metric_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    correlation_rows: list[dict[str, Any]] = []

    for doc in DOCS:
        doc_data = data["doctors"][doc]
        for step in CHECKPOINTS:
            cp = doc_data["checkpoints"][str(step)]
            for method in METHODS:
                item = cp["methods"][method]
                metrics = item.get("metrics", {})
                judge = item.get("judge")
                mem = item.get("train_meta", {})
                row = {
                    "doctor": doc,
                    "checkpoint": step,
                    "method": method,
                    "n_val": int(metrics.get("n_cases", 0)),
                    "n_clusters": int(metrics.get("n_clusters", 0)),
                    "memory_entries": mem.get("memory_entry_count"),
                    "memory_chars": mem.get("memory_char_count"),
                    "memory_est_tokens": mem.get("memory_est_tokens"),
                    "metric_ci95": dump(metrics.get("ci95")),
                    "noncore_threshold_ci95": dump(
                        {
                            threshold: values.get("ci95", {})
                            for threshold, values in metrics.get("noncore_by_threshold", {}).items()
                        }
                    ),
                }
                for key, _label in METRIC_FIELDS:
                    row[key] = metric_value(metrics, key)
                for key, _label in JUDGE_FIELDS:
                    row[key] = judge_value(judge, key)
                row["judge_ci95"] = dump(
                    {key: judge.get(key, {}).get("ci95") for key, _label in JUDGE_FIELDS if judge and judge.get(key)}
                )
                out_rows.append(row)

                c = item.get("corr_f1@15_vs_syn_score") or {}
                correlation_rows.append(
                    {
                        "doctor": doc,
                        "checkpoint": step,
                        "method": method,
                        "n": c.get("n"),
                        "pearson_r": c.get("pearson_r"),
                        "pearson_p": c.get("pearson_p"),
                        "spearman_rho": c.get("spearman_rho"),
                        "spearman_p": c.get("spearman_p"),
                        "applicable": bool(c),
                    }
                )

                for scope, cost in (
                    ("train_total_cumulative", mem.get("train_cost")),
                    ("train_main_cumulative", mem.get("main_train_cost")),
                    ("train_curator_cumulative", mem.get("curator_train_cost")),
                    ("validation", item.get("eval_cost")),
                    ("judge", (judge or {}).get("cost")),
                ):
                    if not isinstance(cost, dict):
                        continue
                    cost_rows.append(
                        {
                            "doctor": doc,
                            "checkpoint": step,
                            "method": method,
                            "scope": scope,
                            "cumulative": scope.endswith("cumulative"),
                            "calls": cost.get("calls"),
                            "live_calls": cost.get("live_calls"),
                            "cache_hits": cost.get("cache_hits"),
                            "retries": cost.get("retries"),
                            "errors": cost.get("errors"),
                            "truncated_calls": cost.get("truncated_calls"),
                            "truncation_rate": cost.get("truncation_rate"),
                            "prompt_tokens": cost.get("prompt_tokens"),
                            "completion_tokens": cost.get("completion_tokens"),
                            "reasoning_tokens": cost.get("reasoning_tokens"),
                            "total_tokens": cost.get("total_tokens"),
                            "finish_reasons": dump(cost.get("finish_reasons")),
                            "endpoints": dump(cost.get("endpoints")),
                            "memory_entries": mem.get("memory_entry_count"),
                            "memory_est_tokens": mem.get("memory_est_tokens"),
                        }
                    )

    # The pooled correlations use all 300 observations, not a mean of coefficients.
    for step in CHECKPOINTS:
        for method, corr in data["pooled_correlations"][str(step)].items():
            correlation_rows.append({
                "doctor": "pooled_3_doctor", "checkpoint": step, "method": method,
                "n": corr["n"], "pearson_r": corr["pearson_r"], "pearson_p": corr["pearson_p"],
                "spearman_rho": corr["spearman_rho"], "spearman_p": corr["spearman_p"],
                "applicable": True,
            })
    if not paired:
        write_csv(REPORTS / "p1_full_metrics_by_doctor.csv", out_rows)
        write_csv(REPORTS / "p1_full_costs_endpoints.csv", cost_rows)
        write_csv(REPORTS / "p1_full_correlations.csv", correlation_rows)

    # Arithmetic macro means across doctor-level means; no case reweighting.
    macro_rows: list[dict[str, Any]] = []
    macro_lookup: dict[tuple[int, str], dict[str, float | None]] = {}
    for step in CHECKPOINTS:
        for method in METHODS:
            picked = [r for r in out_rows if r["checkpoint"] == step and r["method"] == method]
            record: dict[str, Any] = {
                "checkpoint": step,
                "method": method,
                "n_total": sum(int(r["n_val"] or 0) for r in picked),
                "clusters_total": sum(int(r["n_clusters"] or 0) for r in picked),
            }
            lookup: dict[str, float | None] = {}
            for key, _label in (*METRIC_FIELDS, *JUDGE_FIELDS):
                values = [r[key] for r in picked if r[key] is not None]
                val = mean(values) if values else None
                record[key] = val
                lookup[key] = val
            macro_lookup[(step, method)] = lookup
            macro_rows.append(record)
    if not paired:
        write_csv(REPORTS / "p1_full_macro_metrics.csv", macro_rows)

    # Existing paired tests are emitted as stored; no new inference is invented
    # where the experiment did not persist case-level inputs.
    paired_rows: list[dict[str, Any]] = []
    for doc in DOCS:
        for step in CHECKPOINTS:
            contrasts = data["doctors"][doc]["checkpoints"][str(step)].get("contrasts", {})
            for baseline in BASELINES:
                for group_name in (f"all_vs_{baseline}", f"evolving_vs_{baseline}"):
                    group = contrasts.get(group_name, {})
                    for metric, methods in group.items():
                        if not isinstance(methods, dict):
                            continue
                        for method, test in methods.items():
                            paired_rows.append(
                                {
                                    "doctor": doc,
                                    "checkpoint": step,
                                    "baseline": baseline,
                                    "contrast_family": group_name,
                                    "metric": metric,
                                    "method": method,
                                    "difference": test.get("diff"),
                                    "ci95_low": (test.get("ci95") or [None, None])[0],
                                    "ci95_high": (test.get("ci95") or [None, None])[1],
                                    "p_value": test.get("p_value"),
                                    "p_holm": test.get("p_holm"),
                                    "n_cases": test.get("n_cases"),
                                    "n_clusters": test.get("n_clusters"),
                                    "n_boot": test.get("n_boot"),
                                    "seed": test.get("seed"),
                                }
                            )
    if not paired:
        write_csv(REPORTS / "p1_full_paired_contrasts_by_doctor.csv", paired_rows)

    # Use the same family selection for the compact macro and doctor columns.
    # Keep the complete supplemental families separate from the original tests.
    tests_index = {
        (r["doctor"], r["checkpoint"], r["contrast_family"], r["method"], r["metric"]): r
        for r in paired_rows
    }
    macro_delta_rows: list[dict[str, Any]] = []
    for step in CHECKPOINTS:
        for baseline in BASELINES:
            for method in METHODS:
                if method == baseline:
                    continue
                for key, _label in (*METRIC_FIELDS, *JUDGE_FIELDS):
                    av = macro_lookup[(step, method)].get(key)
                    bv = macro_lookup[(step, baseline)].get(key)
                    if av is None or bv is None:
                        delta = None
                    else:
                        delta = av - bv
                    if key == "syndrome_score":
                        test_metric = "judge_syndrome_score"
                    elif key == "syndrome_equiv_rate":
                        test_metric = "judge_syndrome_equivalent"
                    elif key == "treatment_score":
                        test_metric = "judge_treatment_score"
                    elif key == "treatment_equiv_rate":
                        test_metric = "judge_treatment_equivalent"
                    else:
                        test_metric = key
                    family = ("evolving_vs_" if method in EVOLVING_METHODS else "all_vs_") + baseline
                    doc_tests = [
                        tests_index.get((doc, step, family, method, test_metric))
                        for doc in DOCS
                    ]
                    observed = [x for x in doc_tests if x]
                    macro_test = macro_tests.get((step, family, method, key), {})
                    if macro_test and (delta is None or not math.isclose(
                        float(macro_test["difference"]), delta, abs_tol=1e-12, rel_tol=0
                    )):
                        raise ValueError("Supplement differs from the reported macro delta")
                    macro_delta_rows.append(
                        {
                            "checkpoint": step,
                            "baseline": baseline,
                            "method": method,
                            "metric": key,
                            "macro_delta": delta,
                            "contrast_family": family if observed or macro_test else None,
                            "macro_ci95_low": macro_test.get("ci95_low"),
                            "macro_ci95_high": macro_test.get("ci95_high"),
                            "macro_p_value": macro_test.get("p_value"),
                            "macro_p_holm": macro_test.get("p_holm"),
                            "p_holm_by_doctor": dump(
                                {
                                    doc: x["p_holm"]
                                    for doc, x in zip(DOCS, doc_tests)
                                    if x and x["p_holm"] is not None
                                }
                            ),
                            "inferential_status": (
                                "N/A" if delta is None else
                                "supplemental macro and per-doctor paired tests" if macro_test else
                                "descriptive macro delta; stored doctor tests" if observed else
                                "descriptive delta only; no persisted matching test"
                            ),
                        }
                    )
    if sum(row["macro_p_holm"] is not None for row in macro_delta_rows) != 585:
        raise ValueError("Incomplete matching macro contrasts")
    if paired:
        write_csv(supplement_path, extra)
    write_csv(REPORTS / "p1_full_macro_deltas.csv", macro_delta_rows)

    s6 = data["stage6_ablations"]
    s6_rows: list[dict[str, Any]] = []
    for arm, values in s6["pooled_summary"].items():
        for metric in ("p@5", "f1@15", "noncore_f1@15"):
            obj = values.get(metric, {})
            s6_rows.append(
                {
                    "row_type": "arm",
                    "contrast": "",
                    "arm": arm,
                    "metric": metric,
                    "mean": obj.get("mean"),
                    "ci95_low": (obj.get("ci95") or [None, None])[0],
                    "ci95_high": (obj.get("ci95") or [None, None])[1],
                    "difference": None,
                    "p_value": None,
                    "p_holm": None,
                    "n_cases": obj.get("n_cases"),
                    "n_clusters": obj.get("n_clusters"),
                    "family": "",
                }
            )
    for contrast, values in s6["pooled_contrasts"].items():
        for metric, obj in values.items():
            s6_rows.append(
                {
                    "row_type": "contrast",
                    "contrast": contrast,
                    "arm": "",
                    "metric": metric,
                    "mean": None,
                    "ci95_low": (obj.get("ci95") or [None, None])[0],
                    "ci95_high": (obj.get("ci95") or [None, None])[1],
                    "difference": obj.get("diff"),
                    "p_value": obj.get("p_value"),
                    "p_holm": obj.get("p_holm"),
                    "n_cases": obj.get("n_cases"),
                    "n_clusters": obj.get("n_clusters"),
                    "family": obj.get("holm_family"),
                }
            )
    for doctor, doctor_data in s6["per_doctor"].items():
        for arm, arm_obj in doctor_data.get("arms", {}).items():
            metrics = arm_obj.get("metrics", {})
            for metric in ("p@5", "f1@15", "noncore_f1@15"):
                if metric == "noncore_f1@15":
                    ci = metrics.get("noncore_by_threshold", {}).get("0.40", {}).get("ci95", {}).get(metric)
                else:
                    ci = metrics.get("ci95", {}).get(metric)
                s6_rows.append(
                    {
                        "row_type": "doctor_arm",
                        "contrast": doctor,
                        "arm": arm,
                        "metric": metric,
                        "mean": metrics.get(metric),
                        "ci95_low": (ci or [None, None])[0],
                        "ci95_high": (ci or [None, None])[1],
                        "difference": None,
                        "p_value": None,
                        "p_holm": None,
                        "n_cases": metrics.get("n_cases"),
                        "n_clusters": metrics.get("n_clusters"),
                        "family": "doctor-level descriptive",
                    }
                )
        for contrast, values in doctor_data.get("contrasts", {}).items():
            for metric, obj in values.items():
                s6_rows.append(
                    {
                        "row_type": "doctor_contrast",
                        "contrast": f"{doctor}:{contrast}",
                        "arm": "",
                        "metric": metric,
                        "mean": None,
                        "ci95_low": (obj.get("ci95") or [None, None])[0],
                        "ci95_high": (obj.get("ci95") or [None, None])[1],
                        "difference": obj.get("diff"),
                        "p_value": obj.get("p_value"),
                        "p_holm": obj.get("p_holm"),
                        "n_cases": obj.get("n_cases"),
                        "n_clusters": obj.get("n_clusters"),
                        "family": "doctor-level raw contrast; pooled Holm in arm row_type=contrast",
                    }
                )
    if not paired:
        write_csv(REPORTS / "p1_stage6_results.csv", s6_rows)

    s7 = data["stage7_low_budget_llm"]
    s7_rows: list[dict[str, Any]] = []
    for doc in DOCS:
        for arm, obj in s7["per_doctor"][doc]["arms"].items():
            met = obj.get("metrics", {})
            s7_rows.append(
                {
                    "scope": doc,
                    "arm": arm,
                    "budget_m": obj.get("budget_m"),
                    "actual_pool_size": obj.get("actual_pool_size"),
                    "memory_tokens": obj.get("memory_tokens"),
                    "memory_tokens_clipped": obj.get("memory_tokens_clipped"),
                    "mean_prompt_tokens": obj.get("mean_prompt_tokens"),
                    "p@5": met.get("p@5"),
                    "f1@10": met.get("f1@10"),
                    "f1@15": met.get("f1@15"),
                    "ndcg@5": met.get("ndcg@5"),
                    "noncore_f1@15": met.get("noncore_f1@15"),
                    "noncore_0.30_f1@15": metric_value(met, "noncore_0.30_f1@15"),
                    "noncore_0.50_f1@15": metric_value(met, "noncore_0.50_f1@15"),
                    "metric_ci95": dump(met.get("ci95")),
                    "noncore_threshold_ci95": dump(
                        {
                            threshold: values.get("ci95", {})
                            for threshold, values in met.get("noncore_by_threshold", {}).items()
                        }
                    ),
                    "calls": (obj.get("eval_cost") or {}).get("calls"),
                    "live_calls": (obj.get("eval_cost") or {}).get("live_calls"),
                    "total_tokens": (obj.get("eval_cost") or {}).get("total_tokens"),
                    "endpoint_counts": dump(obj.get("endpoint_counts")),
                    "n_cases": met.get("n_cases"),
                    "n_clusters": met.get("n_clusters"),
                }
            )
    for arm, obj in s7["pooled_summary"].items():
        met = obj.get("metrics", {})
        s7_rows.append(
            {
                "scope": "pooled_3_doctor",
                "arm": arm,
                "budget_m": s7["per_doctor"][DOCS[0]]["arms"][arm]["budget_m"],
                "actual_pool_size": mean(s7["per_doctor"][doc]["arms"][arm]["actual_pool_size"] for doc in DOCS),
                "memory_tokens": obj.get("memory_tokens_mean"),
                "memory_tokens_clipped": obj.get("memory_tokens_clipped_mean"),
                "mean_prompt_tokens": obj.get("mean_prompt_tokens"),
                "p@5": (met.get("p@5") or {}).get("mean"),
                "f1@10": (met.get("f1@10") or {}).get("mean"),
                "f1@15": (met.get("f1@15") or {}).get("mean"),
                "ndcg@5": (met.get("ndcg@5") or {}).get("mean"),
                "noncore_f1@15": (met.get("noncore_f1@15") or {}).get("mean"),
                "noncore_0.30_f1@15": (met.get("noncore_0.30_f1@15") or {}).get("mean"),
                "noncore_0.50_f1@15": (met.get("noncore_0.50_f1@15") or {}).get("mean"),
                "metric_ci95": dump({k: v.get("ci95") for k, v in met.items() if isinstance(v, dict) and "ci95" in v}),
                "calls": None,
                "live_calls": None,
                "total_tokens": None,
                "endpoint_counts": "see stage endpoint telemetry",
                "n_cases": (met.get("f1@15") or {}).get("n_cases"),
                "n_clusters": (met.get("f1@15") or {}).get("n_clusters"),
            }
        )
    if not paired:
        write_csv(REPORTS / "p1_stage7_results.csv", s7_rows)

    # Stage 6–9 method/doctor cost rows keep token accounting separate from the
    # scheduler's actual HTTP attempt windows below.
    s8 = data["stage8_train_d0_drafts"]
    stage_cost_rows: list[dict[str, Any]] = []

    def add_stage_cost(stage: str, doctor: str, arm: str, scope: str, cost: Any, endpoint_counts: Any = None) -> None:
        if not isinstance(cost, dict):
            return
        stage_cost_rows.append(
            {
                "stage": stage,
                "doctor": doctor,
                "arm": arm,
                "scope": scope,
                "calls": cost.get("calls"),
                "live_calls": cost.get("live_calls"),
                "cache_hits": cost.get("cache_hits"),
                "retries": cost.get("retries"),
                "errors": cost.get("errors"),
                "truncated_calls": cost.get("truncated_calls"),
                "truncation_rate": cost.get("truncation_rate"),
                "prompt_tokens": cost.get("prompt_tokens"),
                "completion_tokens": cost.get("completion_tokens"),
                "reasoning_tokens": cost.get("reasoning_tokens"),
                "total_tokens": cost.get("total_tokens"),
                "finish_reasons": dump(cost.get("finish_reasons")),
                "response_endpoints": dump(cost.get("endpoints")),
                "endpoint_counts": dump(endpoint_counts),
                "api_elapsed_seconds": cost.get("api_elapsed_seconds", cost.get("elapsed_seconds")),
            }
        )

    for doc in DOCS:
        for arm, obj in data["stage6_ablations"]["per_doctor"][doc]["arms"].items():
            add_stage_cost("Stage 6", doc, arm, "validation", obj.get("eval_cost"), obj.get("endpoint_counts"))
            add_stage_cost("Stage 6", doc, arm, "judge", (obj.get("judge") or {}).get("cost"))
        for arm, obj in s7["per_doctor"][doc]["arms"].items():
            add_stage_cost("Stage 7", doc, arm, "validation", obj.get("eval_cost"), obj.get("endpoint_counts"))
        d0 = s8["per_doctor"][doc]
        add_stage_cost("Stage 8", doc, "zero_shot_d0_train", "training", d0.get("cost"), d0.get("endpoint_counts"))
    for arm, obj in data["stage9_diffskill_smoke"]["arms"].items():
        add_stage_cost("Stage 9", "108635", arm, "training", (obj.get("train_meta") or {}).get("train_cost"))
        add_stage_cost("Stage 9", "108635", arm, "validation", obj.get("eval_cost"), obj.get("endpoint_counts"))
        add_stage_cost("Stage 9", "108635", arm, "judge", (obj.get("judge") or {}).get("cost"))
    if not paired:
        write_csv(REPORTS / "p1_stage6_9_costs.csv", stage_cost_rows)

    s8 = data["stage8_train_d0_drafts"]
    router_rows: list[dict[str, Any]] = []
    stage_sections = (
        ("stage6_ablations", "Stage 6"),
        ("stage7_low_budget_llm", "Stage 7"),
        ("stage8_train_d0_drafts", "Stage 8"),
        ("stage9_diffskill_smoke", "Stage 9"),
    )
    for key, label in stage_sections:
        for run in data[key].get("endpoint_router_runs", []):
            sched = run.get("scheduler", {})
            eps = sched.get("endpoints", {})
            for endpoint in ("magpie_workbuddy", "opencode_go"):
                e = eps.get(endpoint, {})
                router_rows.append(
                    {
                        "stage": label,
                        "run_started_utc": run.get("started_at_utc"),
                        "routing_mode": run.get("routing_mode"),
                        "window_seconds": run.get("elapsed_seconds"),
                        "endpoint": endpoint,
                        "attempts": e.get("http_attempts", 0),
                        "successes": e.get("successes", 0),
                        "failures": e.get("failures", 0),
                        "cache_hits": e.get("cache_hits", 0),
                        "peak_in_flight": e.get("peak_in_flight", 0),
                        "configured_limit": e.get("limit"),
                        "avg_latency_seconds": e.get("avg_latency_seconds"),
                        "total_service_seconds": e.get("total_service_seconds"),
                        "total_stage_attempts": sched.get("total_http_attempts", sched.get("http_attempts", 0)),
                        "peak_total_in_flight": sched.get("peak_total_in_flight", 0),
                        "successes_per_second": e.get("successes", 0) / run["elapsed_seconds"],
                        "success_share": e["successes"] / sched["total_successes"] if sched["total_successes"] else None,
                        "mean_service_seconds": e["total_service_seconds"] / e["completed"] if e.get("completed") else None,
                        "cooldown_remaining_seconds": e.get("cooldown_remaining_seconds"),
                        "exhausted": e.get("exhausted"),
                    }
                )
    if not paired:
        write_csv(REPORTS / "p1_endpoint_router_telemetry.csv", router_rows)

    # Stage 9: full same-scope metric rows for both application arms and saved baselines.
    s9 = data["stage9_diffskill_smoke"]
    stage9_rows: list[dict[str, Any]] = []
    for name, metrics in s9["reference_metrics"].items():
        ref_judge = data["doctors"]["108635"]["checkpoints"]["100"]["methods"].get(name, {}).get("judge")
        row = {"method": name, "scope": "reference", "apply_mode": "reference", "n_cases": metrics.get("n_cases"), "n_clusters": metrics.get("n_clusters")}
        for key, _label in METRIC_FIELDS:
            row[key] = metric_value(metrics, key)
        row["metric_ci95"] = dump(metrics.get("ci95"))
        row["noncore_threshold_ci95"] = dump(
            {threshold: values.get("ci95", {}) for threshold, values in metrics.get("noncore_by_threshold", {}).items()}
        )
        for key, _label in JUDGE_FIELDS:
            row[key] = judge_value(ref_judge, key)
        row["judge_ci95"] = dump(
            {key: ref_judge.get(key, {}).get("ci95") for key, _label in JUDGE_FIELDS if ref_judge and ref_judge.get(key)}
        )
        stage9_rows.append(row)
    for name, arm in s9["arms"].items():
        metrics = arm.get("metrics", {})
        judge = arm.get("judge")
        row = {"method": name, "scope": "application", "apply_mode": arm.get("apply_mode"), "n_cases": metrics.get("n_cases"), "n_clusters": metrics.get("n_clusters")}
        for key, _label in METRIC_FIELDS:
            row[key] = metric_value(metrics, key)
        row["metric_ci95"] = dump(metrics.get("ci95"))
        row["noncore_threshold_ci95"] = dump(
            {threshold: values.get("ci95", {}) for threshold, values in metrics.get("noncore_by_threshold", {}).items()}
        )
        for key, _label in JUDGE_FIELDS:
            row[key] = judge_value(judge, key)
        row["judge_ci95"] = dump(
            {key: judge.get(key, {}).get("ci95") for key, _label in JUDGE_FIELDS if judge and judge.get(key)}
        )
        stage9_rows.append(row)
    if not paired:
        write_csv(REPORTS / "p1_stage9_results.csv", stage9_rows)

    stage9_contrast_rows: list[dict[str, Any]] = []
    for contrast, metric_tests in s9.get("contrasts", {}).items():
        for metric, methods in metric_tests.items():
            for method, test in methods.items():
                if not isinstance(test, dict):
                    continue
                stage9_contrast_rows.append(
                    {
                        "contrast": contrast,
                        "metric": metric,
                        "method": method,
                        "difference": test.get("diff"),
                        "ci95_low": (test.get("ci95") or [None, None])[0],
                        "ci95_high": (test.get("ci95") or [None, None])[1],
                        "p_value": test.get("p_value"),
                        "p_holm": test.get("p_holm"),
                        "n_cases": test.get("n_cases"),
                        "n_clusters": test.get("n_clusters"),
                        "n_boot": test.get("n_boot"),
                        "seed": test.get("seed"),
                    }
                )
    if not paired:
        write_csv(REPORTS / "p1_stage9_contrasts.csv", stage9_contrast_rows)

    stage9_batch_rows: list[dict[str, Any]] = []
    for b in s9.get("batch_diagnostics", []):
        stage9_batch_rows.append(
            {
                "batch": b.get("batch_idx"),
                "step": b.get("step"),
                "proposals": b.get("proposals_total"),
                "accepted_new": b.get("accepted_new"),
                "accepted_from_pending": b.get("accepted_from_pending"),
                "accepted_total": b.get("accepted_total"),
                "deferred_to_pending": b.get("proposals_deferred_to_pending"),
                "reject_clause_too_long": b.get("rejected_clause_too_long"),
                "reject_too_many_clauses": b.get("rejected_too_many_clauses"),
                "reject_ungrounded": b.get("rejected_ungrounded"),
                "reject_low_support": b.get("rejected_low_support"),
                "reject_wilson_threshold": b.get("rejected_wilson_threshold"),
                "reject_nonpositive_gain": b.get("rejected_nonpositive_gain"),
                "reject_malformed": b.get("rejected_malformed"),
                "proposal_truncated": b.get("proposal_truncated"),
                "proposal_retried": b.get("proposal_retried"),
                "oos_support_values": dump((b.get("oos_support_distribution") or {}).get("values")),
            }
        )
    if not paired:
        write_csv(REPORTS / "p1_stage9_batch_diagnostics.csv", stage9_batch_rows)

    # Frontier: all 18 core methods at their 3 saved checkpoints plus 6 Stage 7 arms.
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )

    def make_frontier(path: Path, doc: str | None) -> None:
        fig, (refs, ax) = plt.subplots(
            1, 2, figsize=(15.5, 8), gridspec_kw={"width_ratios": [1, 2.4]}
        )
        selected = [r for r in out_rows if doc is None or r["doctor"] == doc]
        series = {}
        for method in METHODS:
            points = []
            for step in CHECKPOINTS:
                group = [r for r in selected if r["method"] == method and r["checkpoint"] == step]
                points.append((mean(r["memory_est_tokens"] for r in group),
                               100 * mean(r["noncore_f1@15"] for r in group)))
            series[method] = points

        # References do not record persistent text size, even when a prompt uses cases.
        baselines = [m for m in METHODS if m not in EVOLVING_METHODS]
        for col, step in enumerate(CHECKPOINTS):
            for row, method in enumerate(baselines):
                y = series[method][col][1]
                refs.text(col, row, f"{y:.1f}", ha="center", va="center", fontsize=10,
                          color="#17364d", fontweight="bold" if col == 2 else "normal")
        refs.set_xticks(range(3), CHECKPOINTS)
        refs.set_yticks(range(len(baselines)), [DISPLAY[m] for m in baselines])
        refs.set_xlim(-0.5, 2.5)
        refs.set_ylim(len(baselines) - 0.5, -0.5)
        refs.set_title("References · NonCore F1@15 (%)", pad=14)
        refs.set_xlabel("Training step")
        for row in range(0, len(baselines), 2):
            refs.axhspan(row - 0.5, row + 0.5, color="#edf3f7", zorder=0)
        refs.tick_params(length=0, pad=6)
        for spine in refs.spines.values():
            spine.set_visible(False)

        for i, method in enumerate(EVOLVING_METHODS):
            xs, ys = zip(*series[method])
            color = plt.get_cmap("tab10")(i)
            ax.plot(xs, ys, color=color, lw=1.7, alpha=0.9, label=DISPLAY[method])
            ax.scatter(xs, ys, s=[30, 58, 100], color=color, edgecolors="white",
                       linewidths=0.7, zorder=3)
        for is_rag, group in ((False, STAGE7_ARMS[:3]), (True, STAGE7_ARMS[3:])):
            scope = doc or "pooled_3_doctor"
            points = [next(r for r in s7_rows if r["scope"] == scope and r["arm"] == arm) for arm in group]
            xs = [r["memory_tokens_clipped"] for r in points]
            ys = [100 * r["noncore_f1@15"] for r in points]
            ax.plot(xs, ys, "--", marker="^" if is_rag else "D", lw=1.5, ms=8,
                    color="#363152" if is_rag else "#03745d", markeredgecolor="white",
                    markeredgewidth=0.7, label="RAG k=5 · pool 10/25/50" if is_rag else "Casebook · 10/25/50")
        ax.set_xscale("log")
        ax.set_xlabel("Estimated tokens per memory snapshot or clipped Stage 7 pool (log scale)")
        ax.set_ylabel("NonCore F1@15 (%)")
        ax.set_title("Evolving methods and Stage 7 case pools", pad=14)
        ax.grid(True, which="major", alpha=0.27)
        ax.margins(x=0.07, y=0.09)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9, frameon=False)
        title = "Three-doctor mean · 300 validation cases" if doc is None else f"Doctor {doc} · 100 validation cases"
        fig.suptitle(f"Memory budget frontier   /   {title}", fontsize=16, y=0.97)
        fig.text(0.02, 0.064, "Core threshold 40%. Circle size increases from step 100 to 250 to 500. "
                 "Stage 7 budgets cover the entire pool. RAG retrieves up to five cases per query.", fontsize=10)
        fig.text(0.02, 0.028, "References have no recorded text budget. Oracle uses gold labels. "
                 "Prompt length and persistent memory size measure different costs.", fontsize=10)
        fig.tight_layout(rect=(0, 0.11, 1, 0.93), w_pad=3)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)

    if not paired:
        make_frontier(FIGURES / "p2_memory_budget_frontier_full.png", None)
        for doctor in DOCS:
            make_frontier(FIGURES / f"p2_memory_budget_frontier_{doctor}.png", doctor)

    # Count the window once. Both endpoints share its elapsed wall time.
    throughput_table = []
    active = [r for r in router_rows if r["total_stage_attempts"]]
    for label in [label for _, label in stage_sections] + ["合计"]:
        rows = [r for r in active if label == "合计" or r["stage"] == label]
        windows = {r["run_started_utc"]: r["window_seconds"] for r in rows}
        seconds = sum(windows.values())
        total = sum(r["successes"] for r in rows)
        cells = []
        for endpoint in ("magpie_workbuddy", "opencode_go"):
            records = [r for r in rows if r["endpoint"] == endpoint]
            successes = sum(r["successes"] for r in records)
            peak = max(r["peak_in_flight"] for r in records)
            cells.append(f"{successes:,} / {successes / total:.2%} / {successes / seconds:.4f} / {peak}")
        peak_total = max(r["peak_total_in_flight"] for r in rows)
        throughput_table.append(f"| {label} | {seconds:,.3f} | {cells[0]} | {cells[1]} | {peak_total} |")

    macro_all = [r for r in extra if r["scope"] == "macro" and r["contrast_family"].startswith("all_vs_")]
    supplement_summary = []
    for key, label in (("cov@5", "Cov@5"), *JUDGE_FIELDS):
        rows = [r for r in macro_all if r["metric"] == key]
        significant = sum(float(r["p_holm"]) < 0.05 for r in rows)
        ex = next(r for r in rows if int(r["checkpoint"]) == 500
                  and r["method"] == "expel" and r["baseline"] == "case_rag_k5")
        supplement_summary.append(
            f"| {label} | {significant}/{len(rows)} | {float(ex['difference']):+.4f} | "
            f"[{float(ex['ci95_low']):+.4f}, {float(ex['ci95_high']):+.4f}] | {float(ex['p_holm']):.4f} |"
        )
    markdown: list[str] = []
    markdown.extend(
        [
            "# P1 全量结果与 Stage 9 DiffSkill 单医生冒烟报告",
            "",
            "**范围：** P1 Stage 4–8 三医生完整运行，Stage 9 仅医生 `108635` 的前 100 例训练流与 100 例 val。底层模型保持冻结，结果仅来自已落盘 P1 train/val 产物。结果 JSON：[`runs/p1_full/results.json`](../runs/p1_full/results.json)；Stage 9 快照：[`runs/p1_full/stage9_diffskill_smoke.json`](../runs/p1_full/stage9_diffskill_smoke.json)。",
            "",
            "> **数据访问注记：** 研究方核实规范 GroupSplit seed=42 为 train 18,000 / val 2,000 / test 5,000，三者互斥；P1 三位医生的 1,500 训练和 300 val 记录分别完全属于规范 train/val，与冻结 test 交集为零。原官方 split 的 4 组跨组重复已弃用。按各医生 P1 ID 清单聚合前缀（本报告不输出具体 ID）：108635 train `gc_test_` 357/500 (71.4%)、val 21/100 (21.0%)；124126 为 347/500 (69.4%)、19/100 (19.0%)；182 为 374/500 (74.8%)、19/100 (19.0%)；合计 train 1,078/1,500 (71.9%)，val 59/300 (19.7%)。`gc_test_` 是原始 Parquet split 的来源标签，不是规范 split 标签；[选样代码](../scripts/run_p1_t0_analysis.py#L691)按 `case_id` 字典序取每位医生训练集前 500 条，因此 `gc_test_` 来源占比较高。验证集按医生用 seed 42 打乱，抽取 100 条后再排序。证据见 [P0 报告](p0_rationale_induction_report.md) §1.1、L145、L340 与 [`src/rskill/data.py`](../src/rskill/data.py#L399) 的原始 ID 生成和 L518–599 的 GroupSplit/manifest 实现。",
            "",
            "> **边界问题披露：** 当前 runner 在 [`scripts/run_p1_experiment.py`](../scripts/run_p1_experiment.py#L3075) 先调用 `load_gancao_emr()`；该函数会逐份读取官方 `train/valid/test` Parquet（[`src/rskill/data.py`](../src/rskill/data.py#L369-L399)），之后才在内存中套用规范 split manifest（runner L3076–3078）。因此本轮 runner 启动时确实物化了规范 test 的原始记录，违反了冻结集不得读取的要求。可见的下游取样、训练、评测仅指定规范 train/val。全量标签映射仍在进程中，未经逐请求审计，具体限制见第 13 节。本轮离线补充只读取 P1 结果汇总、独立的三医生清单、对应 val 预测和 Judge 产物，未加载原始数据、全量划分或冻结集。",
            "",
            "## 1. 完成范围与 Stage 4 计数",
            "",
            "| 阶段 | 已完成范围 | 可核查计数 |",
            "|---|---|---:|",
            "| Stage 0–3 | 沿用此前的参照和进化方法产物 | 交接时已有 53 个 SQLite 缓存 |",
            "| Stage 4 | 12 个非 DC、非 Oracle LLM 方法的 LLMRationaleJudge | 102/102 个独立 Judge 文件；每医生 34 个 |",
            "| Stage 5 | 修复版 dynamic_cheatsheet 从训练流 0–500，step 100/250/500 val + Judge | 3×500 train；9 个 checkpoint 评测/Judge |",
            "| Stage 6 | B1 三臂 + B2 两臂，三医生各 100 val + Judge | 15 个 arm×doctor 评测单元；9 个新 Judge 文件，基线重用 6 个 |",
            "| Stage 7 | 6 个低预算读病例 LLM 参照 | 6×3×100=1,800 val；按设计无 Judge |",
            "| Stage 8 | 三医生各自前 500 训练流 d0 草稿 | 1,500 草稿；1,499 个有效、1 个无效；截断 0 |",
            "| Stage 9 | 108635×100 train/100 val 两种应用 | 2 arms；100 val；100/100 train 和 val d0 均复用 |",
            "",
            "既有 `runs/p1_full/bge_m3_embedding_cache.npz` 中 3,297 个 1,024 维向量覆盖 B2 的 600 条记忆及 300 条 val 查询，文件保留未覆盖；Stage 4–8 的 resume 从已有产物恢复，没有新增嵌入服务调用。",
            "",
            "`12×3×3=108` 是把每个方法都当成 3 个独立 checkpoint 的名义格数；`zero_shot_llm` 的 3 个 checkpoint 使用同一医生不变输出，故每医生只落一份 invariant Judge。唯一文件数因此是 `3×(11×3+1)=102`。进度条 `72/102` 是当时已落盘的唯一 Judge 文件数（不是最终数）；最终为 102/102。`judge/` 目录总计 121 个 JSON：102 Stage 4、9 Stage 5、9 Stage 6 新增、1 Stage 9；Stage 6 的另外 6 个 arm 复用了 Stage 4 的 ExpeL-full 与 ReasoningBank 基线 Judge。",
            "",
            "## 2. 统计口径",
            "",
            "P1 以三医生等权平均为宏指标，对照为 `zero_shot_llm`、`case_rag_k5`、`zero_shot_profile`。每个差值均为方法减对照。1,989 格宏差值中，585 格有补充配对推断，1,224 格只报告差值，180 格因无 Judge 不适用。Stage 6/7 沿用按医生与 `text_key` 组合键成簇后合并的口径，n=300。",
            "",
            "### 2.1 原检验与补充范围",
            "",
            "原 [分医生检验](../scripts/run_p1_experiment.py#L1485) 的 3,645 行完整保留。每个医生、检查点、对照和指标分别做 Holm 校正。全部方法族对其余 17 种方法校正 P@5、F1@15、NC-F1@15（40%），对有 Judge 的其余 12 种方法校正证候语义分。8 种进化方法另成一族，覆盖这四项及 F1@5、NDCG@5、证候等价率、治法等价率、治法语义分。",
            "",
            "本次 [补充分析](p1_full_paired_supplement.csv) 覆盖三个检查点和三个对照。宏平均按检查点、对照和指标分别校正，Cov@5 用 17 方法族，四项 Judge 各用 12 方法族，另列各项的 8 方法族。共 945 行，含 585 个不同差值及 360 个重叠的进化方法比较。分医生新增 1,647 行，每医生 549 行，包含 Cov@5 两族及证候等价率、治法等价率、治法语义分的 12 方法族。已保存的检验不替换。补表 `scope` 中 `doctor_1` 至 `doctor_3` 按报告开头数据访问注记的医生列出顺序，`macro` 为等权宏平均。",
            "",
            "### 2.2 配对与重采样",
            "",
            "三医生清单的 [唯一文本计数](../scripts/run_p1_t0_analysis.py#L731) 与 [评测簇数](../src/rskill/metrics.py#L385) 均为每医生 100 例、100 个 `text_key`。去除跨检查点复用后，144 份 val 预测及 111 份 Judge 均与相应清单一一对应，三份清单合计 300 个互异验证 ID。每医生内一例即一簇，按排序后的验证 ID 对齐，仅在内存中处理键。现有清单和逐例产物没有原始 `text_key` 映射，[既有合并统计](../scripts/analyze_p1_interim.py#L220) 又加了医生前缀，无法证实跨医生文本互异。300 指三个医生层内合计的簇数，跨医生同文产生的相关性无法估计。",
            "",
            "先逐项核对 162 个 Cov@5 和 468 个 Judge 分医生点估计，全部与原表相符（绝对误差小于 10⁻¹²）。[补算程序](../scripts/p1_paired_inference.py) 用 seed 42 一次生成三个独立的医生抽样块，每层有放回抽取 100 簇，重复 5,000 次。同层各方法、对照、指标和检查点共享抽样，先在层内求配对差，再将同轮三个差值等权平均。按 [原双侧检验](../src/rskill/stats.py#L47) 取 2.5% 和 97.5% 分位区间，记原差为 Δ、抽样差为 Δ′，令 B 为 |Δ′ − Δ| ≥ |Δ| 的次数（浮点容差 10⁻¹⁵），双侧 p = (B + 1) / 5,001。原检验按文本键排序，补算按验证 ID 排序，有限次抽样结果不要求相同。",
            "",
            "Judge 直接使用 [原评分规则](../scripts/run_p1_experiment.py#L1231) 的等价指示与语义分。Cov@5 每次重算该医生抽中病例有效 Top-5 药名的去重并集大小，除以固定医生活跃词表大小，预测失败计空列表。覆盖率对稀有药和重复抽样敏感，分位区间可能偏移，作为探索性结果解读。",
            "",
            "下表的显著数汇集全部检查点和对照的全部方法族，阈值为各族内 p_holm < 0.05，未再跨族校正。后三列举第 500 步 ExpeL 减 Case RAG k=5 的同族宏差值，均用原始量纲。区间未作多重校正。",
            "",
            "| 指标 | 显著数 / 比较数 | 示例差值 | 示例 95% CI | 示例 p_holm |",
            "|---|---:|---:|---:|---:|",
            *supplement_summary,
            "",
            "### 2.3 无法补算的指标",
            "",
            "现有 [P1 结果](../scripts/run_p1_experiment.py#L1550) 和 [中期汇总](../scripts/analyze_p1_interim.py#L438) 未保存逐例处方指标，隔离产物也没有 val 处方金标准。P@5 缺逐例 Top-5 命中数，F1@10/15 缺逐例命中数与金标准药数，NDCG@5 缺各名次命中标记与理想折损增益，NC-F1@15（30%/40%/50%）缺各阈值去核心后的逐例命中和分母。MacroR@5 需要每次重新统计各药的金标准出现数及命中数，再对当次出现的药等权平均，缺逐例金标准药集合。以上八项各 153 格均无法新增宏推断，分医生亦仅保留原检验范围。未用汇总 p 值、置信区间或相关系数反推样本。",
            "",
            "[逐医生指标](p1_full_metrics_by_doctor.csv) · [宏平均指标](p1_full_macro_metrics.csv) · [宏平均差值与检验](p1_full_macro_deltas.csv) · [原分医生检验](p1_full_paired_contrasts_by_doctor.csv) · [补充检验](p1_full_paired_supplement.csv) · [逐例 F1@15–证候语义分相关](p1_full_correlations.csv)。宏差值表按 `contrast_family` 为进化方法选 8 方法族，其余选全部方法族。`macro_p_holm` 为补算结果，`p_holm_by_doctor` 只列原分医生结果，新增分医生检验请查补表。",
            "",
            "## 3. P1 主结果：18 方法 × 3 checkpoint",
            "",
            "百分比是三医生均值；NonCore F1 的主阈值为训练集医生级药物频率 ≥40%，30%/50% 仅作阈值敏感性分析。Judge 指标为同医生同 checkpoint 的 LLMRationaleJudge 等价率与语义分。",
            "",
            "| Step | 方法 | P@5 | F1@10 | F1@15 | NDCG@5 | MacroR@5 | Cov@5 | NC-F1@15 30% | NC-F1@15 40% | NC-F1@15 50% | 证候等价 | 证候语义 | 治法等价 | 治法语义 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for step in CHECKPOINTS:
        for method in METHODS:
            item = macro_lookup[(step, method)]
            values = [fmt_pct(item.get(k)) for k, _label in METRIC_FIELDS]
            judges = [fmt_pct(item.get(k)) for k, _label in JUDGE_FIELDS]
            markdown.append(f"| {step} | {DISPLAY[method]} | " + " | ".join(values + judges) + " |")

    markdown.extend(
        [
            "",
            "第 500 步，kNN k=10 的宏平均 F1@15（56.55%）和 NC-F1@15（40.90%）均居首。其 NC-F1@15 比 Case RAG k=5 高 4.29 个百分点，三位医生 108635、124126、182 对应的 17 方法族 p_holm 依次为 0.0216、0.1578、0.0336。",
            "",
            "逐例相关性使用处方 **F1@15** 与证候语义分（[计算代码](../scripts/run_p1_experiment.py#L1478)）。有 Judge 的 13 种方法提供 117 组分医生结果（每组 n=100）和 39 组合并结果（每组 n=300）。其余 5 种无 Judge。第 500 步合并样本中，ExpeL 的 Pearson r=0.066、Spearman ρ=0.053，Case RAG k=5 为 0.027、0.016，ACE 为 0.496、0.451。相关性表列出未经多重校正的双侧 p 值。跨医生合并相关可能受医生间差异影响。",
            "",
            "## 4. 调用、token 与端点",
            "",
            "逐方法逐医生逐 checkpoint 的累计训练、主训练、curator、val 和 Judge 成本在 [成本附表](p1_full_costs_endpoints.csv)。其中累计训练各 checkpoint 不是独立新增量；应以 `live_calls`、`cache_hits` 和 `finish_reasons` 分列读取，token 列按 ledger 记录，缺值即不可追溯。`endpoints` 是缓存响应的端点来源标签，部分旧行保留 `legacy` 后缀；不能把它等同为 Stage 6–9 的实时 HTTP 请求分布。",
            "各 cost ledger 记录 arm/method 级 prompt/completion/reasoning/total tokens；没有可复核的逐端点 token 细分，故不能按端点响应数比例反推 token 消耗。",
            "",
            "以下只计首次有实网请求的阶段窗口，两端共用相同的阶段耗时分母。每格依次列成功次数、占本阶段成功数的比例、成功次数/秒和该端峰值在途数。耗时包括阶段内计算、等待和请求。Stage 4–5 运行时尚无这套路由计时，无法核算同口径分端吞吐。",
            "",
            "| 窗口 | 耗时（秒） | WorkBuddy | OpenCode Go | 合计峰值在途 |",
            "|---|---:|---:|---:|---:|",
            *throughput_table,
            "",
            "四个窗口共尝试 6,218 次，传输成功 6,218 次，失败 0。两端各窗口均无额外重试，结束时剩余冷却为 0，未标记额度耗尽。遥测没有显示 429 或失败触发的端点冷却，也无法判断服务商内部是否限速。成功传输仍可能产生无效草稿。详见[路由遥测](p1_endpoint_router_telemetry.csv)。",
            "",
            "Stage 8 的 WorkBuddy 累计占用 2,555.976 秒，峰值 6，因此至少有 425.996 秒在途。Go 的一个请求占用 18.688 秒。两端占用时长下界之和超过同一窗口 435.828 秒约 **8.86 秒**，证实存在两端同时在途。这里按[调度器持有请求槽位的时间](../src/rskill/llm.py#L1196)计算，精确重叠时刻和其他阶段的双端重叠时长无法从峰值反推。",
            "",
            "Stage 6–9 的 `auto_dual` 由顺序回退改为并发调度，让各医生共享端点容量。使用已校准的 WorkBuddy（`http://127.0.0.1:3425/v1`）和 OpenCode Go（`https://opencode.ai/zen/go/v1`），全局上限分别为 8、4。[调度器](../src/rskill/llm.py#L1132)从可用端点中优先选择延迟指数移动平均 ×（在途数 + 1）最小者。合计服务时长除以完成数，WorkBuddy 平均 1.71 秒、Go 平均 18.96 秒。请求偏向响应较快的 WorkBuddy，符合该选择规则。遥测的 `avg_latency_seconds` 为窗口末的指数移动平均。",
            "",
            "并发路由和 5 个双端单测在独立提交 `5658ad64d11d067a35e7424b7fe94b7069148508` 中，提交时间为北京时间 03:37:20，Stage 6 首个计时窗口于 03:38:53 开始。[测试源码](../tests/test_rskill.py#L418)覆盖优先路由与切换、双端失败脱敏、共享并发上限、在途去重与缓存复用、缓存优先与额度隔离。缺少带时间戳的启动前测试结果，无法确认 Stage 6 前的通过数。",
            "",
            "**三文件离线验收。** 早先的 63 项通过来自含未提交 DiffSkill 代码和测试的工作区。该测试副本多两项，且冒烟用例显式提供了 `endpoint`。独立提交 `e77bf350` 上 60/61 通过，未提供该参数的原冒烟用例在 Stage 8 写汇总时失败。修复仅让 [Stage 8](../scripts/run_p1_experiment.py#L2477) 和 [Stage 9](../scripts/run_p1_experiment.py#L2877) 的 `opencode_disabled` 字段沿用历史缺省值，模拟调用仍走原有 Mock 路径。修复后的隔离源码快照运行 `python -m pytest tests/test_rskill.py tests/test_rskill_methods.py tests/test_diffskill.py`，61/61 通过。",
            "",
            "Stage 0–5 在并发版恢复时的 `pre_stage6_endpoint_router` 为零尝试，Stage 6–8 再汇总亦为零尝试。Stage 6 成本表中 ExpeL full 和 ReasoningBank items only 的 6 组 Judge 复用旧账本，合计 1,200 次不重复计费。Stage 6 新增 900 次验证和 1,800 次 Judge。旧 `opencode_ledger` 未反映并发路由，实网尝试按 scheduler 统计。",
            "",
            "## 5. 修复版 Dynamic Cheatsheet 与截断控制",
            "",
            "归档 `dc_truncated_control` 的整段 curator 缓存（共 763 次，其中 749 次截断，附表中同一医生的两行快照共用该医生的整段分母）显示 98.0%–98.46% 的 `finish_reason=length`，各医生 step100 与 step250 快照相同，且只记录 4–5 次更新。修复版增加了记忆项落盘和可增长快照：step500 的 memory 约为 5–12 条、3,334–4,110 估计 token；三个 checkpoint 的走势和对应 val 效果见 [DC 对照表](p1_dynamic_cheatsheet_truncation.csv)。",
            "",
            "**修复版没有消除 curator 截断。** step500 curator 累计截断率仍为 62.5%–69.3%（全训练调用数口径为 39.3%–44.3%）；修复版第 100/250/500 步的宏平均 F1@15 为 44.70% / 44.77% / 44.38%，NC-F1@15 为 33.94% / 33.27% / 32.54%。快照已变化，截断仍频繁。归档控制只保留训练 cost/meta 与 step100/250 快照，没有同口径 val/Judge 指标，无法给出控制组与修复组效果差值；本报告不从不同历史运行拼造因果对比。",
            "",
            "## 6. Stage 6：B1/B2 消融",
            "",
            "| Arm | P@5 (95% CI) | F1@15 (95% CI) | NC-F1@15 (95% CI) |",
            "|---|---:|---:|---:|",
        ]
    )
    for arm, vals in s6["pooled_summary"].items():
        cells = []
        for metric in ("p@5", "f1@15", "noncore_f1@15"):
            obj = vals[metric]
            lo, hi = obj["ci95"]
            cells.append(f"{fmt_pct(obj['mean'])} [{fmt_pct(lo)}, {fmt_pct(hi)}]")
        markdown.append(f"| {arm} | " + " | ".join(cells) + " |")
    markdown.extend(
        [
            "",
            "| 计划差值 | Metric | Δ | 95% CI | p | p_holm | Holm family |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for contrast, vals in s6["pooled_contrasts"].items():
        for metric, obj in vals.items():
            lo, hi = obj["ci95"]
            markdown.append(
                f"| {contrast} | {metric} | {fmt_pct(obj['diff'])} | [{fmt_pct(lo)}, {fmt_pct(hi)}] | {fmt_p(obj['p_value'])} | {fmt_p(obj.get('p_holm'))} | {obj.get('holm_family', 'N/A')} |"
            )
    markdown.extend(
        [
            "",
            "Stage 6 `n=300`，差值方向是 contrast 名称中的前项减后项。B1 三个 pairwise 对照按每个指标 3 个 planned contrasts 校正；B2 每个指标只有 1 个 planned contrast。分医生对比仅存原始 p 值，校正适用于三医生合并结果。详见 [Stage 6 附表](p1_stage6_results.csv)。",
            "",
            "## 7. Stage 7：低预算病例参照与预算前沿",
            "",
            "| Arm | 整池估计 token 均值 | 每次完整 prompt token 均值 | P@5 | F1@15 | NC-F1@15 | Judge |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for arm, vals in s7["pooled_summary"].items():
        m = vals["metrics"]
        markdown.append(
            f"| {arm} | {vals.get('memory_tokens_clipped_mean', vals.get('memory_tokens_mean', 0)):.0f} | {vals['mean_prompt_tokens']:.1f} | {fmt_pct(m['p@5']['mean'])} | {fmt_pct(m['f1@15']['mean'])} | {fmt_pct(m['noncore_f1@15']['mean'])} | 未执行 |"
        )
    markdown.extend(
        [
            "",
            "![3 医生 P1 与 Stage 7 记忆预算前沿](figures/p2_memory_budget_frontier_full.png)",
            "",
            "总图对每个方法、每个检查点的预算和 NC-F1@15 分别取三医生均值，每医生 100 例 val。左侧列出 10 个未单独计量记忆文本的参照，账面零值不能作为零检索成本，Oracle 使用答案标签。右侧横轴为估计 token（对数刻度），进化方法取第 100/250/500 步的快照大小，圆点随步数变大。纵轴为核心药阈值 40% 的 NC-F1@15。",
            "",
            "Stage 7 的 10/25/50 指每医生原型池病例数。[整池预算](../src/rskill/baselines.py#L109)按池内每条文本裁至 320 字符并加入药名后估算 token，三医生取均值。Casebook 展示全池，RAG 每次仅检索至多 5 条，因此整池预算相同而[完整提示用量](p1_stage7_results.csv)不同。原型池与持久技能快照的成本口径也有差异。",
            "",
            "| 医生 | 分医生预算前沿 |",
            "|---|---|",
        ]
    )
    for doc in DOCS:
        markdown.append(f"| {doc} | ![doctor {doc}](figures/p2_memory_budget_frontier_{doc}.png) |")

    markdown.extend(
        [
            "",
            "## 8. Stage 8：d0 草稿",
            "",
            f"Stage 8 共 `{s8.get('total_cases')}` 条训练草稿，成功解析 `{s8.get('total_ok')}`，截断 `{s8.get('total_truncated')}`，实际调用 `{s8.get('total_calls')}`，温度 `{s8.get('temperature')}`、max_tokens `{s8.get('max_tokens')}`。唯一无效草稿属于 124126（499/500 有效）。108635 和 182 各 500/500 有效，因此未影响冒烟。Stage 9 读取 108635 的草稿文件，训练仅使用前 100 条。训练和验证各命中 100/100 条 d0。",
            "",
            "## 9. Stage 9：108635 单医生 DiffSkill 冒烟",
            "",
            "| 方法 | n | P@5 | F1@10 | F1@15 | NDCG@5 | MacroR@5 | Cov@5 | NC-F1@15 30% | NC-F1@15 40% | NC-F1@15 50% | 证候等价 | 证候分 | 治法等价 | 治法分 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in stage9_rows:
        metric_cells = [fmt_pct(row.get(k)) for k, _label in METRIC_FIELDS]
        judge_cells = [fmt_pct(row.get(k)) for k, _label in JUDGE_FIELDS]
        markdown.append(f"| {row['method']} | {row.get('n_cases')} | " + " | ".join(metric_cells + judge_cells) + " |")

    counts = s9["library_audit"].get("audit_counters", {})
    md_batches = [
        "",
        "Stage 9 的完整指标也保存在 [Stage 9 结果表](p1_stage9_results.csv)；样本外支持数、逐批提案/按原因拒收/接受数见 [批次诊断表](p1_stage9_batch_diagnostics.csv)。五批共 15 个提案、接受 1、转 pending 8；拒收原因计数：too-many-clauses 2、ungrounded 1、low-support 2、Wilson threshold 6；其余 hard reject 原因 0。类别计数是拒收/复核事件，不是互斥 proposal 行数：同一 pending 候选可跨批复核并再次记 reject。Pending 与 accepted 也属于状态转移，不按互斥类别相加。Active skill 的批次 OOS support 依次为 6、7、8；最终 `active=1, pending=3`。",
        "Stage 9 的 zero-shot/case-rag/expel Judge 指标复用 Stage 4 中 108635、step100、同一 100 例 val 的落盘结果；global frequency 与 kNN 无 Judge。`diffskill_programmatic` 是程序化处方应用，不调用 Judge；因此 Judge N/A 不代表分数为 0。",
        "",
        "同一 100 例 val 上，两种应用的技能触发率均为 8%。LLM 臂只对 8 例发起应用请求，其余 92 例沿用 d0。与零样本相比，LLM 臂 F1@15 高 0.23 个百分点（p_holm=0.4991），NC-F1@15 高 0.10 个百分点（p_holm=1）。程序化臂这两项均与零样本持平。与 Case RAG k=5 相比，两臂这两项均较低（各 p_holm=0.0004，每对照每指标校正两臂）。LLM 臂逐例 F1@15 与证候语义分的 Pearson r=0.095，Spearman ρ=0.070。",
        "",
        f"DiffSkill LLM application 与 programmatic application 的 NC-F1@15 差 `{fmt_pct(s9['arms']['diffskill']['metrics']['noncore_f1@15'] - s9['arms']['diffskill_programmatic']['metrics']['noncore_f1@15'])}`；本冒烟不据此做泛化结论。Judge 只用于 LLM 应用：证候等价 `{fmt_pct(judge_value(s9['arms']['diffskill'].get('judge'), 'syndrome_equiv_rate'))}`、语义分 `{fmt_pct(judge_value(s9['arms']['diffskill'].get('judge'), 'syndrome_score'))}`，治法等价 `{fmt_pct(judge_value(s9['arms']['diffskill'].get('judge'), 'treatment_equiv_rate'))}`、语义分 `{fmt_pct(judge_value(s9['arms']['diffskill'].get('judge'), 'treatment_score'))}`；每项 n=100，5000 次 bootstrap、seed42。",
        "",
        "**批次接受技能原文（全量，因仅有 1 条）：**",
        "",
    ]
    markdown.extend(md_batches)
    top_skills = s9.get("top_accepted_skills") or []
    if top_skills:
        text = top_skills[0].get("rendered_text") or ""
        text = re.sub(r"gc_(?:train|valid|test)_\d+", "[训练样本来源已隐去]", text)
        markdown.extend(["```text", text, "```", ""])
    else:
        markdown.extend(["没有落盘的接受技能原文。", ""])
    markdown.extend(
        [
            "Stage 9 使用 `tfidf_svd_offline`，保留 Stage 4–8 已有的 BGE-M3 缓存。启动检查时 SSH、服务脚本和解释器可用，GPU 4 实际为 RTX 4090，已有其他进程占用。因此冒烟回退到本地嵌入，没有启动远端服务或本机隧道，也未干预原占用进程。嵌入差异可能影响近邻检索，结果仅代表本次配置。",
            "",
            "**实现版本限制。** `results.json` 与 `stage9_diffskill_smoke.json` 的五批诊断一致，`rejected_too_many_clauses` 合计 2，`pruned_ops_count` 合计 27，提案及修订重试计数均为 0。剪枝计数可含复核事件，不能按独立技能数解读。前两项字段与未提交的 DiffSkill 改动吻合，[交付版从头训练的批次诊断](../src/rskill/methods/diffskill.py#L2650) 不生成它们。两臂[共用技能快照](../scripts/run_p1_experiment.py#L2663)，[程序化臂也加载该快照](../scripts/run_p1_experiment.py#L2716)。子句拒收、样本外操作筛选和提案预算差异可能影响两臂，应用重试还可能影响 LLM 臂。[旧快照可恢复批次诊断](../src/rskill/methods/diffskill.py#L2714)，未留存可核验的当时源码快照，无法确定各步运行的确切版本或量化分数影响。表中保留历史实测值，未用交付代码重跑冒烟。",
            "",
            "## 10. 记忆快照摘录与问题",
            "",
            "8 种进化方法在医生 108635 的第 100/250/500 步各选一条非标题内容，合计 24 条。STaR 保留抽象推理，三个检查点所选文字相同。其余 7 种方法各有 3 条不同摘录。详见[记忆快照来源、选择规则和脱敏摘录](p1_memory_snapshot_excerpts.csv)。",
            "",
            "问题与建议：",
            "",
            "1. DC 修复后仍有高 curator length 截断率，建议后续独立实验检查 curator 输出长度/增量更新策略，并在更改 protocol 或预算前另行版本化；本次结果口径不改。",
            "2. Stage 7 没有 Judge，不能把病例参照的处方指标误读为理法等价性结论。",
            "3. Stage 9 只有一位医生、100 例验证和 1 条被接受技能，是范围受限的 smoke test；尚不能支持三医生或 500 步结论。",
            "4. 历史 Stage 4–5 的 scheduler request window 没有与当前路由一同记录；逐方法成本 ledger 可复核调用/token，而 endpoint router 的可靠 attempt 分布从 Stage 6 开始。",
            "5. runner 启动时物化全体原始 Parquet 的数据边界问题需要单独修复后才能声称字面意义上的 test 不读取；本报告与本次离线构建不再访问源 test。",
            "",
            "## 附录索引",
            "",
            "- [每医生 18×3 指标、阈值与 memory size](p1_full_metrics_by_doctor.csv)",
            "- [三医生宏平均指标](p1_full_macro_metrics.csv)",
            "- [宏平均差值、区间和 p_holm](p1_full_macro_deltas.csv)",
            "- [原分医生配对 bootstrap](p1_full_paired_contrasts_by_doctor.csv)",
            "- [宏平均和分医生配对补充检验](p1_full_paired_supplement.csv)",
            "- [每方法调用、token、截断和端点来源](p1_full_costs_endpoints.csv)",
            "- [F1@15 与证候语义分逐例相关性](p1_full_correlations.csv)",
            "- [Stage 6 B1/B2 汇总与 Holm 检验](p1_stage6_results.csv)",
            "- [Stage 7 分医生/pooled 结果](p1_stage7_results.csv)",
            "- [Stage 9 应用与基线指标](p1_stage9_results.csv)",
            "- [Stage 9 配对差值与 p_holm](p1_stage9_contrasts.csv)",
            "- [Stage 9 五批诊断](p1_stage9_batch_diagnostics.csv)",
            "- [Stage 6–9 方法级 cost ledger](p1_stage6_9_costs.csv)",
            "- [Stage 6–9 scheduler endpoint telemetry](p1_endpoint_router_telemetry.csv)",
            "- [Dynamic Cheatsheet 截断/记忆走势](p1_dynamic_cheatsheet_truncation.csv)",
            "- [8 种方法的 24 条记忆快照摘录](p1_memory_snapshot_excerpts.csv)",
            "",
            "Windows 工作区分支 `research/rationale-induction`。使用 `python scripts/build_p1_full_stage9_report.py --summaries-only` 从汇总重建，复用补充检验表、归档对照表和记忆摘录。具备隔离 P1 产物时可加 `--paired` 重新生成补充检验，无需调用模型。",
        ]
    )

    markdown.extend(
        [
            "",
            "## 13. 数据访问路径审计与边界",
            "",
            "本节区分物理读取、规范划分、下游样本选择和证据限制。启动时 runner 在 [`scripts/run_p1_experiment.py:3071–3078`](../scripts/run_p1_experiment.py#L3071) 调用 `HerbNormalizer.from_repo` 与 `load_gancao_emr`；后者逐份读取官方 train/valid/test Parquet，并把全部病例文本和处方标签组装成 `CaseInput`/`CaseGold`（[`src/rskill/data.py:369–410`](../src/rskill/data.py#L369)）。之后 `apply_saved_splits` 用已有 seed=42 清单按 ID 建立 train/val/test 对象（[`src/rskill/data.py:619–627`](../src/rskill/data.py#L619)）。所以冻结规范 test 的病例内容确实在 runner 启动时被物理读入并物化；不能表述为“从未读取”。",
            "",
            "下游范围按静态调用点可见为：训练流由医生 manifest 的 train ID 截取前 500（Stage 9 前 100），评估流只由 val ID 取 100；Stage 6/7/8/9 的 `engine.run` 使用这些列表（例如 [`scripts/run_p1_experiment.py:1640–1641`](../scripts/run_p1_experiment.py#L1640)、[`2538–2542`](../scripts/run_p1_experiment.py#L2538)）。医生词表、核心药统计和全局活跃词表使用规范 train（`canon_train`），不是规范 test（例如 runner L1278–1284、L2544–2546）。`gc_golds` 则由全量 loader 返回并作为完整 `GoldStore` 映射传入；静态代码中未见将 test ID 列表传入训练、预测、Judge 或指标函数，但没有做逐请求运行时捕获，故此结论限于可见调用路径，不能扩成对所有间接路径的绝对保证。GroupSplit/manifest 依赖病例键与 split ID，规范拆分过程及 P1 train/val/test 互斥依据见本报告数据注记和 P0 报告。",
            "",
            "另有一个独立于病例 Parquet 的词表路径：`HerbNormalizer.from_repo` 读取 `kb/herb_aliases.json`，并在文件存在时读取 `data/raw/PTM/data/herbs_contains.txt` 建立 `known_canon`（[`src/rskill/data.py:141–164`](../src/rskill/data.py#L141)）。历史工作区测试 `test_herb_normalizer_handles_sku_and_processing` 曾使用该 raw 词表。交付版单测仅使用仓库内的别名表（`ptm_herbs_path=None`），本次独立验收未读取 raw。该词表不是逐例病历或处方记录，但其词汇来源是否覆盖规范 test 才出现的药名未经原始数据访问审计，可能产生全局药名词汇可见性；历史测试使用过该词表，未读取 test Parquet 病例。",
            "",
            "可见请求按选定 train/val 流构建，训练流提供记忆和案例检索。BGE 缓存覆盖 B2 的 600 条训练记忆和 300 条验证查询，其他条目来源未逐条核实。全量 gold 映射和分组信息均曾进入进程，[加载器](../src/rskill/data.py#L418)还对全库建立患者分组。未发现按规范 test 选样、拟合模型或评估的调用点。现有汇总无法证明请求正文、日志和历史缓存完全没有隐性影响。",
            "",
            "本次补充分析使用 `--summaries-only --paired`，读取三医生专用的 `p1_single_doctor_splits.json`、对应的 P1 验证预测与 Judge 逐例输出，并用结果汇总交叉核对。逐例键和配对数据只在内存中使用，附表只写聚合统计。未访问原始病例、全库划分、全量金标准、冻结集或模型缓存。第 14 节的类型计数沿用上次专项核对。",
            "",
            "后续运行建议：先离线导出并固定仅含规范 train/val 的 CaseInput/CaseGold 文件，再让 runner 只加载该隔离产物；将 test ID/标签从进程可见的 `GoldStore` 移除，把病历处理和评估配置设为 allowlist；药名规范词表改用与该评估数据独立、明确版本化的词表；在端点、日志、SQLite cache 和 embedding cache 的写入边界加 split 标签及运行时拒绝 test。当前结果未重算或改口径；本报告中的 GroupSplit 零交集说明的是规范划分关系，不否认 runner 曾物理读取其 test 内容。",
            "",
            "交接记录注明旧进程以 `--max_stage 8` 启动，曾设置 SQLite 同名保护目录。保护目录若阻止客户端打开 SQLite，会在该客户端请求前报错。缺少该进程的退出码、固定事件及目录删除时间记录，无法确认是否触发此错误、是否在首笔新请求前停止或何时清理。最终产物和恢复窗口的零尝试只说明后续运行状态。收尾检查时未发现匹配的 runner、嵌入服务、隧道、18432 监听或保护目录。",
            "",
            "## 14. Stage 9 药名解析聚合审计",
            "",
            "按交付源码定位，`DiffSkillAgent` 的 d0 与 LLM application 使用共享 `parse_prescription_response`（[`src/rskill/methods/base.py:53–105`](../src/rskill/methods/base.py#L53)，调用点 [`src/rskill/methods/diffskill.py:1856`](../src/rskill/methods/diffskill.py#L1856)、[`2008–2017`](../src/rskill/methods/diffskill.py#L2008)）；`_extract_list` 将列表项转换成字符串后才交给 normalizer（[`src/rskill/baselines.py:310–315`](../src/rskill/baselines.py#L310)）。若某个 herbs 项是对象，当前代码会 `str(object)` 而不会读取嵌套的 `name`；programmatic 臂则对已缓存 d0 药名执行确定性操作，不解析 LLM herb 项（`diffskill.py:1928–1956`）。此前按清单匹配 Stage 9 使用的 train/val 输出，离线统计 `raw_response` 与规范化 `herbs` 字段，仅保留聚合计数：train d0 100/100 例，raw response 可解析 100，`herbs` 字段为 list 100，原始 list 元素 str/dict/other=`1779/0/0`，受影响例 0/100；val d0 100/100 例，raw 可解析 100，字段为 list 100，元素 `1769/0/0`，受影响例 0/100；DiffSkill LLM 臂最终输出 100/100 例（含 92 条沿用的 d0），raw 可解析 100，字段为 list 100，元素 `1771/0/0`，受影响例 0/100。三组 normalized 预测元素均为字符串，分别 1777、1764、1766 个，形似对象残片均为 0；raw response 缺失或不可解析均为 0。以上给出 d0 两组各 100 的分母及应用臂 100 的分母，未输出 prompt、标签、病例字段或 ID。该 Stage 9 实际输出未见先导实验所疑的对象项截断；解析器的一般对象输入边界仍存在，但不据此改动当前指标。历史实现与交付源码的差异见第 9 节。",
        ]
    )

    report_path = REPORTS / "p1_full_and_stage9_report.md"
    report_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"wrote {report_path.relative_to(ROOT)}")
    if paired:
        print(f"validated {len(extra)} supplemental contrasts, {len(macro_tests)} macro")
        return
    for path in sorted(REPORTS.glob("p1_*.csv")):
        if summaries_only and path.name in ("p1_memory_snapshot_excerpts.csv", "p1_dynamic_cheatsheet_truncation.csv"):
            continue
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")
    print(f"wrote {FIGURES / 'p2_memory_budget_frontier_full.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries-only", action="store_true",
                        help="Reuse the existing memory excerpts and DC control table")
    parser.add_argument("--paired", action="store_true",
                        help="Rebuild paired tests from isolated P1 val artifacts (implies --summaries-only)")
    args = parser.parse_args()
    main(summaries_only=args.summaries_only, paired=args.paired)
