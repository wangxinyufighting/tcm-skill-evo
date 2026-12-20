from __future__ import annotations

"""Build the offline P1 Stage 4–9 report from existing aggregate artifacts.

This builder intentionally reads only runs/p1_full/results.json, the archived
dynamic-cheatsheet aggregate audit, snapshot memory text, and judge filenames.
It does not load source data, split manifests, prediction JSONL, or test cases.
"""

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


def main() -> None:
    data = load_json(RESULTS_PATH)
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
    write_csv(REPORTS / "p1_full_paired_contrasts_by_doctor.csv", paired_rows)

    # Descriptive macro deltas for all measures and three requested baselines.
    # p_holm is attached only when the runner persisted that exact family.
    tests_index = {
        (r["doctor"], r["checkpoint"], r["baseline"], r["method"], r["metric"]): r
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
                    doc_tests = [
                        tests_index.get((doc, step, baseline, method, test_metric))
                        for doc in DOCS
                    ]
                    observed = [x for x in doc_tests if x]
                    macro_delta_rows.append(
                        {
                            "checkpoint": step,
                            "baseline": baseline,
                            "method": method,
                            "metric": key,
                            "macro_delta": delta,
                            "p_holm_by_doctor": dump(
                                {
                                    doc: x["p_holm"]
                                    for doc, x in zip(DOCS, doc_tests)
                                    if x and x["p_holm"] is not None
                                }
                            ),
                            "inferential_status": "stored paired cluster bootstrap; per-doctor p_holm" if observed else "descriptive delta only; no persisted matching test",
                        }
                    )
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
                    "p@5": met.get("p@5"),
                    "f1@10": met.get("f1@10"),
                    "f1@15": met.get("f1@15"),
                    "ndcg@5": met.get("ndcg@5"),
                    "noncore_f1@15": met.get("noncore_f1@15"),
                    "noncore_0.30_f1@15": met.get("noncore_0.30_f1@15"),
                    "noncore_0.50_f1@15": met.get("noncore_0.50_f1@15"),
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
                "budget_m": obj.get("budget_m"),
                "actual_pool_size": None,
                "memory_tokens": obj.get("memory_tokens_mean"),
                "memory_tokens_clipped": obj.get("memory_tokens_clipped_mean"),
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
                    }
                )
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
    write_csv(REPORTS / "p1_stage9_batch_diagnostics.csv", stage9_batch_rows)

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

    # Frontier: all 18 core methods at their 3 saved checkpoints plus 6 Stage 7 arms.
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )

    def make_frontier(path: Path, doc: str | None) -> None:
        fig, ax = plt.subplots(figsize=(15.5, 9.2))
        method_rows = out_rows if doc is None else [r for r in out_rows if r["doctor"] == doc]
        for method in METHODS:
            rows = sorted((r for r in method_rows if r["method"] == method), key=lambda x: x["checkpoint"])
            xs = [float(r["memory_est_tokens"] or 0) for r in rows]
            ys = [100 * float(r["noncore_f1@15"]) for r in rows]
            is_oracle = method.startswith("oracle_")
            is_structured = method in ("global_freq", "knn_k5", "knn_k10")
            marker = "X" if is_oracle else ("s" if is_structured else "o")
            ax.plot(
                xs,
                ys,
                marker=marker,
                markersize=5.8 if not is_oracle else 7.2,
                linewidth=1.1 if method in EVOLVING_METHODS else 0.65,
                linestyle="-" if method in EVOLVING_METHODS else ":",
                alpha=0.9 if method in EVOLVING_METHODS else 0.72,
                label=DISPLAY[method],
            )
        if doc is None:
            stage7_source = s7["pooled_summary"]
            for arm in STAGE7_ARMS:
                item = stage7_source[arm]
                x = float(item.get("memory_tokens_clipped_mean", item.get("memory_tokens_mean", 0)) or 0)
                y_obj = item.get("metrics", {}).get("noncore_f1@15", {})
                y = 100 * float(y_obj.get("mean", 0))
                ax.scatter([x], [y], marker="D", s=56, edgecolors="black", linewidths=0.45, label=DISPLAY[arm], zorder=5)
        else:
            for arm in STAGE7_ARMS:
                item = s7["per_doctor"][doc]["arms"][arm]
                x = float(item.get("memory_tokens_clipped", item.get("memory_tokens", 0)) or 0)
                y = 100 * float(item.get("metrics", {}).get("noncore_f1@15", 0))
                ax.scatter([x], [y], marker="D", s=52, edgecolors="black", linewidths=0.45, label=DISPLAY[arm], zorder=5)
        ax.set_xscale("symlog", linthresh=400)
        ax.set_xlabel("Estimated memory text budget (tokens; symlog; Stage 7 uses clipped prompt tokens)")
        ax.set_ylabel("NonCore F1@15 (%) — core-herb threshold 40%")
        if doc is None:
            ax.set_title("P1 full memory budget frontier: 18 methods × 3 checkpoints + Stage 7 references\n3 doctors, 100 val cases per doctor (n=300)")
        else:
            ax.set_title(f"Memory budget frontier — doctor {doc}\n100 val cases; Stage 7 has no rationale Judge")
        ax.grid(True, which="both", alpha=0.24)
        ax.set_ylim(bottom=0)
        if doc is None:
            ax.legend(loc="upper left", bbox_to_anchor=(1.015, 1), fontsize=8.2, frameon=False, ncol=1)
        else:
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), fontsize=7.8, frameon=False, ncol=4)
        if doc is None:
            fig.text(
                0.01,
                0.01,
                "Point groups: connected markers follow 100/250/500; X=oracle uses answer labels and is not comparable; square=non-text structured baselines. "
                "RAG and Stage 7 use retrieved case context, so token budgets are not directly equivalent to a persistent skill library.",
                fontsize=8,
                wrap=True,
            )
        fig.tight_layout(rect=(0, 0.14, 0.76, 1) if doc is None else (0, 0.14, 1, 1))
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)

    make_frontier(FIGURES / "p2_memory_budget_frontier_full.png", None)
    for doctor in DOCS:
        make_frontier(FIGURES / f"p2_memory_budget_frontier_{doctor}.png", doctor)

    # Markdown main tables.
    markdown: list[str] = []
    markdown.extend(
        [
            "# P1 全量结果与 Stage 9 DiffSkill 单医生冒烟报告",
            "",
            "**范围：** P1 Stage 4–8 三医生完整运行，Stage 9 仅医生 `108635` 的前 100 例训练流与 100 例 val。底层模型保持冻结，结果仅来自已落盘 P1 train/val 产物。结果 JSON：[`runs/p1_full/results.json`](../runs/p1_full/results.json)；Stage 9 快照：[`runs/p1_full/stage9_diffskill_smoke.json`](../runs/p1_full/stage9_diffskill_smoke.json)。",
            "",
            "> **数据访问注记：** 研究方核实规范 GroupSplit seed=42 为 train 18,000 / val 2,000 / test 5,000，三者互斥；P1 三位医生的 1,500 训练和 300 val 记录分别完全属于规范 train/val，与冻结 test 交集为零。原官方 split 的 4 组跨组重复已弃用。按各医生 P1 ID 清单聚合前缀（本报告不输出具体 ID）：108635 train `gc_test_` 357/500 (71.4%)、val 21/100 (21.0%)；124126 为 347/500 (69.4%)、19/100 (19.0%)；182 为 374/500 (74.8%)、19/100 (19.0%)；合计 train 1,078/1,500 (71.9%)，val 59/300 (19.7%)。`gc_test_` 是原始 Parquet split 的来源标签，不是规范 split 标签；P1 清单按 `case_id` 字典序选取医生前 500/100 条，故前缀比例高不代表命中规范 test。证据见 [P0 报告](p0_rationale_induction_report.md) §1.1、L145、L340 与 [`src/rskill/data.py`](../src/rskill/data.py#L399) 的原始 ID 生成和 L518–599 的 GroupSplit/manifest 实现。",
            "",
            "> **边界问题披露：** 当前 runner 在 [`scripts/run_p1_experiment.py`](../scripts/run_p1_experiment.py#L3075) 先调用 `load_gancao_emr()`；该函数会逐份读取官方 `train/valid/test` Parquet（[`src/rskill/data.py`](../src/rskill/data.py#L369-L399)），之后才在内存中套用规范 split manifest（runner L3076–3078）。因此本轮 runner 启动时确实物化了规范 test 的原始记录；规范 test 没有进入 P1 训练索引、预测、评分或报告，P1 实际计算只用 train/val，但“绝不读取冻结 test 病例”的字面限制没有满足。报告生成脚本不加载 split manifest、源数据、预测 JSONL 或 test；本轮不再访问原始数据。",
            "",
            "## 1. 完成范围与 Stage 4 计数",
            "",
            "| 阶段 | 已完成范围 | 可核查计数 |",
            "|---|---|---:|",
            "| Stage 0–3 | 既有 53 个 SQLite 缓存和 18 方法结果 | 53 个缓存文件；沿用既有产物 |",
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
            "P1 每医生每 checkpoint 为 100 个 val `text_key` 簇，三医生宏平均是三个医生均值的算术平均，不按病例数量重加权；因此主表 `n=300` 是覆盖数，CI 不通过平均单医生区间构造。Stage 6/7 使用三医生 val 案例的 pooled `text_key` 分组 cluster bootstrap。预存区间和配对差值均为 5,000 次、seed 42。P1 对照的 `p_holm` 保留 runner 已计算的 family：每个医生×checkpoint×baseline×metric 内对 17 个非自身方法做 Holm（证候语义分 family 对 Judge 可用方法）；runner 为进化方法另存 8 方法 family 的拓展指标。主表 N/A 表示无 Judge 或不适用，绝不补造。",
            "",
            "完整逐医生数值、配对检验、成本、端点归属和相关性见 [逐医生指标](p1_full_metrics_by_doctor.csv)、[宏平均指标](p1_full_macro_metrics.csv)、[配对差值与 p_holm](p1_full_macro_deltas.csv)、[逐医生配对检验](p1_full_paired_contrasts_by_doctor.csv)、[逐例 F1@15–证候语义分相关](p1_full_correlations.csv)。",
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
            "每项指标相对 `zero_shot_llm`、`case_rag_k5`、`zero_shot_profile` 的宏平均差值都在附表中；只对 runner 实际保存了配对 cluster bootstrap 的 metric/family 给出 `p_holm`，其他差值为描述性比较并标为未执行推断检验。`NonCore_F1@15` 逐例相关性对 Judge 证候语义分的 Pearson 与 Spearman 结果见相关性 CSV；方法无 Judge 时为 N/A。",
            "",
            "## 4. 调用、token 与端点",
            "",
            "逐方法逐医生逐 checkpoint 的累计训练、主训练、curator、val 和 Judge 成本在 [成本附表](p1_full_costs_endpoints.csv)。其中累计训练各 checkpoint 不是独立新增量；应以 `live_calls`、`cache_hits` 和 `finish_reasons` 分列读取，token 列按 ledger 记录，缺值即不可追溯。`endpoints` 是缓存响应的端点来源标签，部分旧行保留 `legacy` 后缀；不能把它等同为 Stage 6–9 的实时 HTTP 请求分布。",
            "各 cost ledger 记录 arm/method 级 prompt/completion/reasoning/total tokens；没有可复核的逐端点 token 细分，故不能按端点响应数比例反推 token 消耗。",
            "",
            "Stage 6–9 的 scheduler telemetry 是实际 HTTP attempt 口径：Stage 6 `2,700` 次（WorkBuddy 2,674、Go 26，806.906 秒，峰值并发 8）；Stage 7 `1,800`（1,795/5，683.531 秒，峰值 6）；Stage 8 `1,500`（1,499/1，435.828 秒，峰值 6）；Stage 9 `218`（212/6，134.812 秒，峰值 8）。四阶段合计 6,218 次，其中 WorkBuddy 6,180 (99.39%)、OpenCode Go 38 (0.61%)；所有记录成功、失败 0。按阶段 wall time 折算 3.35、2.63、3.44、1.62 attempts/s，是包含等待与并行重叠的阶段平均值，不是单端基准吞吐。Stage 6–9 的端点各自配置上限为 8/4；实测峰值与服务时间总和大于 wall time 均支持实际并行重叠。详细窗口、峰值和平均延迟见 [scheduler telemetry](p1_endpoint_router_telemetry.csv)。",
            "",
            "Stage 6–9 使用 `auto_dual` 并发路由，端点仅为校准过的 WorkBuddy (`http://127.0.0.1:3425/v1`) 与 OpenCode Go (`https://opencode.ai/zen/go/v1`)。改造目的在于让已校准的低并发 Go 端与 WorkBuddy 同时承接请求、以共享并发上限与缓存去重，避免多个 doctor/client 把每个客户端的并发上限倍增；路由不复制单次请求。Stage 0–5 在本次恢复窗口的 `pre_stage6_endpoint_router` 记录为 0 attempt/0 cache hit，意味着它们以已落盘结果恢复；Stage 6–8 再聚合窗口也是 0 attempt，而早先唯一实跑窗口已在上表单独报告。旧 `opencode_ledger` 为 0，不代表 Go 未用；Stage 6–9 的权威 Go 计数来自 scheduler。",
            "",
            "## 5. 修复版 Dynamic Cheatsheet 与截断控制",
            "",
            "归档 `dc_truncated_control` 对 250-step curator 缓存显示 98.0%–98.46% 的 `finish_reason=length`，各医生 step100 与 step250 快照相同，且只记录 4–5 次更新。修复版增加了记忆项落盘和可增长快照：step500 的 memory 约为 5–12 条、3,334–4,110 估计 token；三个 checkpoint 的走势和对应 val 效果见 [DC 对照表](p1_dynamic_cheatsheet_truncation.csv)。",
            "",
            "**修复版没有消除 curator 截断。** step500 curator 累计截断率仍为 62.5%–69.3%（全训练调用数口径为 39.3%–44.3%）；因此旧版明显停滞被修复，但截断仍是运行问题。归档控制只保留训练 cost/meta 与 step100/250 快照，没有同口径 val/Judge 指标，无法给出控制组与修复组效果差值；本报告不从不同历史运行拼造因果对比。",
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
            "Stage 6 `n=300`，差值方向是 contrast 名称中的前项减后项。B1 三个 pairwise 对照按每个指标 3 个 planned contrasts 校正；B2 每个指标只有 1 个 planned contrast。原始医生级表见 [Stage 6 附表](p1_stage6_results.csv)。",
            "",
            "## 7. Stage 7：低预算病例参照与预算前沿",
            "",
            "| Arm | 注入记忆 token 均值 | P@5 | F1@15 | NC-F1@15 | Judge |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for arm, vals in s7["pooled_summary"].items():
        m = vals["metrics"]
        markdown.append(
            f"| {arm} | {vals.get('memory_tokens_clipped_mean', vals.get('memory_tokens_mean', 0)):.0f} | {fmt_pct(m['p@5']['mean'])} | {fmt_pct(m['f1@15']['mean'])} | {fmt_pct(m['noncore_f1@15']['mean'])} | 未执行 |"
        )
    markdown.extend(
        [
            "",
            "![3 医生 P1 与 Stage 7 记忆预算前沿](figures/p2_memory_budget_frontier_full.png)",
            "",
            "三医生前沿图横轴为记忆文本估计 token（symlog）；P1 方法显示 step100/250/500，Stage 7 使用裁剪后实际注入 prompt 的 memory token 均值。结构化 kNN/频率点的序列化记忆文本为 0；oracle 使用金标准信息，标为不可比。RAG/Casebook 是每次查询检索病例上下文，不能与持久化技能记忆视为同一设置。纵轴均按医生 core-herb 40% 阈值算 NonCore F1@15；P1/Stage 7 每医生 100 val，宏/pooled `n=300`。Stage 7 在三医生汇总达到的 NC-F1 数值与所有方法见附图和 [Stage 7 表](p1_stage7_results.csv)。",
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
            f"Stage 8 共 `{s8.get('total_cases')}` 条训练草稿，成功解析 `{s8.get('total_ok')}`，截断 `{s8.get('total_truncated')}`，实际调用 `{s8.get('total_calls')}`，温度 `{s8.get('temperature')}`、max_tokens `{s8.get('max_tokens')}`。Stage 9 只加载 108635 的 100 条前缀，train/val d0 分别 `100/100`；Stage 8 其余两医生草稿保留，不扩展成 Stage 9。",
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
            "Stage 9 的实际 embedder 为 `tfidf_svd_offline`，不重算 Stage 4–8 之前落盘的 BGE-M3 embedding cache。SSH 可连且远端服务脚本与解释器可用，但启动检查显示远程 GPU 4 是 RTX 4090（不是请求描述的 A6000）且被其他进程占用；按约定回退，没有启动远端服务或本机 SSH 隧道，也没有停止/改动占用进程。因而本任务自身没有 GPU server/隧道需清理；GPU 4 仍由别的进程占用。本机复核无实验 runner/隧道残留。",
            "",
            "## 10. 记忆快照摘录与问题",
            "",
            "每种通用进化方法各给出 step100/250/500 一条代表性快照，来源、选择规则与脱敏摘录见 [记忆快照原文附表](p1_memory_snapshot_excerpts.csv)。只替换原始来源 ID 和可能的直接数字标识；表中不含病例 ID、姓名或联系方式。",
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
            "- [宏平均差值与预存 p_holm](p1_full_macro_deltas.csv)",
            "- [逐医生配对 bootstrap](p1_full_paired_contrasts_by_doctor.csv)",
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
            "运行环境：本地 Windows 工作区，分支 `research/rationale-induction`。构建命令：`python scripts/build_p1_full_stage9_report.py`。",
        ]
    )

    markdown.extend(
        [
            "",
            "## 13. 数据访问路径审计与边界",
            "",
            "本节区分物理读取、规范划分、下游样本选择和证据限制。启动时 runner 在 [`scripts/run_p1_experiment.py:3071–3078`](../scripts/run_p1_experiment.py#L3071) 调用 `HerbNormalizer.from_repo` 与 `load_gancao_emr`；后者逐份读取官方 train/valid/test Parquet，并把全部病例文本和处方标签组装成 `CaseInput`/`CaseGold`（[`src/rskill/data.py:369–410`](../src/rskill/data.py#L369)）。之后 `apply_saved_splits` 用已有 seed=42 清单按 ID 建立 train/val/test 对象（[`src/rskill/data.py:619–627`](../src/rskill/data.py#L619)）。所以冻结规范 test 的病例内容确实在 runner 启动时被物理读入并短暂物化；不能表述为“从未读取”。",
            "",
            "下游范围按静态调用点可见为：训练流由医生 manifest 的 train ID 截取前 500（Stage 9 前 100），评估流只由 val ID 取 100；Stage 6/7/8/9 的 `engine.run` 使用这些列表（例如 [`scripts/run_p1_experiment.py:1640–1641`](../scripts/run_p1_experiment.py#L1640)、[`2538–2542`](../scripts/run_p1_experiment.py#L2538)）。医生词表、核心药统计和全局活跃词表使用规范 train（`canon_train`），不是规范 test（例如 runner L1278–1284、L2544–2546）。`gc_golds` 则由全量 loader 返回并作为完整 `GoldStore` 映射传入；静态代码中未见将 test ID 列表传入训练、预测、Judge 或指标函数，但没有做逐请求运行时捕获，故此结论限于可见调用路径，不能扩成对所有间接路径的绝对保证。GroupSplit/manifest 依赖病例键与 split ID，规范拆分过程及 P1 train/val/test 互斥依据见本报告数据注记和 P0 报告。",
            "",
            "另有一个独立于病例 Parquet 的词表路径：`HerbNormalizer.from_repo` 读取 `kb/herb_aliases.json`，并在文件存在时读取 `data/raw/PTM/data/herbs_contains.txt` 建立 `known_canon`（[`src/rskill/data.py:141–164`](../src/rskill/data.py#L141)）。此前目标 pytest 的 `test_herb_normalizer_handles_sku_and_processing` 使用该 raw 词表，已通过 63 项；为消除后续测试的 raw 读取，现将此单测改为只用 checked-in aliases（`ptm_herbs_path=None`），并重新运行目标测试。该词表不是逐例病历或处方记录，但其词汇来源是否覆盖规范 test 才出现的药名未经原始数据访问审计，可能产生全局药名词汇可见性；历史 pytest 对此有一次词表读取，未读取 test Parquet 病例。",
            "",
            "模型请求的输入列表在可见 runner 路径中是所选 train/val 流；训练记忆/案例检索由训练流构建，Stage 9 仅复用 Stage 8 的 train d0 和同一 val 的 d0。现有 BGE 缓存已知覆盖 B2 的 600 条训练记忆及 300 条 val 查询向量；其余缓存记录的来源键未在本次审计中读取或核实。端点 ledger/runner 结果与按 train/val 输入选择的一致性有既有遥测支持，但本次没有查看原始日志正文、逐例预测 JSONL、SQLite 请求正文或 embedding cache 内容，因此这些对象不能作为“所有缓存都绝无 test 派生内容”的独立证明。启动时物化的 test 没有出现在可见训练、预测、Judge 或报告参数中；实际影响是边界字面要求未满足，规范测试集没有被列为评估集，残余隐性路径未逐项动态验证。",
            "",
            "离线工具边界：报告生成器只导入标准库与 matplotlib，并读取既有 `results.json`、归档 DC 汇总、memory snapshot 文本和 Judge 文件名；代码注释与实现均未加载源数据、split manifest、prediction JSONL 或 test。目标 pytest 的模块导入路径本身不读取病例；原单测的 raw lexicon 访问已移除，本次最终 pytest 复跑只使用 checked-in aliases。报告重建只读代码、报告和聚合 JSON，没有重新运行实验、刷新数据、调用端点或打开原始/冻结病例。",
            "",
            "后续运行建议：先离线导出并固定仅含规范 train/val 的 CaseInput/CaseGold 文件，再让 runner 只加载该隔离产物；将 test ID/标签从进程可见的 `GoldStore` 移除，把病历处理和评估配置设为 allowlist；药名规范词表改用与该评估数据独立、明确版本化的词表；在端点、日志、SQLite cache 和 embedding cache 的写入边界加 split 标签及运行时拒绝 test。当前结果未重算或改口径；本报告中的 GroupSplit 零交集说明的是规范划分关系，不否认 runner 曾物理读取其 test 内容。",
            "",
            "阶段切换与清理：协调者的交接说明实际旧 runner 使用 `--max_stage 8`，并设置了专属 SQLite 同名保护目录；没有使用 `--max_stage 5`。代码在 Stage 8 后 `max_stage <= 8` 时会正常 return（[`scripts/run_p1_experiment.py:3501–3503`](../scripts/run_p1_experiment.py#L3501)），现有 Stage 8 完成产物与此相符；但工作区中未找到该旧进程的持久化 exit code、固定退出事件或保护目录创建/删除记录。因此不能证明该旧进程确切是正常 return 还是人工停止，也不能证明它是否在第一笔新 HTTP 请求前停止或历史保护目录已按时清理。当前只核到匹配的 runner/embedder 进程 0、隧道进程 0、本地 18432 listener 0，且在工作区/Temp 未发现名称可匹配的保护目录；这只证明现在没有残留，不能证明历史退出原因或清理时序。Stage 0–5 续跑 router snapshot 为 0 attempts/0 cache hits，Stage 6–8 的后续重聚合为 0 attempts；这些请求计数也不替代进程退出记录。",
            "",
            "## 14. Stage 9 药名解析聚合审计",
            "",
            "Stage 9 `DiffSkillAgent` 的 d0 与 LLM application 使用共享 `parse_prescription_response`（[`src/rskill/methods/base.py:53–105`](../src/rskill/methods/base.py#L53)，调用点 [`src/rskill/methods/diffskill.py:1919`](../src/rskill/methods/diffskill.py#L1919)、[`2116–2125`](../src/rskill/methods/diffskill.py#L2116)）；`_extract_list` 将列表项转换成字符串后才交给 normalizer（[`src/rskill/baselines.py:310–315`](../src/rskill/baselines.py#L310)）。若某个 herbs 项是对象，当前代码会 `str(object)` 而不会读取嵌套的 `name`；programmatic 臂则对已缓存 d0 药名执行确定性操作，不解析 LLM herb 项（`diffskill.py:2031–2055`）。在明确属于本次 Stage 9 train/val 的已保存 JSONL 中，只读取 `raw_response` 与规范化 `herbs` 字段并只输出聚合计数：train d0 100/100 例，raw response 可解析 100，`herbs` 字段为 list 100，原始 list 元素 str/dict/other=`1779/0/0`，受影响例 0/100；val d0 100/100 例，raw 可解析 100，字段为 list 100，元素 `1769/0/0`，受影响例 0/100；DiffSkill LLM application 100/100 例，raw 可解析 100，字段为 list 100，元素 `1771/0/0`，受影响例 0/100。三组 normalized 预测元素均为字符串，分别 1777、1764、1766 个，形似对象残片均为 0；raw response 缺失或不可解析均为 0。以上给出 d0 两组各 100 的分母及应用臂 100 的分母，未读取或输出 prompt、标签、病例字段或 ID。该 Stage 9 实际输出未见先导实验所疑的对象项截断；解析器的一般对象输入边界仍存在，但不据此改动当前指标。v3 先导分支未用于本 Stage 9。",
        ]
    )

    report_path = REPORTS / "p1_full_and_stage9_report.md"
    report_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"wrote {report_path.relative_to(ROOT)}")
    for path in sorted(REPORTS.glob("p1_*.csv")):
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")
    print(f"wrote {FIGURES / 'p2_memory_budget_frontier_full.png'}")


if __name__ == "__main__":
    main()
