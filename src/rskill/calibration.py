"""Endpoint calibration metrics, paired equivalence gate, and report helpers."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .metrics import f1_at_k, jaccard, noncore_metrics_at_k, precision_at_k
from .schema import CaseGold, CaseInput, Prediction
from .stats import cluster_bootstrap_ci, cluster_paired_bootstrap

PRIMARY_CALIBRATION_METRICS: tuple[str, ...] = ("p@5", "f1@15", "noncore_f1@15")
SENSITIVITY_CALIBRATION_METRICS: tuple[str, ...] = ("noncore_0.30_f1@15", "noncore_0.50_f1@15")


def _dedup_ordered(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(x).strip() for x in items if str(x).strip()))


def select_stratified_val_subset(
    val_case_ids_by_doctor: Mapping[str, Sequence[str]],
    quotas: Mapping[str, int] | None = None,
) -> dict[str, list[str]]:
    """Deterministically select a uniform stratified subset per doctor from fixed val order."""
    default_quotas = {"108635": 34, "124126": 33, "182": 33}
    target = dict(quotas if quotas is not None else default_quotas)
    selected: dict[str, list[str]] = {}
    for doc_id, n_take in target.items():
        ids = list(val_case_ids_by_doctor[doc_id])
        n = len(ids)
        k = int(n_take)
        if k <= 0:
            selected[doc_id] = []
            continue
        if k >= n:
            selected[doc_id] = ids
            continue
        # Deterministic uniform spacing across [0, n-1] preserving original order
        idxs = [int(round(i * (n - 1) / float(k - 1))) for i in range(k)]
        # Guarantee strictly unique indices (always true when k <= n)
        assert len(set(idxs)) == k, f"Duplicate indices in stratified selection for {doc_id}"
        selected[doc_id] = [ids[i] for i in idxs]
    return selected


def score_prediction_for_calibration(
    pred: Prediction,
    gold: CaseGold,
    core_by_thr: Mapping[str, set[str]],
) -> dict[str, float]:
    """Compute per-case calibration metrics (P@5, F1@15, NonCore_F1@15 across 30/40/50%)."""
    pred_h = _dedup_ordered(pred.herbs) if pred.ok else []
    gold_h = list(dict.fromkeys(gold.herbs))
    nc40 = noncore_metrics_at_k(pred_h, gold_h, set(core_by_thr["0.40"]), k=15)
    nc30 = noncore_metrics_at_k(pred_h, gold_h, set(core_by_thr["0.30"]), k=15)
    nc50 = noncore_metrics_at_k(pred_h, gold_h, set(core_by_thr["0.50"]), k=15)
    return {
        "p@5": precision_at_k(pred_h, gold_h, k=5),
        "f1@15": f1_at_k(pred_h, gold_h, k=15),
        "noncore_f1@15": nc40["f1"],
        "noncore_0.30_f1@15": nc30["f1"],
        "noncore_0.50_f1@15": nc50["f1"],
        "ok": 1.0 if pred.ok else 0.0,
        "len_pred": float(len(pred_h)),
        "ge15": 1.0 if len(pred_h) >= 15 else 0.0,
    }


def compute_calibration_group_stats(
    records: Sequence[dict[str, Any]],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired endpoint agreement and cluster-bootstrap metric contrasts for a slice of paired records.

    Each element in `records` must contain:
      - `pair_id`: unique key (e.g. `"{method}:{doc_id}:{case_id}"`)
      - `cluster_id`: cluster key (e.g. `"{doc_id}:{text_key}"`)
      - `wb_pred`: Prediction (WorkBuddy reference)
      - `go_pred`: Prediction (OpenCode Go candidate)
      - `wb_metrics`: dict[str, float]
      - `go_metrics`: dict[str, float]
      - `wb_telemetry`: dict[str, Any] (prompt_tokens, completion_tokens, total_tokens, reasoning_tokens, finish_reason, raw_text)
      - `go_telemetry`: dict[str, Any] (same + elapsed, reasoning_content)
    """
    n = len(records)
    if n == 0:
        return {"n_pairs": 0, "n_clusters": 0}

    group_by_id: dict[str, str] = {}
    set_em_by_id: dict[str, float] = {}
    ord_em_by_id: dict[str, float] = {}
    raw_em_by_id: dict[str, float] = {}
    jacc15_by_id: dict[str, float] = {}

    all_metrics = PRIMARY_CALIBRATION_METRICS + SENSITIVITY_CALIBRATION_METRICS
    wb_vals: dict[str, dict[str, float]] = {m: {} for m in all_metrics}
    go_vals: dict[str, dict[str, float]] = {m: {} for m in all_metrics}

    wb_ok = 0
    go_ok = 0
    wb_len_trunc = 0
    go_len_trunc = 0
    wb_pt: list[int] = []
    wb_ct: list[int] = []
    wb_tt: list[int] = []
    wb_rt: list[int] = []
    go_pt: list[int] = []
    go_ct: list[int] = []
    go_tt: list[int] = []
    go_rt: list[int] = []
    go_lat: list[float] = []
    go_rc_nonempty = 0
    go_rt_nonzero = 0
    go_pred_lens: list[int] = []
    wb_pred_lens: list[int] = []

    for rec in records:
        pid = str(rec["pair_id"])
        cid = str(rec["cluster_id"])
        group_by_id[pid] = cid

        wb_p: Prediction = rec["wb_pred"]
        go_p: Prediction = rec["go_pred"]
        wb_top15 = _dedup_ordered(wb_p.herbs)[:15] if wb_p.ok else []
        go_top15 = _dedup_ordered(go_p.herbs)[:15] if go_p.ok else []
        wb_pred_lens.append(len(_dedup_ordered(wb_p.herbs)) if wb_p.ok else 0)
        go_pred_lens.append(len(_dedup_ordered(go_p.herbs)) if go_p.ok else 0)

        set_em_by_id[pid] = 1.0 if set(wb_top15) == set(go_top15) else 0.0
        ord_em_by_id[pid] = 1.0 if wb_top15 == go_top15 else 0.0
        jacc15_by_id[pid] = jaccard(wb_top15, go_top15)

        wb_t = dict(rec.get("wb_telemetry") or {})
        go_t = dict(rec.get("go_telemetry") or {})
        wb_raw = str(wb_t.get("raw_text", wb_p.raw_response) or "").strip()
        go_raw = str(go_t.get("raw_text", go_p.raw_response) or "").strip()
        raw_em_by_id[pid] = 1.0 if (wb_raw and wb_raw == go_raw) else 0.0

        if wb_p.ok:
            wb_ok += 1
        if go_p.ok:
            go_ok += 1
        if str(wb_t.get("finish_reason", wb_p.meta.get("finish_reason", ""))).strip().lower() == "length":
            wb_len_trunc += 1
        if str(go_t.get("finish_reason", go_p.meta.get("finish_reason", ""))).strip().lower() == "length":
            go_len_trunc += 1

        wb_pt.append(int(wb_t.get("prompt_tokens", 0) or 0))
        wb_ct.append(int(wb_t.get("completion_tokens", 0) or 0))
        wb_tt.append(int(wb_t.get("total_tokens", 0) or 0))
        wb_rt.append(int(wb_t.get("reasoning_tokens", 0) or 0))

        go_pt.append(int(go_t.get("prompt_tokens", 0) or 0))
        go_ct.append(int(go_t.get("completion_tokens", 0) or 0))
        go_tt.append(int(go_t.get("total_tokens", 0) or 0))
        rt_v = int(go_t.get("reasoning_tokens", 0) or 0)
        go_rt.append(rt_v)
        if rt_v > 0:
            go_rt_nonzero += 1
        if str(go_t.get("reasoning_content", "") or "").strip():
            go_rc_nonempty += 1
        if go_t.get("elapsed") is not None and float(go_t.get("elapsed", 0.0)) > 0.0:
            go_lat.append(float(go_t["elapsed"]))

        for m in all_metrics:
            wb_vals[m][pid] = float(rec["wb_metrics"][m])
            go_vals[m][pid] = float(rec["go_metrics"][m])

    jacc_arr = np.array([jacc15_by_id[pid] for pid in sorted(jacc15_by_id)], dtype=float)
    jacc_boot = cluster_bootstrap_ci(jacc15_by_id, group_by_id, n_boot=n_boot, seed=seed)
    set_em_boot = cluster_bootstrap_ci(set_em_by_id, group_by_id, n_boot=n_boot, seed=seed)
    ord_em_boot = cluster_bootstrap_ci(ord_em_by_id, group_by_id, n_boot=n_boot, seed=seed)
    raw_em_boot = cluster_bootstrap_ci(raw_em_by_id, group_by_id, n_boot=n_boot, seed=seed)

    metrics_out: dict[str, Any] = {}
    for m in all_metrics:
        wb_ci = cluster_bootstrap_ci(wb_vals[m], group_by_id, n_boot=n_boot, seed=seed)
        go_ci = cluster_bootstrap_ci(go_vals[m], group_by_id, n_boot=n_boot, seed=seed)
        paired = cluster_paired_bootstrap(go_vals[m], wb_vals[m], group_by_id, n_boot=n_boot, seed=seed)
        metrics_out[m] = {
            "workbuddy": wb_ci,
            "opencode_go": go_ci,
            "diff_go_minus_wb": paired,
        }

    lat_summary: dict[str, float] = {}
    if go_lat:
        la = np.array(go_lat, dtype=float)
        lat_summary = {
            "n_timed": int(len(go_lat)),
            "mean_sec": round(float(np.mean(la)), 3),
            "median_sec": round(float(np.median(la)), 3),
            "p95_sec": round(float(np.quantile(la, 0.95)), 3),
            "max_sec": round(float(np.max(la)), 3),
        }
    else:
        lat_summary = {"n_timed": 0, "mean_sec": 0.0, "median_sec": 0.0, "p95_sec": 0.0, "max_sec": 0.0}

    return {
        "n_pairs": n,
        "n_clusters": len(set(group_by_id.values())),
        "agreement": {
            "top15_set_exact_match": {
                "rate": set_em_boot["mean"],
                "count": int(sum(set_em_by_id.values())),
                "n": n,
                "ci95": set_em_boot["ci95"],
            },
            "top15_ordered_exact_match": {
                "rate": ord_em_boot["mean"],
                "count": int(sum(ord_em_by_id.values())),
                "n": n,
                "ci95": ord_em_boot["ci95"],
            },
            "raw_text_exact_match": {
                "rate": raw_em_boot["mean"],
                "count": int(sum(raw_em_by_id.values())),
                "n": n,
                "ci95": raw_em_boot["ci95"],
            },
            "top15_jaccard": {
                "mean": float(jacc_boot["mean"]),
                "median": float(np.median(jacc_arr)),
                "std": float(np.std(jacc_arr)),
                "min": float(np.min(jacc_arr)),
                "max": float(np.max(jacc_arr)),
                "ci95": jacc_boot["ci95"],
            },
        },
        "metrics": metrics_out,
        "diagnostics": {
            "workbuddy_json_ok_rate": wb_ok / float(n),
            "opencode_go_json_ok_rate": go_ok / float(n),
            "workbuddy_length_trunc_rate": wb_len_trunc / float(n),
            "opencode_go_length_trunc_rate": go_len_trunc / float(n),
            "workbuddy_mean_pred_len": round(float(np.mean(wb_pred_lens)), 2),
            "opencode_go_mean_pred_len": round(float(np.mean(go_pred_lens)), 2),
            "workbuddy_tokens": {
                "prompt_mean": round(float(np.mean(wb_pt)), 1),
                "completion_mean": round(float(np.mean(wb_ct)), 1),
                "total_mean": round(float(np.mean(wb_tt)), 1),
                "prompt_sum": int(sum(wb_pt)),
                "completion_sum": int(sum(wb_ct)),
                "total_sum": int(sum(wb_tt)),
                "reasoning_sum": int(sum(wb_rt)),
            },
            "opencode_go_tokens": {
                "prompt_mean": round(float(np.mean(go_pt)), 1),
                "completion_mean": round(float(np.mean(go_ct)), 1),
                "total_mean": round(float(np.mean(go_tt)), 1),
                "prompt_sum": int(sum(go_pt)),
                "completion_sum": int(sum(go_ct)),
                "total_sum": int(sum(go_tt)),
                "reasoning_sum": int(sum(go_rt)),
                "reasoning_max": int(max(go_rt)) if go_rt else 0,
                "reasoning_nonzero_count": int(go_rt_nonzero),
                "reasoning_content_nonempty_count": int(go_rc_nonempty),
            },
            "opencode_go_latency": lat_summary,
        },
    }


def evaluate_equivalence_gate(
    method_stats: Mapping[str, Mapping[str, Any]],
    *,
    combined_stats: Mapping[str, Any] | None = None,
    methods: Sequence[str] = ("zero_shot_llm", "case_rag_k5"),
    metrics: Sequence[str] = PRIMARY_CALIBRATION_METRICS,
    max_abs_diff: float = 0.015,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Strict Equivalence Gate across `(methods x metrics)` (6 primary checks).

    Pass criterion for EVERY primary check:
      1. `|diff| <= max_abs_diff` (default `0.015`, i.e., 1.5 percentage points)
      2. `ci95[0] <= 0.0 <= ci95[1]` (95% cluster bootstrap CI includes 0)

    Returns structured verdict (`EQUIVALENT (PASS)` or `NOT_EQUIVALENT (FAIL)`) and per-check details.
    """
    checks: list[dict[str, Any]] = []
    for method in methods:
        m_block = method_stats[method]["metrics"]
        for metric in metrics:
            diff_obj = m_block[metric]["diff_go_minus_wb"]
            diff = float(diff_obj["diff"])
            lo, hi = float(diff_obj["ci95"][0]), float(diff_obj["ci95"][1])
            within_margin = abs(diff) <= float(max_abs_diff) + tol
            ci_includes_zero = (lo <= 0.0 + tol) and (hi >= 0.0 - tol)
            passed = bool(within_margin and ci_includes_zero)
            checks.append(
                {
                    "scope": method,
                    "metric": metric,
                    "diff": diff,
                    "diff_pp": round(diff * 100.0, 4),
                    "ci95": [lo, hi],
                    "ci95_pp": [round(lo * 100.0, 4), round(hi * 100.0, 4)],
                    "p_value": float(diff_obj.get("p_value", 1.0)),
                    "within_margin": within_margin,
                    "ci_includes_zero": ci_includes_zero,
                    "passed": passed,
                }
            )

    combined_checks: list[dict[str, Any]] = []
    if combined_stats is not None and "metrics" in combined_stats:
        c_block = combined_stats["metrics"]
        for metric in metrics:
            diff_obj = c_block[metric]["diff_go_minus_wb"]
            diff = float(diff_obj["diff"])
            lo, hi = float(diff_obj["ci95"][0]), float(diff_obj["ci95"][1])
            within_margin = abs(diff) <= float(max_abs_diff) + tol
            ci_includes_zero = (lo <= 0.0 + tol) and (hi >= 0.0 - tol)
            combined_checks.append(
                {
                    "scope": "combined",
                    "metric": metric,
                    "diff": diff,
                    "diff_pp": round(diff * 100.0, 4),
                    "ci95": [lo, hi],
                    "ci95_pp": [round(lo * 100.0, 4), round(hi * 100.0, 4)],
                    "p_value": float(diff_obj.get("p_value", 1.0)),
                    "within_margin": within_margin,
                    "ci_includes_zero": ci_includes_zero,
                    "passed": bool(within_margin and ci_includes_zero),
                }
            )

    all_passed = bool(checks) and all(c["passed"] for c in checks)
    combined_passed = bool(combined_checks) and all(c["passed"] for c in combined_checks)
    failed_checks = [f"{c['scope']}:{c['metric']}" for c in checks if not c["passed"]]
    return {
        "max_abs_diff": float(max_abs_diff),
        "max_abs_diff_pp": round(float(max_abs_diff) * 100.0, 2),
        "n_primary_checks": len(checks),
        "n_primary_passed": sum(1 for c in checks if c["passed"]),
        "primary_passed": all_passed,
        "verdict": "EQUIVALENT (PASS)" if all_passed else "NOT_EQUIVALENT (FAIL)",
        "failed_primary_checks": failed_checks,
        "primary_checks": checks,
        "combined_passed": combined_passed if combined_checks else None,
        "combined_checks": combined_checks,
    }
