"""Score Completed Licensed-TCM-Physician Blind Audit CSV Against Sealed Key & LLM Judge.

Implements:
  1. Horvitz-Thompson / Inverse-Probability-Weighted (IPW) stratified population-unbiased
     estimates (correcting for intentional oversampling of disagreement strata B & C) with
     5,000-resample stratified bootstrap 95% confidence intervals.
  2. Per-stratum agreement and physician preference breakdown (Strata A-E).
  3. Full-spectrum unweighted LLM-Judge vs Physician calibration (Pearson r, Spearman rho,
     Cohen's kappa).
  4. Optional 2-physician Inter-Annotator Agreement (IAA) via `--csv2` on overlapping cases.

Usage:
    python -B scripts/score_v4_clinical_audit.py \
        --csv runs/scaling_v4/v4_5_reviewer_diagnostics/clinical_audit_50/clinical_audit_50_blind_worksheet.csv \
        --key runs/scaling_v4/v4_5_reviewer_diagnostics/clinical_audit_50/clinical_audit_50_sealed_key.json \
        --manifest runs/scaling_v4/v4_5_reviewer_diagnostics/clinical_audit_50/clinical_audit_50_manifest.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rskill.s2 import engine


def _cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float(np.mean(a == b))
    pa = float(np.mean(a))
    pb = float(np.mean(b))
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    return round((po - pe) / max(1e-9, 1.0 - pe), 4)


def compute_ipw_stratified_summary(
    records: list[dict[str, Any]],
    pop_counts: dict[str, int],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Horvitz-Thompson IPW population estimates + stratified bootstrap 95% CI."""
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_stratum[str(rec["stratum"])].append(rec)

    active_strata = [s for s in sorted(by_stratum) if by_stratum[s] and pop_counts.get(s, 0) > 0]
    pop_total = float(sum(pop_counts[s] for s in active_strata))
    strata_weights = {s: pop_counts[s] / pop_total for s in active_strata}

    def _ht_estimate(sample_by_s: dict[str, list[dict[str, Any]]], key: str) -> float:
        return float(sum(strata_weights[s] * float(np.mean([r[key] for r in sample_by_s[s]])) for s in active_strata))

    metric_keys = (
        "v4_syn", "rag_syn", "diff_syn",
        "v4_trt", "rag_trt", "diff_trt",
        "v4_fth", "rag_fth", "diff_fth",
        "v4_eq_s", "rag_eq_s",
        "v4_eq_t", "rag_eq_t",
        "pref_v4", "pref_rag", "pref_tie",
    )

    point = {k: round(_ht_estimate(by_stratum, k), 4) for k in metric_keys}

    rng = np.random.default_rng(seed)
    boot_vals: dict[str, list[float]] = {k: [] for k in metric_keys}
    for _ in range(n_boot):
        resampled = {}
        for s in active_strata:
            arr = by_stratum[s]
            idx = rng.integers(0, len(arr), size=len(arr))
            resampled[s] = [arr[int(i)] for i in idx]
        for k in metric_keys:
            boot_vals[k].append(_ht_estimate(resampled, k))

    ci95 = {}
    for k in metric_keys:
        lo, hi = np.percentile(boot_vals[k], [2.5, 97.5])
        ci95[k] = [round(float(lo), 4), round(float(hi), 4)]

    per_stratum = {}
    for s in active_strata:
        arr = by_stratum[s]
        per_stratum[s] = {
            "n_sample": len(arr),
            "n_population": int(pop_counts[s]),
            "pop_weight": round(strata_weights[s], 4),
            "v4_syn_mean": round(float(np.mean([r["v4_syn"] for r in arr])), 3),
            "rag_syn_mean": round(float(np.mean([r["rag_syn"] for r in arr])), 3),
            "v4_trt_mean": round(float(np.mean([r["v4_trt"] for r in arr])), 3),
            "rag_trt_mean": round(float(np.mean([r["rag_trt"] for r in arr])), 3),
            "pref_v4_pct": round(100.0 * float(np.mean([r["pref_v4"] for r in arr])), 1),
            "pref_rag_pct": round(100.0 * float(np.mean([r["pref_rag"] for r in arr])), 1),
            "pref_tie_pct": round(100.0 * float(np.mean([r["pref_tie"] for r in arr])), 1),
        }

    return {
        "estimator": "Horvitz-Thompson Stratified IPW (population-unbiased for 1,000-case blind test)",
        "pop_total_covered": int(pop_total),
        "strata_weights": {s: round(w, 4) for s, w in strata_weights.items()},
        "ipw_point_estimates": point,
        "ipw_bootstrap_95ci": ci95,
        "per_stratum_breakdown": per_stratum,
    }


def _load_annotated_records(csv_path: Path, key_map: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = []
    by_id = {}
    for r in rows:
        aid = r["audit_id"]
        if not r["doc_sysA_syn_1to5"].strip():
            continue
        k = key_map[aid]
        a_is_v4 = (k["system_a_arm"] == "archskill_v4")

        def _pair(col_a, col_b):
            va, vb = float(r[col_a]), float(r[col_b])
            return (va, vb) if a_is_v4 else (vb, va)

        vs, rs = _pair("doc_sysA_syn_1to5", "doc_sysB_syn_1to5")
        vt, rt = _pair("doc_sysA_trt_1to5", "doc_sysB_trt_1to5")
        vf, rf = _pair("doc_sysA_faithful_1to5", "doc_sysB_faithful_1to5")
        ves, res = _pair("doc_sysA_syn_equiv_0or1", "doc_sysB_syn_equiv_0or1")
        vet, ret = _pair("doc_sysA_trt_equiv_0or1", "doc_sysB_trt_equiv_0or1")

        pref = r["doc_pref_A_B_Tie"].strip().upper()
        if pref == "A":
            winner = k["system_a_arm"]
        elif pref == "B":
            winner = k["system_b_arm"]
        else:
            winner = "Tie"

        rec = {
            "audit_id": aid,
            "case_id": k["case_id"],
            "stratum": k["stratum"],
            "v4_syn": vs, "rag_syn": rs, "diff_syn": vs - rs,
            "v4_trt": vt, "rag_trt": rt, "diff_trt": vt - rt,
            "v4_fth": vf, "rag_fth": rf, "diff_fth": vf - rf,
            "v4_eq_s": 100.0 * int(ves), "rag_eq_s": 100.0 * int(res),
            "v4_eq_t": 100.0 * int(vet), "rag_eq_t": 100.0 * int(ret),
            "pref_v4": 100.0 if winner == "archskill_v4" else 0.0,
            "pref_rag": 100.0 if winner == "case_rag_5" else 0.0,
            "pref_tie": 100.0 if winner == "Tie" else 0.0,
            "winner": winner,
            "judge_v4": k["judge_v4"],
            "judge_rag": k["judge_rag"],
        }
        records.append(rec)
        by_id[aid] = rec
    return records, by_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Completed physician #1 annotation CSV")
    ap.add_argument("--key", required=True, help="Sealed key JSON")
    ap.add_argument("--manifest", default="", help="Stratification manifest JSON (defaults next to --key)")
    ap.add_argument("--csv2", default="", help="Optional physician #2 overlap annotation CSV for IAA")
    ap.add_argument("--out", default="", help="Optional output JSON path")
    args = ap.parse_args()

    key_path = Path(args.key)
    key_obj = json.loads(key_path.read_text(encoding="utf-8"))
    key_map = {r["audit_id"]: r for r in key_obj["records"]}

    manifest_path = Path(args.manifest) if args.manifest else (key_path.parent / "clinical_audit_50_manifest.json")
    pop_counts = {}
    if manifest_path.exists():
        pop_counts = json.loads(manifest_path.read_text(encoding="utf-8")).get("population_stratum_counts_1k", {})

    records, by_id1 = _load_annotated_records(Path(args.csv), key_map)
    if not records:
        print("No completed physician rows found yet. Fill doc_* columns in CSV first.")
        return

    # Full-spectrum unweighted LLM-Judge vs Physician calibration (pooled across both arms = 2*n evals)
    j_syn, h_syn, j_eq_s, h_eq_s = [], [], [], []
    j_trt, h_trt, j_eq_t, h_eq_t = [], [], [], []
    for rec in records:
        for j_obj, hs, ht, hes, het in (
            (rec["judge_v4"], rec["v4_syn"], rec["v4_trt"], int(rec["v4_eq_s"] > 50), int(rec["v4_eq_t"] > 50)),
            (rec["judge_rag"], rec["rag_syn"], rec["rag_trt"], int(rec["rag_eq_s"] > 50), int(rec["rag_eq_t"] > 50)),
        ):
            j_syn.append(float(j_obj["syndrome"]["score"]))
            h_syn.append(hs)
            j_eq_s.append(int(bool(j_obj["syndrome"]["equivalent"])))
            h_eq_s.append(hes)
            j_trt.append(float(j_obj["treatment"]["score"]))
            h_trt.append(ht)
            j_eq_t.append(int(bool(j_obj["treatment"]["equivalent"])))
            h_eq_t.append(het)

    summary: dict[str, Any] = {
        "protocol": "reference_guided_double_blind_clinical_audit",
        "n_scored": len(records),
        "unweighted_sample_summary": {
            "note": "Disagreement strata B & C are intentionally oversampled; use ipw_population_estimates for population-unbiased system comparison.",
            "v4_syn_mean": round(float(np.mean([r["v4_syn"] for r in records])), 3),
            "rag_syn_mean": round(float(np.mean([r["rag_syn"] for r in records])), 3),
            "v4_trt_mean": round(float(np.mean([r["v4_trt"] for r in records])), 3),
            "rag_trt_mean": round(float(np.mean([r["rag_trt"] for r in records])), 3),
            "v4_fth_mean": round(float(np.mean([r["v4_fth"] for r in records])), 3),
            "rag_fth_mean": round(float(np.mean([r["rag_fth"] for r in records])), 3),
            "raw_preference_counts": dict(Counter(r["winner"] for r in records)),
        },
        "judge_vs_physician_calibration_full_spectrum": {
            "n_evals": len(j_syn),
            "syndrome_pearson_r": round(float(pearsonr(j_syn, h_syn)[0]), 4),
            "syndrome_spearman_rho": round(float(spearmanr(j_syn, h_syn)[0]), 4),
            "syndrome_cohen_kappa": _cohen_kappa(np.asarray(j_eq_s), np.asarray(h_eq_s)),
            "treatment_pearson_r": round(float(pearsonr(j_trt, h_trt)[0]), 4),
            "treatment_spearman_rho": round(float(spearmanr(j_trt, h_trt)[0]), 4),
            "treatment_cohen_kappa": _cohen_kappa(np.asarray(j_eq_t), np.asarray(h_eq_t)),
        },
    }

    if pop_counts:
        summary["ipw_population_estimates"] = compute_ipw_stratified_summary(records, pop_counts)

    # Optional 2-physician Inter-Annotator Agreement (IAA) on overlapping subset
    if args.csv2:
        _, by_id2 = _load_annotated_records(Path(args.csv2), key_map)
        common = sorted(set(by_id1) & set(by_id2))
        if common:
            s1, s2_, t1, t2_, es1, es2, et1, et2 = [], [], [], [], [], [], [], []
            pref_agree = 0
            for aid in common:
                r1, r2 = by_id1[aid], by_id2[aid]
                for k_s, k_t, k_es, k_et in (
                    ("v4_syn", "v4_trt", "v4_eq_s", "v4_eq_t"),
                    ("rag_syn", "rag_trt", "rag_eq_s", "rag_eq_t"),
                ):
                    s1.append(r1[k_s]); s2_.append(r2[k_s])
                    t1.append(r1[k_t]); t2_.append(r2[k_t])
                    es1.append(int(r1[k_es] > 50)); es2.append(int(r2[k_es] > 50))
                    et1.append(int(r1[k_et] > 50)); et2.append(int(r2[k_et] > 50))
                if r1["winner"] == r2["winner"]:
                    pref_agree += 1
            summary["inter_physician_iaa"] = {
                "n_overlap_cases": len(common),
                "n_overlap_system_evals": len(s1),
                "syndrome_spearman_rho": round(float(spearmanr(s1, s2_)[0]), 4),
                "syndrome_equiv_kappa": _cohen_kappa(np.asarray(es1), np.asarray(es2)),
                "treatment_spearman_rho": round(float(spearmanr(t1, t2_)[0]), 4),
                "treatment_equiv_kappa": _cohen_kappa(np.asarray(et1), np.asarray(et2)),
                "preference_exact_agreement_pct": round(100.0 * pref_agree / len(common), 2),
            }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        engine.atomic_write_json(Path(args.out), summary)


if __name__ == "__main__":
    main()
