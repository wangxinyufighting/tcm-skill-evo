#!/usr/bin/env python3
"""P2-A6 Zero-API Analysis: Doctor-Vocab SUPPRESS Filter Ceiling & Baseline.

Strictly 0 API calls (never imports or calls any LLM/Judge/HTTP client) and strictly
never touches the frozen 5,000-case `test` split.

Evaluates post-hoc doctor-vocabulary filtering on persisted P1 step=500 val predictions
(`zero_shot_llm`, `case_rag_k5`, `expel`) across the 3 P1 doctors (`108635`, `124126`,
`182`; n=100/doc, n=300 total independent `text_key` clusters) and compares against both
the unfiltered predictions and `knn_k10` (step=500).

Doctor vocabulary prevalence definitions:
  - Primary (strictly zero future leakage at step=500): doctor's `train[:500]` stream.
  - Sensitivity: doctor's full canonical `train` (~1,800 cases/doc).
  - Thresholds: tau in {0.5%, 1%, 2%, 5%}.

Post-hoc filtering modes:
  - Primary scope (Top-15 input): filter herbs in `dedup(pred.herbs)[:15]` with
    `P_doc(h) < tau`:
      (a) `delete_only`: drop `< tau` herbs without backfill (tracks kept count,
          deleted count, deleted TP/FP counts, and filter precision = FP / deleted).
      (b) `delete_backfill_knn10`: drop `< tau` herbs, then backfill remaining slots
          up to 15 from the doctor's `step=500` `knn_k10` ranking (skipping kept herbs).
  - Supplementary control (`full_list_then_top15`): filter the full deduplicated
    prediction list (~18 herbs) first, then take Top-15 (and backfill with `knn_k10`
    if still < 15 in backfill mode).

Writes structured JSON to `runs/p1_full/p2_a6_suppress.json`.
"""
from __future__ import annotations

import collections
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.data import HerbNormalizer, apply_saved_splits, load_gancao_emr
from rskill.metrics import compute_core_herbs, f1_at_k, noncore_metrics_at_k, precision_at_k
from rskill.schema import CaseGold, CaseInput, Prediction
from rskill.stats import cluster_bootstrap_ci, cluster_paired_bootstrap, holm_bonferroni

P1_DOCTORS: tuple[str, ...] = ("108635", "124126", "182")
METHODS: tuple[str, ...] = ("zero_shot_llm", "case_rag_k5", "expel")
TAUS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
MODES: tuple[str, ...] = ("delete_only", "delete_backfill_knn10")
METRICS_PRIMARY: tuple[str, ...] = (
    "p@5",
    "f1@15",
    "noncore_p@15",
    "noncore_r@15",
    "noncore_f1@15",
)
METRICS_SENS: tuple[str, ...] = (
    "noncore_0.30_p@15",
    "noncore_0.30_r@15",
    "noncore_0.30_f1@15",
    "noncore_0.50_p@15",
    "noncore_0.50_r@15",
    "noncore_0.50_f1@15",
)
ALL_METRICS: tuple[str, ...] = METRICS_PRIMARY + METRICS_SENS
N_BOOT: int = 5000
BOOT_SEED: int = 42


def _tau_key(tau: float) -> str:
    return f"{tau * 100:.1f}%" if (tau * 100) % 1 != 0 else f"{int(round(tau * 100))}%"


def _dedup(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(h).strip() for h in items if str(h).strip()))


def _load_preds(path: Path) -> dict[str, Prediction]:
    out: dict[str, Prediction] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        p = Prediction.from_dict(json.loads(ln))
        out[p.case_id] = p
    return out


def _pred_path(run_root: Path, doc: str, method: str, step: int = 500) -> Path:
    if method == "zero_shot_llm":
        return run_root / "preds" / doc / "zero_shot_llm_val.jsonl"
    return run_root / "preds" / doc / f"{method}_step{step}_val.jsonl"


def _score_herbs(
    pred_herbs: Sequence[str],
    gold_herbs: Sequence[str],
    core_by_thr: dict[str, set[str]],
) -> dict[str, float]:
    h = _dedup(pred_herbs)
    nc40 = noncore_metrics_at_k(h, gold_herbs, core_by_thr["0.40"], k=15)
    nc30 = noncore_metrics_at_k(h, gold_herbs, core_by_thr["0.30"], k=15)
    nc50 = noncore_metrics_at_k(h, gold_herbs, core_by_thr["0.50"], k=15)
    return {
        "p@5": precision_at_k(h, gold_herbs, 5),
        "f1@15": f1_at_k(h, gold_herbs, 15),
        "noncore_p@15": nc40["p"],
        "noncore_r@15": nc40["r"],
        "noncore_f1@15": nc40["f1"],
        "noncore_0.30_p@15": nc30["p"],
        "noncore_0.30_r@15": nc30["r"],
        "noncore_0.30_f1@15": nc30["f1"],
        "noncore_0.50_p@15": nc50["p"],
        "noncore_0.50_r@15": nc50["r"],
        "noncore_0.50_f1@15": nc50["f1"],
    }


def _apply_vocab_filter(
    raw_pred_herbs: Sequence[str],
    knn_herbs: Sequence[str],
    allowed_vocab: set[str],
    *,
    mode: str,
    scope: str,
    k: int = 15,
) -> tuple[list[str], dict[str, Any]]:
    """Apply doctor-vocab filter to one case's prediction.

    Returns `(final_herbs, trace)` where `trace` records kept/deleted/backfilled lists.
    """
    dedup_full = _dedup(raw_pred_herbs)
    if scope == "top15":
        src = dedup_full[:k]
    elif scope == "full_then_top15":
        src = dedup_full
    else:
        raise ValueError(f"Unknown scope: {scope!r}")

    kept_all = [h for h in src if h in allowed_vocab]
    deleted_all = [h for h in src if h not in allowed_vocab]

    kept = kept_all[:k]
    # For filter precision accounting, track herbs actually dropped from `src` (in full_then_top15,
    # dropped before truncation; in top15, dropped from Top-15 directly).
    deleted = deleted_all

    if mode == "delete_only":
        final = list(kept)
        backfilled: list[str] = []
    elif mode == "delete_backfill_knn10":
        final = list(kept)
        seen = set(final)
        backfilled = []
        for kh in _dedup(knn_herbs):
            if len(final) >= k:
                break
            if kh not in seen:
                final.append(kh)
                seen.add(kh)
                backfilled.append(kh)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    return final, {
        "input_len": len(src),
        "kept_len": len(kept),
        "deleted_herbs": deleted,
        "backfilled_herbs": backfilled,
        "final_len": len(final),
    }


def _bootstrap_summary(
    per_case: dict[str, dict[str, float]],
    group_by_id: dict[str, str],
    metrics: Sequence[str] = ALL_METRICS,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in metrics:
        vals = {cid: per_case[cid][m] for cid in per_case}
        boot = cluster_bootstrap_ci(vals, group_by_id, n_boot=N_BOOT, seed=BOOT_SEED)
        out[m] = {"mean": boot["mean"], "ci95": boot["ci95"]}
    return out


def _evaluate_vocab_regime(
    regime_name: str,
    *,
    vocab_prev_by_doc: dict[str, dict[str, float]],
    vocab_n_by_doc: dict[str, int],
    val_by_doc: dict[str, list[CaseInput]],
    golds: dict[str, CaseGold],
    core_by_doc: dict[str, dict[str, set[str]]],
    preds_by_method: dict[str, dict[str, dict[str, Prediction]]],
    knn_preds_by_doc: dict[str, dict[str, Prediction]],
    orig_per_case_by_method: dict[str, dict[str, dict[str, float]]],
    knn_per_case: dict[str, dict[str, float]],
    pooled_groups: dict[str, str],
    doc_groups: dict[str, dict[str, str]],
    scope: str,
) -> dict[str, Any]:
    """Run all (method x mode x tau) combinations under a given vocab regime and input scope."""
    # 1. Vocab size and minimum count table per tau and per doctor
    vocab_info: dict[str, Any] = {"regime": regime_name, "scope": scope, "thresholds": {}}
    allowed_by_tau_doc: dict[str, dict[str, set[str]]] = {}
    for tau in TAUS:
        tk = _tau_key(tau)
        per_doc_v: dict[str, Any] = {}
        allowed_by_tau_doc[tk] = {}
        for doc in P1_DOCTORS:
            n_tr = vocab_n_by_doc[doc]
            min_cnt = int(math.ceil(tau * n_tr - 1e-12))
            prev = vocab_prev_by_doc[doc]
            allowed = {h for h, r in prev.items() if r >= tau - 1e-12}
            allowed_by_tau_doc[tk][doc] = allowed
            # Verify equivalence between rate >= tau and count >= min_cnt
            for h, r in prev.items():
                cnt = int(round(r * n_tr))
                assert (cnt >= min_cnt) == (h in allowed), f"Threshold mismatch on {doc}/{h}: cnt={cnt}, min_cnt={min_cnt}"
            per_doc_v[doc] = {
                "n_train": n_tr,
                "min_count": min_cnt,
                "effective_min_rate": min_cnt / float(n_tr),
                "total_vocab_size": len(prev),
                "retained_vocab_size": len(allowed),
                "retained_vocab_frac": len(allowed) / float(max(1, len(prev))),
            }
        vocab_info["thresholds"][tk] = {
            "tau": tau,
            "per_doctor": per_doc_v,
            "macro_retained_vocab_size": float(np.mean([per_doc_v[d]["retained_vocab_size"] for d in P1_DOCTORS])),
            "macro_total_vocab_size": float(np.mean([per_doc_v[d]["total_vocab_size"] for d in P1_DOCTORS])),
        }

    # 2. Compute filtered metrics & deletion diagnostics across all (method, mode, tau)
    results_by_method: dict[str, Any] = {}
    # Collect p-values across the 4 thresholds per (method, mode, contrast_target, metric) for Holm-Bonferroni
    # AND also compute global family Holm across all 8 (mode x tau) per (method, contrast_target, metric)
    for method in METHODS:
        m_out: dict[str, Any] = {}
        orig_pooled_pc = orig_per_case_by_method[method]

        for mode in MODES:
            mode_out: dict[str, Any] = {}
            # Store raw paired test dicts so we can attach Holm-adjusted p-values cleanly
            p_vs_orig_by_metric: dict[str, dict[str, float]] = {met: {} for met in METRICS_PRIMARY}
            p_vs_knn_by_metric: dict[str, dict[str, float]] = {met: {} for met in METRICS_PRIMARY}
            doc_p_vs_orig: dict[str, dict[str, dict[str, float]]] = {
                d: {met: {} for met in METRICS_PRIMARY} for d in P1_DOCTORS
            }
            doc_p_vs_knn: dict[str, dict[str, dict[str, float]]] = {
                d: {met: {} for met in METRICS_PRIMARY} for d in P1_DOCTORS
            }

            for tau in TAUS:
                tk = _tau_key(tau)
                pooled_pc: dict[str, dict[str, float]] = {}
                per_doc_block: dict[str, Any] = {}

                # Pooled deletion & backfill accumulators
                tot_input_len = 0
                tot_kept_len = 0
                tot_final_len = 0
                tot_deleted = 0
                tot_del_fp = 0
                tot_del_tp = 0
                tot_del_nc = 0
                tot_del_nc_fp = 0
                tot_del_nc_tp = 0
                tot_backfilled = 0
                tot_bf_tp = 0
                tot_bf_fp = 0
                tot_cases = 0

                for doc in P1_DOCTORS:
                    va = val_by_doc[doc]
                    allowed = allowed_by_tau_doc[tk][doc]
                    cores = core_by_doc[doc]
                    core40 = cores["0.40"]
                    doc_pc: dict[str, dict[str, float]] = {}

                    d_in = d_kept = d_fin = d_del = d_fp = d_tp = 0
                    d_nc_del = d_nc_fp = d_nc_tp = 0
                    d_bf = d_bf_tp = d_bf_fp = 0

                    for c in va:
                        cid = c.case_id
                        gh = set(golds[cid].herbs)
                        pr = preds_by_method[method][doc][cid]
                        kn = knn_preds_by_doc[doc][cid]
                        raw_h = pr.herbs if pr.ok else []
                        knn_h = kn.herbs if kn.ok else []

                        final_h, trace = _apply_vocab_filter(
                            raw_h,
                            knn_h,
                            allowed,
                            mode=mode,
                            scope=scope,
                            k=15,
                        )
                        row = _score_herbs(final_h, golds[cid].herbs, cores)
                        doc_pc[cid] = row
                        pooled_pc[f"{doc}:{cid}"] = row

                        d_in += trace["input_len"]
                        d_kept += trace["kept_len"]
                        d_fin += trace["final_len"]
                        for h in trace["deleted_herbs"]:
                            d_del += 1
                            is_tp = h in gh
                            if is_tp:
                                d_tp += 1
                            else:
                                d_fp += 1
                            if h not in core40:
                                d_nc_del += 1
                                if is_tp:
                                    d_nc_tp += 1
                                else:
                                    d_nc_fp += 1
                        for h in trace["backfilled_herbs"]:
                            d_bf += 1
                            if h in gh:
                                d_bf_tp += 1
                            else:
                                d_bf_fp += 1

                    n_c = len(va)
                    tot_cases += n_c
                    tot_input_len += d_in
                    tot_kept_len += d_kept
                    tot_final_len += d_fin
                    tot_deleted += d_del
                    tot_del_fp += d_fp
                    tot_del_tp += d_tp
                    tot_del_nc += d_nc_del
                    tot_del_nc_fp += d_nc_fp
                    tot_del_nc_tp += d_nc_tp
                    tot_backfilled += d_bf
                    tot_bf_tp += d_bf_tp
                    tot_bf_fp += d_bf_fp

                    # Per-doctor bootstrap & paired tests
                    d_grp = doc_groups[doc]
                    d_summary = _bootstrap_summary(doc_pc, d_grp, ALL_METRICS)
                    d_orig_pc = {c.case_id: orig_pooled_pc[f"{doc}:{c.case_id}"] for c in va}
                    d_knn_pc = {c.case_id: knn_per_case[f"{doc}:{c.case_id}"] for c in va}

                    d_vs_orig: dict[str, Any] = {}
                    d_vs_knn: dict[str, Any] = {}
                    for met in METRICS_PRIMARY:
                        r_o = cluster_paired_bootstrap(
                            {cid: doc_pc[cid][met] for cid in d_grp},
                            {cid: d_orig_pc[cid][met] for cid in d_grp},
                            d_grp,
                            n_boot=N_BOOT,
                            seed=BOOT_SEED,
                        )
                        r_k = cluster_paired_bootstrap(
                            {cid: doc_pc[cid][met] for cid in d_grp},
                            {cid: d_knn_pc[cid][met] for cid in d_grp},
                            d_grp,
                            n_boot=N_BOOT,
                            seed=BOOT_SEED,
                        )
                        d_vs_orig[met] = r_o
                        d_vs_knn[met] = r_k
                        doc_p_vs_orig[doc][met][tk] = r_o["p_value"]
                        doc_p_vs_knn[doc][met][tk] = r_k["p_value"]

                    per_doc_block[doc] = {
                        "n_cases": n_c,
                        "metrics": d_summary,
                        "vs_orig": d_vs_orig,
                        "vs_knn_k10": d_vs_knn,
                        "filter_stats": {
                            "mean_input_len": d_in / float(n_c),
                            "mean_kept_len": d_kept / float(n_c),
                            "mean_final_len": d_fin / float(n_c),
                            "mean_deleted": d_del / float(n_c),
                            "total_deleted": d_del,
                            "deleted_fp": d_fp,
                            "deleted_tp": d_tp,
                            "filter_precision_fp_rate": d_fp / float(d_del) if d_del > 0 else 1.0,
                            "deleted_tp_rate": d_tp / float(d_del) if d_del > 0 else 0.0,
                            "deleted_noncore_total": d_nc_del,
                            "deleted_noncore_fp": d_nc_fp,
                            "deleted_noncore_tp": d_nc_tp,
                            "noncore_filter_precision": d_nc_fp / float(d_nc_del) if d_nc_del > 0 else 1.0,
                            "mean_backfilled": d_bf / float(n_c),
                            "backfilled_tp": d_bf_tp,
                            "backfilled_fp": d_bf_fp,
                            "backfill_precision_tp_rate": d_bf_tp / float(d_bf) if d_bf > 0 else 0.0,
                        },
                    }

                # Pooled (identical to 3-doctor macro mean since n=100/doc) bootstrap & paired tests
                pooled_summary = _bootstrap_summary(pooled_pc, pooled_groups, ALL_METRICS)
                vs_orig: dict[str, Any] = {}
                vs_knn: dict[str, Any] = {}
                for met in METRICS_PRIMARY:
                    r_o = cluster_paired_bootstrap(
                        {cid: pooled_pc[cid][met] for cid in pooled_groups},
                        {cid: orig_pooled_pc[cid][met] for cid in pooled_groups},
                        pooled_groups,
                        n_boot=N_BOOT,
                        seed=BOOT_SEED,
                    )
                    r_k = cluster_paired_bootstrap(
                        {cid: pooled_pc[cid][met] for cid in pooled_groups},
                        {cid: knn_per_case[cid][met] for cid in pooled_groups},
                        pooled_groups,
                        n_boot=N_BOOT,
                        seed=BOOT_SEED,
                    )
                    vs_orig[met] = r_o
                    vs_knn[met] = r_k
                    p_vs_orig_by_metric[met][tk] = r_o["p_value"]
                    p_vs_knn_by_metric[met][tk] = r_k["p_value"]

                # Gap recovery ratio vs knn_k10: (filtered - orig) / (knn_k10 - orig)
                gap_recovery: dict[str, Any] = {}
                for met in ("f1@15", "noncore_p@15", "noncore_r@15", "noncore_f1@15", "p@5"):
                    v_orig = float(np.mean([orig_pooled_pc[cid][met] for cid in pooled_groups]))
                    v_knn = float(np.mean([knn_per_case[cid][met] for cid in pooled_groups]))
                    v_filt = pooled_summary[met]["mean"]
                    initial_gap = v_knn - v_orig
                    gain = v_filt - v_orig
                    recovery_frac = (gain / initial_gap) if abs(initial_gap) > 1e-12 else 0.0
                    remaining_gap = v_knn - v_filt
                    gap_recovery[met] = {
                        "orig": v_orig,
                        "filtered": v_filt,
                        "knn_k10": v_knn,
                        "gain_vs_orig": gain,
                        "initial_gap_knn_minus_orig": initial_gap,
                        "remaining_gap_knn_minus_filtered": remaining_gap,
                        "gap_recovered_frac": recovery_frac,
                    }

                mode_out[tk] = {
                    "tau": tau,
                    "macro": pooled_summary,
                    "vs_orig": vs_orig,
                    "vs_knn_k10": vs_knn,
                    "gap_recovery": gap_recovery,
                    "filter_stats": {
                        "mean_input_len": tot_input_len / float(tot_cases),
                        "mean_kept_len": tot_kept_len / float(tot_cases),
                        "mean_final_len": tot_final_len / float(tot_cases),
                        "mean_deleted": tot_deleted / float(tot_cases),
                        "total_deleted": tot_deleted,
                        "deleted_fp": tot_del_fp,
                        "deleted_tp": tot_del_tp,
                        "filter_precision_fp_rate": tot_del_fp / float(tot_deleted) if tot_deleted > 0 else 1.0,
                        "deleted_tp_rate": tot_del_tp / float(tot_deleted) if tot_deleted > 0 else 0.0,
                        "deleted_noncore_total": tot_del_nc,
                        "deleted_noncore_fp": tot_del_nc_fp,
                        "deleted_noncore_tp": tot_del_nc_tp,
                        "noncore_filter_precision": tot_del_nc_fp / float(tot_del_nc) if tot_del_nc > 0 else 1.0,
                        "mean_backfilled": tot_backfilled / float(tot_cases),
                        "backfilled_tp": tot_bf_tp,
                        "backfilled_fp": tot_bf_fp,
                        "backfill_precision_tp_rate": tot_bf_tp / float(tot_backfilled) if tot_backfilled > 0 else 0.0,
                    },
                    "per_doctor": per_doc_block,
                }

            # Apply Holm-Bonferroni across the 4 thresholds within each (method, mode, metric)
            for met in METRICS_PRIMARY:
                adj_o = holm_bonferroni(p_vs_orig_by_metric[met])
                adj_k = holm_bonferroni(p_vs_knn_by_metric[met])
                for tk in adj_o:
                    mode_out[tk]["vs_orig"][met]["p_holm"] = adj_o[tk]
                    mode_out[tk]["vs_knn_k10"][met]["p_holm"] = adj_k[tk]
                for doc in P1_DOCTORS:
                    d_adj_o = holm_bonferroni(doc_p_vs_orig[doc][met])
                    d_adj_k = holm_bonferroni(doc_p_vs_knn[doc][met])
                    for tk in d_adj_o:
                        mode_out[tk]["per_doctor"][doc]["vs_orig"][met]["p_holm"] = d_adj_o[tk]
                        mode_out[tk]["per_doctor"][doc]["vs_knn_k10"][met]["p_holm"] = d_adj_k[tk]

            m_out[mode] = mode_out

        # Also apply joint 8-way Holm across (mode x tau) per (method, metric) as p_holm_8way
        for met in METRICS_PRIMARY:
            joint_o: dict[str, float] = {}
            joint_k: dict[str, float] = {}
            for mode in MODES:
                for tau in TAUS:
                    tk = _tau_key(tau)
                    joint_o[f"{mode}|{tk}"] = m_out[mode][tk]["vs_orig"][met]["p_value"]
                    joint_k[f"{mode}|{tk}"] = m_out[mode][tk]["vs_knn_k10"][met]["p_value"]
            adj_jo = holm_bonferroni(joint_o)
            adj_jk = holm_bonferroni(joint_k)
            for mode in MODES:
                for tau in TAUS:
                    tk = _tau_key(tau)
                    m_out[mode][tk]["vs_orig"][met]["p_holm_8way"] = adj_jo[f"{mode}|{tk}"]
                    m_out[mode][tk]["vs_knn_k10"][met]["p_holm_8way"] = adj_jk[f"{mode}|{tk}"]

        results_by_method[method] = m_out

    return {"vocab_info": vocab_info, "methods": results_by_method}


def main() -> None:
    t0 = time.monotonic()
    run_root = ROOT / "runs" / "p1_full"

    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb" / "herb_aliases.json",
        ptm_herbs_path=ROOT / "data" / "raw" / "PTM" / "data" / "herbs_contains.txt",
    )
    gc_cases, gc_golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    canon_splits = apply_saved_splits(gc_cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    # Strict guard: NEVER read test split!
    canon_train = canon_splits["train"]
    canon_val = canon_splits["val"]
    assert all(c.split == "train" for c in canon_train)
    assert all(c.split == "val" for c in canon_val)

    manifest = json.loads((ROOT / "data" / "gancao_emr_rskill" / "p1_single_doctor_splits.json").read_text(encoding="utf-8"))
    train_by_id = {c.case_id: c for c in canon_train}
    val_by_id = {c.case_id: c for c in canon_val}

    train500_by_doc = {
        d: [train_by_id[cid] for cid in manifest["doctors"][d]["train_case_ids"][:500]] for d in P1_DOCTORS
    }
    val_by_doc = {
        d: [val_by_id[cid] for cid in manifest["doctors"][d]["val_case_ids"]] for d in P1_DOCTORS
    }

    # Build doctor vocab prevalences (primary: train[:500]; sensitivity: full canonical train ~1,800)
    # and fixed evaluation core sets (0.30, 0.40, 0.50 on canonical train, matching P1/P2 100%)
    prev500_by_doc: dict[str, dict[str, float]] = {}
    n500_by_doc: dict[str, int] = {}
    prev_full_by_doc: dict[str, dict[str, float]] = {}
    n_full_by_doc: dict[str, int] = {}
    core_by_doc: dict[str, dict[str, set[str]]] = {}

    preds_by_method: dict[str, dict[str, dict[str, Prediction]]] = {m: {} for m in METHODS}
    knn_preds_by_doc: dict[str, dict[str, Prediction]] = {}

    pooled_groups: dict[str, str] = {}
    doc_groups: dict[str, dict[str, str]] = {}

    for doc in P1_DOCTORS:
        tr500 = train500_by_doc[doc]
        tr_full = [c for c in canon_train if c.doctor_id == doc]
        va = val_by_doc[doc]
        assert len(tr500) == 500 and len(va) == 100

        _, prev500 = compute_core_herbs([gc_golds[c.case_id].herbs for c in tr500], threshold=0.40)
        _, prev_full = compute_core_herbs([gc_golds[c.case_id].herbs for c in tr_full], threshold=0.40)
        prev500_by_doc[doc] = prev500
        n500_by_doc[doc] = len(tr500)
        prev_full_by_doc[doc] = prev_full
        n_full_by_doc[doc] = len(tr_full)

        full_hlists = [gc_golds[c.case_id].herbs for c in tr_full]
        core_by_doc[doc] = {
            f"{thr:.2f}": compute_core_herbs(full_hlists, threshold=thr)[0]
            for thr in (0.30, 0.40, 0.50)
        }

        doc_groups[doc] = {c.case_id: c.text_key for c in va}
        for c in va:
            pooled_groups[f"{doc}:{c.case_id}"] = f"{doc}:{c.text_key}"

        for m in METHODS:
            preds_by_method[m][doc] = _load_preds(_pred_path(run_root, doc, m, 500))
            assert len(preds_by_method[m][doc]) == len(va), f"Incomplete preds for {doc}/{m}"
        knn_preds_by_doc[doc] = _load_preds(_pred_path(run_root, doc, "knn_k10", 500))
        assert len(knn_preds_by_doc[doc]) == len(va), f"Incomplete preds for {doc}/knn_k10"

    # Compute exact unfiltered baseline metrics (3 methods + knn_k10 + global_freq for reference)
    orig_per_case_by_method: dict[str, dict[str, dict[str, float]]] = {}
    baselines_summary: dict[str, Any] = {}

    knn_per_case: dict[str, dict[str, float]] = {}
    knn_per_doc_summary: dict[str, Any] = {}
    for doc in P1_DOCTORS:
        va = val_by_doc[doc]
        d_pc = {}
        for c in va:
            pr = knn_preds_by_doc[doc][c.case_id]
            row = _score_herbs(pr.herbs if pr.ok else [], gc_golds[c.case_id].herbs, core_by_doc[doc])
            d_pc[c.case_id] = row
            knn_per_case[f"{doc}:{c.case_id}"] = row
        knn_per_doc_summary[doc] = {
            "metrics": _bootstrap_summary(d_pc, doc_groups[doc], ALL_METRICS),
            "mean_pred_len": float(np.mean([len(_dedup(knn_preds_by_doc[doc][c.case_id].herbs)) for c in va])),
        }
    baselines_summary["knn_k10"] = {
        "macro": _bootstrap_summary(knn_per_case, pooled_groups, ALL_METRICS),
        "per_doctor": knn_per_doc_summary,
    }

    for m in METHODS:
        m_pc: dict[str, dict[str, float]] = {}
        d_sum: dict[str, Any] = {}
        all_lens = []
        for doc in P1_DOCTORS:
            va = val_by_doc[doc]
            d_pc = {}
            d_lens = []
            for c in va:
                pr = preds_by_method[m][doc][c.case_id]
                hl = _dedup(pr.herbs) if pr.ok else []
                d_lens.append(len(hl))
                all_lens.append(len(hl))
                row = _score_herbs(hl, gc_golds[c.case_id].herbs, core_by_doc[doc])
                d_pc[c.case_id] = row
                m_pc[f"{doc}:{c.case_id}"] = row
            d_vs_knn = {
                met: cluster_paired_bootstrap(
                    {cid: d_pc[cid][met] for cid in doc_groups[doc]},
                    {cid: knn_per_case[f"{doc}:{cid}"][met] for cid in doc_groups[doc]},
                    doc_groups[doc],
                    n_boot=N_BOOT,
                    seed=BOOT_SEED,
                )
                for met in METRICS_PRIMARY
            }
            d_sum[doc] = {
                "metrics": _bootstrap_summary(d_pc, doc_groups[doc], ALL_METRICS),
                "vs_knn_k10": d_vs_knn,
                "mean_full_pred_len": float(np.mean(d_lens)),
            }
        orig_per_case_by_method[m] = m_pc
        m_vs_knn = {
            met: cluster_paired_bootstrap(
                {cid: m_pc[cid][met] for cid in pooled_groups},
                {cid: knn_per_case[cid][met] for cid in pooled_groups},
                pooled_groups,
                n_boot=N_BOOT,
                seed=BOOT_SEED,
            )
            for met in METRICS_PRIMARY
        }
        baselines_summary[m] = {
            "macro": _bootstrap_summary(m_pc, pooled_groups, ALL_METRICS),
            "vs_knn_k10": m_vs_knn,
            "mean_full_pred_len": float(np.mean(all_lens)),
            "per_doctor": d_sum,
        }

    print("[A6] Evaluating PRIMARY regime: train[:500] vocab, Top-15 input filter...", flush=True)
    primary_top15 = _evaluate_vocab_regime(
        "train500",
        vocab_prev_by_doc=prev500_by_doc,
        vocab_n_by_doc=n500_by_doc,
        val_by_doc=val_by_doc,
        golds=gc_golds,
        core_by_doc=core_by_doc,
        preds_by_method=preds_by_method,
        knn_preds_by_doc=knn_preds_by_doc,
        orig_per_case_by_method=orig_per_case_by_method,
        knn_per_case=knn_per_case,
        pooled_groups=pooled_groups,
        doc_groups=doc_groups,
        scope="top15",
    )

    print("[A6] Evaluating CONTROL scope: train[:500] vocab, Full-list-then-Top-15 filter...", flush=True)
    control_full_list = _evaluate_vocab_regime(
        "train500",
        vocab_prev_by_doc=prev500_by_doc,
        vocab_n_by_doc=n500_by_doc,
        val_by_doc=val_by_doc,
        golds=gc_golds,
        core_by_doc=core_by_doc,
        preds_by_method=preds_by_method,
        knn_preds_by_doc=knn_preds_by_doc,
        orig_per_case_by_method=orig_per_case_by_method,
        knn_per_case=knn_per_case,
        pooled_groups=pooled_groups,
        doc_groups=doc_groups,
        scope="full_then_top15",
    )

    print("[A6] Evaluating SENSITIVITY regime: full canonical train (~1,800) vocab, Top-15 input filter...", flush=True)
    sensitivity_full_train = _evaluate_vocab_regime(
        "canonical_train_full",
        vocab_prev_by_doc=prev_full_by_doc,
        vocab_n_by_doc=n_full_by_doc,
        val_by_doc=val_by_doc,
        golds=gc_golds,
        core_by_doc=core_by_doc,
        preds_by_method=preds_by_method,
        knn_preds_by_doc=knn_preds_by_doc,
        orig_per_case_by_method=orig_per_case_by_method,
        knn_per_case=knn_per_case,
        pooled_groups=pooled_groups,
        doc_groups=doc_groups,
        scope="top15",
    )

    # Identify exact Doctor-Vocab-Filter Baseline targets (best tau per method & mode by NonCore_F1@15 and F1@15)
    best_baselines: dict[str, Any] = {}
    for mode in MODES:
        best_overall_nc = None
        best_overall_f1 = None
        by_m: dict[str, Any] = {}
        for m in METHODS:
            cands = primary_top15["methods"][m][mode]
            best_tk_nc = max(cands.keys(), key=lambda tk: cands[tk]["macro"]["noncore_f1@15"]["mean"])
            best_tk_f1 = max(cands.keys(), key=lambda tk: cands[tk]["macro"]["f1@15"]["mean"])
            by_m[m] = {
                "best_by_noncore_f1": {
                    "tau_key": best_tk_nc,
                    "noncore_f1@15": cands[best_tk_nc]["macro"]["noncore_f1@15"]["mean"],
                    "noncore_p@15": cands[best_tk_nc]["macro"]["noncore_p@15"]["mean"],
                    "noncore_r@15": cands[best_tk_nc]["macro"]["noncore_r@15"]["mean"],
                    "f1@15": cands[best_tk_nc]["macro"]["f1@15"]["mean"],
                    "p@5": cands[best_tk_nc]["macro"]["p@5"]["mean"],
                    "gap_recovered_noncore_p": cands[best_tk_nc]["gap_recovery"]["noncore_p@15"]["gap_recovered_frac"],
                    "gap_recovered_noncore_f1": cands[best_tk_nc]["gap_recovery"]["noncore_f1@15"]["gap_recovered_frac"],
                },
                "best_by_f1_15": {
                    "tau_key": best_tk_f1,
                    "f1@15": cands[best_tk_f1]["macro"]["f1@15"]["mean"],
                    "noncore_f1@15": cands[best_tk_f1]["macro"]["noncore_f1@15"]["mean"],
                    "noncore_p@15": cands[best_tk_f1]["macro"]["noncore_p@15"]["mean"],
                    "p@5": cands[best_tk_f1]["macro"]["p@5"]["mean"],
                },
            }
            for tk, blk in cands.items():
                nc_val = blk["macro"]["noncore_f1@15"]["mean"]
                f1_val = blk["macro"]["f1@15"]["mean"]
                if best_overall_nc is None or nc_val > best_overall_nc["noncore_f1@15"]:
                    best_overall_nc = {
                        "method": m,
                        "mode": mode,
                        "tau_key": tk,
                        "noncore_f1@15": nc_val,
                        "noncore_p@15": blk["macro"]["noncore_p@15"]["mean"],
                        "noncore_r@15": blk["macro"]["noncore_r@15"]["mean"],
                        "f1@15": f1_val,
                        "p@5": blk["macro"]["p@5"]["mean"],
                    }
                if best_overall_f1 is None or f1_val > best_overall_f1["f1@15"]:
                    best_overall_f1 = {
                        "method": m,
                        "mode": mode,
                        "tau_key": tk,
                        "f1@15": f1_val,
                        "noncore_f1@15": nc_val,
                        "noncore_p@15": blk["macro"]["noncore_p@15"]["mean"],
                        "p@5": blk["macro"]["p@5"]["mean"],
                    }
        best_baselines[mode] = {
            "by_method": by_m,
            "best_overall_by_noncore_f1": best_overall_nc,
            "best_overall_by_f1_15": best_overall_f1,
        }

    payload = {
        "meta": {
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "zero_api": True,
            "test_split_touched": False,
            "doctors": list(P1_DOCTORS),
            "methods": list(METHODS),
            "taus": list(TAUS),
            "tau_keys": [_tau_key(t) for t in TAUS],
            "modes": list(MODES),
            "n_val_per_doc": 100,
            "n_val_total": 300,
            "n_clusters_total": len(set(pooled_groups.values())),
            "n_clusters_per_doc": {d: len(set(doc_groups[d].values())) for d in P1_DOCTORS},
            "n_boot": N_BOOT,
            "boot_seed": BOOT_SEED,
            "wall_sec": round(time.monotonic() - t0, 2),
        },
        "baselines_unfiltered": baselines_summary,
        "primary_train500_top15": primary_top15,
        "control_train500_full_then_top15": control_full_list,
        "sensitivity_canonical_full_train_top15": sensitivity_full_train,
        "doctor_vocab_filter_baseline_targets": best_baselines,
    }

    out_path = run_root / "p2_a6_suppress.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    print(f"[A6 DONE] Saved {out_path} in {payload['meta']['wall_sec']:.1f}s", flush=True)

    # Concise stdout summary
    k_nc_p = baselines_summary["knn_k10"]["macro"]["noncore_p@15"]["mean"] * 100
    k_nc_f1 = baselines_summary["knn_k10"]["macro"]["noncore_f1@15"]["mean"] * 100
    k_f1 = baselines_summary["knn_k10"]["macro"]["f1@15"]["mean"] * 100
    print(f"  [knn_k10@500] F1@15={k_f1:.2f}% | NC_P@15={k_nc_p:.2f}% | NC_F1@15={k_nc_f1:.2f}%", flush=True)
    for m in METHODS:
        bm = baselines_summary[m]["macro"]
        print(
            f"  [ORIG {m:14s}] F1@15={bm['f1@15']['mean']*100:.2f}% | "
            f"NC_P@15={bm['noncore_p@15']['mean']*100:.2f}% | NC_R@15={bm['noncore_r@15']['mean']*100:.2f}% | "
            f"NC_F1@15={bm['noncore_f1@15']['mean']*100:.2f}% | P@5={bm['p@5']['mean']*100:.2f}%",
            flush=True,
        )
        for mode in MODES:
            for tk in [_tau_key(t) for t in TAUS]:
                blk = primary_top15["methods"][m][mode][tk]
                mm = blk["macro"]
                fs = blk["filter_stats"]
                gr = blk["gap_recovery"]
                print(
                    f"    [{mode:21s} tau={tk:4s}] F1@15={mm['f1@15']['mean']*100:5.2f}% | "
                    f"NC_P={mm['noncore_p@15']['mean']*100:5.2f}% (rec {gr['noncore_p@15']['gap_recovered_frac']*100:+5.1f}%) | "
                    f"NC_R={mm['noncore_r@15']['mean']*100:5.2f}% | "
                    f"NC_F1={mm['noncore_f1@15']['mean']*100:5.2f}% (rec {gr['noncore_f1@15']['gap_recovered_frac']*100:+5.1f}%) | "
                    f"del={fs['mean_deleted']:4.2f} (FPprec={fs['filter_precision_fp_rate']*100:5.1f}%)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
