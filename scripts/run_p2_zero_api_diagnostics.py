#!/usr/bin/env python3
"""P2 Zero-API Diagnostic Analyses (A1-A4) & Memory Budget Frontier Charts.

Strictly 0 API calls (never imports or calls any LLM/Judge/HTTP client) and strictly
never touches the frozen 5,000-case `test` split.

Computes:
  - A1: Non-core rationale value (within-doctor TF-IDF kNN k=10, top-20 output)
        across both:
          (1) All 10 doctors canonical train (18,000) -> val (2,000)
          (2) P1 3 doctors (108635 / 124126 / 182) canonical (~1,800 -> 200, n=600)
              AND P1 stream (500 -> 100, n=300), with per-doctor details.
        Reports F1@15 and NonCore P/R/F1@15 (>=40% primary + >=30% & >=50% sensitivity),
        5,000-iter text_key cluster bootstrap 95% CIs, and Holm-Bonferroni p_holm.
  - A2: Memory Budget Frontier (memory_tokens vs NonCore_F1@15) on P1 3 doctors (n=300):
        m in {10, 25, 50, 100, 250, 500} under Random (3 seeds) and TF-IDF k-means
        Prototype selection for kNN (k=10, k=5), overlaid with cached Case-RAG, all
        completed P1 methods (100/250/500), and partial ACE preview (hollow markers).
        Generates 300-DPI PNG + PDF figures:
          - reports/figures/p2_memory_budget_frontier.{png,pdf}
          - reports/figures/p2_memory_budget_per_doctor.{png,pdf}
  - A3: Skill Content Novelty (zero-API H1 proxy): greedy longest-match canonical herb
        extraction over memory snapshots, strict 4-way mutually exclusive partition
        (Core / Doctor-Specific Non-Core / Textbook Non-Core / Other Rare), unique-type
        and mention-weighted distributions, plus coverage of kNN-used & kNN-hit
        doctor-specific non-core herbs.
  - A4: Per-doctor non-core herb miss audit (step=500, n=100 val per doctor):
        Top-20 non-core herbs hit by knn_k10@15 but missed by expel@15, missed by
        case_rag_k5@15, and jointly missed by both, with category attribution breakdown.
"""
from __future__ import annotations

import collections
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.baselines import format_doctor_herb_profile
from rskill.data import HerbNormalizer, apply_saved_splits, load_gancao_emr
from rskill.methods.base import clip_text, estimate_tokens
from rskill.metrics import compute_core_herbs, f1_at_k, noncore_metrics_at_k, precision_at_k
from rskill.schema import CaseGold, CaseInput, MemoryState, Prediction
from rskill.stats import cluster_bootstrap_ci, cluster_paired_bootstrap, holm_bonferroni

P1_DOCTORS: tuple[str, ...] = ("108635", "124126", "182")
CHECKPOINTS: tuple[int, ...] = (100, 250, 500)
BUDGETS: tuple[int, ...] = (10, 25, 50, 100, 250, 500)
RANDOM_SEEDS: tuple[int, ...] = (42, 43, 44)
COMPLETED_EVOLVING: tuple[str, ...] = ("star_rationale", "expel", "hypogenic", "htt")

FILTER_NAMES: tuple[str, ...] = (
    "same_syndrome_overlap",
    "same_syndrome_exact",
    "same_treatment_overlap",
    "same_treatment_exact",
    "same_syn_and_trt_overlap",
    "same_syn_and_trt_exact",
    "same_formula_overlap",
    "same_formula_exact",
)


def _load_preds(path: Path) -> dict[str, Prediction]:
    out: dict[str, Prediction] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        p = Prediction.from_dict(json.loads(ln))
        out[p.case_id] = p
    return out


def _pred_path(run_root: Path, doc: str, method: str, step: int) -> Path:
    if method in ("zero_shot_llm", "oracle_syn_trt", "oracle_syn_trt_formula"):
        return run_root / "preds" / doc / f"{method}_val.jsonl"
    return run_root / "preds" / doc / f"{method}_step{step}_val.jsonl"


def _vote_from_indices(
    row_sims: np.ndarray,
    cand_indices: Sequence[int] | np.ndarray,
    tr_herbs: list[set[str]],
    k: int,
    top_k: int = 20,
) -> list[str]:
    if len(cand_indices) == 0:
        return []
    c_arr = np.asarray(cand_indices, dtype=int)
    c_sims = row_sims[c_arr]
    valid = c_sims >= 0.0
    if not valid.any():
        return []
    c_arr = c_arr[valid]
    c_sims = c_sims[valid]
    top_n = min(k, len(c_arr))
    if top_n < len(c_arr):
        part = np.argpartition(-c_sims, top_n - 1)[:top_n]
        order = part[np.argsort(-c_sims[part], kind="mergesort")]
    else:
        order = np.argsort(-c_sims, kind="mergesort")
    scores: collections.Counter[str] = collections.Counter()
    for pos in order:
        ti = int(c_arr[pos])
        w = max(float(c_sims[pos]), 1e-6)
        for h in tr_herbs[ti]:
            scores[h] += w
    return [h for h, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]]


def _score_pred_row(
    pred_herbs: list[str],
    gold_herbs: Sequence[str],
    core_by_thr: dict[str, set[str]],
) -> dict[str, float]:
    nc40 = noncore_metrics_at_k(pred_herbs, gold_herbs, core_by_thr["0.40"], k=15)
    nc30 = noncore_metrics_at_k(pred_herbs, gold_herbs, core_by_thr["0.30"], k=15)
    nc50 = noncore_metrics_at_k(pred_herbs, gold_herbs, core_by_thr["0.50"], k=15)
    return {
        "p@5": precision_at_k(pred_herbs, gold_herbs, 5),
        "f1@15": f1_at_k(pred_herbs, gold_herbs, 15),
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


def _eval_a1_slice(
    slice_name: str,
    tr_by_doc: dict[str, list[CaseInput]],
    va_by_doc: dict[str, list[CaseInput]],
    core_by_doc: dict[str, dict[str, set[str]]],
    golds: dict[str, CaseGold],
    *,
    k: int = 10,
    top_k: int = 20,
    n_boot: int = 5000,
) -> dict[str, Any]:
    """Evaluate within-doctor kNN(k=10) + rationale filters on a given (train, val) slice."""
    doctors = sorted(va_by_doc.keys())
    group_by_cid: dict[str, str] = {}
    base_k10_rows: dict[str, dict[str, float]] = {}
    base_k5_rows: dict[str, dict[str, float]] = {}
    strict_rows: dict[str, dict[str, dict[str, float]]] = {fn: {} for fn in FILTER_NAMES}
    fb_rows: dict[str, dict[str, dict[str, float]]] = {fn: {} for fn in FILTER_NAMES}
    pool_sizes: dict[str, list[int]] = {fn: [] for fn in FILTER_NAMES}
    per_doc: dict[str, dict[str, Any]] = {}

    for doc in doctors:
        d_tr = tr_by_doc[doc]
        d_va = va_by_doc[doc]
        assert all(c.split != "test" for c in d_tr) and all(c.split != "test" for c in d_va)
        d_cores = core_by_doc[doc]

        vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            sublinear_tf=True,
            min_df=2 if len(d_tr) >= 20 else 1,
            max_features=80000,
        )
        X_tr = vec.fit_transform([c.text for c in d_tr]).astype(np.float32)
        X_va = vec.transform([c.text for c in d_va]).astype(np.float32)
        sim_mat = (X_va @ X_tr.T).toarray()

        tr_cids = [c.case_id for c in d_tr]
        tr_tkeys = [c.text_key for c in d_tr]
        tr_herbs = [set(golds[c.case_id].herbs) for c in d_tr]

        idx_by_syn_exact: dict[tuple[str, ...], list[int]] = collections.defaultdict(list)
        idx_by_trt_exact: dict[tuple[str, ...], list[int]] = collections.defaultdict(list)
        idx_by_frm_exact: dict[tuple[str, ...], list[int]] = collections.defaultdict(list)
        idx_by_st_exact: dict[tuple, list[int]] = collections.defaultdict(list)
        idx_by_syn_item: dict[str, set[int]] = collections.defaultdict(set)
        idx_by_trt_item: dict[str, set[int]] = collections.defaultdict(set)
        idx_by_frm_item: dict[str, set[int]] = collections.defaultdict(set)

        for idx, c in enumerate(d_tr):
            g = golds[c.case_id]
            ks = tuple(sorted(set(g.syndrome)))
            kt = tuple(sorted(set(g.treatment)))
            kf = tuple(sorted(set(g.formula)))
            idx_by_syn_exact[ks].append(idx)
            idx_by_trt_exact[kt].append(idx)
            idx_by_frm_exact[kf].append(idx)
            idx_by_st_exact[(ks, kt)].append(idx)
            for s in ks:
                idx_by_syn_item[s].add(idx)
            for t in kt:
                idx_by_trt_item[t].add(idx)
            for f in kf:
                idx_by_frm_item[f].add(idx)

        all_idx = np.arange(len(d_tr), dtype=int)
        doc_k10: list[dict[str, float]] = []
        doc_k5: list[dict[str, float]] = []
        doc_fb: dict[str, list[dict[str, float]]] = {fn: [] for fn in FILTER_NAMES}
        doc_matched: dict[str, int] = {fn: 0 for fn in FILTER_NAMES}

        for vi, c in enumerate(d_va):
            cid = c.case_id
            group_by_cid[cid] = f"{doc}:{c.text_key}"
            g = golds[cid]

            row_sims = sim_mat[vi].copy()
            # Strict exclusion of self & text_key twins (aligned with KNNVotingBaseline)
            for ti in range(len(d_tr)):
                if tr_cids[ti] == cid or tr_tkeys[ti] == c.text_key:
                    row_sims[ti] = -1.0

            p_k10 = _vote_from_indices(row_sims, all_idx, tr_herbs, k, top_k=top_k)
            r_k10 = _score_pred_row(p_k10, g.herbs, d_cores)
            base_k10_rows[cid] = r_k10
            doc_k10.append(r_k10)

            p_k5 = _vote_from_indices(row_sims, all_idx, tr_herbs, 5, top_k=top_k)
            r_k5 = _score_pred_row(p_k5, g.herbs, d_cores)
            base_k5_rows[cid] = r_k5
            doc_k5.append(r_k5)

            syn_ov = set().union(*(idx_by_syn_item.get(s, set()) for s in g.syndrome)) if g.syndrome else set()
            trt_ov = set().union(*(idx_by_trt_item.get(t, set()) for t in g.treatment)) if g.treatment else set()
            frm_ov = set().union(*(idx_by_frm_item.get(f, set()) for f in g.formula)) if g.formula else set()
            ks = tuple(sorted(set(g.syndrome)))
            kt = tuple(sorted(set(g.treatment)))
            kf = tuple(sorted(set(g.formula)))

            cands_map = {
                "same_syndrome_overlap": sorted(syn_ov),
                "same_syndrome_exact": idx_by_syn_exact.get(ks, []),
                "same_treatment_overlap": sorted(trt_ov),
                "same_treatment_exact": idx_by_trt_exact.get(kt, []),
                "same_syn_and_trt_overlap": sorted(syn_ov & trt_ov),
                "same_syn_and_trt_exact": idx_by_st_exact.get((ks, kt), []),
                "same_formula_overlap": sorted(frm_ov),
                "same_formula_exact": idx_by_frm_exact.get(kf, []),
            }
            for fn, cands in cands_map.items():
                valid_cands = [ti for ti in cands if row_sims[ti] >= 0.0]
                if valid_cands:
                    pf = _vote_from_indices(row_sims, valid_cands, tr_herbs, k, top_k=top_k)
                    rf = _score_pred_row(pf, g.herbs, d_cores)
                    strict_rows[fn][cid] = rf
                    fb_rows[fn][cid] = rf
                    pool_sizes[fn].append(len(valid_cands))
                    doc_fb[fn].append(rf)
                    doc_matched[fn] += 1
                else:
                    fb_rows[fn][cid] = r_k10
                    doc_fb[fn].append(r_k10)

        def _mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
            keys = list(rows[0].keys())
            return {mk: float(np.mean([r[mk] for r in rows])) for mk in keys}

        m_k10 = _mean_dict(doc_k10)
        m_k5 = _mean_dict(doc_k5)
        doc_rec: dict[str, Any] = {
            "doctor_id": doc,
            "n_train": len(d_tr),
            "n_val": len(d_va),
            "core_count_30": len(d_cores["0.30"]),
            "core_count_40": len(d_cores["0.40"]),
            "core_count_50": len(d_cores["0.50"]),
            "knn_k5": m_k5,
            "knn_k10": m_k10,
            "filters": {},
        }
        for fn in FILTER_NAMES:
            mf = _mean_dict(doc_fb[fn])
            doc_rec["filters"][fn] = {
                "coverage": doc_matched[fn] / float(len(d_va)),
                "n_matched": doc_matched[fn],
                "full": mf,
                "delta_f1@15": mf["f1@15"] - m_k10["f1@15"],
                "delta_noncore_f1@15": mf["noncore_f1@15"] - m_k10["noncore_f1@15"],
                "delta_noncore_0.30_f1@15": mf["noncore_0.30_f1@15"] - m_k10["noncore_0.30_f1@15"],
                "delta_noncore_0.50_f1@15": mf["noncore_0.50_f1@15"] - m_k10["noncore_0.50_f1@15"],
                "delta_p@5": mf["p@5"] - m_k10["p@5"],
            }
        per_doc[doc] = doc_rec

    metrics_boot = (
        "p@5",
        "f1@15",
        "noncore_p@15",
        "noncore_r@15",
        "noncore_f1@15",
        "noncore_0.30_f1@15",
        "noncore_0.50_f1@15",
    )

    def _boot_map(rows_map: dict[str, dict[str, float]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for mk in metrics_boot:
            vals = {cid: r[mk] for cid, r in rows_map.items()}
            out[mk] = cluster_bootstrap_ci(vals, group_by_cid, n_boot=n_boot, seed=42)
        return out

    base_k10_boot = _boot_map(base_k10_rows)
    base_k5_boot = _boot_map(base_k5_rows)

    filters_out: dict[str, Any] = {}
    pvals_by_metric: dict[str, dict[str, float]] = {mk: {} for mk in metrics_boot}
    pvals_strict_by_metric: dict[str, dict[str, float]] = {mk: {} for mk in ("f1@15", "noncore_f1@15")}

    for fn in FILTER_NAMES:
        st_map = strict_rows[fn]
        fb_map = fb_rows[fn]
        fb_boot = _boot_map(fb_map)
        st_boot = _boot_map(st_map) if st_map else {}

        delta_full: dict[str, Any] = {}
        for mk in metrics_boot:
            la = {cid: fb_map[cid][mk] for cid in fb_map}
            rb = {cid: base_k10_rows[cid][mk] for cid in fb_map}
            res = cluster_paired_bootstrap(la, rb, group_by_cid, n_boot=n_boot, seed=42)
            delta_full[mk] = res
            pvals_by_metric[mk][fn] = res["p_value"]

        delta_strict: dict[str, Any] = {}
        if st_map:
            for mk in ("f1@15", "noncore_f1@15"):
                la = {cid: st_map[cid][mk] for cid in st_map}
                rb = {cid: base_k10_rows[cid][mk] for cid in st_map}
                res = cluster_paired_bootstrap(la, rb, group_by_cid, n_boot=n_boot, seed=42)
                delta_strict[mk] = res
                pvals_strict_by_metric[mk][fn] = res["p_value"]

        filters_out[fn] = {
            "coverage": len(st_map) / float(len(base_k10_rows)),
            "n_matched": len(st_map),
            "n_total": len(base_k10_rows),
            "mean_cand_pool": float(np.mean(pool_sizes[fn])) if pool_sizes[fn] else 0.0,
            "full": fb_boot,
            "strict": st_boot,
            "delta_full_vs_k10": delta_full,
            "delta_strict_vs_k10": delta_strict,
            "macro_doctor_delta_f1@15": float(np.mean([per_doc[d]["filters"][fn]["delta_f1@15"] for d in doctors])),
            "macro_doctor_delta_noncore_f1@15": float(
                np.mean([per_doc[d]["filters"][fn]["delta_noncore_f1@15"] for d in doctors])
            ),
        }

    for mk in metrics_boot:
        for fn, ap in holm_bonferroni(pvals_by_metric[mk]).items():
            filters_out[fn]["delta_full_vs_k10"][mk]["p_holm"] = ap
    for mk in ("f1@15", "noncore_f1@15"):
        for fn, ap in holm_bonferroni(pvals_strict_by_metric[mk]).items():
            if mk in filters_out[fn]["delta_strict_vs_k10"]:
                filters_out[fn]["delta_strict_vs_k10"][mk]["p_holm"] = ap

    return {
        "slice_name": slice_name,
        "doctors": doctors,
        "n_train_total": sum(len(tr_by_doc[d]) for d in doctors),
        "n_val_total": len(base_k10_rows),
        "k": k,
        "top_k": top_k,
        "knn_k5": base_k5_boot,
        "knn_k10": base_k10_boot,
        "filters": filters_out,
        "per_doctor": per_doc,
    }


def run_a1(
    canon_train: list[CaseInput],
    canon_val: list[CaseInput],
    golds: dict[str, CaseGold],
    manifest: dict[str, Any],
    core_by_doc_all: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    """A1: Non-core rationale value (10-doc canonical + 3-doc canonical + 3-doc P1 stream)."""
    tr_by_doc_all: dict[str, list[CaseInput]] = collections.defaultdict(list)
    va_by_doc_all: dict[str, list[CaseInput]] = collections.defaultdict(list)
    for c in canon_train:
        tr_by_doc_all[c.doctor_id].append(c)
    for c in canon_val:
        va_by_doc_all[c.doctor_id].append(c)

    train_by_id = {c.case_id: c for c in canon_train}
    val_by_id = {c.case_id: c for c in canon_val}

    tr_by_doc_3_canon = {d: tr_by_doc_all[d] for d in P1_DOCTORS}
    va_by_doc_3_canon = {d: va_by_doc_all[d] for d in P1_DOCTORS}

    tr_by_doc_3_p1 = {
        d: [train_by_id[cid] for cid in manifest["doctors"][d]["train_case_ids"][:500]]
        for d in P1_DOCTORS
    }
    va_by_doc_3_p1 = {
        d: [val_by_id[cid] for cid in manifest["doctors"][d]["val_case_ids"]]
        for d in P1_DOCTORS
    }

    print("[A1] Running 10-doctor canonical train (18,000) -> val (2,000)...", flush=True)
    res_10doc = _eval_a1_slice("all_10_doctors_canonical", tr_by_doc_all, va_by_doc_all, core_by_doc_all, golds)

    print("[A1] Running 3-doctor canonical (~1,800 -> 200, n=600)...", flush=True)
    res_3doc_canon = _eval_a1_slice("p1_3_doctors_canonical", tr_by_doc_3_canon, va_by_doc_3_canon, core_by_doc_all, golds)

    print("[A1] Running 3-doctor P1 stream (500 -> 100, n=300)...", flush=True)
    res_3doc_p1 = _eval_a1_slice("p1_3_doctors_stream500", tr_by_doc_3_p1, va_by_doc_3_p1, core_by_doc_all, golds)

    return {
        "all_10_doctors_canonical": res_10doc,
        "p1_3_doctors_canonical": res_3doc_canon,
        "p1_3_doctors_stream500": res_3doc_p1,
    }


def _cases_memory_tokens(cases: Sequence[CaseInput], golds: dict[str, CaseGold], *, clipped: bool = False) -> int:
    total = 0
    for c in cases:
        txt = clip_text(c.text, 320) if clipped else c.text
        herbs_str = "、".join(golds[c.case_id].herbs)
        total += estimate_tokens(f"{txt}\n{herbs_str}")
    return int(total)


def _select_kmeans_prototypes(train_cases: list[CaseInput], m: int) -> list[int]:
    """Select m real training cases closest to KMeans(n_clusters=m) centroids on TF-IDF."""
    n = len(train_cases)
    if m >= n:
        return list(range(n))
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        sublinear_tf=True,
        min_df=2 if n >= 20 else 1,
        max_features=80000,
    )
    X = vec.fit_transform([c.text for c in train_cases])
    km = KMeans(n_clusters=m, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_  # shape (m, d)
    # Squared Euclidean distance on L2-normalized rows: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
    x_norm2 = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    c_norm2 = np.sum(centers * centers, axis=1)
    dots = np.asarray(X @ centers.T)

    selected: list[int] = []
    used: set[int] = set()
    for ci in range(m):
        members = np.where(labels == ci)[0]
        if len(members) > 0:
            dists = x_norm2[members] + c_norm2[ci] - 2.0 * dots[members, ci]
            order = members[np.argsort(dists, kind="mergesort")]
            chosen = None
            for idx in order:
                if int(idx) not in used:
                    chosen = int(idx)
                    break
            if chosen is not None:
                selected.append(chosen)
                used.add(chosen)
                continue
        # Fallback for any degenerate empty cluster: closest unused training point to centroid
        all_dists = x_norm2 + c_norm2[ci] - 2.0 * dots[:, ci]
        for idx in np.argsort(all_dists, kind="mergesort"):
            if int(idx) not in used:
                selected.append(int(idx))
                used.add(int(idx))
                break
    assert len(selected) == m
    return sorted(selected)


def _eval_knn_on_subset(
    sub_train: list[CaseInput],
    val_cases: list[CaseInput],
    golds: dict[str, CaseGold],
    core_by_thr: dict[str, set[str]],
    *,
    ks: tuple[int, ...] = (5, 10),
    top_k: int = 20,
) -> dict[int, dict[str, dict[str, float]]]:
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        sublinear_tf=True,
        min_df=2 if len(sub_train) >= 20 else 1,
        max_features=80000,
    )
    X_tr = vec.fit_transform([c.text for c in sub_train]).astype(np.float32)
    X_va = vec.transform([c.text for c in val_cases]).astype(np.float32)
    sim_mat = (X_va @ X_tr.T).toarray()
    tr_cids = [c.case_id for c in sub_train]
    tr_tkeys = [c.text_key for c in sub_train]
    tr_herbs = [set(golds[c.case_id].herbs) for c in sub_train]
    all_idx = np.arange(len(sub_train), dtype=int)

    out: dict[int, dict[str, dict[str, float]]] = {kv: {} for kv in ks}
    for vi, c in enumerate(val_cases):
        row_sims = sim_mat[vi].copy()
        for ti in range(len(sub_train)):
            if tr_cids[ti] == c.case_id or tr_tkeys[ti] == c.text_key:
                row_sims[ti] = -1.0
        g = golds[c.case_id]
        for kv in ks:
            eff_k = min(kv, len(sub_train))
            pred = _vote_from_indices(row_sims, all_idx, tr_herbs, eff_k, top_k=top_k)
            out[kv][c.case_id] = _score_pred_row(pred, g.herbs, core_by_thr)
    return out


def run_a2(
    run_root: Path,
    train_stream_by_doc: dict[str, list[CaseInput]],
    val_by_doc: dict[str, list[CaseInput]],
    golds: dict[str, CaseGold],
    core_by_doc: dict[str, dict[str, set[str]]],
    interim: dict[str, Any],
) -> dict[str, Any]:
    """A2: Memory Budget Frontier (memory_tokens vs NonCore_F1@15)."""
    print("[A2] Running Memory Budget Frontier (Random 3 seeds + k-means Prototypes)...", flush=True)
    pooled_groups = {
        f"{doc}:{c.case_id}": f"{doc}:{c.text_key}"
        for doc in P1_DOCTORS
        for c in val_by_doc[doc]
    }

    # 1. Random subsetting (3 seeds) & k-means prototypes across BUDGETS
    random_results: dict[str, Any] = {}
    proto_results: dict[str, Any] = {}

    for m in BUDGETS:
        # Random across 3 seeds
        seed_macro_k10_nc: list[float] = []
        seed_macro_k10_f1: list[float] = []
        seed_macro_k5_nc: list[float] = []
        seed_macro_k5_f1: list[float] = []
        seed_tok_full: list[float] = []
        seed_tok_clip: list[float] = []
        per_doc_rand: dict[str, dict[str, list[float]]] = {
            d: {"k10_nc": [], "k10_f1": [], "k5_nc": [], "k5_f1": [], "tok_full": [], "tok_clip": []}
            for d in P1_DOCTORS
        }
        seed42_pooled_k10_nc: dict[str, float] = {}
        seed42_pooled_k10_f1: dict[str, float] = {}
        seed42_pooled_k5_nc: dict[str, float] = {}
        seed42_pooled_k5_f1: dict[str, float] = {}

        for seed in RANDOM_SEEDS:
            rng = np.random.default_rng(seed)
            doc_k10_nc, doc_k10_f1, doc_k5_nc, doc_k5_f1 = [], [], [], []
            doc_tf, doc_tc = [], []
            for doc in P1_DOCTORS:
                tr = train_stream_by_doc[doc]
                va = val_by_doc[doc]
                if m >= len(tr):
                    sub = list(tr)
                else:
                    idxs = sorted(int(i) for i in rng.choice(len(tr), size=m, replace=False))
                    sub = [tr[i] for i in idxs]
                tf = _cases_memory_tokens(sub, golds, clipped=False)
                tc = _cases_memory_tokens(sub, golds, clipped=True)
                res = _eval_knn_on_subset(sub, va, golds, core_by_doc[doc], ks=(5, 10), top_k=20)
                k10_nc = float(np.mean([r["noncore_f1@15"] for r in res[10].values()]))
                k10_f1 = float(np.mean([r["f1@15"] for r in res[10].values()]))
                k5_nc = float(np.mean([r["noncore_f1@15"] for r in res[5].values()]))
                k5_f1 = float(np.mean([r["f1@15"] for r in res[5].values()]))

                per_doc_rand[doc]["k10_nc"].append(k10_nc)
                per_doc_rand[doc]["k10_f1"].append(k10_f1)
                per_doc_rand[doc]["k5_nc"].append(k5_nc)
                per_doc_rand[doc]["k5_f1"].append(k5_f1)
                per_doc_rand[doc]["tok_full"].append(tf)
                per_doc_rand[doc]["tok_clip"].append(tc)

                doc_k10_nc.append(k10_nc)
                doc_k10_f1.append(k10_f1)
                doc_k5_nc.append(k5_nc)
                doc_k5_f1.append(k5_f1)
                doc_tf.append(tf)
                doc_tc.append(tc)

                if seed == RANDOM_SEEDS[0]:
                    for cid, r in res[10].items():
                        seed42_pooled_k10_nc[f"{doc}:{cid}"] = r["noncore_f1@15"]
                        seed42_pooled_k10_f1[f"{doc}:{cid}"] = r["f1@15"]
                    for cid, r in res[5].items():
                        seed42_pooled_k5_nc[f"{doc}:{cid}"] = r["noncore_f1@15"]
                        seed42_pooled_k5_f1[f"{doc}:{cid}"] = r["f1@15"]

            seed_macro_k10_nc.append(float(np.mean(doc_k10_nc)))
            seed_macro_k10_f1.append(float(np.mean(doc_k10_f1)))
            seed_macro_k5_nc.append(float(np.mean(doc_k5_nc)))
            seed_macro_k5_f1.append(float(np.mean(doc_k5_f1)))
            seed_tok_full.append(float(np.mean(doc_tf)))
            seed_tok_clip.append(float(np.mean(doc_tc)))

        def _seed_stats(vals: list[float]) -> dict[str, float]:
            return {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 and m < 500 else 0.0,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

        random_results[str(m)] = {
            "m": m,
            "seeds": list(RANDOM_SEEDS),
            "tokens_full_mean": float(np.mean(seed_tok_full)),
            "tokens_clipped_mean": float(np.mean(seed_tok_clip)),
            "knn_k10_noncore_f1@15": _seed_stats(seed_macro_k10_nc),
            "knn_k10_noncore_f1@15_ci95_seed42": cluster_bootstrap_ci(seed42_pooled_k10_nc, pooled_groups, n_boot=5000, seed=42)["ci95"],
            "knn_k10_f1@15": _seed_stats(seed_macro_k10_f1),
            "knn_k10_f1@15_ci95_seed42": cluster_bootstrap_ci(seed42_pooled_k10_f1, pooled_groups, n_boot=5000, seed=42)["ci95"],
            "knn_k5_noncore_f1@15": _seed_stats(seed_macro_k5_nc),
            "knn_k5_noncore_f1@15_ci95_seed42": cluster_bootstrap_ci(seed42_pooled_k5_nc, pooled_groups, n_boot=5000, seed=42)["ci95"],
            "knn_k5_f1@15": _seed_stats(seed_macro_k5_f1),
            "knn_k5_f1@15_ci95_seed42": cluster_bootstrap_ci(seed42_pooled_k5_f1, pooled_groups, n_boot=5000, seed=42)["ci95"],
            "per_doctor": {
                doc: {
                    "tokens_full_mean": float(np.mean(per_doc_rand[doc]["tok_full"])),
                    "tokens_clipped_mean": float(np.mean(per_doc_rand[doc]["tok_clip"])),
                    "knn_k10_noncore_f1@15": _seed_stats(per_doc_rand[doc]["k10_nc"]),
                    "knn_k10_f1@15": _seed_stats(per_doc_rand[doc]["k10_f1"]),
                    "knn_k5_noncore_f1@15": _seed_stats(per_doc_rand[doc]["k5_nc"]),
                    "knn_k5_f1@15": _seed_stats(per_doc_rand[doc]["k5_f1"]),
                }
                for doc in P1_DOCTORS
            },
        }

        # K-means Prototypes
        p_pooled_k10_nc: dict[str, float] = {}
        p_pooled_k10_f1: dict[str, float] = {}
        p_pooled_k5_nc: dict[str, float] = {}
        p_pooled_k5_f1: dict[str, float] = {}
        p_per_doc: dict[str, Any] = {}
        p_tf_list, p_tc_list = [], []

        for doc in P1_DOCTORS:
            tr = train_stream_by_doc[doc]
            va = val_by_doc[doc]
            idxs = _select_kmeans_prototypes(tr, m)
            sub = [tr[i] for i in idxs]
            tf = _cases_memory_tokens(sub, golds, clipped=False)
            tc = _cases_memory_tokens(sub, golds, clipped=True)
            p_tf_list.append(tf)
            p_tc_list.append(tc)
            res = _eval_knn_on_subset(sub, va, golds, core_by_doc[doc], ks=(5, 10), top_k=20)
            for cid, r in res[10].items():
                p_pooled_k10_nc[f"{doc}:{cid}"] = r["noncore_f1@15"]
                p_pooled_k10_f1[f"{doc}:{cid}"] = r["f1@15"]
            for cid, r in res[5].items():
                p_pooled_k5_nc[f"{doc}:{cid}"] = r["noncore_f1@15"]
                p_pooled_k5_f1[f"{doc}:{cid}"] = r["f1@15"]
            p_per_doc[doc] = {
                "tokens_full": tf,
                "tokens_clipped": tc,
                "knn_k10_noncore_f1@15": float(np.mean([r["noncore_f1@15"] for r in res[10].values()])),
                "knn_k10_f1@15": float(np.mean([r["f1@15"] for r in res[10].values()])),
                "knn_k5_noncore_f1@15": float(np.mean([r["noncore_f1@15"] for r in res[5].values()])),
                "knn_k5_f1@15": float(np.mean([r["f1@15"] for r in res[5].values()])),
            }

        proto_results[str(m)] = {
            "m": m,
            "tokens_full_mean": float(np.mean(p_tf_list)),
            "tokens_clipped_mean": float(np.mean(p_tc_list)),
            "knn_k10_noncore_f1@15": cluster_bootstrap_ci(p_pooled_k10_nc, pooled_groups, n_boot=5000, seed=42),
            "knn_k10_f1@15": cluster_bootstrap_ci(p_pooled_k10_f1, pooled_groups, n_boot=5000, seed=42),
            "knn_k5_noncore_f1@15": cluster_bootstrap_ci(p_pooled_k5_nc, pooled_groups, n_boot=5000, seed=42),
            "knn_k5_f1@15": cluster_bootstrap_ci(p_pooled_k5_f1, pooled_groups, n_boot=5000, seed=42),
            "per_doctor": p_per_doc,
        }
        print(
            f"  m={m:3d} | tok_full={np.mean(seed_tok_full):7.0f} | "
            f"Rand k10 NC={np.mean(seed_macro_k10_nc)*100:5.2f}%±{random_results[str(m)]['knn_k10_noncore_f1@15']['std']*100:4.2f}% | "
            f"Proto k10 NC={proto_results[str(m)]['knn_k10_noncore_f1@15']['mean']*100:5.2f}%",
            flush=True,
        )

    # 2. Memory token accounting for ALL completed methods + reference baselines + partial ACE
    # Compute prefix train[:step] raw & clipped tokens + profile tokens per doctor
    prefix_tokens: dict[str, dict[int, dict[str, int]]] = {d: {} for d in P1_DOCTORS}
    for doc in P1_DOCTORS:
        tr = train_stream_by_doc[doc]
        for step in CHECKPOINTS:
            sub = tr[:step]
            mem = MemoryState()
            for c in sub:
                mem.add(c, golds[c.case_id], include_rationale=False)
            prof_txt = format_doctor_herb_profile(mem, top_n=30)
            # global_freq top-20 list tokens
            cnt = collections.Counter()
            for c in sub:
                cnt.update(set(golds[c.case_id].herbs))
            gf_top20 = [h for h, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:20]]
            prefix_tokens[doc][step] = {
                "raw_full": _cases_memory_tokens(sub, golds, clipped=False),
                "raw_clipped": _cases_memory_tokens(sub, golds, clipped=True),
                "profile_top30": estimate_tokens(prof_txt),
                "global_freq_top20": estimate_tokens("、".join(gf_top20)),
            }

    method_points: dict[str, dict[str, Any]] = {}
    all_plot_methods = (
        "zero_shot_llm",
        "global_freq",
        "zero_shot_profile",
        "case_rag_k5",
        "case_rag_k5_profile",
        "case_rag_k10",
        "knn_k5",
        "knn_k10",
        "hypogenic",
        "htt",
        "star_rationale",
        "expel",
    )

    for m in all_plot_methods:
        method_points[m] = {}
        for step in CHECKPOINTS:
            per_doc_pts: dict[str, Any] = {}
            for doc in P1_DOCTORS:
                ds = interim["per_doctor_summary"][doc][str(step)][m]
                nc = float(ds["noncore_f1@15"])
                f1 = float(ds["f1@15"])
                pt_info = prefix_tokens[doc][step]
                aux: dict[str, Any] = {}
                if m == "zero_shot_llm":
                    tok = 0
                elif m == "global_freq":
                    tok = pt_info["global_freq_top20"]
                elif m == "zero_shot_profile":
                    tok = pt_info["profile_top30"]
                elif m in ("case_rag_k5", "case_rag_k10", "knn_k5", "knn_k10"):
                    tok = pt_info["raw_full"]
                    aux["tokens_clipped"] = pt_info["raw_clipped"]
                elif m == "case_rag_k5_profile":
                    tok = pt_info["raw_full"] + pt_info["profile_top30"]
                    aux["tokens_clipped"] = pt_info["raw_clipped"] + pt_info["profile_top30"]
                elif m in ("hypogenic", "htt"):
                    snap = json.loads((run_root / "snapshots" / doc / m / f"step_{step}.json").read_text(encoding="utf-8"))
                    tok = int(snap["est_tokens"])
                    aux["entry_count"] = int(snap["entry_count"])
                elif m == "star_rationale":
                    snap = json.loads((run_root / "snapshots" / doc / m / f"step_{step}.json").read_text(encoding="utf-8"))
                    tok_snap = int(snap["est_tokens"])
                    # Also compute total stored tokens including original case texts in state['examples']
                    tok_with_cases = tok_snap + sum(estimate_tokens(ex.get("text", "")) for ex in snap["state"]["examples"])
                    tok = tok_snap
                    aux["tokens_with_raw_case_texts"] = tok_with_cases
                    aux["entry_count"] = int(snap["entry_count"])
                elif m == "expel":
                    snap = json.loads((run_root / "snapshots" / doc / m / f"step_{step}.json").read_text(encoding="utf-8"))
                    tok_ins = int(snap["est_tokens"])
                    tok_pool = pt_info["raw_full"]
                    tok = tok_ins + tok_pool  # True total memory stored by ExpeL (insights + case pool)
                    aux["insights_only_tokens"] = tok_ins
                    aux["case_pool_tokens_full"] = tok_pool
                    aux["case_pool_tokens_clipped"] = pt_info["raw_clipped"]
                    aux["entry_count"] = int(snap["entry_count"])
                else:
                    tok = 0

                per_doc_pts[doc] = {
                    "memory_tokens": tok,
                    "noncore_f1@15": nc,
                    "f1@15": f1,
                    **aux,
                }

            macro_nc = float(interim["macro_3doc_summary"][str(step)][m]["noncore_f1@15"])
            macro_f1 = float(interim["macro_3doc_summary"][str(step)][m]["f1@15"])
            macro_tok = float(np.mean([per_doc_pts[d]["memory_tokens"] for d in P1_DOCTORS]))
            extra_macro: dict[str, Any] = {}
            if m == "expel":
                extra_macro["insights_only_tokens_mean"] = float(
                    np.mean([per_doc_pts[d]["insights_only_tokens"] for d in P1_DOCTORS])
                )
                extra_macro["case_pool_tokens_full_mean"] = float(
                    np.mean([per_doc_pts[d]["case_pool_tokens_full"] for d in P1_DOCTORS])
                )
            if m == "star_rationale":
                extra_macro["tokens_with_raw_case_texts_mean"] = float(
                    np.mean([per_doc_pts[d]["tokens_with_raw_case_texts"] for d in P1_DOCTORS])
                )
            if "tokens_clipped" in per_doc_pts[P1_DOCTORS[0]]:
                extra_macro["tokens_clipped_mean"] = float(
                    np.mean([per_doc_pts[d]["tokens_clipped"] for d in P1_DOCTORS])
                )

            method_points[m][str(step)] = {
                "memory_tokens_mean": macro_tok,
                "noncore_f1@15": macro_nc,
                "f1@15": macro_f1,
                **extra_macro,
                "per_doctor": per_doc_pts,
            }

    # Partial ACE preview (step=100 all 3 docs; step=250 108635 & 124126 only)
    ace_preview: dict[str, Any] = {}
    for step in (100, 250):
        avail_docs = [d for d in P1_DOCTORS if str(step) in (interim["ace_partial_eval"].get(d) or {})]
        per_d = {}
        for d in avail_docs:
            snap = json.loads((run_root / "snapshots" / d / "ace" / f"step_{step}.json").read_text(encoding="utf-8"))
            s = interim["ace_partial_eval"][d][str(step)]["summary"]
            per_d[d] = {
                "memory_tokens": int(snap["est_tokens"]),
                "entry_count": int(snap["entry_count"]),
                "noncore_f1@15": float(s["noncore_f1@15"]),
                "f1@15": float(s["f1@15"]),
            }
        if avail_docs:
            ace_preview[str(step)] = {
                "doctors_included": avail_docs,
                "n_doctors": len(avail_docs),
                "memory_tokens_mean": float(np.mean([per_d[d]["memory_tokens"] for d in avail_docs])),
                "noncore_f1@15": float(np.mean([per_d[d]["noncore_f1@15"] for d in avail_docs])),
                "f1@15": float(np.mean([per_d[d]["f1@15"] for d in avail_docs])),
                "per_doctor": per_d,
            }

    return {
        "budgets": list(BUDGETS),
        "random_knn": random_results,
        "prototype_knn": proto_results,
        "methods": method_points,
        "ace_preview": ace_preview,
        "prefix_tokens_by_doctor": {
            d: {str(k): v for k, v in m_d.items()} for d, m_d in prefix_tokens.items()
        },
    }


def _configure_matplotlib_zh() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def _compute_pareto_envelope(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Upper-left Pareto frontier: minimize tokens (x), maximize NonCore_F1@15 (y)."""
    pts = sorted(points, key=lambda p: (p[0], -p[1]))
    front: list[tuple[float, float]] = []
    best_y = -1e9
    for x, y in pts:
        if y > best_y + 1e-9:
            front.append((x, y))
            best_y = y
    return front


def plot_a2_figures(a2: dict[str, Any], fig_dir: Path) -> dict[str, str]:
    """Generate 300-DPI PNG + PDF Memory Budget Frontier charts (macro + per-doctor)."""
    _configure_matplotlib_zh()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: 3-Doctor Macro Average Pareto Frontier ---
    fig, ax = plt.subplots(figsize=(11.5, 6.8))

    # Zero-shot reference horizontal line
    zs_nc = a2["methods"]["zero_shot_llm"]["500"]["noncore_f1@15"] * 100.0
    ax.axhline(zs_nc, color="#7f7f7f", linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)
    ax.text(
        65,
        zs_nc + 0.35,
        f"zero_shot_llm (0 tokens): {zs_nc:.2f}%",
        fontsize=8.5,
        color="#555555",
        va="bottom",
    )

    # kNN curves (Random ± std & k-means Prototype)
    rx = [a2["random_knn"][str(m)]["tokens_full_mean"] for m in BUDGETS]
    ry10 = [a2["random_knn"][str(m)]["knn_k10_noncore_f1@15"]["mean"] * 100.0 for m in BUDGETS]
    rstd10 = [a2["random_knn"][str(m)]["knn_k10_noncore_f1@15"]["std"] * 100.0 for m in BUDGETS]
    ry5 = [a2["random_knn"][str(m)]["knn_k5_noncore_f1@15"]["mean"] * 100.0 for m in BUDGETS]
    rstd5 = [a2["random_knn"][str(m)]["knn_k5_noncore_f1@15"]["std"] * 100.0 for m in BUDGETS]

    px = [a2["prototype_knn"][str(m)]["tokens_full_mean"] for m in BUDGETS]
    py10 = [a2["prototype_knn"][str(m)]["knn_k10_noncore_f1@15"]["mean"] * 100.0 for m in BUDGETS]
    py5 = [a2["prototype_knn"][str(m)]["knn_k5_noncore_f1@15"]["mean"] * 100.0 for m in BUDGETS]

    ax.fill_between(
        rx,
        [y - s for y, s in zip(ry10, rstd10)],
        [y + s for y, s in zip(ry10, rstd10)],
        color="#1f77b4",
        alpha=0.14,
        zorder=2,
    )
    ax.plot(rx, ry10, color="#1f77b4", marker="o", linewidth=2.2, markersize=6.5, label="kNN k=10 (随机抽取 ± std)", zorder=4)
    ax.plot(px, py10, color="#0b3c70", marker="s", linestyle="-.", linewidth=2.0, markersize=6.0, label="kNN k=10 (k-means 原型)", zorder=5)
    ax.plot(rx, ry5, color="#6baed6", marker="^", linestyle=":", linewidth=1.6, markersize=5.5, label="kNN k=5 (随机抽取)", zorder=3)
    ax.plot(px, py5, color="#3182bd", marker="D", linestyle="--", linewidth=1.5, markersize=5.0, alpha=0.85, label="kNN k=5 (k-means 原型)", zorder=3)

    for m_val, xv, yv in zip(BUDGETS, rx, ry10):
        ox, oy = (0, 8)
        if m_val == 50:
            ox, oy = (10, -13)
        elif m_val == 25:
            ox, oy = (18, -4)
        elif m_val == 100:
            ox, oy = (-10, 9)
        ax.annotate(f"m={m_val}", (xv, yv), textcoords="offset points", xytext=(ox, oy), ha="center", fontsize=7.8, color="#1f77b4")

    # Compute & plot upper-left Pareto envelope across all valid points (excluding 0-token & partial ACE)
    pareto_candidates: list[tuple[float, float]] = []
    for x, y in zip(rx, ry10):
        pareto_candidates.append((x, y))
    for x, y in zip(px, py10):
        pareto_candidates.append((x, y))
    for x, y in zip(rx, ry5):
        pareto_candidates.append((x, y))
    for x, y in zip(px, py5):
        pareto_candidates.append((x, y))
    for mname in ("global_freq", "zero_shot_profile", "hypogenic", "htt", "star_rationale", "expel", "case_rag_k5", "case_rag_k10", "case_rag_k5_profile"):
        for step in CHECKPOINTS:
            pt = a2["methods"][mname][str(step)]
            if pt["memory_tokens_mean"] > 0:
                pareto_candidates.append((pt["memory_tokens_mean"], pt["noncore_f1@15"] * 100.0))
    front = _compute_pareto_envelope(pareto_candidates)
    ax.plot(
        [p[0] for p in front],
        [p[1] for p in front],
        color="#2ca02c",
        linestyle="-",
        linewidth=3.5,
        alpha=0.28,
        label="帕累托前沿包络线 (Pareto Frontier)",
        zorder=2,
    )

    # Plot reference baselines & evolving methods trajectories (100 -> 250 -> 500)
    traj_specs = [
        ("global_freq", "#8c564b", "v", "global_freq (Top-20)", 5.5),
        ("zero_shot_profile", "#bcbd22", "P", "zero_shot_profile (Top-30)", 6.5),
        ("hypogenic", "#e377c2", "X", "HypoGeniC (纯假设库)", 7.0),
        ("htt", "#9467bd", "p", "HtT (纯规则库)", 7.0),
        ("case_rag_k5", "#ff7f0e", "o", "Case-RAG k=5 (缓存)", 6.8),
        ("case_rag_k10", "#d62728", "^", "Case-RAG k=10 (缓存)", 6.8),
        ("case_rag_k5_profile", "#ff9896", "v", "Case-RAG k=5+Profile (先验中毒)", 6.2),
        ("star_rationale", "#17becf", "d", "STaR-Rationale (推理库)", 6.8),
        ("expel", "#2ca02c", "*", "ExpeL (总记忆: Insights+病例池)", 11.0),
    ]
    for mname, col, mk, lbl, ms in traj_specs:
        xs = [a2["methods"][mname][str(st)]["memory_tokens_mean"] for st in CHECKPOINTS]
        ys = [a2["methods"][mname][str(st)]["noncore_f1@15"] * 100.0 for st in CHECKPOINTS]
        ax.plot(xs, ys, color=col, marker=mk, linewidth=1.8, markersize=ms, label=lbl, zorder=6)
        # Annotate step 500 endpoint cleanly without overlap
        dx, dy = (8, 4)
        ha_align = "left"
        use_arrow = False
        if mname == "case_rag_k5":
            dx, dy = (10, -12)
            use_arrow = True
        elif mname == "case_rag_k10":
            dx, dy = (10, 0)
        elif mname == "star_rationale":
            dx, dy = (14, -26)
            ha_align = "left"
            use_arrow = True
        elif mname == "expel":
            dx, dy = (10, 5)
        elif mname == "hypogenic":
            dx, dy = (8, 5)
        elif mname == "htt":
            dx, dy = (-8, -17)
            ha_align = "right"
            use_arrow = True
        elif mname == "global_freq":
            dx, dy = (8, -4)
        elif mname == "zero_shot_profile":
            dx, dy = (8, -12)
        elif mname == "case_rag_k5_profile":
            dx, dy = (10, -4)
        ann_kw: dict[str, Any] = dict(
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha_align,
            fontsize=7.6,
            color=col,
            fontweight="bold" if mname in ("expel", "hypogenic", "htt") else "normal",
        )
        if use_arrow:
            ann_kw["arrowprops"] = dict(arrowstyle="-", color=col, lw=0.7, alpha=0.6)
        ax.annotate(f"{mname}@500 ({ys[-1]:.1f}%)", (xs[-1], ys[-1]), **ann_kw)

    # Also show ExpeL insights-only token coordinate at step=500 as hollow star connected by faint dashed line
    expel_ins_x = a2["methods"]["expel"]["500"]["insights_only_tokens_mean"]
    expel_tot_x = a2["methods"]["expel"]["500"]["memory_tokens_mean"]
    expel_y = a2["methods"]["expel"]["500"]["noncore_f1@15"] * 100.0
    ax.plot([expel_ins_x, expel_tot_x], [expel_y, expel_y], color="#2ca02c", linestyle=":", linewidth=1.1, alpha=0.65, zorder=3)
    ax.scatter([expel_ins_x], [expel_y], facecolors="none", edgecolors="#2ca02c", marker="*", s=130, linewidths=1.5, zorder=7, label="ExpeL 仅 Insights 文本体量 (不含病例池)")
    ax.annotate(
        f"ExpeL 仅 Insights\n({expel_ins_x:.0f} tok, 实际需病例池)",
        (expel_ins_x, expel_y),
        textcoords="offset points",
        xytext=(-12, 8),
        ha="center",
        fontsize=7.3,
        color="#1e7a1e",
    )

    # Partial ACE preview (hollow squares, dashed line)
    if "100" in a2["ace_preview"]:
        ace_pts_x = [a2["ace_preview"]["100"]["memory_tokens_mean"]]
        ace_pts_y = [a2["ace_preview"]["100"]["noncore_f1@15"] * 100.0]
        if "250" in a2["ace_preview"]:
            ace_pts_x.append(a2["ace_preview"]["250"]["memory_tokens_mean"])
            ace_pts_y.append(a2["ace_preview"]["250"]["noncore_f1@15"] * 100.0)
        ax.plot(ace_pts_x, ace_pts_y, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.7, zorder=5)
        ax.scatter(
            ace_pts_x,
            ace_pts_y,
            facecolors="white",
            edgecolors="#d62728",
            marker="s",
            s=65,
            linewidths=1.6,
            zorder=7,
            label="ACE 预览 (空心: s100全3医 / s250仅2医)",
        )
        ax.annotate(
            f"ACE@100 (3医)\n{ace_pts_y[0]:.1f}%",
            (ace_pts_x[0], ace_pts_y[0]),
            textcoords="offset points",
            xytext=(-16, 12),
            ha="center",
            fontsize=7.5,
            color="#b22222",
            arrowprops=dict(arrowstyle="-", color="#d62728", lw=0.7, alpha=0.6),
        )
        if len(ace_pts_x) > 1:
            ax.annotate(
                f"ACE@250 (2医预览)\n{ace_pts_y[1]:.1f}%",
                (ace_pts_x[1], ace_pts_y[1]),
                textcoords="offset points",
                xytext=(-22, -28),
                ha="right",
                fontsize=7.4,
                color="#b22222",
                arrowprops=dict(arrowstyle="-", color="#d62728", lw=0.7, alpha=0.6),
            )

    ax.set_xscale("log")
    ax.set_xlim(45, 1050000)
    ax.set_ylim(12, 44.5)
    ax.set_xlabel("记忆总 Token 数（log10 标尺，统一 estimate_tokens 口径）", fontsize=11)
    ax.set_ylabel("病例特异非核心药 NonCore_F1@15 (%)（主阈值 ≥40%）", fontsize=11)
    ax.set_title("P2-A2 记忆预算帕累托前沿：3 医生宏平均（n = 300 独立 val 簇）", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, which="major", linestyle="-", alpha=0.35)
    ax.grid(True, which="minor", linestyle=":", alpha=0.18)
    ax.legend(loc="lower right", fontsize=7.6, ncol=2, framealpha=0.92)
    fig.tight_layout()

    p1_png = fig_dir / "p2_memory_budget_frontier.png"
    p1_pdf = fig_dir / "p2_memory_budget_frontier.pdf"
    fig.savefig(p1_png, dpi=300)
    fig.savefig(p1_pdf)
    plt.close(fig)

    # --- Figure 2: Per-Doctor Faceted Memory Budget Frontier ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), sharey=False)
    doc_titles = {
        "108635": "医生 108635（儿科五官呼吸，19 味核心药）",
        "124126": "医生 124126（儿科内分泌，11 味核心药）",
        "182": "医生 182（成人内科，2 味核心药）",
    }

    for ax, doc in zip(axes, P1_DOCTORS):
        zs_d = a2["methods"]["zero_shot_llm"]["500"]["per_doctor"][doc]["noncore_f1@15"] * 100.0
        ax.axhline(zs_d, color="#7f7f7f", linestyle="--", linewidth=1.1, alpha=0.8)

        drx = [a2["random_knn"][str(m)]["per_doctor"][doc]["tokens_full_mean"] for m in BUDGETS]
        dry10 = [a2["random_knn"][str(m)]["per_doctor"][doc]["knn_k10_noncore_f1@15"]["mean"] * 100.0 for m in BUDGETS]
        drstd10 = [a2["random_knn"][str(m)]["per_doctor"][doc]["knn_k10_noncore_f1@15"]["std"] * 100.0 for m in BUDGETS]
        dpx = [a2["prototype_knn"][str(m)]["per_doctor"][doc]["tokens_full"] for m in BUDGETS]
        dpy10 = [a2["prototype_knn"][str(m)]["per_doctor"][doc]["knn_k10_noncore_f1@15"] * 100.0 for m in BUDGETS]
        dry5 = [a2["random_knn"][str(m)]["per_doctor"][doc]["knn_k5_noncore_f1@15"]["mean"] * 100.0 for m in BUDGETS]

        ax.fill_between(
            drx,
            [y - s for y, s in zip(dry10, drstd10)],
            [y + s for y, s in zip(dry10, drstd10)],
            color="#1f77b4",
            alpha=0.14,
        )
        ax.plot(drx, dry10, color="#1f77b4", marker="o", linewidth=2.0, markersize=5.5, label="kNN k=10 (随机±std)")
        ax.plot(dpx, dpy10, color="#0b3c70", marker="s", linestyle="-.", linewidth=1.8, markersize=5.0, label="kNN k=10 (原型)")
        ax.plot(drx, dry5, color="#6baed6", marker="^", linestyle=":", linewidth=1.4, markersize=4.5, label="kNN k=5 (随机)")

        for mname, col, mk, lbl, ms in traj_specs:
            xs = [a2["methods"][mname][str(st)]["per_doctor"][doc]["memory_tokens"] for st in CHECKPOINTS]
            ys = [a2["methods"][mname][str(st)]["per_doctor"][doc]["noncore_f1@15"] * 100.0 for st in CHECKPOINTS]
            ax.plot(xs, ys, color=col, marker=mk, linewidth=1.5, markersize=ms * 0.85, label=lbl)

        # Hollow ACE points available for this doctor
        ax_ace_x, ax_ace_y = [], []
        for st_s in ("100", "250"):
            if st_s in a2["ace_preview"] and doc in a2["ace_preview"][st_s]["per_doctor"]:
                dpt = a2["ace_preview"][st_s]["per_doctor"][doc]
                ax_ace_x.append(dpt["memory_tokens"])
                ax_ace_y.append(dpt["noncore_f1@15"] * 100.0)
        if ax_ace_x:
            ax.plot(ax_ace_x, ax_ace_y, color="#d62728", linestyle="--", linewidth=1.1, alpha=0.7)
            ax.scatter(ax_ace_x, ax_ace_y, facecolors="white", edgecolors="#d62728", marker="s", s=50, linewidths=1.4, zorder=7, label="ACE 预览(空心)")

        ax.set_xscale("log")
        ax.set_xlim(45, 350000)
        ax.set_title(doc_titles[doc], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("记忆总 Token 数 (log10)", fontsize=9.5)
        ax.grid(True, which="major", linestyle="-", alpha=0.35)
        ax.grid(True, which="minor", linestyle=":", alpha=0.18)

    axes[0].set_ylabel("NonCore_F1@15 (%)（主阈值 ≥40%）", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.0, bbox_to_anchor=(0.5, -0.02), framealpha=0.95)
    fig.suptitle("P2-A2 逐医生记忆预算前沿（n = 100 val / 医）", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0.0, 0.11, 1.0, 0.95])

    p2_png = fig_dir / "p2_memory_budget_per_doctor.png"
    p2_pdf = fig_dir / "p2_memory_budget_per_doctor.pdf"
    fig.savefig(p2_png, dpi=300)
    fig.savefig(p2_pdf)
    plt.close(fig)

    return {
        "frontier_png": str(p1_png.relative_to(ROOT)).replace("\\", "/"),
        "frontier_pdf": str(p1_pdf.relative_to(ROOT)).replace("\\", "/"),
        "per_doctor_png": str(p2_png.relative_to(ROOT)).replace("\\", "/"),
        "per_doctor_pdf": str(p2_pdf.relative_to(ROOT)).replace("\\", "/"),
    }


def _build_herb_extractor(
    norm: HerbNormalizer,
    canon_train_herbs: set[str],
    zs_val_herbs: set[str],
) -> tuple[re.Pattern[str], dict[str, str]]:
    """Build greedy longest-match surface-to-canonical herb regex (len >= 2 only)."""
    surf2canon: dict[str, str] = {}
    for k in norm.aliases:
        if len(k) >= 2:
            surf2canon[k] = norm.normalize(k)
    for h in norm.known_canon:
        if len(h) >= 2 and h not in surf2canon:
            surf2canon[h] = norm.normalize(h)
    for h in canon_train_herbs | zs_val_herbs:
        if len(h) >= 2 and h not in surf2canon:
            surf2canon[h] = h
    # Sort descending by surface length so Python left-to-right regex always picks longest match
    ordered_surfs = sorted(surf2canon.keys(), key=lambda s: (-len(s), s))
    pat = re.compile("|".join(re.escape(s) for s in ordered_surfs))
    return pat, surf2canon


def _extract_herbs_longest(text: str, pat: re.Pattern[str], surf2canon: dict[str, str]) -> collections.Counter[str]:
    cnt: collections.Counter[str] = collections.Counter()
    for m in pat.finditer(text):
        cnt[surf2canon[m.group(0)]] += 1
    return cnt


def _classify_herb(p_doc: float, p_llm: float) -> str:
    """Strictly mutually exclusive 4-way herb partition."""
    if p_doc >= 0.40 - 1e-12:
        return "core"
    if p_llm > 0.02 + 1e-12:
        return "textbook_noncore"
    if p_doc >= 0.10 - 1e-12:
        return "doctor_specific_noncore"
    return "other_rare"


def run_a3_and_a4(
    run_root: Path,
    canon_train: list[CaseInput],
    val_by_doc: dict[str, list[CaseInput]],
    golds: dict[str, CaseGold],
    core_by_doc: dict[str, dict[str, set[str]]],
    norm: HerbNormalizer,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A3 (Skill Content Novelty) & A4 (LLM vs kNN Non-Core Miss Audit)."""
    print("[A3/A4] Computing per-doctor herb partitions, snapshot extraction, and miss audits...", flush=True)

    # 1. Per-doctor P_doc (canonical full train ~1,800) & P_llm (zero_shot_llm n=100 val)
    p_doc_map: dict[str, dict[str, float]] = {}
    p_llm_map: dict[str, dict[str, float]] = {}
    zs_all_herbs: set[str] = set()
    herb_partition_report: dict[str, Any] = {}

    for doc in P1_DOCTORS:
        d_tr = [c for c in canon_train if c.doctor_id == doc]
        _, prev_doc = compute_core_herbs([golds[c.case_id].herbs for c in d_tr], threshold=0.40)
        p_doc_map[doc] = prev_doc

        zs_preds = _load_preds(_pred_path(run_root, doc, "zero_shot_llm", 500))
        va = val_by_doc[doc]
        llm_cnt: collections.Counter[str] = collections.Counter()
        for c in va:
            pr = zs_preds[c.case_id]
            if pr.ok:
                for h in set(pr.herbs):
                    llm_cnt[h] += 1
                    zs_all_herbs.add(h)
        p_llm = {h: llm_cnt[h] / float(len(va)) for h in llm_cnt}
        p_llm_map[doc] = p_llm

        univ = set(prev_doc.keys()) | set(p_llm.keys())
        cats: dict[str, list[str]] = {
            "core": [],
            "doctor_specific_noncore": [],
            "textbook_noncore": [],
            "other_rare": [],
        }
        for h in univ:
            cat = _classify_herb(prev_doc.get(h, 0.0), p_llm.get(h, 0.0))
            cats[cat].append(h)

        # Inclusive-of-core doctor-specific reference: P_doc >= 10% and P_llm <= 2%
        doc_spec_incl_core = sorted(
            [h for h in univ if prev_doc.get(h, 0.0) >= 0.10 - 1e-12 and p_llm.get(h, 0.0) <= 0.02 + 1e-12],
            key=lambda h: (-prev_doc.get(h, 0.0), h),
        )
        tb_high = sorted(
            [h for h in cats["textbook_noncore"] if p_llm.get(h, 0.0) >= 0.10 - 1e-12],
            key=lambda h: (-p_llm.get(h, 0.0), h),
        )

        herb_partition_report[doc] = {
            "n_doc_train": len(d_tr),
            "n_val_zs": len(va),
            "core_count": len(cats["core"]),
            "core_herbs": sorted(cats["core"], key=lambda h: (-prev_doc.get(h, 0.0), h)),
            "doctor_specific_noncore_count": len(cats["doctor_specific_noncore"]),
            "doctor_specific_noncore_herbs": [
                {"herb": h, "p_doc": round(prev_doc.get(h, 0.0), 4), "p_llm": round(p_llm.get(h, 0.0), 4)}
                for h in sorted(cats["doctor_specific_noncore"], key=lambda h: (-prev_doc.get(h, 0.0), h))
            ],
            "doctor_specific_incl_core_count": len(doc_spec_incl_core),
            "doctor_specific_core_overlap": [h for h in doc_spec_incl_core if prev_doc.get(h, 0.0) >= 0.40 - 1e-12],
            "textbook_noncore_count": len(cats["textbook_noncore"]),
            "textbook_noncore_high10_count": len(tb_high),
            "textbook_noncore_top15": [
                {"herb": h, "p_doc": round(prev_doc.get(h, 0.0), 4), "p_llm": round(p_llm.get(h, 0.0), 4)}
                for h in sorted(cats["textbook_noncore"], key=lambda h: (-p_llm.get(h, 0.0), h))[:15]
            ],
            "other_rare_count": len(cats["other_rare"]),
        }

    # Build greedy longest-match herb extractor
    canon_train_herbs = {h for c in canon_train for h in golds[c.case_id].herbs}
    pat, surf2canon = _build_herb_extractor(norm, canon_train_herbs, zs_all_herbs)

    # 2. kNN(k=10, step=500) used & truly hit doctor-specific non-core herbs on val
    knn_ds_profile: dict[str, dict[str, Any]] = {}
    for doc in P1_DOCTORS:
        va = val_by_doc[doc]
        knn_preds = _load_preds(_pred_path(run_root, doc, "knn_k10", 500))
        used_ds: collections.Counter[str] = collections.Counter()
        hit_ds: collections.Counter[str] = collections.Counter()
        gold_ds: collections.Counter[str] = collections.Counter()
        for c in va:
            gh = set(golds[c.case_id].herbs)
            ph15 = list(dict.fromkeys(knn_preds[c.case_id].herbs))[:15]
            for h in gh:
                if _classify_herb(p_doc_map[doc].get(h, 0.0), p_llm_map[doc].get(h, 0.0)) == "doctor_specific_noncore":
                    gold_ds[h] += 1
            for h in ph15:
                if _classify_herb(p_doc_map[doc].get(h, 0.0), p_llm_map[doc].get(h, 0.0)) == "doctor_specific_noncore":
                    used_ds[h] += 1
                    if h in gh:
                        hit_ds[h] += 1
        knn_ds_profile[doc] = {
            "gold_ds_unique": len(gold_ds),
            "gold_ds_instances": int(sum(gold_ds.values())),
            "knn_used_ds_unique": len(used_ds),
            "knn_used_ds_instances": int(sum(used_ds.values())),
            "knn_hit_ds_unique": len(hit_ds),
            "knn_hit_ds_instances": int(sum(hit_ds.values())),
            "used_ds_counter": dict(used_ds),
            "hit_ds_counter": dict(hit_ds),
        }

    # 3. Extract herbs from ALL available snapshots (completed 4 + partial 4)
    def _analyze_snapshot_text(doc: str, text: str) -> dict[str, Any]:
        cnt = _extract_herbs_longest(text, pat, surf2canon)
        total_u = len(cnt)
        total_m = int(sum(cnt.values()))
        cat_u: dict[str, int] = {k: 0 for k in ("core", "doctor_specific_noncore", "textbook_noncore", "other_rare")}
        cat_m: dict[str, int] = {k: 0 for k in ("core", "doctor_specific_noncore", "textbook_noncore", "other_rare")}
        ds_mentioned: list[tuple[str, int]] = []
        for h, c_val in cnt.items():
            cat = _classify_herb(p_doc_map[doc].get(h, 0.0), p_llm_map[doc].get(h, 0.0))
            cat_u[cat] += 1
            cat_m[cat] += int(c_val)
            if cat == "doctor_specific_noncore":
                ds_mentioned.append((h, int(c_val)))
        ds_mentioned.sort(key=lambda kv: (-kv[1], kv[0]))

        # Coverage of kNN-used & kNN-hit doctor-specific non-core herbs
        mentioned_set = set(cnt.keys())
        used_c = knn_ds_profile[doc]["used_ds_counter"]
        hit_c = knn_ds_profile[doc]["hit_ds_counter"]

        cov_used_u = sum(1 for h in used_c if h in mentioned_set) / float(max(1, len(used_c)))
        cov_used_w = sum(v for h, v in used_c.items() if h in mentioned_set) / float(max(1, sum(used_c.values())))
        cov_hit_u = sum(1 for h in hit_c if h in mentioned_set) / float(max(1, len(hit_c)))
        cov_hit_w = sum(v for h, v in hit_c.items() if h in mentioned_set) / float(max(1, sum(hit_c.values())))

        return {
            "unique_herbs": total_u,
            "total_mentions": total_m,
            "unique_counts": cat_u,
            "unique_shares": {k: (cat_u[k] / float(total_u) if total_u > 0 else 0.0) for k in cat_u},
            "mention_counts": cat_m,
            "mention_shares": {k: (cat_m[k] / float(total_m) if total_m > 0 else 0.0) for k in cat_m},
            "knn_used_ds_cov_unique": cov_used_u,
            "knn_used_ds_cov_weighted": cov_used_w,
            "knn_hit_ds_cov_unique": cov_hit_u,
            "knn_hit_ds_cov_weighted": cov_hit_w,
            "ds_mentioned_top10": ds_mentioned[:10],
        }

    all_snapshot_specs: list[tuple[str, Path, tuple[int, ...]]] = [
        ("star_rationale", run_root / "snapshots", (100, 250, 500)),
        ("expel", run_root / "snapshots", (100, 250, 500)),
        ("hypogenic", run_root / "snapshots", (100, 250, 500)),
        ("htt", run_root / "snapshots", (100, 250, 500)),
        ("ace", run_root / "snapshots", (100, 250, 500)),
        ("training_free_grpo", run_root / "snapshots", (100, 250)),
        ("reasoning_bank", run_root / "snapshots", (100, 250)),
        ("dc_truncated_control", run_root / "dc_truncated_control" / "snapshots", (100,)),
    ]

    snapshot_audit: dict[str, dict[str, Any]] = {}
    for mname, base_dir, steps in all_snapshot_specs:
        m_dir_name = "dynamic_cheatsheet" if mname == "dc_truncated_control" else mname
        snapshot_audit[mname] = {}
        for st in steps:
            per_d: dict[str, Any] = {}
            per_d_rat: dict[str, Any] = {}
            for doc in P1_DOCTORS:
                sp = base_dir / doc / m_dir_name / f"step_{st}.json"
                if not sp.exists():
                    continue
                snap = json.loads(sp.read_text(encoding="utf-8"))
                per_d[doc] = {
                    "est_tokens": int(snap["est_tokens"]),
                    "entry_count": int(snap["entry_count"]),
                    **_analyze_snapshot_text(doc, str(snap.get("memory_text") or "")),
                }
                if mname == "star_rationale":
                    # Also inspect rationale-only text (excluding appended '| 处方：...' gold herbs)
                    rat_lines = [
                        ln.split("| 处方：", 1)[0]
                        for ln in str(snap.get("memory_text") or "").splitlines()[1:]
                    ]
                    per_d_rat[doc] = _analyze_snapshot_text(doc, "\n".join(rat_lines))

            if not per_d:
                continue
            docs_here = list(per_d.keys())
            macro_row: dict[str, Any] = {
                "doctors_included": docs_here,
                "n_doctors": len(docs_here),
                "est_tokens_mean": float(np.mean([per_d[d]["est_tokens"] for d in docs_here])),
                "unique_herbs_mean": float(np.mean([per_d[d]["unique_herbs"] for d in docs_here])),
                "total_mentions_mean": float(np.mean([per_d[d]["total_mentions"] for d in docs_here])),
                "unique_shares_mean": {
                    cat: float(np.mean([per_d[d]["unique_shares"][cat] for d in docs_here]))
                    for cat in ("core", "doctor_specific_noncore", "textbook_noncore", "other_rare")
                },
                "mention_shares_mean": {
                    cat: float(np.mean([per_d[d]["mention_shares"][cat] for d in docs_here]))
                    for cat in ("core", "doctor_specific_noncore", "textbook_noncore", "other_rare")
                },
                "knn_used_ds_cov_unique_mean": float(np.mean([per_d[d]["knn_used_ds_cov_unique"] for d in docs_here])),
                "knn_used_ds_cov_weighted_mean": float(np.mean([per_d[d]["knn_used_ds_cov_weighted"] for d in docs_here])),
                "knn_hit_ds_cov_unique_mean": float(np.mean([per_d[d]["knn_hit_ds_cov_unique"] for d in docs_here])),
                "knn_hit_ds_cov_weighted_mean": float(np.mean([per_d[d]["knn_hit_ds_cov_weighted"] for d in docs_here])),
                "per_doctor": per_d,
            }
            if per_d_rat:
                macro_row["rationale_only_macro"] = {
                    "unique_herbs_mean": float(np.mean([per_d_rat[d]["unique_herbs"] for d in docs_here])),
                    "unique_shares_mean": {
                        cat: float(np.mean([per_d_rat[d]["unique_shares"][cat] for d in docs_here]))
                        for cat in ("core", "doctor_specific_noncore", "textbook_noncore", "other_rare")
                    },
                    "mention_shares_mean": {
                        cat: float(np.mean([per_d_rat[d]["mention_shares"][cat] for d in docs_here]))
                        for cat in ("core", "doctor_specific_noncore", "textbook_noncore", "other_rare")
                    },
                    "knn_hit_ds_cov_unique_mean": float(np.mean([per_d_rat[d]["knn_hit_ds_cov_unique"] for d in docs_here])),
                    "knn_hit_ds_cov_weighted_mean": float(np.mean([per_d_rat[d]["knn_hit_ds_cov_weighted"] for d in docs_here])),
                }
            snapshot_audit[mname][str(st)] = macro_row

    a3_payload = {
        "extractor_vocab_size": len(surf2canon),
        "herb_partition_by_doctor": herb_partition_report,
        "knn_step500_doctor_specific_profile": knn_ds_profile,
        "snapshot_audit": snapshot_audit,
    }

    # --- A4: Per-Doctor Non-Core Miss Audit (step=500, n=100 val per doctor) ---
    a4_per_doc: dict[str, Any] = {}
    pooled_totals: dict[str, collections.Counter[str]] = {
        "knn_hits_by_cat": collections.Counter(),
        "miss_expel_by_cat": collections.Counter(),
        "miss_rag_by_cat": collections.Counter(),
        "miss_both_by_cat": collections.Counter(),
        "expel_only_hits_by_cat": collections.Counter(),
        "rag_only_hits_by_cat": collections.Counter(),
    }

    for doc in P1_DOCTORS:
        va = val_by_doc[doc]
        core40 = core_by_doc[doc]["0.40"]
        knn_preds = _load_preds(_pred_path(run_root, doc, "knn_k10", 500))
        expel_preds = _load_preds(_pred_path(run_root, doc, "expel", 500))
        rag_preds = _load_preds(_pred_path(run_root, doc, "case_rag_k5", 500))

        knn_hit_cnt: collections.Counter[str] = collections.Counter()
        expel_hit_cnt: collections.Counter[str] = collections.Counter()
        rag_hit_cnt: collections.Counter[str] = collections.Counter()
        miss_expel_cnt: collections.Counter[str] = collections.Counter()
        miss_rag_cnt: collections.Counter[str] = collections.Counter()
        miss_both_cnt: collections.Counter[str] = collections.Counter()
        expel_only_cnt: collections.Counter[str] = collections.Counter()
        rag_only_cnt: collections.Counter[str] = collections.Counter()

        for c in va:
            g_nc = {h for h in golds[c.case_id].herbs if h not in core40}
            k15 = {h for h in list(dict.fromkeys(knn_preds[c.case_id].herbs))[:15] if h not in core40}
            e15 = {h for h in list(dict.fromkeys(expel_preds[c.case_id].herbs))[:15] if h not in core40}
            r15 = {h for h in list(dict.fromkeys(rag_preds[c.case_id].herbs))[:15] if h not in core40}

            kh = k15 & g_nc
            eh = e15 & g_nc
            rh = r15 & g_nc
            knn_hit_cnt.update(kh)
            expel_hit_cnt.update(eh)
            rag_hit_cnt.update(rh)

            me = kh - eh
            mr = kh - rh
            mb = kh - eh - rh
            miss_expel_cnt.update(me)
            miss_rag_cnt.update(mr)
            miss_both_cnt.update(mb)

            expel_only_cnt.update(eh - kh)
            rag_only_cnt.update(rh - kh)

        def _cat_breakdown(counter: collections.Counter[str]) -> dict[str, Any]:
            by_cat: dict[str, int] = {"doctor_specific_noncore": 0, "textbook_noncore": 0, "other_rare": 0}
            uniq_by_cat: dict[str, int] = {"doctor_specific_noncore": 0, "textbook_noncore": 0, "other_rare": 0}
            for h, cnt_v in counter.items():
                cat = _classify_herb(p_doc_map[doc].get(h, 0.0), p_llm_map[doc].get(h, 0.0))
                if cat in by_cat:
                    by_cat[cat] += int(cnt_v)
                    uniq_by_cat[cat] += 1
            tot = int(sum(by_cat.values()))
            return {
                "total_instances": tot,
                "unique_herbs": len(counter),
                "instances_by_cat": by_cat,
                "shares_by_cat": {k: (by_cat[k] / float(tot) if tot > 0 else 0.0) for k in by_cat},
                "unique_by_cat": uniq_by_cat,
            }

        def _top20_rows(miss_cnt: collections.Counter[str]) -> list[dict[str, Any]]:
            ordered = sorted(miss_cnt.items(), key=lambda kv: (-kv[1], -knn_hit_cnt[kv[0]], kv[0]))[:20]
            rows = []
            for h, mc in ordered:
                cat = _classify_herb(p_doc_map[doc].get(h, 0.0), p_llm_map[doc].get(h, 0.0))
                rows.append({
                    "herb": h,
                    "category": cat,
                    "p_doc": round(p_doc_map[doc].get(h, 0.0), 4),
                    "p_llm": round(p_llm_map[doc].get(h, 0.0), 4),
                    "knn_hits": int(knn_hit_cnt[h]),
                    "miss_count": int(mc),
                    "miss_rate": round(mc / float(max(1, knn_hit_cnt[h])), 4),
                })
            return rows

        b_knn = _cat_breakdown(knn_hit_cnt)
        b_me = _cat_breakdown(miss_expel_cnt)
        b_mr = _cat_breakdown(miss_rag_cnt)
        b_mb = _cat_breakdown(miss_both_cnt)
        b_eo = _cat_breakdown(expel_only_cnt)
        b_ro = _cat_breakdown(rag_only_cnt)

        for cat in ("doctor_specific_noncore", "textbook_noncore", "other_rare"):
            pooled_totals["knn_hits_by_cat"][cat] += b_knn["instances_by_cat"][cat]
            pooled_totals["miss_expel_by_cat"][cat] += b_me["instances_by_cat"][cat]
            pooled_totals["miss_rag_by_cat"][cat] += b_mr["instances_by_cat"][cat]
            pooled_totals["miss_both_by_cat"][cat] += b_mb["instances_by_cat"][cat]
            pooled_totals["expel_only_hits_by_cat"][cat] += b_eo["instances_by_cat"][cat]
            pooled_totals["rag_only_hits_by_cat"][cat] += b_ro["instances_by_cat"][cat]

        a4_per_doc[doc] = {
            "total_knn_nc_hits": int(sum(knn_hit_cnt.values())),
            "total_expel_nc_hits": int(sum(expel_hit_cnt.values())),
            "total_rag_nc_hits": int(sum(rag_hit_cnt.values())),
            "knn_hits_breakdown": b_knn,
            "miss_expel_breakdown": b_me,
            "miss_rag_breakdown": b_mr,
            "miss_both_breakdown": b_mb,
            "expel_only_hits_breakdown": b_eo,
            "rag_only_hits_breakdown": b_ro,
            "top20_miss_expel": _top20_rows(miss_expel_cnt),
            "top20_miss_case_rag_k5": _top20_rows(miss_rag_cnt),
            "top20_miss_both": _top20_rows(miss_both_cnt),
        }

    def _pool_summary(cnt_map: collections.Counter[str]) -> dict[str, Any]:
        tot = int(sum(cnt_map.values()))
        return {
            "total_instances": tot,
            "instances_by_cat": {k: int(cnt_map[k]) for k in ("doctor_specific_noncore", "textbook_noncore", "other_rare")},
            "shares_by_cat": {
                k: (cnt_map[k] / float(tot) if tot > 0 else 0.0)
                for k in ("doctor_specific_noncore", "textbook_noncore", "other_rare")
            },
        }

    a4_payload = {
        "pooled_3_doctors": {k: _pool_summary(v) for k, v in pooled_totals.items()},
        "per_doctor": a4_per_doc,
    }
    return a3_payload, a4_payload


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--replot_only", action="store_true", help="Regenerate figures from saved p2_zero_api_diagnostics.json")
    cli_args = ap.parse_args()

    t0 = time.monotonic()
    run_root = ROOT / "runs" / "p1_full"
    fig_dir = ROOT / "reports" / "figures"

    if cli_args.replot_only:
        payload = json.loads((run_root / "p2_zero_api_diagnostics.json").read_text(encoding="utf-8"))
        fig_paths = plot_a2_figures(payload["a2_memory_budget_frontier"], fig_dir)
        print("Replotted figures:", fig_paths)
        return

    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb" / "herb_aliases.json",
        ptm_herbs_path=ROOT / "data" / "raw" / "PTM" / "data" / "herbs_contains.txt",
    )
    gc_cases, gc_golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    canon_splits = apply_saved_splits(gc_cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    # Strict guard: only read train and val, NEVER test!
    canon_train = canon_splits["train"]
    canon_val = canon_splits["val"]
    assert all(c.split == "train" for c in canon_train)
    assert all(c.split == "val" for c in canon_val)

    manifest = json.loads((ROOT / "data" / "gancao_emr_rskill" / "p1_single_doctor_splits.json").read_text(encoding="utf-8"))
    interim = json.loads((run_root / "interim_analysis.json").read_text(encoding="utf-8"))

    # Compute core herbs (30% / 40% / 50%) for all 10 doctors from canonical train
    tr_by_doc_all: dict[str, list[CaseInput]] = collections.defaultdict(list)
    for c in canon_train:
        tr_by_doc_all[c.doctor_id].append(c)
    core_by_doc_all: dict[str, dict[str, set[str]]] = {}
    for doc, d_tr in sorted(tr_by_doc_all.items()):
        hlists = [gc_golds[c.case_id].herbs for c in d_tr]
        core_by_doc_all[doc] = {}
        for thr in (0.30, 0.40, 0.50):
            cf, _ = compute_core_herbs(hlists, threshold=thr)
            core_by_doc_all[doc][f"{thr:.2f}"] = cf

    train_by_id = {c.case_id: c for c in canon_train}
    val_by_id = {c.case_id: c for c in canon_val}
    train_stream_by_doc = {
        doc: [train_by_id[cid] for cid in manifest["doctors"][doc]["train_case_ids"][:500]]
        for doc in P1_DOCTORS
    }
    val_by_doc = {
        doc: [val_by_id[cid] for cid in manifest["doctors"][doc]["val_case_ids"]]
        for doc in P1_DOCTORS
    }

    a1 = run_a1(canon_train, canon_val, gc_golds, manifest, core_by_doc_all)
    a2 = run_a2(run_root, train_stream_by_doc, val_by_doc, gc_golds, core_by_doc_all, interim)
    fig_paths = plot_a2_figures(a2, fig_dir)
    a2["figures"] = fig_paths
    a3, a4 = run_a3_and_a4(run_root, canon_train, val_by_doc, gc_golds, core_by_doc_all, norm)

    payload = {
        "meta": {
            "zero_api_verified": True,
            "test_split_untouched": True,
            "elapsed_sec": round(time.monotonic() - t0, 2),
        },
        "a1_noncore_rationale_value": a1,
        "a2_memory_budget_frontier": a2,
        "a3_skill_content_novelty": a3,
        "a4_llm_vs_knn_miss_audit": a4,
    }
    out_path = run_root / "p2_zero_api_diagnostics.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[P2 ZERO-API DIAGNOSTICS DONE] Saved to {out_path} in {payload['meta']['elapsed_sec']:.1f}s")
    print("Figures:", fig_paths)


if __name__ == "__main__":
    main()
