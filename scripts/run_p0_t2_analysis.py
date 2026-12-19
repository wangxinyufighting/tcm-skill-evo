#!/usr/bin/env python3
"""P0 T2: Ceiling & underdetermination analysis on PTM and Gancao-EMR (zero LLM calls).

Computes all T2 diagnostics with text_key cluster bootstrap 95% CIs and Holm-Bonferroni
corrections, and saves deterministic Gancao GroupSplits to `data/gancao_emr_rskill/splits.json`
and full structured results to `runs/p0_t2_analysis.json`.
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.data import (
    HerbNormalizer,
    build_group_splits,
    filter_ptm_unique,
    load_gancao_emr,
    load_ptm,
    save_splits,
)
from rskill.metrics import jaccard, precision_at_k
from rskill.schema import CaseGold, CaseInput
from rskill.stats import cluster_bootstrap_ci, cluster_paired_bootstrap, holm_bonferroni


def _p5_sym(h_a: tuple[str, ...], h_b: tuple[str, ...]) -> float:
    return 0.5 * (precision_at_k(h_a, h_b, 5) + precision_at_k(h_b, h_a, 5))


def _global_top5(cases: list[CaseInput], golds: dict[str, CaseGold], *, ref_cases: list[CaseInput] | None = None, n_boot: int = 3000) -> dict:
    ref = ref_cases if ref_cases is not None else cases
    cnt = collections.Counter(h for c in ref for h in set(golds[c.case_id].herbs))
    top5 = [h for h, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
    vals = {c.case_id: precision_at_k(top5, golds[c.case_id].herbs, 5) for c in cases}
    groups = {c.case_id: c.text_key for c in cases}
    boot = cluster_bootstrap_ci(vals, groups, n_boot=n_boot, seed=42)
    return {"top5": top5, **boot}


def _exact_twins_analysis(
    cases: list[CaseInput],
    golds: dict[str, CaseGold],
    *,
    key_fn: Callable[[CaseInput], str],
    n_boot: int = 3000,
) -> dict:
    by_k: dict[str, list[CaseInput]] = collections.defaultdict(list)
    for c in cases:
        by_k[key_fn(c)].append(c)
    groups_ge2 = {k: v for k, v in by_k.items() if len(v) >= 2}
    groups_ge3 = {k: v for k, v in by_k.items() if len(v) >= 3}

    # Pairwise metrics clustered by group key (case-pair weighted, resampling clusters)
    pair_p5_by_g: dict[str, list[float]] = collections.defaultdict(list)
    pair_jacc_by_g: dict[str, list[float]] = collections.defaultdict(list)
    pair_eq_by_g: dict[str, list[float]] = collections.defaultdict(list)
    n_pairs = 0

    # LOO vote per case
    loo_ge2: dict[str, float] = {}
    loo_ge3: dict[str, float] = {}
    grp_of_cid: dict[str, str] = {}

    for k, grp in groups_ge2.items():
        m = len(grp)
        # Pairwise
        for i in range(m):
            hi = golds[grp[i].case_id].herbs
            si = set(hi)
            for j in range(i + 1, m):
                hj = golds[grp[j].case_id].herbs
                sj = set(hj)
                pair_p5_by_g[k].append(_p5_sym(hi, hj))
                pair_jacc_by_g[k].append(jaccard(si, sj))
                pair_eq_by_g[k].append(1.0 if si == sj else 0.0)
                n_pairs += 1
        # LOO vote
        tot = collections.Counter(h for c in grp for h in set(golds[c.case_id].herbs))
        for c in grp:
            sc = set(golds[c.case_id].herbs)
            rem = tot.copy()
            for h in sc:
                rem[h] -= 1
                if rem[h] <= 0:
                    del rem[h]
            pred5 = [h for h, _ in sorted(rem.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
            score = precision_at_k(pred5, sc, 5)
            loo_ge2[c.case_id] = score
            grp_of_cid[c.case_id] = k
            if m >= 3:
                loo_ge3[c.case_id] = score

    def _cluster_boot_from_lists(by_g: dict[str, list[float]]) -> dict:
        if not by_g:
            return {"mean": 0.0, "ci95": [0.0, 0.0], "n_items": 0, "n_clusters": 0}
        keys = sorted(by_g)
        sums = np.array([sum(by_g[g]) for g in keys], dtype=float)
        sizes = np.array([len(by_g[g]) for g in keys], dtype=float)
        obs = float(sums.sum() / sizes.sum())
        rng = np.random.default_rng(42)
        idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
        boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return {"mean": obs, "ci95": [float(lo), float(hi)], "n_items": int(sizes.sum()), "n_clusters": len(keys)}

    return {
        "n_groups_ge2": len(groups_ge2),
        "n_cases_ge2": sum(len(v) for v in groups_ge2.values()),
        "n_groups_ge3": len(groups_ge3),
        "n_cases_ge3": sum(len(v) for v in groups_ge3.values()),
        "n_pairs": n_pairs,
        "pair_p@5": _cluster_boot_from_lists(pair_p5_by_g),
        "pair_jaccard": _cluster_boot_from_lists(pair_jacc_by_g),
        "pair_exact_eq": _cluster_boot_from_lists(pair_eq_by_g),
        "loo_ge2": cluster_bootstrap_ci(loo_ge2, grp_of_cid, n_boot=n_boot, seed=42),
        "loo_ge3": cluster_bootstrap_ci(loo_ge3, grp_of_cid, n_boot=n_boot, seed=42),
    }


def _near_twins_analysis(
    cases: list[CaseInput],
    golds: dict[str, CaseGold],
    *,
    thresholds: tuple[float, ...] = (0.90,),
    chunk_size: int = 1000,
    n_boot: int = 3000,
    max_pairs_cap: int = 500000,
) -> dict:
    """Chunked sparse TF-IDF cosine near-twin analysis (char_wb 2-4, sublinear TF)."""
    t0 = time.monotonic()
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        sublinear_tf=True,
        min_df=2,
        max_features=100000,
    )
    X = vec.fit_transform([c.text for c in cases]).astype(np.float32)
    N = X.shape[0]
    min_thr = min(thresholds)

    # Track per-case neighbors for each threshold and max similarity (excluding self)
    max_sim_non_self = np.zeros(N, dtype=np.float32)
    max_sim_non_exact = np.zeros(N, dtype=np.float32)

    # Store unordered pairs (i < j) with sim >= min_thr
    tkeys = [c.text_key for c in cases]
    docs = [c.doctor_id for c in cases]
    herbs_list = [golds[c.case_id].herbs for c in cases]
    herb_sets = [set(h) for h in herbs_list]

    # Accumulators per threshold
    stats_by_thr = {}
    for thr in thresholds:
        stats_by_thr[thr] = {
            "all_pairs_p5": collections.defaultdict(list),
            "all_pairs_jacc": collections.defaultdict(list),
            "all_pairs_eq": collections.defaultdict(list),
            "all_covered": set(),
            "pure_pairs_p5": collections.defaultdict(list),
            "pure_pairs_jacc": collections.defaultdict(list),
            "pure_pairs_eq": collections.defaultdict(list),
            "pure_covered": set(),
            "same_doc_p5": collections.defaultdict(list),
            "same_doc_jacc": collections.defaultdict(list),
            "diff_doc_p5": collections.defaultdict(list),
            "diff_doc_jacc": collections.defaultdict(list),
            "pure_same_doc_p5": collections.defaultdict(list),
            "pure_same_doc_jacc": collections.defaultdict(list),
            "pure_diff_doc_p5": collections.defaultdict(list),
            "pure_diff_doc_jacc": collections.defaultdict(list),
            "nbrs_all": collections.defaultdict(list),
            "nbrs_pure": collections.defaultdict(list),
            "pair_count_all": 0,
            "pair_count_pure": 0,
        }

    XT = X.T.tocsr()
    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        sims = (X[start:end] @ XT).toarray()
        for local_r in range(end - start):
            i = start + local_r
            row = sims[local_r]
            row[i] = -1.0
            max_sim_non_self[i] = float(row.max())
            # Also find indices >= min_thr
            hits = np.flatnonzero(row >= min_thr)
            # For max_sim_non_exact: check top non-exact
            if tkeys[i]:
                # Quick exact check only on hits >= 0.99 or argmax
                best_j = int(np.argmax(row))
                if tkeys[best_j] != tkeys[i]:
                    max_sim_non_exact[i] = float(row[best_j])
                else:
                    # Mask exact twins in this row
                    row_ne = row.copy()
                    for hj in hits:
                        if tkeys[hj] == tkeys[i]:
                            row_ne[hj] = -1.0
                    max_sim_non_exact[i] = float(row_ne.max())

            for j in hits:
                j = int(j)
                if j <= i:
                    continue
                s = float(row[j])
                is_exact = (tkeys[i] == tkeys[j])
                p5 = _p5_sym(herbs_list[i], herbs_list[j])
                jc = jaccard(herb_sets[i], herb_sets[j])
                eq = 1.0 if herb_sets[i] == herb_sets[j] else 0.0
                # Cluster key for pair: min(tkey_i, tkey_j)
                ckey = tkeys[i] if tkeys[i] <= tkeys[j] else tkeys[j]
                both_have_doc = bool(docs[i] and docs[j])
                same_doc = both_have_doc and (docs[i] == docs[j])

                for thr in thresholds:
                    if s < thr:
                        continue
                    st = stats_by_thr[thr]
                    st["pair_count_all"] += 1
                    st["all_covered"].add(i)
                    st["all_covered"].add(j)
                    st["nbrs_all"][i].append(j)
                    st["nbrs_all"][j].append(i)
                    if st["pair_count_all"] <= max_pairs_cap:
                        st["all_pairs_p5"][ckey].append(p5)
                        st["all_pairs_jacc"][ckey].append(jc)
                        st["all_pairs_eq"][ckey].append(eq)
                        if both_have_doc:
                            if same_doc:
                                st["same_doc_p5"][ckey].append(p5)
                                st["same_doc_jacc"][ckey].append(jc)
                            else:
                                st["diff_doc_p5"][ckey].append(p5)
                                st["diff_doc_jacc"][ckey].append(jc)
                    if not is_exact:
                        st["pair_count_pure"] += 1
                        st["pure_covered"].add(i)
                        st["pure_covered"].add(j)
                        st["nbrs_pure"][i].append(j)
                        st["nbrs_pure"][j].append(i)
                        if st["pair_count_pure"] <= max_pairs_cap:
                            st["pure_pairs_p5"][ckey].append(p5)
                            st["pure_pairs_jacc"][ckey].append(jc)
                            st["pure_pairs_eq"][ckey].append(eq)
                            if both_have_doc:
                                if same_doc:
                                    st["pure_same_doc_p5"][ckey].append(p5)
                                    st["pure_same_doc_jacc"][ckey].append(jc)
                                else:
                                    st["pure_diff_doc_p5"][ckey].append(p5)
                                    st["pure_diff_doc_jacc"][ckey].append(jc)

    def _cboot(by_g: dict[str, list[float]]) -> dict:
        if not by_g:
            return {"mean": 0.0, "ci95": [0.0, 0.0], "n_pairs": 0, "n_clusters": 0}
        keys = sorted(by_g)
        sums = np.array([sum(by_g[g]) for g in keys], dtype=float)
        sizes = np.array([len(by_g[g]) for g in keys], dtype=float)
        obs = float(sums.sum() / sizes.sum())
        rng = np.random.default_rng(42)
        idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
        boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return {"mean": obs, "ci95": [float(lo), float(hi)], "n_pairs": int(sizes.sum()), "n_clusters": len(keys)}

    def _loo_from_nbrs(nbrs_map: dict[int, list[int]]) -> dict:
        vals: dict[str, float] = {}
        grps: dict[str, str] = {}
        for i, nlist in nbrs_map.items():
            if not nlist:
                continue
            cnt = collections.Counter()
            for j in nlist:
                for h in herb_sets[j]:
                    cnt[h] += 1
            pred5 = [h for h, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
            cid = cases[i].case_id
            vals[cid] = precision_at_k(pred5, herb_sets[i], 5)
            grps[cid] = tkeys[i]
        return cluster_bootstrap_ci(vals, grps, n_boot=n_boot, seed=42)

    out_by_thr = {}
    for thr in thresholds:
        st = stats_by_thr[thr]
        out_by_thr[f"{thr:.2f}"] = {
            "all": {
                "n_pairs": st["pair_count_all"],
                "n_cases": len(st["all_covered"]),
                "pair_p@5": _cboot(st["all_pairs_p5"]),
                "pair_jaccard": _cboot(st["all_pairs_jacc"]),
                "pair_exact_eq": _cboot(st["all_pairs_eq"]),
                "loo_p@5": _loo_from_nbrs(st["nbrs_all"]),
                "same_doc_p@5": _cboot(st["same_doc_p5"]),
                "same_doc_jaccard": _cboot(st["same_doc_jacc"]),
                "diff_doc_p@5": _cboot(st["diff_doc_p5"]),
                "diff_doc_jaccard": _cboot(st["diff_doc_jacc"]),
            },
            "pure_excluding_exact": {
                "n_pairs": st["pair_count_pure"],
                "n_cases": len(st["pure_covered"]),
                "pair_p@5": _cboot(st["pure_pairs_p5"]),
                "pair_jaccard": _cboot(st["pure_pairs_jacc"]),
                "pair_exact_eq": _cboot(st["pure_pairs_eq"]),
                "loo_p@5": _loo_from_nbrs(st["nbrs_pure"]),
                "same_doc_p@5": _cboot(st["pure_same_doc_p5"]),
                "same_doc_jaccard": _cboot(st["pure_same_doc_jacc"]),
                "diff_doc_p@5": _cboot(st["pure_diff_doc_p5"]),
                "diff_doc_jaccard": _cboot(st["pure_diff_doc_jacc"]),
            },
        }

    q_pts = [10, 25, 50, 75, 90, 95, 99, 100]
    return {
        "tfidf_config": {"analyzer": "char_wb", "ngram_range": [2, 4], "sublinear_tf": True, "min_df": 2, "max_features": 100000},
        "n_cases_total": N,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "max_nn_sim_quantiles": {f"p{q}": round(float(np.percentile(max_sim_non_self, q)), 4) for q in q_pts},
        "max_nn_sim_non_exact_quantiles": {f"p{q}": round(float(np.percentile(max_sim_non_exact, q)), 4) for q in q_pts},
        "by_threshold": out_by_thr,
    }


def _gancao_hidden_rationale_ceiling(
    train_cases: list[CaseInput],
    val_cases: list[CaseInput],
    golds: dict[str, CaseGold],
    *,
    n_boot: int = 5000,
) -> dict:
    """T2 Section 4: Hidden rationale ceiling on Gancao canonical train (18k) -> val (2k)."""
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        sublinear_tf=True,
        min_df=2,
        max_features=100000,
    )
    X_tr = vec.fit_transform([c.text for c in train_cases]).astype(np.float32)
    X_va = vec.transform([c.text for c in val_cases]).astype(np.float32)
    # Full cosine matrix: 2000 x 18000 float32 = ~144 MB (fast & exact!)
    sim_mat = (X_va @ X_tr.T).toarray()

    tr_herbs = [set(golds[c.case_id].herbs) for c in train_cases]
    tr_syn = [set(golds[c.case_id].syndrome) for c in train_cases]
    tr_trt = [set(golds[c.case_id].treatment) for c in train_cases]
    tr_frm = [set(golds[c.case_id].formula) for c in train_cases]
    tr_doc = [c.doctor_id for c in train_cases]

    global_cnt = collections.Counter(h for hs in tr_herbs for h in hs)
    global_top5 = [h for h, _ in sorted(global_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]

    # Pre-index train indices by exact tuple keys and by single-label membership
    idx_by_syn_exact: dict[tuple[str, ...], list[int]] = collections.defaultdict(list)
    idx_by_trt_exact: dict[tuple[str, ...], list[int]] = collections.defaultdict(list)
    idx_by_frm_exact: dict[tuple[str, ...], list[int]] = collections.defaultdict(list)
    idx_by_st_exact: dict[tuple, list[int]] = collections.defaultdict(list)
    idx_by_stf_exact: dict[tuple, list[int]] = collections.defaultdict(list)
    idx_by_doc: dict[str, list[int]] = collections.defaultdict(list)

    idx_by_syn_item: dict[str, set[int]] = collections.defaultdict(set)
    idx_by_trt_item: dict[str, set[int]] = collections.defaultdict(set)
    idx_by_frm_item: dict[str, set[int]] = collections.defaultdict(set)

    # Precompute herb counts per single label for label-only component-union voting
    hcnt_by_syn_item: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    hcnt_by_trt_item: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    hcnt_by_frm_item: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)

    for idx, c in enumerate(train_cases):
        g = golds[c.case_id]
        ks = tuple(sorted(set(g.syndrome)))
        kt = tuple(sorted(set(g.treatment)))
        kf = tuple(sorted(set(g.formula)))
        idx_by_syn_exact[ks].append(idx)
        idx_by_trt_exact[kt].append(idx)
        idx_by_frm_exact[kf].append(idx)
        idx_by_st_exact[(ks, kt)].append(idx)
        idx_by_stf_exact[(ks, kt, kf)].append(idx)
        idx_by_doc[c.doctor_id].append(idx)
        hs = tr_herbs[idx]
        for s in ks:
            idx_by_syn_item[s].add(idx)
            hcnt_by_syn_item[s].update(hs)
        for t in kt:
            idx_by_trt_item[t].add(idx)
            hcnt_by_trt_item[t].update(hs)
        for f in kf:
            idx_by_frm_item[f].add(idx)
            hcnt_by_frm_item[f].update(hs)

    group_by_cid = {c.case_id: c.text_key for c in val_cases}

    def _vote_from_indices(row_sims: np.ndarray, cand_indices: list[int] | np.ndarray, k: int) -> list[str]:
        if len(cand_indices) == 0:
            return []
        c_arr = np.asarray(cand_indices, dtype=int)
        c_sims = row_sims[c_arr]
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
        return [h for h, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]

    def _unweighted_vote_indices(cand_indices: list[int] | set[int]) -> list[str]:
        if not cand_indices:
            return []
        cnt: collections.Counter[str] = collections.Counter()
        for ti in cand_indices:
            for h in tr_herbs[ti]:
                cnt[h] += 1
        return [h for h, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]

    # 1. Plain input kNN for k=5, 10, 20
    all_tr_idx = np.arange(len(train_cases), dtype=int)
    knn_plain_scores: dict[int, dict[str, float]] = {}
    knn_plain_preds: dict[int, dict[str, list[str]]] = {}
    knn_plain_summary: dict[str, dict] = {}
    for k in (5, 10, 20):
        sc = {}
        pr = {}
        for vi, c in enumerate(val_cases):
            pred5 = _vote_from_indices(sim_mat[vi], all_tr_idx, k)
            pr[c.case_id] = pred5
            sc[c.case_id] = precision_at_k(pred5, golds[c.case_id].herbs, 5)
        knn_plain_scores[k] = sc
        knn_plain_preds[k] = pr
        knn_plain_summary[f"k={k}"] = cluster_bootstrap_ci(sc, group_by_cid, n_boot=n_boot, seed=42)

    # Pick best k as primary reference (report sensitivity for all 3)
    best_k = max((5, 10, 20), key=lambda k: knn_plain_summary[f"k={k}"]["mean"])
    base_scores = knn_plain_scores[best_k]

    # 2. Input kNN + oracle filter conditions (using best_k)
    def _eval_knn_filter(name: str, cand_fn: Callable[[CaseInput, CaseGold], list[int]]) -> dict:
        strict_scores: dict[str, float] = {}
        fallback_scores: dict[str, float] = {}
        matched_cids = []
        avg_pool = []
        for vi, c in enumerate(val_cases):
            g = golds[c.case_id]
            cands = cand_fn(c, g)
            if cands:
                pred5 = _vote_from_indices(sim_mat[vi], cands, best_k)
                s = precision_at_k(pred5, g.herbs, 5)
                strict_scores[c.case_id] = s
                fallback_scores[c.case_id] = s
                matched_cids.append(c.case_id)
                avg_pool.append(len(cands))
            else:
                fallback_scores[c.case_id] = base_scores[c.case_id]
        strict_boot = cluster_bootstrap_ci(strict_scores, group_by_cid, n_boot=n_boot, seed=42) if strict_scores else {"mean": 0.0, "ci95": [0.0, 0.0], "n_cases": 0, "n_clusters": 0}
        fb_boot = cluster_bootstrap_ci(fallback_scores, group_by_cid, n_boot=n_boot, seed=42)
        paired = cluster_paired_bootstrap(fallback_scores, base_scores, group_by_cid, n_boot=n_boot, seed=42)
        paired_strict = (
            cluster_paired_bootstrap(
                strict_scores,
                {cid: base_scores[cid] for cid in matched_cids},
                group_by_cid,
                n_boot=n_boot,
                seed=42,
            )
            if matched_cids
            else None
        )
        return {
            "name": name,
            "k": best_k,
            "coverage": len(matched_cids) / float(len(val_cases)),
            "n_matched": len(matched_cids),
            "n_total": len(val_cases),
            "mean_cand_pool": float(np.mean(avg_pool)) if avg_pool else 0.0,
            "strict_matched": strict_boot,
            "strict_delta_vs_knn": paired_strict,
            "full_with_fallback": fb_boot,
            "full_delta_vs_knn": paired,
        }

    knn_filters = {
        "knn+same_syndrome_exact": _eval_knn_filter(
            "knn+same_syndrome_exact",
            lambda c, g: idx_by_syn_exact.get(tuple(sorted(set(g.syndrome))), []),
        ),
        "knn+same_syndrome_overlap": _eval_knn_filter(
            "knn+same_syndrome_overlap",
            lambda c, g: sorted(set().union(*(idx_by_syn_item.get(s, set()) for s in g.syndrome))),
        ),
        "knn+same_treatment_exact": _eval_knn_filter(
            "knn+same_treatment_exact",
            lambda c, g: idx_by_trt_exact.get(tuple(sorted(set(g.treatment))), []),
        ),
        "knn+same_treatment_overlap": _eval_knn_filter(
            "knn+same_treatment_overlap",
            lambda c, g: sorted(set().union(*(idx_by_trt_item.get(t, set()) for t in g.treatment))),
        ),
        "knn+same_syn_and_trt_exact": _eval_knn_filter(
            "knn+same_syn_and_trt_exact",
            lambda c, g: idx_by_st_exact.get((tuple(sorted(set(g.syndrome))), tuple(sorted(set(g.treatment)))), []),
        ),
        "knn+same_syn_and_trt_overlap": _eval_knn_filter(
            "knn+same_syn_and_trt_overlap",
            lambda c, g: sorted(
                set().union(*(idx_by_syn_item.get(s, set()) for s in g.syndrome))
                & set().union(*(idx_by_trt_item.get(t, set()) for t in g.treatment))
            ),
        ),
        "knn+same_formula_overlap": _eval_knn_filter(
            "knn+same_formula_overlap",
            lambda c, g: sorted(set().union(*(idx_by_frm_item.get(f, set()) for f in g.formula))),
        ),
        "knn+same_doctor": _eval_knn_filter(
            "knn+same_doctor",
            lambda c, g: idx_by_doc.get(c.doctor_id, []),
        ),
    }

    # Holm-Bonferroni across the filter contrasts (full_with_fallback vs plain kNN)
    pvals_filter = {k: v["full_delta_vs_knn"]["p_value"] for k, v in knn_filters.items()}
    holm_filter = holm_bonferroni(pvals_filter)
    for k, adj_p in holm_filter.items():
        knn_filters[k]["full_delta_vs_knn"]["p_holm"] = adj_p

    # 3. Label-only (ZERO symptom text!) voting from train
    def _eval_label_only(name: str, pred_fn: Callable[[CaseInput, CaseGold], tuple[list[str], bool]]) -> dict:
        strict_scores: dict[str, float] = {}
        fb_global_scores: dict[str, float] = {}
        matched = 0
        for c in val_cases:
            g = golds[c.case_id]
            pred5, is_match = pred_fn(c, g)
            if is_match and pred5:
                s = precision_at_k(pred5, g.herbs, 5)
                strict_scores[c.case_id] = s
                fb_global_scores[c.case_id] = s
                matched += 1
            else:
                fb_global_scores[c.case_id] = precision_at_k(global_top5, g.herbs, 5)
        strict_boot = cluster_bootstrap_ci(strict_scores, group_by_cid, n_boot=n_boot, seed=42) if strict_scores else {"mean": 0.0, "ci95": [0.0, 0.0], "n_cases": 0, "n_clusters": 0}
        fb_boot = cluster_bootstrap_ci(fb_global_scores, group_by_cid, n_boot=n_boot, seed=42)
        paired_vs_knn = cluster_paired_bootstrap(fb_global_scores, base_scores, group_by_cid, n_boot=n_boot, seed=42)
        return {
            "name": name,
            "coverage": matched / float(len(val_cases)),
            "n_matched": matched,
            "n_total": len(val_cases),
            "strict_matched": strict_boot,
            "full_with_global_fallback": fb_boot,
            "full_delta_vs_knn": paired_vs_knn,
        }

    def _weighted_component_vote(items: tuple[str, ...], hcnt_map: dict[str, collections.Counter[str]], df_map: dict[str, set[int]]) -> tuple[list[str], bool]:
        # Average P(herb | label) across each label in the case
        scores: collections.Counter[str] = collections.Counter()
        matched_any = False
        for it in set(items):
            n_docs = len(df_map.get(it, set()))
            if n_docs == 0:
                continue
            matched_any = True
            for h, cnt in hcnt_map[it].items():
                scores[h] += cnt / float(n_docs)
        if not matched_any:
            return [], False
        return [h for h, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:5]], True

    def _joint_component_vote(g: CaseGold, include_formula: bool) -> tuple[list[str], bool]:
        scores: collections.Counter[str] = collections.Counter()
        matched_any = False
        for s in set(g.syndrome):
            n_d = len(idx_by_syn_item.get(s, set()))
            if n_d:
                matched_any = True
                for h, cnt in hcnt_by_syn_item[s].items():
                    scores[h] += cnt / float(n_d)
        for t in set(g.treatment):
            n_d = len(idx_by_trt_item.get(t, set()))
            if n_d:
                matched_any = True
                for h, cnt in hcnt_by_trt_item[t].items():
                    scores[h] += cnt / float(n_d)
        if include_formula:
            for f in set(g.formula):
                n_d = len(idx_by_frm_item.get(f, set()))
                if n_d:
                    matched_any = True
                    for h, cnt in hcnt_by_frm_item[f].items():
                        scores[h] += 2.0 * (cnt / float(n_d))
        if not matched_any:
            return [], False
        return [h for h, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:5]], True

    label_only = {
        "syndrome_exact_set": _eval_label_only(
            "syndrome_exact_set",
            lambda c, g: (_unweighted_vote_indices(idx_by_syn_exact.get(tuple(sorted(set(g.syndrome))), [])), bool(idx_by_syn_exact.get(tuple(sorted(set(g.syndrome))), []))),
        ),
        "syndrome_component_avg": _eval_label_only(
            "syndrome_component_avg",
            lambda c, g: _weighted_component_vote(g.syndrome, hcnt_by_syn_item, idx_by_syn_item),
        ),
        "treatment_exact_set": _eval_label_only(
            "treatment_exact_set",
            lambda c, g: (_unweighted_vote_indices(idx_by_trt_exact.get(tuple(sorted(set(g.treatment))), [])), bool(idx_by_trt_exact.get(tuple(sorted(set(g.treatment))), []))),
        ),
        "treatment_component_avg": _eval_label_only(
            "treatment_component_avg",
            lambda c, g: _weighted_component_vote(g.treatment, hcnt_by_trt_item, idx_by_trt_item),
        ),
        "formula_exact_set": _eval_label_only(
            "formula_exact_set",
            lambda c, g: (_unweighted_vote_indices(idx_by_frm_exact.get(tuple(sorted(set(g.formula))), [])), bool(idx_by_frm_exact.get(tuple(sorted(set(g.formula))), []))),
        ),
        "formula_component_avg": _eval_label_only(
            "formula_component_avg",
            lambda c, g: _weighted_component_vote(g.formula, hcnt_by_frm_item, idx_by_frm_item),
        ),
        "syn+trt_exact_set": _eval_label_only(
            "syn+trt_exact_set",
            lambda c, g: (_unweighted_vote_indices(idx_by_st_exact.get((tuple(sorted(set(g.syndrome))), tuple(sorted(set(g.treatment)))), [])), bool(idx_by_st_exact.get((tuple(sorted(set(g.syndrome))), tuple(sorted(set(g.treatment)))), []))),
        ),
        "syn+trt_component_avg": _eval_label_only(
            "syn+trt_component_avg",
            lambda c, g: _joint_component_vote(g, include_formula=False),
        ),
        "syn+trt+formula_exact_set": _eval_label_only(
            "syn+trt+formula_exact_set",
            lambda c, g: (_unweighted_vote_indices(idx_by_stf_exact.get((tuple(sorted(set(g.syndrome))), tuple(sorted(set(g.treatment))), tuple(sorted(set(g.formula)))), [])), bool(idx_by_stf_exact.get((tuple(sorted(set(g.syndrome))), tuple(sorted(set(g.treatment))), tuple(sorted(set(g.formula)))), []))),
        ),
        "syn+trt+formula_component_avg": _eval_label_only(
            "syn+trt+formula_component_avg",
            lambda c, g: _joint_component_vote(g, include_formula=True),
        ),
        "doctor_id_only": _eval_label_only(
            "doctor_id_only",
            lambda c, g: (_unweighted_vote_indices(idx_by_doc.get(c.doctor_id, [])), bool(idx_by_doc.get(c.doctor_id, []))),
        ),
    }

    # Check formula-herbs structural determinacy: for top-5 formulas, what fraction of train cases contain the formula's core herbs?
    top_formulas = collections.Counter(f for c in train_cases for f in set(golds[c.case_id].formula)).most_common(10)
    formula_diag = []
    for fname, cnt in top_formulas:
        c_idxs = idx_by_frm_item[fname]
        hcnt = hcnt_by_frm_item[fname]
        top5_h = [(h, round(c / len(c_idxs), 3)) for h, c in hcnt.most_common(6)]
        formula_diag.append({"formula": fname, "train_cases": len(c_idxs), "top6_herbs_prob": top5_h})

    return {
        "n_train": len(train_cases),
        "n_val": len(val_cases),
        "primary_k": best_k,
        "global_top5_train_to_val": _global_top5(val_cases, golds, ref_cases=train_cases, n_boot=n_boot),
        "input_knn_sensitivity": knn_plain_summary,
        "knn_with_oracle_filters": knn_filters,
        "label_only_no_symptoms": label_only,
        "formula_determinacy_top10": formula_diag,
    }


def main() -> None:
    t_start = time.monotonic()
    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb" / "herb_aliases.json",
        ptm_herbs_path=ROOT / "data" / "raw" / "PTM" / "data" / "herbs_contains.txt",
    )

    print("[1/4] Loading PTM...", flush=True)
    ptm_cases, ptm_golds = load_ptm(ROOT / "data" / "processed" / "cases.jsonl")
    print(f"      PTM loaded: {len(ptm_cases)} cases", flush=True)

    print("[2/4] Loading Gancao-EMR and building canonical GroupSplits...", flush=True)
    gc_cases, gc_golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    gc_splits = build_group_splits(gc_cases, val_frac=0.08, test_frac=0.20, seed=42, stratify_by_doctor=True)
    split_path = ROOT / "data" / "gancao_emr_rskill" / "splits.json"
    save_splits(
        gc_splits,
        split_path,
        meta={"dataset": "Gancao-TCM-Instruct", "seed": 42, "val_frac": 0.08, "test_frac": 0.20, "stratify_by_doctor": True},
    )
    print(
        f"      Gancao loaded: {len(gc_cases)} cases | splits: "
        f"train={len(gc_splits['train'])}, val={len(gc_splits['val'])}, test={len(gc_splits['test'])}",
        flush=True,
    )

    # Canonicalized herb stats on Gancao
    gc_canon_vocab = set(h for g in gc_golds.values() for h in g.herbs)
    gc_raw_vocab = set(h for g in gc_golds.values() for h in g.raw_herbs)
    gc_train_vocab = set(h for c in gc_splits["train"] for h in gc_golds[c.case_id].herbs)
    gc_canon_lens = np.array([len(g.herbs) for g in gc_golds.values()])
    print(
        f"      Gancao herbs: raw_unique={len(gc_raw_vocab)}, canon_unique={len(gc_canon_vocab)}, "
        f"train_canon_vocab={len(gc_train_vocab)}, canon_len_median={np.median(gc_canon_lens):.0f}, mean={gc_canon_lens.mean():.2f}",
        flush=True,
    )

    print("[3/5] Running PTM-Full T2 analyses (global top5, exact twins, near twins cos>=0.90)...", flush=True)
    ptm_global = _global_top5(ptm_cases, ptm_golds, n_boot=3000)
    ptm_exact_tkey = _exact_twins_analysis(ptm_cases, ptm_golds, key_fn=lambda c: c.text_key, n_boot=3000)
    ptm_exact_desc = _exact_twins_analysis(ptm_cases, ptm_golds, key_fn=lambda c: c.metadata["desc_strip"], n_boot=3000)
    ptm_near = _near_twins_analysis(ptm_cases, ptm_golds, thresholds=(0.90,), chunk_size=1000, n_boot=3000)
    print(f"      PTM-Full near-twins done in {ptm_near['elapsed_sec']}s", flush=True)

    print("[4/5] Filtering PTM-Unique (Cond A + Cond B <0.90) and running within-subset near twins (>=0.80, >=0.70)...", flush=True)
    ptm_uniq_cases, ptm_uniq_filter_stats = filter_ptm_unique(ptm_cases, sim_threshold=0.90, chunk_size=1000)
    ptm_uniq_golds = {c.case_id: ptm_golds[c.case_id] for c in ptm_uniq_cases}
    ptm_uniq_global = _global_top5(ptm_uniq_cases, ptm_uniq_golds, n_boot=3000)
    ptm_uniq_exact = _exact_twins_analysis(ptm_uniq_cases, ptm_uniq_golds, key_fn=lambda c: c.text_key, n_boot=3000)
    ptm_uniq_near = _near_twins_analysis(ptm_uniq_cases, ptm_uniq_golds, thresholds=(0.80, 0.70), chunk_size=1000, n_boot=3000)
    print(
        f"      PTM-Unique: Cond A={ptm_uniq_filter_stats['n_cond_a']} ({ptm_uniq_filter_stats['pct_cond_a']*100:.2f}%), "
        f"Cond A+B={ptm_uniq_filter_stats['n_cond_ab']} ({ptm_uniq_filter_stats['pct_cond_ab']*100:.2f}%), "
        f"near-twins done in {ptm_uniq_near['elapsed_sec']}s",
        flush=True,
    )

    print("[5/5] Running Gancao T2 analyses (global top5, exact/near twins >=0.90/0.80/0.70, hidden rationale ceiling)...", flush=True)
    gc_global_all = _global_top5(gc_cases, gc_golds, n_boot=3000)
    gc_exact_tkey = _exact_twins_analysis(gc_cases, gc_golds, key_fn=lambda c: c.text_key, n_boot=3000)
    gc_exact_pg = _exact_twins_analysis(gc_cases, gc_golds, key_fn=lambda c: c.patient_group_id, n_boot=3000)
    gc_near = _near_twins_analysis(gc_cases, gc_golds, thresholds=(0.90, 0.80, 0.70), chunk_size=1000, n_boot=3000)
    print(f"      Gancao near-twins done in {gc_near['elapsed_sec']}s", flush=True)

    gc_ceiling = _gancao_hidden_rationale_ceiling(gc_splits["train"], gc_splits["val"], gc_golds, n_boot=5000)

    out = {
        "ptm": {
            "n_cases": len(ptm_cases),
            "global_top5": ptm_global,
            "exact_twins_text_key": ptm_exact_tkey,
            "exact_twins_desc_strip": ptm_exact_desc,
            "near_twins": ptm_near,
        },
        "ptm_unique": {
            "filter_stats": ptm_uniq_filter_stats,
            "n_cases": len(ptm_uniq_cases),
            "global_top5": ptm_uniq_global,
            "exact_twins_text_key": ptm_uniq_exact,
            "near_twins": ptm_uniq_near,
        },
        "gancao": {
            "n_cases": len(gc_cases),
            "raw_herb_vocab": len(gc_raw_vocab),
            "canon_herb_vocab": len(gc_canon_vocab),
            "train_canon_herb_vocab": len(gc_train_vocab),
            "canon_herb_len": {
                "min": int(gc_canon_lens.min()),
                "p25": float(np.percentile(gc_canon_lens, 25)),
                "median": float(np.median(gc_canon_lens)),
                "mean": float(gc_canon_lens.mean()),
                "p75": float(np.percentile(gc_canon_lens, 75)),
                "max": int(gc_canon_lens.max()),
            },
            "splits": {sp: len(v) for sp, v in gc_splits.items()},
            "global_top5_all": gc_global_all,
            "exact_twins_text_key": gc_exact_tkey,
            "exact_twins_patient_group_xbs": gc_exact_pg,
            "near_twins": gc_near,
            "hidden_rationale_ceiling_train_to_val": gc_ceiling,
        },
        "total_elapsed_sec": round(time.monotonic() - t_start, 2),
    }

    out_path = ROOT / "runs" / "p0_t2_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved full T2 results to {out_path} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
