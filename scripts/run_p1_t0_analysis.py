#!/usr/bin/env python3
"""P1-T0 zero-API supplementary analyses & P1 quantitative 3-doctor selection.

Computes:
  - T0-1: Within-doctor rationale ceiling (10 doctors, ~1,800 train -> ~200 val each, n=2,000),
          comparing overlap & exact-set filters for syndrome, treatment, syn+trt, and formula,
          with cluster bootstrap 95% CIs, Holm-Bonferroni p-values, per-doctor table & macro avg.
  - T0-2: P0-T4 200-case pilot per-doctor breakdown + full-pool knn_k5 (same 5 neighbors as
          case_rag_k5) + in-doctor knn_k5/knn_k10 references + case_rag_k5 vs knn_k5 paired test.
  - T0-3: Doctor vs Zero-Shot LLM prior gap across all 10 doctors (Top-20 doctor-specific herbs,
          Top-20 LLM-textbook-biased herbs, val20 vs train1800 representativeness, Jaccard/Cos/TVD/JSD).
  - Part 2: 10x10 disease JSD & herb JSD matrices on canonical train (18,000), exhaustive search over
            all C(10,3)=120 doctor triples, and fixed single-doctor stream manifest
            `data/gancao_emr_rskill/p1_single_doctor_splits.json`.
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.baselines import KNNVotingBaseline
from rskill.data import HerbNormalizer, apply_saved_splits, load_gancao_emr
from rskill.metrics import f1_at_k, ndcg_at_k, precision_at_k
from rskill.schema import CaseGold, CaseInput, MemoryState, Prediction
from rskill.stats import cluster_bootstrap_ci, cluster_paired_bootstrap, holm_bonferroni


def _jsd_base2(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in base 2, bounded in [0, 1]."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    ps, qs = p.sum(), q.sum()
    if ps <= 0 or qs <= 0:
        return 0.0
    p = p / ps
    q = q / qs
    m = 0.5 * (p + q)
    mask_p = p > 0
    mask_q = q > 0
    kl_pm = float(np.sum(p[mask_p] * np.log2(p[mask_p] / m[mask_p])))
    kl_qm = float(np.sum(q[mask_q] * np.log2(q[mask_q] / m[mask_q])))
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def _tvd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    ps, qs = p.sum(), q.sum()
    if ps <= 0 or qs <= 0:
        return 0.0
    return float(0.5 * np.abs(p / ps - q / qs).sum())


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _vote_from_indices(
    row_sims: np.ndarray,
    cand_indices: list[int] | np.ndarray,
    tr_herbs: list[set[str]],
    k: int,
    top_k: int = 5,
) -> list[str]:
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
    return [h for h, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]]


def run_t0_1_within_doctor_rationale(
    train_cases: list[CaseInput],
    val_cases: list[CaseInput],
    golds: dict[str, CaseGold],
    *,
    k: int = 10,
    n_boot: int = 5000,
) -> dict:
    """T0-1: Strictly within-doctor TF-IDF kNN (k=10) + rationale filtering."""
    tr_by_doc: dict[str, list[CaseInput]] = collections.defaultdict(list)
    va_by_doc: dict[str, list[CaseInput]] = collections.defaultdict(list)
    for c in train_cases:
        tr_by_doc[c.doctor_id].append(c)
    for c in val_cases:
        va_by_doc[c.doctor_id].append(c)

    doctors = sorted(tr_by_doc)
    group_by_cid = {c.case_id: c.text_key for c in val_cases}

    filter_names = [
        "same_syndrome_overlap",
        "same_syndrome_exact",
        "same_treatment_overlap",
        "same_treatment_exact",
        "same_syn_and_trt_overlap",
        "same_syn_and_trt_exact",
        "same_formula_overlap",
        "same_formula_exact",
    ]

    base_scores: dict[str, float] = {}
    base_k5_scores: dict[str, float] = {}
    filter_strict_scores: dict[str, dict[str, float]] = {fn: {} for fn in filter_names}
    filter_fb_scores: dict[str, dict[str, float]] = {fn: {} for fn in filter_names}
    filter_pool_sizes: dict[str, list[int]] = {fn: [] for fn in filter_names}
    per_doctor_summary: dict[str, dict] = {}

    for doc in doctors:
        d_tr = tr_by_doc[doc]
        d_va = va_by_doc[doc]
        vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            sublinear_tf=True,
            min_df=2,
            max_features=100000,
        )
        X_tr = vec.fit_transform([c.text for c in d_tr]).astype(np.float32)
        X_va = vec.transform([c.text for c in d_va]).astype(np.float32)
        sim_mat = (X_va @ X_tr.T).toarray()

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
        doc_base: dict[str, float] = {}
        doc_k5: dict[str, float] = {}
        doc_fb: dict[str, dict[str, float]] = {fn: {} for fn in filter_names}
        doc_matched_cnt: dict[str, int] = {fn: 0 for fn in filter_names}

        for vi, c in enumerate(d_va):
            g = golds[c.case_id]
            p_base = _vote_from_indices(sim_mat[vi], all_idx, tr_herbs, k)
            s_base = precision_at_k(p_base, g.herbs, 5)
            base_scores[c.case_id] = s_base
            doc_base[c.case_id] = s_base

            p_k5 = _vote_from_indices(sim_mat[vi], all_idx, tr_herbs, 5)
            s_k5 = precision_at_k(p_k5, g.herbs, 5)
            base_k5_scores[c.case_id] = s_k5
            doc_k5[c.case_id] = s_k5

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
                if cands:
                    pred5 = _vote_from_indices(sim_mat[vi], cands, tr_herbs, k)
                    sc = precision_at_k(pred5, g.herbs, 5)
                    filter_strict_scores[fn][c.case_id] = sc
                    filter_fb_scores[fn][c.case_id] = sc
                    filter_pool_sizes[fn].append(len(cands))
                    doc_fb[fn][c.case_id] = sc
                    doc_matched_cnt[fn] += 1
                else:
                    filter_fb_scores[fn][c.case_id] = s_base
                    doc_fb[fn][c.case_id] = s_base

        d_mean_base = float(np.mean(list(doc_base.values())))
        d_mean_k5 = float(np.mean(list(doc_k5.values())))
        doc_rec = {
            "doctor_id": doc,
            "n_train": len(d_tr),
            "n_val": len(d_va),
            "in_doc_knn_k5": d_mean_k5,
            "in_doc_knn_k10": d_mean_base,
            "filters": {},
        }
        for fn in filter_names:
            fm = float(np.mean(list(doc_fb[fn].values())))
            doc_rec["filters"][fn] = {
                "full_p@5": fm,
                "delta_vs_base": fm - d_mean_base,
                "coverage": doc_matched_cnt[fn] / float(len(d_va)),
                "n_matched": doc_matched_cnt[fn],
            }
        per_doctor_summary[doc] = doc_rec

    base_boot = cluster_bootstrap_ci(base_scores, group_by_cid, n_boot=n_boot, seed=42)
    base_k5_boot = cluster_bootstrap_ci(base_k5_scores, group_by_cid, n_boot=n_boot, seed=42)

    overall_filters: dict[str, dict] = {}
    pvals: dict[str, float] = {}
    for fn in filter_names:
        strict_sc = filter_strict_scores[fn]
        fb_sc = filter_fb_scores[fn]
        strict_boot = (
            cluster_bootstrap_ci(strict_sc, group_by_cid, n_boot=n_boot, seed=42)
            if strict_sc
            else {"mean": 0.0, "ci95": [0.0, 0.0], "n_cases": 0, "n_clusters": 0}
        )
        fb_boot = cluster_bootstrap_ci(fb_sc, group_by_cid, n_boot=n_boot, seed=42)
        paired = cluster_paired_bootstrap(fb_sc, base_scores, group_by_cid, n_boot=n_boot, seed=42)
        paired_strict = (
            cluster_paired_bootstrap(
                strict_sc,
                {cid: base_scores[cid] for cid in strict_sc},
                group_by_cid,
                n_boot=n_boot,
                seed=42,
            )
            if strict_sc
            else None
        )
        pvals[fn] = paired["p_value"]
        macro_full = float(np.mean([per_doctor_summary[d]["filters"][fn]["full_p@5"] for d in doctors]))
        macro_delta = float(np.mean([per_doctor_summary[d]["filters"][fn]["delta_vs_base"] for d in doctors]))
        overall_filters[fn] = {
            "coverage": len(strict_sc) / float(len(val_cases)),
            "n_matched": len(strict_sc),
            "n_total": len(val_cases),
            "mean_cand_pool": float(np.mean(filter_pool_sizes[fn])) if filter_pool_sizes[fn] else 0.0,
            "strict_matched": strict_boot,
            "strict_delta_vs_base": paired_strict,
            "full_with_fallback": fb_boot,
            "full_delta_vs_base": paired,
            "macro_avg_10_doctors_p@5": macro_full,
            "macro_avg_10_doctors_delta": macro_delta,
        }

    holm = holm_bonferroni(pvals)
    for fn, ap in holm.items():
        overall_filters[fn]["full_delta_vs_base"]["p_holm"] = ap

    macro_base_k10 = float(np.mean([per_doctor_summary[d]["in_doc_knn_k10"] for d in doctors]))
    macro_base_k5 = float(np.mean([per_doctor_summary[d]["in_doc_knn_k5"] for d in doctors]))

    return {
        "n_train_total": len(train_cases),
        "n_val_total": len(val_cases),
        "k": k,
        "tfidf_scope": "strictly_per_doctor_train",
        "in_doc_knn_k5": base_k5_boot,
        "in_doc_knn_k10": base_boot,
        "macro_avg_10_doctors_k5": macro_base_k5,
        "macro_avg_10_doctors_k10": macro_base_k10,
        "filters": overall_filters,
        "per_doctor": per_doctor_summary,
    }


def _load_preds_jsonl(path: Path) -> dict[str, Prediction]:
    out: dict[str, Prediction] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            p = Prediction.from_dict(json.loads(line))
            out[p.case_id] = p
    return out


def run_t0_2_pilot_breakdown(
    train_cases: list[CaseInput],
    val_cases: list[CaseInput],
    golds: dict[str, CaseGold],
    pilot_dir: Path,
    *,
    n_boot: int = 5000,
) -> tuple[dict, list[CaseInput], dict[str, Prediction]]:
    """T0-2: P0-T4 200-case per-doctor breakdown + full-pool knn_k5 + in-doctor kNN."""
    pilot_res = json.loads((pilot_dir / "results.json").read_text(encoding="utf-8"))
    eval_ids: list[str] = pilot_res["sample_audit"]["case_ids"]
    val_by_id = {c.case_id: c for c in val_cases}
    eval_cases = [val_by_id[cid] for cid in eval_ids]
    group_by_cid = {c.case_id: c.text_key for c in eval_cases}

    # Load existing P0-T4 predictions
    preds_by_arm: dict[str, dict[str, Prediction]] = {
        "global_freq": _load_preds_jsonl(pilot_dir / "preds_global_freq.jsonl"),
        "zero_shot_llm": _load_preds_jsonl(pilot_dir / "preds_zero_shot_llm.jsonl"),
        "oracle_syn_trt": _load_preds_jsonl(pilot_dir / "preds_oracle_syn_trt.jsonl"),
        "oracle_syn_trt_formula": _load_preds_jsonl(pilot_dir / "preds_oracle_syn_trt_formula.jsonl"),
        "case_rag_k5": _load_preds_jsonl(pilot_dir / "preds_case_rag_k5.jsonl"),
        "knn_k10": _load_preds_jsonl(pilot_dir / "preds_knn_k10.jsonl"),
    }

    # Run full-pool knn_k5 using exact same MemoryState and _TfidfMemoryIndex as CaseRAGBaseline(k=5)
    mem_full = MemoryState()
    for c in train_cases:
        mem_full.add(c, golds[c.case_id], include_rationale=False)
    mem_full.assert_disjoint_from(eval_cases)

    knn5_agent = KNNVotingBaseline(k=5, top_k=15, weighted=True)
    knn5_preds: dict[str, Prediction] = {}
    exact_neighbor_match = 0
    for c in eval_cases:
        pr = knn5_agent.predict(c, mem_full)
        knn5_preds[c.case_id] = pr
        rag_nids = preds_by_arm["case_rag_k5"][c.case_id].meta.get("neighbor_ids", [])
        if pr.meta.get("neighbor_ids", []) == rag_nids:
            exact_neighbor_match += 1
    preds_by_arm["knn_k5"] = knn5_preds

    # Persist knn_k5 predictions for auditability
    knn5_path = pilot_dir / "preds_knn_k5.jsonl"
    with knn5_path.open("w", encoding="utf-8") as fh:
        for c in eval_cases:
            fh.write(json.dumps(knn5_preds[c.case_id].to_dict(), ensure_ascii=False) + "\n")

    # Compute within-doctor knn_k5 and knn_k10 references on the exact same 200 cases
    tr_by_doc: dict[str, list[CaseInput]] = collections.defaultdict(list)
    for c in train_cases:
        tr_by_doc[c.doctor_id].append(c)
    in_doc_k5_preds: dict[str, Prediction] = {}
    in_doc_k10_preds: dict[str, Prediction] = {}
    for doc in sorted(tr_by_doc):
        d_mem = MemoryState()
        for c in tr_by_doc[doc]:
            d_mem.add(c, golds[c.case_id], include_rationale=False)
        a5 = KNNVotingBaseline(k=5, top_k=15, weighted=True)
        a10 = KNNVotingBaseline(k=10, top_k=15, weighted=True)
        for c in eval_cases:
            if c.doctor_id == doc:
                in_doc_k5_preds[c.case_id] = a5.predict(c, d_mem)
                in_doc_k10_preds[c.case_id] = a10.predict(c, d_mem)
    preds_by_arm["in_doc_knn_k5"] = in_doc_k5_preds
    preds_by_arm["in_doc_knn_k10"] = in_doc_k10_preds

    arm_order = [
        "zero_shot_llm",
        "oracle_syn_trt",
        "oracle_syn_trt_formula",
        "case_rag_k5",
        "knn_k5",
        "knn_k10",
        "in_doc_knn_k5",
        "in_doc_knn_k10",
    ]
    p5_by_arm: dict[str, dict[str, float]] = {}
    f1_by_arm: dict[str, dict[str, float]] = {}
    ndcg_by_arm: dict[str, dict[str, float]] = {}
    overall_arms: dict[str, dict] = {}
    for arm in arm_order:
        p5_map = {}
        f1_map = {}
        ndcg_map = {}
        for c in eval_cases:
            pr = preds_by_arm[arm][c.case_id]
            ph = pr.herbs if pr.ok else []
            gh = golds[c.case_id].herbs
            p5_map[c.case_id] = precision_at_k(ph, gh, 5)
            f1_map[c.case_id] = f1_at_k(ph, gh, 5)
            ndcg_map[c.case_id] = ndcg_at_k(ph, gh, 5)
        p5_by_arm[arm] = p5_map
        f1_by_arm[arm] = f1_map
        ndcg_by_arm[arm] = ndcg_map
        overall_arms[arm] = {
            "p@5": cluster_bootstrap_ci(p5_map, group_by_cid, n_boot=n_boot, seed=42),
            "f1@5": cluster_bootstrap_ci(f1_map, group_by_cid, n_boot=n_boot, seed=42),
            "ndcg@5": cluster_bootstrap_ci(ndcg_map, group_by_cid, n_boot=n_boot, seed=42),
        }

    # Per-doctor table
    doctors = sorted({c.doctor_id for c in eval_cases})
    per_doctor: dict[str, dict] = {}
    doc_win_rag = 0
    doc_tie_rag = 0
    doc_loss_rag = 0
    for doc in doctors:
        d_cids = [c.case_id for c in eval_cases if c.doctor_id == doc]
        row = {"doctor_id": doc, "n": len(d_cids)}
        for arm in arm_order:
            row[arm] = float(np.mean([p5_by_arm[arm][cid] for cid in d_cids]))
        diff_doc = row["case_rag_k5"] - row["knn_k5"]
        row["rag_minus_knn_k5"] = diff_doc
        if diff_doc > 1e-12:
            doc_win_rag += 1
        elif diff_doc < -1e-12:
            doc_loss_rag += 1
        else:
            doc_tie_rag += 1
        per_doctor[doc] = row

    # Case-level win/tie/loss for case_rag_k5 vs knn_k5
    case_win = sum(1 for cid in eval_ids if p5_by_arm["case_rag_k5"][cid] > p5_by_arm["knn_k5"][cid] + 1e-12)
    case_loss = sum(1 for cid in eval_ids if p5_by_arm["case_rag_k5"][cid] < p5_by_arm["knn_k5"][cid] - 1e-12)
    case_tie = len(eval_ids) - case_win - case_loss

    rag_vs_knn5 = {
        "p@5": cluster_paired_bootstrap(p5_by_arm["case_rag_k5"], p5_by_arm["knn_k5"], group_by_cid, n_boot=n_boot, seed=42),
        "f1@5": cluster_paired_bootstrap(f1_by_arm["case_rag_k5"], f1_by_arm["knn_k5"], group_by_cid, n_boot=n_boot, seed=42),
        "ndcg@5": cluster_paired_bootstrap(ndcg_by_arm["case_rag_k5"], ndcg_by_arm["knn_k5"], group_by_cid, n_boot=n_boot, seed=42),
        "doctor_win_tie_loss": {"rag_win": doc_win_rag, "tie": doc_tie_rag, "rag_loss": doc_loss_rag},
        "case_win_tie_loss": {"rag_win": case_win, "tie": case_tie, "rag_loss": case_loss},
        "exact_same_5_neighbors_count": exact_neighbor_match,
        "total_eval_cases": len(eval_cases),
    }

    return (
        {
            "n_eval": len(eval_cases),
            "overall": overall_arms,
            "per_doctor": per_doctor,
            "case_rag_k5_vs_knn_k5": rag_vs_knn5,
        },
        eval_cases,
        preds_by_arm["zero_shot_llm"],
    )


def run_t0_3_prior_gap(
    train_cases: list[CaseInput],
    eval_cases: list[CaseInput],
    golds: dict[str, CaseGold],
    zs_preds: dict[str, Prediction],
) -> dict:
    """T0-3: Doctor vs Zero-Shot LLM prior gap across 10 doctors + overall."""
    doctors = sorted({c.doctor_id for c in eval_cases})
    tr_by_doc: dict[str, list[CaseInput]] = collections.defaultdict(list)
    for c in train_cases:
        tr_by_doc[c.doctor_id].append(c)
    va_by_doc: dict[str, list[CaseInput]] = collections.defaultdict(list)
    for c in eval_cases:
        va_by_doc[c.doctor_id].append(c)

    def _spectrum_stats(doc_c_val: list[CaseInput], doc_c_train: list[CaseInput]) -> dict:
        n_val = len(doc_c_val)
        n_tr = len(doc_c_train)
        cnt_doc_val: collections.Counter[str] = collections.Counter()
        cnt_llm_val: collections.Counter[str] = collections.Counter()
        cnt_doc_tr: collections.Counter[str] = collections.Counter()
        len_doc_val, len_llm_val = [], []

        for c in doc_c_val:
            gh = set(golds[c.case_id].herbs)
            pr = zs_preds[c.case_id]
            ph = set(pr.herbs) if pr.ok else set()
            len_doc_val.append(len(gh))
            len_llm_val.append(len(ph))
            cnt_doc_val.update(gh)
            cnt_llm_val.update(ph)
        for c in doc_c_train:
            cnt_doc_tr.update(set(golds[c.case_id].herbs))

        vocab = sorted(set(cnt_doc_val) | set(cnt_llm_val) | set(cnt_doc_tr))
        p_doc_val = np.array([cnt_doc_val[h] / n_val for h in vocab], dtype=float)
        p_llm_val = np.array([cnt_llm_val[h] / n_val for h in vocab], dtype=float)
        p_doc_tr = np.array([cnt_doc_tr[h] / n_tr for h in vocab], dtype=float)

        # Top-20 / Top-50 sets
        top20_doc_val = {h for h, _ in sorted(cnt_doc_val.items(), key=lambda kv: (-kv[1], kv[0]))[:20]}
        top50_doc_val = {h for h, _ in sorted(cnt_doc_val.items(), key=lambda kv: (-kv[1], kv[0]))[:50]}
        top20_llm_val = {h for h, _ in sorted(cnt_llm_val.items(), key=lambda kv: (-kv[1], kv[0]))[:20]}
        top50_llm_val = {h for h, _ in sorted(cnt_llm_val.items(), key=lambda kv: (-kv[1], kv[0]))[:50]}
        top20_doc_tr = {h for h, _ in sorted(cnt_doc_tr.items(), key=lambda kv: (-kv[1], kv[0]))[:20]}
        top50_doc_tr = {h for h, _ in sorted(cnt_doc_tr.items(), key=lambda kv: (-kv[1], kv[0]))[:50]}

        def _jacc(a: set[str], b: set[str]) -> float:
            return len(a & b) / float(len(a | b)) if (a or b) else 0.0

        # Top-20 Doctor-specific (P_doc_val - P_llm_val descending)
        doc_spec_rows = []
        for h in vocab:
            dv = cnt_doc_val[h] / n_val
            lv = cnt_llm_val[h] / n_val
            dt = cnt_doc_tr[h] / n_tr
            diff = dv - lv
            if diff > 0:
                doc_spec_rows.append({
                    "herb": h,
                    "p_doc_val": round(dv, 4),
                    "p_llm_val": round(lv, 4),
                    "delta_doc_minus_llm": round(diff, 4),
                    "p_doc_train": round(dt, 4),
                })
        doc_spec_rows.sort(key=lambda r: (-r["delta_doc_minus_llm"], -r["p_doc_train"], r["herb"]))

        # Top-20 LLM-textbook-biased (P_llm_val - P_doc_val descending)
        llm_bias_rows = []
        for h in vocab:
            dv = cnt_doc_val[h] / n_val
            lv = cnt_llm_val[h] / n_val
            dt = cnt_doc_tr[h] / n_tr
            diff = lv - dv
            if diff > 0:
                llm_bias_rows.append({
                    "herb": h,
                    "p_llm_val": round(lv, 4),
                    "p_doc_val": round(dv, 4),
                    "delta_llm_minus_doc": round(diff, 4),
                    "p_doc_train": round(dt, 4),
                })
        llm_bias_rows.sort(key=lambda r: (-r["delta_llm_minus_doc"], -r["p_llm_val"], r["p_doc_train"], r["herb"]))

        return {
            "n_val": n_val,
            "n_train": n_tr,
            "mean_herbs_doc_val": round(float(np.mean(len_doc_val)), 2),
            "mean_herbs_llm_val": round(float(np.mean(len_llm_val)), 2),
            "unique_herbs_doc_val": len(cnt_doc_val),
            "unique_herbs_llm_val": len(cnt_llm_val),
            "val_vs_llm": {
                "top20_jaccard": round(_jacc(top20_doc_val, top20_llm_val), 4),
                "top50_jaccard": round(_jacc(top50_doc_val, top50_llm_val), 4),
                "freq_cosine": round(_cosine(p_doc_val, p_llm_val), 4),
                "tvd": round(_tvd(p_doc_val, p_llm_val), 4),
                "jsd_base2": round(_jsd_base2(p_doc_val, p_llm_val), 4),
            },
            "train_vs_llm": {
                "top20_jaccard": round(_jacc(top20_doc_tr, top20_llm_val), 4),
                "top50_jaccard": round(_jacc(top50_doc_tr, top50_llm_val), 4),
                "freq_cosine": round(_cosine(p_doc_tr, p_llm_val), 4),
                "tvd": round(_tvd(p_doc_tr, p_llm_val), 4),
                "jsd_base2": round(_jsd_base2(p_doc_tr, p_llm_val), 4),
            },
            "val_vs_train_representativeness": {
                "top20_jaccard": round(_jacc(top20_doc_val, top20_doc_tr), 4),
                "top50_jaccard": round(_jacc(top50_doc_val, top50_doc_tr), 4),
                "freq_cosine": round(_cosine(p_doc_val, p_doc_tr), 4),
            },
            "top20_doctor_specific": doc_spec_rows[:20],
            "top20_llm_textbook_biased": llm_bias_rows[:20],
        }

    per_doctor = {d: _spectrum_stats(va_by_doc[d], tr_by_doc[d]) for d in doctors}
    overall_pooled = _spectrum_stats(eval_cases, train_cases)
    macro_val_vs_llm = {
        k: round(float(np.mean([per_doctor[d]["val_vs_llm"][k] for d in doctors])), 4)
        for k in ("top20_jaccard", "top50_jaccard", "freq_cosine", "tvd", "jsd_base2")
    }
    return {
        "definition": "Presence frequency P(herb in prescription) over full normalized prescription on 20-case val per doctor (n=200 total), cross-checked against ~1,800 train cases per doctor (n=18,000 total). TVD & JSD (base-2) computed on L1-normalized herb probability distributions.",
        "per_doctor": per_doctor,
        "overall_pooled": overall_pooled,
        "macro_avg_10_doctors_val_vs_llm": macro_val_vs_llm,
    }


def run_part2_select_3_doctors_and_splits(
    train_cases: list[CaseInput],
    val_cases: list[CaseInput],
    test_cases: list[CaseInput],
    golds: dict[str, CaseGold],
    out_split_path: Path,
    *,
    n_train_per_doc: int = 500,
    n_val_per_doc: int = 100,
    val_seed: int = 42,
) -> dict:
    """Part 2: 10x10 disease & herb JSD matrices, optimal 3-doctor triple, and fixed splits."""
    tr_by_doc: dict[str, list[CaseInput]] = collections.defaultdict(list)
    va_by_doc: dict[str, list[CaseInput]] = collections.defaultdict(list)
    for c in train_cases:
        tr_by_doc[c.doctor_id].append(c)
    for c in val_cases:
        va_by_doc[c.doctor_id].append(c)
    doctors = sorted(tr_by_doc)
    n_d = len(doctors)

    # Build disease and herb count vectors on canonical train (18,000)
    disease_vocab = sorted({dis for c in train_cases for dis in golds[c.case_id].disease})
    herb_vocab = sorted({h for c in train_cases for h in set(golds[c.case_id].herbs)})
    d2i = {d: i for i, d in enumerate(disease_vocab)}
    h2i = {h: i for i, h in enumerate(herb_vocab)}

    dis_vecs = np.zeros((n_d, len(disease_vocab)), dtype=float)
    hrb_vecs = np.zeros((n_d, len(herb_vocab)), dtype=float)
    doc_profiles: dict[str, dict] = {}
    for di, doc in enumerate(doctors):
        dcnt: collections.Counter[str] = collections.Counter()
        hcnt: collections.Counter[str] = collections.Counter()
        for c in tr_by_doc[doc]:
            g = golds[c.case_id]
            for dis in g.disease:
                dis_vecs[di, d2i[dis]] += 1.0
                dcnt[dis] += 1
            for h in set(g.herbs):
                hrb_vecs[di, h2i[h]] += 1.0
                hcnt[h] += 1
        doc_profiles[doc] = {
            "n_train": len(tr_by_doc[doc]),
            "n_val": len(va_by_doc[doc]),
            "n_unique_diseases": len(dcnt),
            "n_unique_herbs": len(hcnt),
            "top5_diseases": [[k, int(v), round(v / len(tr_by_doc[doc]), 4)] for k, v in dcnt.most_common(5)],
            "top10_herbs": [[k, int(v), round(v / len(tr_by_doc[doc]), 4)] for k, v in hcnt.most_common(10)],
        }

    dis_jsd = np.zeros((n_d, n_d), dtype=float)
    hrb_jsd = np.zeros((n_d, n_d), dtype=float)
    for i in range(n_d):
        for j in range(i + 1, n_d):
            dj = _jsd_base2(dis_vecs[i], dis_vecs[j])
            hj = _jsd_base2(hrb_vecs[i], hrb_vecs[j])
            dis_jsd[i, j] = dis_jsd[j, i] = dj
            hrb_jsd[i, j] = hrb_jsd[j, i] = hj

    tri_i, tri_j = np.triu_indices(n_d, k=1)
    upper_dis = dis_jsd[tri_i, tri_j]
    upper_hrb = hrb_jsd[tri_i, tri_j]
    r_pearson, p_pearson = pearsonr(upper_dis, upper_hrb)
    r_spearman, p_spearman = spearmanr(upper_dis, upper_hrb)

    # Enumerate all C(10,3)=120 triples
    triples = []
    for i, j, k in itertools.combinations(range(n_d), 3):
        pair_d = [dis_jsd[i, j], dis_jsd[i, k], dis_jsd[j, k]]
        pair_h = [hrb_jsd[i, j], hrb_jsd[i, k], hrb_jsd[j, k]]
        triples.append({
            "doctors": [doctors[i], doctors[j], doctors[k]],
            "mean_disease_jsd": round(float(np.mean(pair_d)), 6),
            "min_disease_jsd": round(float(np.min(pair_d)), 6),
            "pairwise_disease_jsd": [round(float(x), 4) for x in pair_d],
            "mean_herb_jsd": round(float(np.mean(pair_h)), 6),
            "min_herb_jsd": round(float(np.min(pair_h)), 6),
        })
    triples.sort(key=lambda t: (-t["mean_disease_jsd"], -t["min_disease_jsd"], t["doctors"]))
    best_triple = triples[0]
    selected_doctors = list(best_triple["doctors"])

    # Also check rank of best_triple under herb JSD
    triples_by_herb = sorted(triples, key=lambda t: (-t["mean_herb_jsd"], -t["min_herb_jsd"], t["doctors"]))
    herb_rank_of_best = next(idx + 1 for idx, t in enumerate(triples_by_herb) if t["doctors"] == selected_doctors)

    # Build deterministic fixed single-doctor stream splits
    test_ids = {c.case_id for c in test_cases}
    test_tkeys = {c.text_key for c in test_cases}
    test_pgids = {c.patient_group_id for c in test_cases}

    split_manifest_doctors: dict[str, dict] = {}
    for doc in selected_doctors:
        d_tr_all = sorted(tr_by_doc[doc], key=lambda c: c.case_id)
        d_va_all = sorted(va_by_doc[doc], key=lambda c: c.case_id)
        assert len(d_tr_all) >= n_train_per_doc, f"Doctor {doc} has only {len(d_tr_all)} train cases"
        assert len(d_va_all) >= n_val_per_doc, f"Doctor {doc} has only {len(d_va_all)} val cases"

        stream_train = d_tr_all[:n_train_per_doc]
        rng = random.Random(val_seed)
        va_pool = list(d_va_all)
        rng.shuffle(va_pool)
        fixed_val = sorted(va_pool[:n_val_per_doc], key=lambda c: c.case_id)

        # Strict isolation assertions
        tr_ids = {c.case_id for c in stream_train}
        va_ids = {c.case_id for c in fixed_val}
        tr_tkeys = {c.text_key for c in stream_train}
        va_tkeys = {c.text_key for c in fixed_val}
        tr_pgids = {c.patient_group_id for c in stream_train}
        va_pgids = {c.patient_group_id for c in fixed_val}

        assert len(tr_ids) == n_train_per_doc and len(va_ids) == n_val_per_doc
        assert not (tr_ids & va_ids), f"case_id overlap for {doc}"
        assert not (tr_tkeys & va_tkeys), f"text_key overlap for {doc}"
        assert not (tr_pgids & va_pgids), f"patient_group_id overlap for {doc}"
        assert not ((tr_ids | va_ids) & test_ids), f"test case_id overlap for {doc}"
        assert not ((tr_tkeys | va_tkeys) & test_tkeys), f"test text_key overlap for {doc}"
        assert not ((tr_pgids | va_pgids) & test_pgids), f"test patient_group_id overlap for {doc}"

        # Check distribution stationarity of first 500 vs full ~1800 train
        cnt_500 = collections.Counter(d for c in stream_train for d in golds[c.case_id].disease)
        cnt_full = collections.Counter(d for c in d_tr_all for d in golds[c.case_id].disease)
        v500 = np.array([cnt_500[d] for d in disease_vocab], dtype=float)
        vfull = np.array([cnt_full[d] for d in disease_vocab], dtype=float)
        stat_jsd = _jsd_base2(v500, vfull)

        split_manifest_doctors[doc] = {
            "doctor_id": doc,
            "n_train_stream": len(stream_train),
            "n_val_fixed": len(fixed_val),
            "checkpoints": [100, 250, 500],
            "unique_train_text_keys": len(tr_tkeys),
            "unique_val_text_keys": len(va_tkeys),
            "unique_train_patient_groups": len(tr_pgids),
            "unique_val_patient_groups": len(va_pgids),
            "train_val_overlap_text_key": 0,
            "train_val_overlap_patient_group_id": 0,
            "train500_vs_trainfull_disease_jsd": round(stat_jsd, 5),
            "train_case_ids": [c.case_id for c in stream_train],
            "val_case_ids": [c.case_id for c in fixed_val],
        }

    manifest = {
        "meta": {
            "dataset": "Gancao-TCM-Instruct",
            "source_split_file": "data/gancao_emr_rskill/splits.json",
            "selection_criterion": "Max mean pairwise disease JSD (base-2) over all C(10,3)=120 triples on canonical train (18,000)",
            "selected_doctors": selected_doctors,
            "smoke_doctor": selected_doctors[0],
            "n_train_stream": n_train_per_doc,
            "n_val_fixed": n_val_per_doc,
            "checkpoints": [100, 250, 500],
            "val_sample_seed": val_seed,
            "train_order": "canonical_case_id_first_500",
        },
        "doctors": split_manifest_doctors,
    }
    out_split_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_split_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_split_path)

    return {
        "n_train_diseases_unique": len(disease_vocab),
        "n_train_herbs_unique": len(herb_vocab),
        "doctors": doctors,
        "disease_jsd_matrix": {
            doctors[i]: {doctors[j]: round(float(dis_jsd[i, j]), 4) for j in range(n_d)}
            for i in range(n_d)
        },
        "herb_jsd_matrix": {
            doctors[i]: {doctors[j]: round(float(hrb_jsd[i, j]), 4) for j in range(n_d)}
            for i in range(n_d)
        },
        "disease_vs_herb_jsd_consistency": {
            "n_pairs": len(upper_dis),
            "pearson_r": round(float(r_pearson), 4),
            "pearson_p": float(p_pearson),
            "spearman_rho": round(float(r_spearman), 4),
            "spearman_p": float(p_spearman),
        },
        "top10_triples_by_disease_jsd": triples[:10],
        "selected_triple": best_triple,
        "selected_triple_rank_by_herb_jsd": herb_rank_of_best,
        "selected_doctor_profiles": {d: doc_profiles[d] for d in selected_doctors},
        "all_doctor_profiles": doc_profiles,
        "split_manifest_path": str(out_split_path.relative_to(ROOT)).replace("\\", "/"),
        "split_verification": {
            d: {k: v for k, v in split_manifest_doctors[d].items() if k not in ("train_case_ids", "val_case_ids")}
            for d in selected_doctors
        },
    }


def main() -> None:
    t0 = time.monotonic()
    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb" / "herb_aliases.json",
        ptm_herbs_path=ROOT / "data" / "raw" / "PTM" / "data" / "herbs_contains.txt",
    )
    print("[P1-T0] Loading Gancao-EMR and canonical splits...", flush=True)
    gc_cases, gc_golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    splits = apply_saved_splits(gc_cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    train_cases, val_cases, test_cases = splits["train"], splits["val"], splits["test"]
    print(f"        Loaded train={len(train_cases)}, val={len(val_cases)}, test={len(test_cases)} (test untouched for eval)", flush=True)

    print("[T0-1] Running within-doctor rationale ceiling analysis (n=2,000, 10 doctors)...", flush=True)
    t0_1 = run_t0_1_within_doctor_rationale(train_cases, val_cases, gc_golds, k=10, n_boot=5000)
    print(f"       in_doc_knn_k10={t0_1['in_doc_knn_k10']['mean']*100:.2f}% | "
          f"+syn(ov)={t0_1['filters']['same_syndrome_overlap']['full_delta_vs_base']['diff']*100:+.2f}pp (p_holm={t0_1['filters']['same_syndrome_overlap']['full_delta_vs_base']['p_holm']:.4f}) | "
          f"+trt(ov)={t0_1['filters']['same_treatment_overlap']['full_delta_vs_base']['diff']*100:+.2f}pp (p_holm={t0_1['filters']['same_treatment_overlap']['full_delta_vs_base']['p_holm']:.4f}) | "
          f"+frm(ov)={t0_1['filters']['same_formula_overlap']['full_delta_vs_base']['diff']*100:+.2f}pp (p_holm={t0_1['filters']['same_formula_overlap']['full_delta_vs_base']['p_holm']:.4f})",
          flush=True)

    print("[T0-2] Running P0-T4 200-case per-doctor breakdown + knn_k5...", flush=True)
    t0_2, eval_cases_200, zs_preds_200 = run_t0_2_pilot_breakdown(
        train_cases, val_cases, gc_golds, ROOT / "runs" / "p0_t4_pilot", n_boot=5000
    )
    rvk = t0_2["case_rag_k5_vs_knn_k5"]
    print(f"       case_rag_k5={t0_2['overall']['case_rag_k5']['p@5']['mean']*100:.2f}% vs "
          f"knn_k5={t0_2['overall']['knn_k5']['p@5']['mean']*100:.2f}% | "
          f"delta={rvk['p@5']['diff']*100:+.2f}pp (p={rvk['p@5']['p_value']:.4f}) | "
          f"exact_same_5_neighbors={rvk['exact_same_5_neighbors_count']}/200 | "
          f"doc W/T/L={rvk['doctor_win_tie_loss']}", flush=True)

    print("[T0-3] Computing Doctor vs Zero-Shot LLM prior gap across 10 doctors...", flush=True)
    t0_3 = run_t0_3_prior_gap(train_cases, eval_cases_200, gc_golds, zs_preds_200)
    print(f"       Pooled val vs LLM: top20_jacc={t0_3['overall_pooled']['val_vs_llm']['top20_jaccard']:.3f}, "
          f"cos={t0_3['overall_pooled']['val_vs_llm']['freq_cosine']:.3f}, "
          f"TVD={t0_3['overall_pooled']['val_vs_llm']['tvd']:.3f}, "
          f"JSD={t0_3['overall_pooled']['val_vs_llm']['jsd_base2']:.3f} | "
          f"Macro-10doc: {t0_3['macro_avg_10_doctors_val_vs_llm']}", flush=True)

    print("[Part 2] Selecting 3 maximally diverse doctors via 10x10 disease JSD & writing fixed splits...", flush=True)
    part2 = run_part2_select_3_doctors_and_splits(
        train_cases,
        val_cases,
        test_cases,
        gc_golds,
        ROOT / "data" / "gancao_emr_rskill" / "p1_single_doctor_splits.json",
    )
    print(f"       Selected 3 doctors: {part2['selected_triple']['doctors']} | "
          f"mean_dis_jsd={part2['selected_triple']['mean_disease_jsd']:.4f}, "
          f"min_dis_jsd={part2['selected_triple']['min_disease_jsd']:.4f}, "
          f"mean_herb_jsd={part2['selected_triple']['mean_herb_jsd']:.4f} "
          f"(herb rank #{part2['selected_triple_rank_by_herb_jsd']}/120) | "
          f"dis-vs-herb JSD Pearson r={part2['disease_vs_herb_jsd_consistency']['pearson_r']:.3f}",
          flush=True)

    out = {
        "t0_1_within_doctor_rationale": t0_1,
        "t0_2_pilot200_breakdown": t0_2,
        "t0_3_prior_gap": t0_3,
        "part2_doctor_selection": part2,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    out_path = ROOT / "runs" / "p1_t0_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved full P1-T0 results to {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
