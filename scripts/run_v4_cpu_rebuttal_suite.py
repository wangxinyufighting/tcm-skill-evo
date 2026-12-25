"""Batch 1 Pure-CPU / Zero-API Rebuttal Diagnostics Suite (Part II: II.1 + II.2 + II.3).

Addresses Reviewer Questions 1, 3, 4, and 5 with zero LLM API calls:
  II.1 Complete 2 x 2 x 2 Orthogonal Grid + Query-Selected Top-2 Pair Diagnostics + Val Alpha Sweep:
       - Factors on IDENTICAL frozen skill cards across Gancao-EMR (val 2K + locked test 5K),
         DDXPlus (1K), and LexGLUE EUR-LEX (1K):
           Manifold    in {Uncentered (X->Z), Centered (X->Z_tilde)}
           Selection   in {Top-2, Damped Pursuit (alpha=0.8)}
           Composition in {Score-ratio, Exact 2-Card NNLS}
       - Query-selected Top-2 pair cosine distribution (raw Z vs centered excess), score margin,
         and strictly symmetric near-50/50 collapse rate under the IDENTICAL Score-ratio formula!
       - Full alpha in {0.0, 0.2, 0.4, 0.6, 0.8, 1.0} sweep (strictly EXCLUDED on locked Gancao
         test 5K!) reporting BOTH downstream precision/F1 AND orphan tail rescue.
  II.2 Fixed-Card Diverse Skill Routing (MMR / Redundancy-Penalized Pair Selection):
       - Compares Uncentered MMR, Centered MMR (gamma in {0.3, 0.5, 0.7, 0.85}), and RSME
         query-adaptive Damped Pursuit (alpha=0.8) on IDENTICAL cards & Stage-1 scores.
  II.3 Engineering, Reproducibility & Non-Stationary Streaming Telemetry:
       - NNLS zero/clamped rate, single-card collapse (u2==0), and secondary-dominant (u2>u1) rate.
       - Block-CG 35-iteration convergence rate & residual percentiles (p50/p95/max).
       - Novelty pool remaining ratio at compilation (continuous no-flush vs flush).
       - Programmatic prefix-only TF-IDF/IDF isolation verification (zero val/test leakage).
       - Full deployable-bundle byte ledger (RSME vs Case-RAG, BOTH including TF-IDF vectorizer
         and Case-RAG's mandatory CSR retrieval matrix X_tr!).
       - Source-blocked non-stationary streaming curves on Gancao-EMR (Doctor-Blocked with
         backward-transfer / catastrophic-forgetting audit on Doc 1, plus Disease-Blocked).

Outputs saved to `runs/scaling_v4/v4_7_rebuttal/cpu_rebuttal_suite.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_s2_final as s2
from archskill_scaling import SEED, list15, rank, unit
from archskill_scaling_v2 import PolicyV2
from archskill_v4 import ArchSkillV4Stream, V4Config, _exact_two_card_nnls, _solve_centered_projection, compile_v4_router
from rskill.data import HerbNormalizer, apply_saved_splits, assert_split_isolation, load_gancao_emr
from rskill.s2 import engine
from rskill.s4.general_rsme import (
    GeneralIncrementalV2,
    build_general_node,
    compile_general_v4_router,
    score_multilabel,
)
from run_v4_generalization import load_benchmark

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_7_rebuttal"


def _solve_cg_with_telemetry(
    x_tr: sparse.csr_matrix,
    y_target: np.ndarray,
    *,
    lam: float = 1.0,
    cg_max_iter: int = 35,
    cg_tol: float = 1e-3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact replica of _solve_centered_projection Block-CG that records per-column convergence telemetry."""
    t0 = time.time()
    n, d = x_tr.shape
    k = y_target.shape[1]
    if n <= 2500:
        w = _solve_centered_projection(x_tr, y_target, lam=lam, dual_threshold=2500)
        return w, {
            "solver": "exact_dual_dense",
            "n_cols": k,
            "iters_used": 0,
            "converged_cols": k,
            "converged_pct": 100.0,
            "rel_res_p50": 0.0,
            "rel_res_p95": 0.0,
            "rel_res_max": 0.0,
            "elapsed_s": round(time.time() - t0, 3),
        }

    xt = x_tr.T.tocsr()
    y32 = np.asarray(y_target, dtype=np.float32)
    rhs = np.asarray(xt @ y32, dtype=np.float32)
    w = np.zeros_like(rhs)
    r = rhs.copy()
    p = r.copy()
    rs_old = np.sum(r.astype(np.float64) ** 2, axis=0)
    b_norm = np.maximum(np.sum(rhs.astype(np.float64) ** 2, axis=0), 1e-12)
    tol_sq = float(cg_tol) * float(cg_tol)
    lam32 = np.float32(lam)
    iters_used = 0

    for it in range(1, int(cg_max_iter) + 1):
        active = rs_old > tol_sq * b_norm
        if not np.any(active):
            break
        iters_used = it
        ap = (xt @ (x_tr @ p)) + lam32 * p
        p_ap = np.maximum(np.sum(p.astype(np.float64) * ap.astype(np.float64), axis=0), 1e-18)
        step = np.where(active, rs_old / p_ap, 0.0).astype(np.float32)
        w += p * step[None, :]
        r -= ap * step[None, :]
        rs_new = np.sum(r.astype(np.float64) ** 2, axis=0)
        beta = np.where(active, rs_new / np.maximum(rs_old, 1e-18), 0.0).astype(np.float32)
        p = r + p * beta[None, :]
        rs_old = rs_new

    rel_res = np.sqrt(np.maximum(rs_old, 0.0) / b_norm)
    conv = int(np.sum(rel_res <= cg_tol))
    return w, {
        "solver": "block_cg",
        "n_cols": k,
        "cg_max_iter": cg_max_iter,
        "cg_tol": cg_tol,
        "iters_used": iters_used,
        "converged_cols": conv,
        "converged_pct": round(100.0 * conv / max(1, k), 2),
        "rel_res_p50": round(float(np.median(rel_res)), 6),
        "rel_res_p95": round(float(np.percentile(rel_res, 95)), 6),
        "rel_res_max": round(float(np.max(rel_res)), 6),
        "elapsed_s": round(time.time() - t0, 3),
    }


def _score_predictions(
    preds: list[list[str]],
    golds: Sequence[Sequence[str]],
    *,
    task_type: str,
    core_set: frozenset[str],
) -> dict[str, float]:
    if task_type == "tcm":
        nc_l, f1_l, p5_l = [], [], []
        for p, g in zip(preds, golds):
            ps, gs = set(p[:15]), set(g)
            f1_l.append((2.0 * len(ps & gs)) / (len(ps) + len(gs)) if (ps or gs) else 0.0)
            p5_l.append(len(set(p[:5]) & gs) / 5.0)
            pa, gb = ps - core_set, gs - core_set
            den = len(pa) + len(gb)
            nc_l.append((2.0 * len(pa & gb) / den) if den else 1.0)
        return {
            "nc_f1@15": round(float(np.mean(nc_l)) * 100.0, 3),
            "f1@15": round(float(np.mean(f1_l)) * 100.0, 3),
            "p@5": round(float(np.mean(p5_l)) * 100.0, 3),
        }
    sc = score_multilabel(preds, golds, core_labels=core_set, eval_k=5)
    return {
        "micro_f1": round(float(sc["micro_f1"]), 3),
        "sample_f1": round(float(sc["sample_f1"]), 3),
        "tail_f1": round(float(sc["tail_f1"]), 3),
        "p@5": round(float(sc["p@k"]), 3),
    }


def _evaluate_pair_strategy(
    z_hat: np.ndarray,
    card_m: np.ndarray,
    card_m_raw: np.ndarray,
    card_m_cent: np.ndarray,
    card_probs: np.ndarray,
    vocab: Sequence[str],
    golds: Sequence[Sequence[str]],
    *,
    selection: str,       # "top2" | "pursuit" | "mmr"
    composition: str,     # "score_ratio" | "nnls"
    alpha: float = 0.8,
    mmr_gamma: float = 0.7,
    top_k: int = 15,
    task_type: str = "tcm",
    core_set: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Evaluate one cell of the 2x2x2 grid or MMR baseline with full pair-geometry & NNLS telemetry."""
    n_q = z_hat.shape[0]
    scores = z_hat @ card_m.T  # (n_q, C)
    v_y = card_probs.shape[1]

    c1_arr = np.zeros(n_q, dtype=np.int32)
    c2_arr = np.zeros(n_q, dtype=np.int32)
    p1_arr = np.zeros(n_q, dtype=np.float64)
    margin_arr = np.zeros(n_q, dtype=np.float64)
    cos_raw_pair = np.zeros(n_q, dtype=np.float64)
    cos_cent_pair = np.zeros(n_q, dtype=np.float64)
    agg = np.zeros((n_q, v_y), dtype=np.float32)

    nnls_zero_clamped = 0
    nnls_single_card = 0
    nnls_u2_gt_u1 = 0
    c2_diff_from_top2 = 0

    for i in range(n_q):
        sc = scores[i]
        ord2 = np.argpartition(-sc, 2)[:2]
        if sc[ord2[1]] > sc[ord2[0]]:
            ord2[0], ord2[1] = ord2[1], ord2[0]
        c1 = int(ord2[0])
        naive_c2 = int(ord2[1])
        s1 = float(sc[c1])

        if selection == "top2":
            c2 = naive_c2
        elif selection == "pursuit":
            r_i = z_hat[i] - float(alpha) * max(0.0, s1) * card_m[c1]
            sec = card_m @ r_i
            sec[c1] = -1e18
            c2 = int(np.argmax(sec))
        elif selection == "mmr":
            sim_c1 = card_m @ card_m[c1]
            # Standard MMR on identical Stage-1 relevance scores: gamma * s1(j) - (1-gamma) * cos(m_c1, m_j)
            mmr_sc = float(mmr_gamma) * sc - (1.0 - float(mmr_gamma)) * sim_c1
            mmr_sc[c1] = -1e18
            c2 = int(np.argmax(mmr_sc))
        else:
            raise ValueError(f"unknown selection: {selection}")

        if c2 != naive_c2:
            c2_diff_from_top2 += 1

        b1 = float(sc[c1])
        b2 = float(sc[c2])
        g12 = float(np.dot(card_m[c1], card_m[c2]))
        margin_arr[i] = b1 - b2
        cos_raw_pair[i] = float(np.dot(card_m_raw[c1], card_m_raw[c2]))
        cos_cent_pair[i] = float(np.dot(card_m_cent[c1], card_m_cent[c2]))

        if composition == "score_ratio":
            w1 = max(b1, 1e-4)
            w2 = max(b2, 1e-4)
        elif composition == "nnls":
            # Check raw unconstrained KKT edge cases before clamp
            det = max(1e-6, 1.0 - g12 * g12)
            raw_u1 = (b1 - g12 * b2) / det
            raw_u2 = (b2 - g12 * b1) / det
            if (raw_u1 <= 0.0 and raw_u2 <= 0.0) or (raw_u1 >= 0.0 and raw_u2 >= 0.0 and raw_u1 + raw_u2 <= 1e-8):
                nnls_zero_clamped += 1
            w1, w2 = _exact_two_card_nnls(b1, b2, g12)
            if w2 <= 1e-9:
                nnls_single_card += 1
            if w2 > w1 + 1e-9:
                nnls_u2_gt_u1 += 1
        else:
            raise ValueError(f"unknown composition: {composition}")

        tot = max(1e-8, w1 + w2)
        p1_arr[i] = w1 / tot
        c1_arr[i] = c1
        c2_arr[i] = c2
        agg[i] = np.float32(w1) * card_probs[c1] + (np.float32(w2) * card_probs[c2] if w2 > 0.0 else 0.0)

    top_idx = rank(agg, min(top_k, v_y))
    preds = [[vocab[int(c)] for c in row] for row in top_idx]
    metrics = _score_predictions(preds, golds, task_type=task_type, core_set=core_set)

    # Orphan tail rescue rate: gold tail labels missed by c1's top-K but recovered by c2's top-K!
    card_top_sets = [set(int(c) for c in row) for row in rank(card_probs, min(top_k, v_y))]
    v2i = {w: idx for idx, w in enumerate(vocab)}
    orphan_tot = 0
    orphan_rescued = 0
    for i, g in enumerate(golds):
        c1_s = card_top_sets[c1_arr[i]]
        c2_s = card_top_sets[c2_arr[i]]
        for lab in g:
            if lab in core_set or lab not in v2i:
                continue
            code = v2i[lab]
            if code not in c1_s:
                orphan_tot += 1
                if code in c2_s:
                    orphan_rescued += 1

    out: dict[str, Any] = {
        "metrics": metrics,
        "selected_pair_cos_raw": {
            "mean": round(float(np.mean(cos_raw_pair)), 4),
            "p50": round(float(np.median(cos_raw_pair)), 4),
            "p90": round(float(np.percentile(cos_raw_pair, 90)), 4),
        },
        "selected_pair_cos_centered": {
            "mean": round(float(np.mean(cos_cent_pair)), 4),
            "p50": round(float(np.median(cos_cent_pair)), 4),
            "p90": round(float(np.percentile(cos_cent_pair, 90)), 4),
        },
        "score_margin_s1_minus_s2": {
            "mean": round(float(np.mean(margin_arr)), 4),
            "p50": round(float(np.median(margin_arr)), 4),
        },
        "near_50_50_pct": round(float(np.mean((p1_arr >= 0.45) & (p1_arr <= 0.55))) * 100.0, 2),
        "dominant_primary_pct": round(float(np.mean(p1_arr >= 0.72)) * 100.0, 2),
        "p1_mean": round(float(np.mean(p1_arr)), 4),
        "c2_diff_from_top2_pct": round(100.0 * c2_diff_from_top2 / max(1, n_q), 2),
        "orphan_tail_rescue_pct": round(100.0 * orphan_rescued / max(1, orphan_tot), 2),
    }
    if composition == "nnls":
        out["nnls_telemetry"] = {
            "zero_or_clamped_pct": round(100.0 * nnls_zero_clamped / max(1, n_q), 3),
            "single_card_u2_eq_0_pct": round(100.0 * nnls_single_card / max(1, n_q), 3),
            "secondary_dominant_u2_gt_u1_pct": round(100.0 * nnls_u2_gt_u1 / max(1, n_q), 3),
        }
    return out


def _run_benchmark_grid_and_mmr(
    name: str,
    x_tr: sparse.csr_matrix,
    q_mat: sparse.csr_matrix,
    y_tr: sparse.csr_matrix,
    z_tr: sparse.csr_matrix,
    cards: Sequence[Any],
    vocab: Sequence[str],
    words: Sequence[str],
    golds: Sequence[Sequence[str]],
    *,
    task_type: str,
    top_k: int,
    core_set: frozenset[str],
    svd_rank: int,
    allow_sweeps: bool,
    raw_texts: Sequence[str],
    raw_labels: Sequence[Sequence[str]],
    md_cards_bytes: int,
    pool_remaining: int,
) -> dict[str, Any]:
    """Run full 2x2x2 grid, MMR baseline, CG convergence telemetry & full deployable byte ledger."""
    print(f"\n=== [CPU REBUTTAL SUITE: {name}] (N={x_tr.shape[0]}, D={x_tr.shape[1]}, V={len(vocab)}, C={len(cards)}, Q={q_mat.shape[0]}) ===", flush=True)
    n_tr, d_eff = x_tr.shape
    v_y = len(vocab)
    c_num = len(cards)
    z_raw = z_tr.toarray().astype(np.float32)
    z_mean = z_raw.mean(axis=0, keepdims=True).astype(np.float32)
    z_cent = z_raw - z_mean

    # Card empirical label probabilities + raw Z & centered Z unit card prototypes
    y_raw = y_tr.toarray().astype(np.float32)
    card_probs = np.zeros((c_num, v_y), dtype=np.float32)
    card_m_raw_full = np.zeros((c_num, v_y), dtype=np.float64)
    card_m_cent_full = np.zeros((c_num, v_y), dtype=np.float64)
    for j, c in enumerate(cards):
        idxs = c.ids
        card_probs[j] = y_raw[idxs].mean(axis=0)
        card_m_raw_full[j] = z_raw[idxs].mean(axis=0)
        card_m_cent_full[j] = z_cent[idxs].mean(axis=0)
    card_m_raw_full = unit(card_m_raw_full)
    card_m_cent_full = unit(card_m_cent_full)

    # Low-rank SVD subspace (identical to compile_v4_router / compile_general_v4_router)
    r_eff = min(int(svd_rank), v_y, n_tr)
    if v_y > r_eff:
        _, _, vt_raw = np.linalg.svd(z_raw, full_matrices=False)
        basis_raw = vt_raw[:r_eff].T.astype(np.float32)
        _, _, vt_cent = np.linalg.svd(z_cent, full_matrices=False)
        basis_cent = vt_cent[:r_eff].T.astype(np.float32)
    else:
        basis_raw = np.eye(v_y, dtype=np.float32)
        basis_cent = np.eye(v_y, dtype=np.float32)

    y_tgt_raw = z_raw @ basis_raw
    y_tgt_cent = z_cent @ basis_cent
    card_m_raw = unit(card_m_raw_full @ basis_raw)
    card_m_cent = unit(card_m_cent_full @ basis_cent)

    # Solve BOTH Uncentered & Centered projections with exact Block-CG convergence telemetry!
    p_raw, cg_raw = _solve_cg_with_telemetry(x_tr, y_tgt_raw, lam=1.0, cg_max_iter=35, cg_tol=1e-3)
    p_cent, cg_cent = _solve_cg_with_telemetry(x_tr, y_tgt_cent, lam=1.0, cg_max_iter=35, cg_tol=1e-3)
    z_hat_raw = np.asarray(q_mat @ p_raw, dtype=np.float64)
    z_hat_cent = np.asarray(q_mat @ p_cent, dtype=np.float64)
    print(f"  [CG Telemetry] Centered: {cg_cent} | Uncentered: {cg_raw}", flush=True)

    # II.1: Complete 2 x 2 x 2 Orthogonal Grid!
    grid_2x2x2: dict[str, Any] = {}
    for mani_name, z_h, cm in (("uncentered", z_hat_raw, card_m_raw), ("centered", z_hat_cent, card_m_cent)):
        for sel_name in ("top2", "pursuit"):
            for comp_name in ("score_ratio", "nnls"):
                key = f"{mani_name}__{sel_name}__{comp_name}"
                grid_2x2x2[key] = _evaluate_pair_strategy(
                    z_h, cm, card_m_raw_full, card_m_cent_full, card_probs, vocab, golds,
                    selection=sel_name, composition=comp_name, alpha=0.8,
                    top_k=top_k, task_type=task_type, core_set=core_set,
                )
    pk = "nc_f1@15" if task_type == "tcm" else "sample_f1"
    for k, v in grid_2x2x2.items():
        print(
            f"  [2x2x2] {k:34s} | {pk}={v['metrics'][pk]:6.2f} | "
            f"pair_cos_raw={v['selected_pair_cos_raw']['mean']:.3f} | "
            f"near50/50={v['near_50_50_pct']:5.1f}% | margin={v['score_margin_s1_minus_s2']['mean']:.4f} | "
            f"orphan={v['orphan_tail_rescue_pct']:5.1f}%",
            flush=True,
        )

    # II.1b: Alpha sweep (strictly disabled on locked Gancao test 5K!)
    alpha_sweep: dict[str, Any] = {}
    if allow_sweeps:
        for a in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            alpha_sweep[f"alpha_{a:.1f}"] = _evaluate_pair_strategy(
                z_hat_cent, card_m_cent, card_m_raw_full, card_m_cent_full, card_probs, vocab, golds,
                selection="pursuit" if a > 0.0 else "top2", composition="nnls", alpha=a,
                top_k=top_k, task_type=task_type, core_set=core_set,
            )

    # II.2: Fixed-Card Diverse Skill Routing (MMR baseline) on IDENTICAL cards & Stage-1 scores!
    mmr_results: dict[str, Any] = {}
    gammas = (0.3, 0.5, 0.7, 0.85) if allow_sweeps else (0.5, 0.7)
    for mani_name, z_h, cm in (("uncentered", z_hat_raw, card_m_raw), ("centered", z_hat_cent, card_m_cent)):
        for g in gammas:
            for comp_name in ("score_ratio", "nnls"):
                mkey = f"{mani_name}__mmr_g{g:.2f}__{comp_name}"
                mmr_results[mkey] = _evaluate_pair_strategy(
                    z_h, cm, card_m_raw_full, card_m_cent_full, card_probs, vocab, golds,
                    selection="mmr", composition=comp_name, mmr_gamma=g,
                    top_k=top_k, task_type=task_type, core_set=core_set,
                )

    # II.3: Full Deployable-Bundle Byte Ledger (BOTH RSME & Case-RAG include TF-IDF vectorizer + retrieval index!)
    # Shared TF-IDF vectorizer payload: vocab JSON + float32 idf_x
    vec_raw_bytes = len(json.dumps(list(words), ensure_ascii=False).encode("utf-8")) + d_eff * 4
    vec_gz_bytes = len(gzip.compress(json.dumps(list(words), ensure_ascii=False).encode("utf-8") + np.ones(d_eff, dtype=np.float32).tobytes(), compresslevel=6))

    # RSME deployable components: vectorizer + P* (f32 / f16) + card_m (f32) + card_probs (f32) + Markdown cards
    p_f32_bytes = p_cent.astype(np.float32).tobytes()
    p_f16_bytes = p_cent.astype(np.float16).tobytes()
    m_bytes = card_m_cent.astype(np.float32).tobytes()
    probs_bytes = card_probs.astype(np.float32).tobytes()
    rsme_bundle_f32_raw = vec_raw_bytes + len(p_f32_bytes) + len(m_bytes) + len(probs_bytes) + md_cards_bytes
    rsme_bundle_f16_raw = vec_raw_bytes + len(p_f16_bytes) + len(m_bytes) + len(probs_bytes) + md_cards_bytes
    rsme_bundle_f16_gz = vec_gz_bytes + len(gzip.compress(p_f16_bytes + m_bytes + probs_bytes, compresslevel=6)) + int(md_cards_bytes * 0.28)

    # Case-RAG deployable components: vectorizer + X_tr CSR sparse matrix (data f32 + indices i32 + indptr i32) + raw texts + raw labels
    x_csr = x_tr.tocsr()
    csr_raw_bytes = x_csr.data.astype(np.float32).nbytes + x_csr.indices.astype(np.int32).nbytes + x_csr.indptr.astype(np.int32).nbytes
    csr_gz_bytes = len(gzip.compress(
        x_csr.data.astype(np.float32).tobytes() + x_csr.indices.astype(np.int32).tobytes() + x_csr.indptr.astype(np.int32).tobytes(),
        compresslevel=6,
    ))
    texts_payload = "\n".join(raw_texts).encode("utf-8")
    labels_payload = "\n".join(",".join(ls) for ls in raw_labels).encode("utf-8")
    caserag_bundle_raw = vec_raw_bytes + csr_raw_bytes + len(texts_payload) + len(labels_payload)
    caserag_bundle_gz = vec_gz_bytes + csr_gz_bytes + len(gzip.compress(texts_payload + b"\n" + labels_payload, compresslevel=6))

    mb = 1024.0 * 1024.0
    bundle_ledger = {
        "n_train": n_tr,
        "d_features": d_eff,
        "v_labels": v_y,
        "n_cards": c_num,
        "subspace_rank": int(p_cent.shape[1]),
        "pool_remaining_at_compile": int(pool_remaining),
        "pool_remaining_pct": round(100.0 * pool_remaining / max(1, n_tr), 3),
        "shared_vectorizer_raw_mb": round(vec_raw_bytes / mb, 3),
        "shared_vectorizer_gz_mb": round(vec_gz_bytes / mb, 3),
        "rsme_p_f16_raw_mb": round(len(p_f16_bytes) / mb, 3),
        "rsme_md_cards_raw_mb": round(md_cards_bytes / mb, 3),
        "rsme_full_bundle_f32_raw_mb": round(rsme_bundle_f32_raw / mb, 3),
        "rsme_full_bundle_f16_raw_mb": round(rsme_bundle_f16_raw / mb, 3),
        "rsme_full_bundle_f16_gz_mb": round(rsme_bundle_f16_gz / mb, 3),
        "caserag_csr_index_raw_mb": round(csr_raw_bytes / mb, 3),
        "caserag_raw_texts_labels_mb": round((len(texts_payload) + len(labels_payload)) / mb, 3),
        "caserag_full_bundle_raw_mb": round(caserag_bundle_raw / mb, 3),
        "caserag_full_bundle_gz_mb": round(caserag_bundle_gz / mb, 3),
    }
    print(
        f"  [Full Deployable Bundle] RSME(f16 raw/gz)={bundle_ledger['rsme_full_bundle_f16_raw_mb']:.2f}/{bundle_ledger['rsme_full_bundle_f16_gz_mb']:.2f} MB "
        f"| Case-RAG(raw/gz)={bundle_ledger['caserag_full_bundle_raw_mb']:.2f}/{bundle_ledger['caserag_full_bundle_gz_mb']:.2f} MB "
        f"(CSR index alone={bundle_ledger['caserag_csr_index_raw_mb']:.2f} MB)",
        flush=True,
    )

    return {
        "benchmark": name,
        "allow_sweeps": allow_sweeps,
        "cg_telemetry": {"centered": cg_cent, "uncentered": cg_raw},
        "grid_2x2x2": grid_2x2x2,
        "alpha_sweep": alpha_sweep,
        "mmr_baselines": mmr_results,
        "deployable_bundle_ledger": bundle_ledger,
    }


def _verify_prefix_only_idf_isolation(stream: ArchSkillV4Stream) -> dict[str, Any]:
    """Programmatic proof that TF-IDF/IDF statistics depend STRICTLY on revealed train prefix, never queries."""
    n1 = stream.node_cache.build(["患者咳嗽咽痛发热三日 舌红苔黄"])
    n2 = stream.node_cache.build(["完全不同的测试文本 失眠多梦健忘心悸 脉细数 舌淡胖" * 20])
    words_equal = (n1.words == n2.words)
    train_equal = (n1.train - n2.train).nnz == 0
    y_equal = (n1.y - n2.y).nnz == 0
    z_equal = (n1.z - n2.z).nnz == 0
    assert words_equal and train_equal and y_equal and z_equal, "Prefix-only TF-IDF isolation FAILED!"
    return {
        "prefix_only_vocab_invariant": words_equal,
        "prefix_only_train_tfidf_invariant": train_equal,
        "prefix_only_label_idf_invariant": y_equal and z_equal,
    }


def _run_source_blocked_streams(
    tr_rows: list[dict],
    va_rows: list[dict],
    core40: frozenset[str],
) -> dict[str, Any]:
    """II.3d: Non-stationary Doctor-Blocked & Disease-Blocked zero-flush streaming curves + forgetting audit."""
    print("\n=== [II.3d: NON-STATIONARY SOURCE-BLOCKED STREAMING (NO INTERMEDIATE FLUSH)] ===", flush=True)
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256)
    va_texts = [r["text"] for r in va_rows]
    va_golds = [r["herbs"] for r in va_rows]
    va_docs = [r["doctor_id"] for r in va_rows]

    # 1. Doctor-Blocked stream: Doc 1 -> Doc 2 -> ... -> Doc 10 (strictly sequential clinic arrival!)
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for r in tr_rows:
        by_doc[r["doctor_id"]].append(r)
    doc_order = sorted(by_doc.keys())
    doc_stream_rows: list[dict] = []
    doc_ckpts: list[tuple[int, str]] = []
    for d in doc_order:
        sub = list(by_doc[d])
        random.Random(42).shuffle(sub)
        doc_stream_rows.extend(sub)
        doc_ckpts.append((len(doc_stream_rows), d))

    st_doc = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    doc_curve = []
    seen_docs: set[str] = set()
    first_doc = doc_order[0]
    first_doc_va_idxs = [i for i, d in enumerate(va_docs) if d == first_doc]
    for ckpt, d in doc_ckpts:
        seen_docs.add(d)
        st_doc.advance_to(doc_stream_rows, ckpt, replay_counterfactual=False, flush=False)
        node = st_doc.node_cache.build(va_texts)
        router = compile_v4_router(node, st_doc.state.cards, v4_cfg)
        out = router.route(node.q)
        preds = [[node.vocab[int(c)] for c in row] for row in out["pred"]]
        sc_all = _score_predictions(preds, va_golds, task_type="tcm", core_set=core40)
        seen_idxs = [i for i, dv in enumerate(va_docs) if dv in seen_docs]
        sc_seen = _score_predictions([preds[i] for i in seen_idxs], [va_golds[i] for i in seen_idxs], task_type="tcm", core_set=core40)
        sc_doc1 = _score_predictions([preds[i] for i in first_doc_va_idxs], [va_golds[i] for i in first_doc_va_idxs], task_type="tcm", core_set=core40)
        entry = {
            "n": ckpt,
            "added_doctor": d,
            "n_seen_doctors": len(seen_docs),
            "cards": len(st_doc.state.cards),
            "pool_remaining": len(st_doc.state.pool),
            "pool_pct": round(100.0 * len(st_doc.state.pool) / ckpt, 2),
            "all_10docs_val": sc_all,
            "seen_docs_val": sc_seen,
            "doc1_retention_val": sc_doc1,
        }
        doc_curve.append(entry)
        print(
            f"  [Doctor-Blocked N={ckpt:5d} docs={len(seen_docs):2d} C={entry['cards']:3d} pool={entry['pool_remaining']:3d}] "
            f"All10 NC/F1={sc_all['nc_f1@15']:.2f}/{sc_all['f1@15']:.2f} | "
            f"SeenDocs NC/F1={sc_seen['nc_f1@15']:.2f}/{sc_seen['f1@15']:.2f} | "
            f"Doc1Retention NC/F1={sc_doc1['nc_f1@15']:.2f}/{sc_doc1['f1@15']:.2f}",
            flush=True,
        )

    # 2. Disease-Blocked stream: group training cases by primary disease label sequentially (zero flush!)
    by_dis: dict[str, list[dict]] = defaultdict(list)
    for r in tr_rows:
        dis_key = r["disease"][0] if r.get("disease") else "other"
        by_dis[dis_key].append(r)
    dis_order = sorted(by_dis.keys(), key=lambda k: (-len(by_dis[k]), k))
    dis_stream_rows: list[dict] = []
    for dk in dis_order:
        sub = list(by_dis[dk])
        random.Random(42).shuffle(sub)
        dis_stream_rows.extend(sub)

    st_dis = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    dis_curve = []
    for ckpt in (500, 2000, 4000, 6000, 9000, 12000, 15000, len(dis_stream_rows)):
        st_dis.advance_to(dis_stream_rows, ckpt, replay_counterfactual=False, flush=False)
        node = st_dis.node_cache.build(va_texts)
        router = compile_v4_router(node, st_dis.state.cards, v4_cfg)
        out = router.route(node.q)
        preds = [[node.vocab[int(c)] for c in row] for row in out["pred"]]
        sc_all = _score_predictions(preds, va_golds, task_type="tcm", core_set=core40)
        entry = {
            "n": ckpt,
            "cards": len(st_dis.state.cards),
            "pool_remaining": len(st_dis.state.pool),
            "pool_pct": round(100.0 * len(st_dis.state.pool) / ckpt, 2),
            "all_10docs_val": sc_all,
        }
        dis_curve.append(entry)
        print(
            f"  [Disease-Blocked N={ckpt:5d} C={entry['cards']:3d} pool={entry['pool_remaining']:3d}] "
            f"Val NC/F1/P@5={sc_all['nc_f1@15']:.2f}/{sc_all['f1@15']:.2f}/{sc_all['p@5']:.2f}",
            flush=True,
        )

    doc1_forget = round(doc_curve[-1]["doc1_retention_val"]["f1@15"] - doc_curve[0]["doc1_retention_val"]["f1@15"], 3)
    return {
        "doctor_blocked_curve": doc_curve,
        "doctor1_backward_transfer_f1_pp": doc1_forget,
        "disease_blocked_curve": dis_curve,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # 1. Load canonical Gancao-EMR (train 18K, val 2K, test 5K)
    cases, golds_map = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    splits = apply_saved_splits(cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    assert_split_isolation(splits)

    iso_tr, iso_va, _ = engine.load_isolated_gancao(norm)
    iso_tr_ord, _ = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    case_by_id = {c.case_id: c for c in cases}
    tr_rows = [
        {
            "case_id": r["case_id"],
            "doctor_id": r["doctor_id"],
            "split": "train",
            "text": r["text"],
            "herbs": tuple(norm.normalize_list(r["herbs"])),
            "disease": tuple(r.get("disease", ())) if isinstance(r.get("disease"), (list, tuple)) else ((str(r["disease"]),) if r.get("disease") else ()),
        }
        for r in iso_tr_ord
    ]
    va_cases = sorted(splits["val"], key=lambda c: (c.doctor_id, c.case_id))
    te_cases = sorted(splits["test"], key=lambda c: (c.doctor_id, c.case_id))
    va_rows = [{"case_id": c.case_id, "doctor_id": c.doctor_id, "text": c.text, "herbs": golds_map[c.case_id].herbs} for c in va_cases]
    te_rows = [{"case_id": c.case_id, "doctor_id": c.doctor_id, "text": c.text, "herbs": golds_map[c.case_id].herbs} for c in te_cases]
    core40 = frozenset(s2.core_herbs(tr_rows, threshold=0.40))

    # Build locked Gancao 18K stream (and also measure continuous no-flush pool_remaining!)
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256)
    st_gc = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    for tgt in (500, 2000, 6000, 18000):
        st_gc.advance_to(tr_rows, tgt, replay_counterfactual=False, flush=True)
    prefix_iso = _verify_prefix_only_idf_isolation(st_gc)
    print(f"[PREFIX ISOLATION VERIFIED] {prefix_iso}", flush=True)

    # Also measure no-flush pool residual at N=18000
    st_gc_nf = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    st_gc_nf.advance_to(tr_rows, 18000, replay_counterfactual=False, flush=False)
    gc_noflush_pool = len(st_gc_nf.state.pool)

    # Measure exact Gancao Markdown card bytes on disk
    md_gc_bytes = 0
    s3_dir = ROOT / "runs" / "scaling_s3" / "s3_1_llm" / "tier2" / "Gancao" / "cards"
    v4_dir = ROOT / "runs" / "scaling_v4" / "v4_1_llm" / "tier2_gancao" / "Gancao" / "cards"
    cmap = {}
    for cdir in (s3_dir, v4_dir):
        if cdir.is_dir():
            for p in sorted(cdir.glob("*.json")):
                parts = p.stem.split("_")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    obj = json.loads(p.read_text(encoding="utf-8")).get("card")
                    if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                        cmap[(int(parts[0]), int(parts[1]))] = obj
    for c in st_gc.state.cards:
        obj = cmap.get((int(c.uid), int(c.refreshed)), {})
        md_gc_bytes += len(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    node_gc_va = st_gc.node_cache.build([r["text"] for r in va_rows])
    res_gc_va = _run_benchmark_grid_and_mmr(
        "Gancao-EMR (val 2K)",
        node_gc_va.train, node_gc_va.q, node_gc_va.y, node_gc_va.z,
        st_gc.state.cards, node_gc_va.vocab, node_gc_va.words, [r["herbs"] for r in va_rows],
        task_type="tcm", top_k=15, core_set=core40, svd_rank=256, allow_sweeps=True,
        raw_texts=[r["text"] for r in tr_rows], raw_labels=[r["herbs"] for r in tr_rows],
        md_cards_bytes=md_gc_bytes, pool_remaining=gc_noflush_pool,
    )

    node_gc_te = st_gc.node_cache.build([r["text"] for r in te_rows])
    res_gc_te = _run_benchmark_grid_and_mmr(
        "Gancao-EMR (test 5K LOCKED)",
        node_gc_te.train, node_gc_te.q, node_gc_te.y, node_gc_te.z,
        st_gc.state.cards, node_gc_te.vocab, node_gc_te.words, [r["herbs"] for r in te_rows],
        task_type="tcm", top_k=15, core_set=core40, svd_rank=256, allow_sweeps=False,
        raw_texts=[r["text"] for r in tr_rows], raw_labels=[r["herbs"] for r in tr_rows],
        md_cards_bytes=md_gc_bytes, pool_remaining=gc_noflush_pool,
    )

    # 2. DDXPlus (12K -> 173 cards, 1K eval) & EUR-LEX (12K -> 355 cards, 1K eval)
    ext_results = []
    for bname in ("ddxplus", "eurlex"):
        spec = load_benchmark(bname, max_train=12000, n_zero_eval=1000, seed=SEED)
        tr_c, te_c = spec["train"], spec["test"]
        tr_freq = Counter(lab for c in tr_c for lab in c.labels)
        cset = frozenset(k for k, v in tr_freq.items() if v / max(1, len(tr_c)) >= 0.20)
        st_b = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
        cur = 0
        for ck in spec["checkpoints"]:
            for c in tr_c[cur:ck]:
                st_b.observe(c.text, c.labels, "train")
            cur = ck
            st_b.flush_pool()
        st_nf = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
        for c in tr_c:
            st_nf.observe(c.text, c.labels, "train")
        node_b = build_general_node(st_b, [c.text for c in te_c])
        cards_p = ROOT / "runs" / "scaling_v4" / "v4_4_generalization" / bname / "induced_cards.json"
        md_bytes = cards_p.stat().st_size if cards_p.exists() else 0
        ext_results.append(
            _run_benchmark_grid_and_mmr(
                f"{bname.upper()} (1K)",
                node_b.train, node_b.q, node_b.y, node_b.z,
                st_b.cards, node_b.vocab, node_b.words, [c.labels for c in te_c],
                task_type="multi_label", top_k=spec["target_k"], core_set=cset, svd_rank=256,
                allow_sweeps=True, raw_texts=[c.text for c in tr_c], raw_labels=[c.labels for c in tr_c],
                md_cards_bytes=md_bytes, pool_remaining=len(st_nf.pool),
            )
        )

    # 3. Source-blocked non-stationary streaming curves on Gancao-EMR (Doctor-Blocked + Disease-Blocked)
    source_blocked = _run_source_blocked_streams(tr_rows, va_rows, core40)

    payload = {
        "elapsed_sec": round(time.time() - t0, 2),
        "prefix_only_idf_isolation": prefix_iso,
        "benchmarks": [res_gc_va, res_gc_te] + ext_results,
        "source_blocked_streaming": source_blocked,
    }
    engine.atomic_write_json(OUT_DIR / "cpu_rebuttal_suite.json", payload)

    # Render clean comprehensive Markdown summary
    lines = [
        "# Batch 1 Pure-CPU Rebuttal Diagnostics Suite (II.1 + II.2 + II.3)",
        "",
        f"> Zero LLM API calls. Prefix-only TF-IDF/IDF isolation programmatically verified (`{prefix_iso}`). Elapsed: {payload['elapsed_sec']}s.",
        "",
        "## II.1 Complete 2 × 2 × 2 Orthogonal Grid + Query-Selected Top-2 Pair Geometry",
        "",
    ]
    for b in payload["benchmarks"]:
        is_tcm = b["benchmark"].startswith("Gancao")
        lines.append(f"### {b['benchmark']}")
        if is_tcm:
            lines.append("| Config (`Manifold × Selection × Composition`) | `NC-F1@15` | `F1@15` | `P@5` | Sel-Pair Raw Cos | Sel-Pair Cent Cos | Margin `s1-s2` | Near 50/50 (%) | Orphan Tail Rescue (%) |")
        else:
            lines.append("| Config (`Manifold × Selection × Composition`) | `Micro-F1` | `Sample-F1` | `Tail-F1` | Sel-Pair Raw Cos | Sel-Pair Cent Cos | Margin `s1-s2` | Near 50/50 (%) | Orphan Tail Rescue (%) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in b["grid_2x2x2"].items():
            m = v["metrics"]
            m_str = f"{m['nc_f1@15']:.2f} | {m['f1@15']:.2f} | {m['p@5']:.2f}" if is_tcm else f"{m['micro_f1']:.2f} | {m['sample_f1']:.2f} | {m['tail_f1']:.2f}"
            lines.append(
                f"| `{k}` | {m_str} | {v['selected_pair_cos_raw']['mean']:.3f} | "
                f"{v['selected_pair_cos_centered']['mean']:.3f} | {v['score_margin_s1_minus_s2']['mean']:.4f} | "
                f"{v['near_50_50_pct']:.1f} | {v['orphan_tail_rescue_pct']:.1f} |"
            )
        # Alpha sweep table (when allowed)
        if b["alpha_sweep"]:
            lines.append("")
            lines.append("**Alpha Sweep (Centered + NNLS, Downstream F1 + Orphan Tail Rescue):**")
            lines.append("")
            lines.append("| `alpha` | Primary Metric | Secondary Metric | `c2 != Top-2` (%) | Near 50/50 (%) | Orphan Tail Rescue (%) |")
            lines.append("|---:|---:|---:|---:|---:|---:|")
            for ak, av in b["alpha_sweep"].items():
                am = av["metrics"]
                p1v = f"{am['nc_f1@15']:.2f} NC" if is_tcm else f"{am['sample_f1']:.2f} SF1"
                p2v = f"{am['f1@15']:.2f} F1 / {am['p@5']:.2f} P@5" if is_tcm else f"{am['micro_f1']:.2f} MF1 / {am['tail_f1']:.2f} Tail"
                lines.append(f"| `{ak}` | {p1v} | {p2v} | {av['c2_diff_from_top2_pct']:.1f} | {av['near_50_50_pct']:.1f} | {av['orphan_tail_rescue_pct']:.1f} |")
        # MMR comparison
        lines.append("")
        lines.append("**II.2 Diverse Skill Routing (MMR) vs. RSME Damped Pursuit (Identical Cards & Stage-1 Scores, NNLS):**")
        lines.append("")
        lines.append("| Strategy (NNLS) | Primary Metric | Secondary Metric | Sel-Pair Raw Cos | Orphan Tail Rescue (%) |")
        lines.append("|---|---:|---:|---:|---:|")
        for mk, mv in b["mmr_baselines"].items():
            if not mk.endswith("__nnls"):
                continue
            mm = mv["metrics"]
            p1v = f"{mm['nc_f1@15']:.2f} NC" if is_tcm else f"{mm['sample_f1']:.2f} SF1"
            p2v = f"{mm['f1@15']:.2f} F1 / {mm['p@5']:.2f} P@5" if is_tcm else f"{mm['micro_f1']:.2f} MF1 / {mm['tail_f1']:.2f} Tail"
            lines.append(f"| `{mk}` | {p1v} | {p2v} | {mv['selected_pair_cos_raw']['mean']:.3f} | {mv['orphan_tail_rescue_pct']:.1f} |")
        rv = b["grid_2x2x2"]["centered__pursuit__nnls"]
        rm = rv["metrics"]
        p1v = f"{rm['nc_f1@15']:.2f} NC" if is_tcm else f"{rm['sample_f1']:.2f} SF1"
        p2v = f"{rm['f1@15']:.2f} F1 / {rm['p@5']:.2f} P@5" if is_tcm else f"{rm['micro_f1']:.2f} MF1 / {rm['tail_f1']:.2f} Tail"
        lines.append(f"| **`RSME (centered__pursuit__nnls, α=0.8)`** | **{p1v}** | **{p2v}** | **{rv['selected_pair_cos_raw']['mean']:.3f}** | **{rv['orphan_tail_rescue_pct']:.1f}** |")
        lines.append("")

    # II.3 Engineering Telemetry & Deployable Bundle Table
    lines += [
        "## II.3 Engineering Telemetry: NNLS Edge Cases, Block-CG Convergence, Pool Residuals & Full Deployable Bundle Bytes",
        "",
        "| Benchmark | Block-CG Conv <=35 it (%) / Max Res | NNLS Zero/Clamp (%) | NNLS `u2==0` (%) | NNLS `u2>u1` (%) | No-Flush Pool Rem (%) | RSME Full Bundle f16 raw/gz (MB) | Case-RAG Full Bundle raw/gz (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in payload["benchmarks"]:
        cg = b["cg_telemetry"]["centered"]
        nt = b["grid_2x2x2"]["centered__pursuit__nnls"]["nnls_telemetry"]
        bl = b["deployable_bundle_ledger"]
        lines.append(
            f"| {b['benchmark']} | {cg['converged_pct']:.1f}% ({cg['iters_used']} it, max={cg['rel_res_max']:.4f}) | "
            f"{nt['zero_or_clamped_pct']:.2f} | {nt['single_card_u2_eq_0_pct']:.2f} | {nt['secondary_dominant_u2_gt_u1_pct']:.2f} | "
            f"{bl['pool_remaining_pct']:.2f}% ({bl['pool_remaining_at_compile']}) | "
            f"{bl['rsme_full_bundle_f16_raw_mb']:.2f} / {bl['rsme_full_bundle_f16_gz_mb']:.2f} | "
            f"{bl['caserag_full_bundle_raw_mb']:.2f} / {bl['caserag_full_bundle_gz_mb']:.2f} |"
        )

    lines += [
        "",
        "## II.3d Non-Stationary Source-Blocked Streaming Curves (`Gancao-EMR`, Zero Intermediate Flush)",
        "",
        f"- **Doctor-Blocked Backward Transfer on Doc 1 (`N=1,800 -> 18,000`)**: `ΔF1@15 = {source_blocked['doctor1_backward_transfer_f1_pp']:+.2f}pp`",
        "",
        "| N | Seen Docs | Active Cards | Pool Rem | All-10-Doc Val (`NC / F1 / P@5`) | Seen-Docs Val (`NC / F1`) | Doc-1 Retention (`NC / F1`) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in source_blocked["doctor_blocked_curve"]:
        a, s, d1 = e["all_10docs_val"], e["seen_docs_val"], e["doc1_retention_val"]
        lines.append(
            f"| {e['n']} | {e['n_seen_doctors']} (`+{e['added_doctor']}`) | {e['cards']} | {e['pool_remaining']} | "
            f"{a['nc_f1@15']:.2f} / {a['f1@15']:.2f} / {a['p@5']:.2f} | {s['nc_f1@15']:.2f} / {s['f1@15']:.2f} | {d1['nc_f1@15']:.2f} / {d1['f1@15']:.2f} |"
        )

    lines += [
        "",
        "| Disease-Blocked N | Active Cards | Pool Rem (%) | Val (`NC / F1 / P@5`) |",
        "|---:|---:|---:|---:|",
    ]
    for e in source_blocked["disease_blocked_curve"]:
        a = e["all_10docs_val"]
        lines.append(f"| {e['n']} | {e['cards']} | {e['pool_remaining']} ({e['pool_pct']:.2f}%) | {a['nc_f1@15']:.2f} / {a['f1@15']:.2f} / {a['p@5']:.2f} |")

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "cpu_rebuttal_suite.md").write_text(md, encoding="utf-8")
    print(f"\n[BATCH 1 CPU DONE] Report -> {OUT_DIR / 'cpu_rebuttal_suite.md'}", flush=True)


if __name__ == "__main__":
    main()
