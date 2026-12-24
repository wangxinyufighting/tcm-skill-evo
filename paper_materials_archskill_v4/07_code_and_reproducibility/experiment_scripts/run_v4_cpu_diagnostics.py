"""Pure-CPU / 0-API Reviewer Diagnostic Suite for ArchSkill v4 (RSME).

Covers three high-ROI reviewer diagnostics across all 5 benchmarks
(Gancao-EMR [val & locked test], PTM-Unique, FiNER-139, LexGLUE EUR-LEX, DDXPlus)
with ZERO network calls and ZERO modifications to locked hyperparameters (lam=1.0, alpha=0.8):

  1.1 Direct Supervised TF-IDF Ridge Baselines (X_t -> Z_t, X_t -> Delta_Z + z_bar,
      X_t -> Y_bin, X_t -> Y_cent + y_bar) vs. RSME Offline Routing (CDM-SP + OSP),
      ArchSkill v2 (EB-DAMR-4), Case-RAG-5, and kNN-10, with paired bootstrap 95% CI
      and Holm-Bonferroni p-values.
  1.2 Direct Shared-Prior Collapse Geometric Diagnostics:
      ||z_bar||_2 / ||delta_c||_2, pre- vs post-centering pairwise inter-card cosine,
      selected Top-2 card redundancy (raw cos, centered cos, Top-K label Jaccard),
      Top-1/Top-2 score margins & 50/50 weight collapse rates, and alpha sweep
      (alpha in {0.0, 0.4, 0.6, 0.8, 1.0}) for secondary-card divergence & tail recall
      (including companion-free / uncovered-by-c1 tail rescue recall).
  1.4 Complete Lifecycle Cost & Byte Ledger:
      training-time retained structures, recompilation frequency/cost, card create/split/
      refine/audit counts, exact serialized deployment bytes (P*, M, card_probs, TF-IDF,
      induced Markdown cards, ledgers vs. Case-RAG raw memory), and 4-stage inference
      latency breakdown (TF-IDF Vectorization / Router Kernel / Prompt Build / LLM E2E).

Outputs saved to `runs/scaling_v4/v4_5_reviewer_diagnostics/cpu_diagnostics.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

from collections import Counter
from dataclasses import asdict
import gzip
import io
import json
from pathlib import Path
import sys
import time
from time import perf_counter_ns
from typing import Any, Callable, Sequence

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from archskill_scaling import SEED, list15, rank, terms, unit
from archskill_scaling_v2 import PolicyV2
from archskill_v3 import _build_eb_damr_4_operator, _score_eb_damr_4
from archskill_v4 import (
    ArchSkillV4Stream,
    V4Config,
    _exact_two_card_nnls,
    _solve_centered_projection,
    compile_v4_router,
)
from rskill.data import HerbNormalizer, apply_saved_splits, assert_split_isolation, load_gancao_emr
from rskill.s2 import engine
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt, render_card_markdown_v4
from rskill.s4.general_rsme import (
    GeneralIncrementalV2,
    build_general_node,
    build_general_v4_reader_prompt,
    compile_general_v4_router,
    route_knn_vote,
    route_v2_eb_damr,
    score_multilabel,
    score_singlelabel,
    tokenize_english,
)
from run_v4_generalization import load_benchmark

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_5_reviewer_diagnostics"
V4_LLM_DIR = ROOT / "runs" / "scaling_v4" / "v4_1_llm"
S3_LLM_DIR = ROOT / "runs" / "scaling_s3" / "s3_1_llm"
GEN_DIR = ROOT / "runs" / "scaling_v4" / "v4_4_generalization"


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], *, n_boot: int = 5000, seed: int = SEED) -> dict[str, float]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    null_means = means - obs
    p = float((np.sum(np.abs(null_means) >= abs(obs)) + 1.0) / (n_boot + 1.0))
    return {"delta": round(obs, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4), "p": round(p, 6)}


def holm_adjust(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for r_idx, orig_idx in enumerate(order):
        val = min(1.0, float(pvals[orig_idx]) * float(m - r_idx))
        running = max(running, val)
        adj[orig_idx] = round(running, 6)
    return adj


def _csr_bytes(mat: sparse.csr_matrix) -> int:
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def _gzip_bytes(raw: bytes) -> int:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6) as gz:
        gz.write(raw)
    return len(buf.getvalue())


def _npz_bytes(compressed: bool = False, **arrays: np.ndarray) -> int:
    buf = io.BytesIO()
    if compressed:
        np.savez_compressed(buf, **arrays)
    else:
        np.savez(buf, **arrays)
    return len(buf.getvalue())


def _mb(n_bytes: int) -> float:
    return round(float(n_bytes) / (1024.0 * 1024.0), 4)


def _score_tcm_per_case(
    preds: Sequence[Sequence[str]],
    gold_sets: Sequence[set[str]],
    core_set: set[str],
) -> dict[str, Any]:
    n = len(preds)
    nc = np.zeros(n, dtype=np.float64)
    f1 = np.zeros(n, dtype=np.float64)
    p5 = np.zeros(n, dtype=np.float64)
    tail_rec = np.zeros(n, dtype=np.float64)
    for i, (p_raw, g) in enumerate(zip(preds, gold_sets)):
        p = list(dict.fromkeys(p_raw))[:15]
        ps = set(p)
        f1[i] = (2.0 * len(ps & g)) / (15.0 + len(g)) if g else 0.0
        p5[i] = len(set(p[:5]) & g) / 5.0
        pa, gb = ps - core_set, g - core_set
        den = len(pa) + len(gb)
        nc[i] = (2.0 * len(pa & gb) / den) if den else 1.0
        tail_rec[i] = (len(pa & gb) / len(gb)) if gb else 1.0
    return {
        "metrics": {
            "nc_f1@15": round(float(nc.mean() * 100.0), 4),
            "f1@15": round(float(f1.mean() * 100.0), 4),
            "p@5": round(float(p5.mean() * 100.0), 4),
            "tail_recall": round(float(tail_rec.mean() * 100.0), 4),
        },
        "per_case": {
            "nc_f1@15": (nc * 100.0).tolist(),
            "f1@15": (f1 * 100.0).tolist(),
            "p@5": (p5 * 100.0).tolist(),
            "tail_recall": (tail_rec * 100.0).tolist(),
        },
    }


def _score_general_per_case(
    preds: Sequence[Sequence[str]],
    golds: Sequence[Sequence[str]],
    *,
    task_type: str,
    core_set: frozenset[str],
    rare_tail_set: frozenset[str] | None = None,
) -> dict[str, Any]:
    if task_type == "single_label":
        sc = score_singlelabel(preds, golds)
        # Also compute rare-class recall (labels with train freq < 1%)
        rare_hits, rare_tot = 0, 0
        pc_acc = [float(x["acc@1"]) for x in sc["per_case"]]
        pc_r2 = [float(x["recall@2"]) for x in sc["per_case"]]
        for p, g in zip(preds, golds):
            g_lab = g[0] if g else ""
            if rare_tail_set and g_lab in rare_tail_set:
                rare_tot += 1
                if p and p[0] == g_lab:
                    rare_hits += 1
        metrics = {k: v for k, v in sc.items() if k != "per_case"}
        metrics["rare_tail_acc@1"] = round(100.0 * rare_hits / max(1, rare_tot), 4)
        return {
            "metrics": metrics,
            "per_case": {"acc@1": pc_acc, "recall@2": pc_r2},
        }
    sc = score_multilabel(preds, golds, core_labels=core_set, eval_k=5)
    # Tail recall per case
    t_rec = []
    for p, g in zip(preds, golds):
        ps, gs = set(p), set(g)
        gt = gs - core_set
        pt = ps - core_set
        t_rec.append(100.0 * len(pt & gt) / len(gt) if gt else 100.0)
    metrics = {k: v for k, v in sc.items() if k != "per_case"}
    metrics["tail_recall"] = round(float(np.mean(t_rec)), 4)
    return {
        "metrics": metrics,
        "per_case": {
            "sample_f1": [float(x["sample_f1"]) for x in sc["per_case"]],
            "tail_f1": [float(x["tail_f1"]) for x in sc["per_case"]],
            "p@k": [float(x["p@k"]) for x in sc["per_case"]],
            "tail_recall": t_rec,
        },
    }


def _topk_labels_from_scores(score_mat: np.ndarray, vocab: Sequence[str], k: int, *, require_positive: bool = False) -> list[list[str]]:
    k_eff = min(int(k), score_mat.shape[1])
    top_cols = rank(score_mat, k_eff)
    out = []
    for i, row in enumerate(top_cols):
        if require_positive:
            labs = [vocab[int(c)] for c in row if score_mat[i, int(c)] > 0.0]
            if not labs:
                labs = [vocab[int(row[0])]]
            out.append(labs)
        else:
            out.append([vocab[int(c)] for c in row])
    return out


def _solve_ridge_chunked_scores(
    x_tr: sparse.csr_matrix,
    q_mat: sparse.csr_matrix,
    target_mat: np.ndarray,
    *,
    lam: float = 1.0,
    chunk_cols: int = 64,
    cg_max_iter: int = 35,
    cg_tol: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """Memory-lean exact Block-CG ridge solve: computes Q @ (X^T X + lam I)^{-1} X^T Y in column chunks."""
    t0 = time.time()
    n_q = q_mat.shape[0]
    n_cols = target_mat.shape[1]
    scores = np.zeros((n_q, n_cols), dtype=np.float64)
    for c0 in range(0, n_cols, chunk_cols):
        c1 = min(n_cols, c0 + chunk_cols)
        p_chunk = _solve_centered_projection(
            x_tr,
            target_mat[:, c0:c1],
            lam=lam,
            dual_threshold=2500,
            cg_max_iter=cg_max_iter,
            cg_tol=cg_tol,
        )
        scores[:, c0:c1] = np.asarray(q_mat @ p_chunk, dtype=np.float64)
    return scores, time.time() - t0


def _direct_ridge_suite(
    x_tr: sparse.csr_matrix,
    q_mat: sparse.csr_matrix,
    y_mat: sparse.csr_matrix,
    z_mat: sparse.csr_matrix,
    vocab: Sequence[str],
    *,
    top_k: int,
    lam: float = 1.0,
) -> dict[str, Any]:
    """Run exact Direct Supervised TF-IDF Ridge baselines on identical X_t -> Z_t / Y_t.

    Uses chunked Block-CG (64 cols/block) and exact algebraic rank-1 centering:
      (X^T X + lam I)^{-1} X^T (M - 1 m^T) = P_M - a_1 m^T,  a_1 = (X^T X + lam I)^{-1} X^T 1
    giving mathematically identical predictions with ~10x lower peak RAM.
    """
    n, d = x_tr.shape
    v_y = len(vocab)
    p_bytes = int(d * v_y * 4)

    z_raw = z_mat.toarray().astype(np.float32)
    z_mean = z_raw.mean(axis=0, keepdims=True).astype(np.float64)

    y_raw = y_mat.toarray().astype(np.float32)
    y_mean = y_raw.mean(axis=0, keepdims=True).astype(np.float64)

    # Single 1-column vector solve for exact algebraic centering across both Z and Y
    ones = np.ones((n, 1), dtype=np.float32)
    qa1, t_a1 = _solve_ridge_chunked_scores(x_tr, q_mat, ones, lam=lam, chunk_cols=1)

    sc_z, t_z = _solve_ridge_chunked_scores(x_tr, q_mat, z_raw, lam=lam, chunk_cols=64)
    sc_dz_only = sc_z - (qa1 @ z_mean)
    sc_dz_plus = sc_dz_only + z_mean

    sc_y, t_y = _solve_ridge_chunked_scores(x_tr, q_mat, y_raw, lam=lam, chunk_cols=64)
    sc_yc_plus = (sc_y - (qa1 @ y_mean)) + y_mean

    out: dict[str, Any] = {
        "direct_ridge_z": {
            "preds": _topk_labels_from_scores(sc_z, vocab, top_k),
            "fit_sec": round(t_z, 2),
            "p_shape": [int(d), int(v_y)],
            "p_mb_f32": _mb(p_bytes),
            "scores": sc_z,
        },
        "direct_ridge_dz_plus_mean": {
            "preds": _topk_labels_from_scores(sc_dz_plus, vocab, top_k),
            "fit_sec": round(t_z + t_a1, 2),
            "p_shape": [int(d), int(v_y)],
            "p_mb_f32": _mb(p_bytes),
        },
        "direct_ridge_dz_only": {
            "preds": _topk_labels_from_scores(sc_dz_only, vocab, top_k),
            "fit_sec": round(t_z + t_a1, 2),
            "p_shape": [int(d), int(v_y)],
            "p_mb_f32": _mb(p_bytes),
        },
        "direct_ridge_y_bin": {
            "preds": _topk_labels_from_scores(sc_y, vocab, top_k),
            "fit_sec": round(t_y, 2),
            "p_shape": [int(d), int(v_y)],
            "p_mb_f32": _mb(p_bytes),
        },
        "direct_ridge_y_cent_plus_mean": {
            "preds": _topk_labels_from_scores(sc_yc_plus, vocab, top_k),
            "fit_sec": round(t_y + t_a1, 2),
            "p_shape": [int(d), int(v_y)],
            "p_mb_f32": _mb(p_bytes),
        },
    }
    return out


def _knn_vote_generic(
    x_tr: sparse.csr_matrix,
    q_mat: sparse.csr_matrix,
    y_tr: sparse.csr_matrix,
    vocab: Sequence[str],
    *,
    k: int,
    top_k: int,
) -> list[list[str]]:
    n_q = q_mat.shape[0]
    tr_t = x_tr.T.tocsr()
    y_csr = y_tr.tocsr()
    k_eff = min(k, x_tr.shape[0])
    out: list[list[str]] = []
    chunk = 250
    for s0 in range(0, n_q, chunk):
        s1 = min(n_q, s0 + chunk)
        sims = (q_mat[s0:s1] @ tr_t).toarray().astype(np.float32)
        idx = np.argpartition(-sims, k_eff - 1, axis=1)[:, :k_eff]
        ar = np.arange(s1 - s0)[:, None]
        vals = sims[ar, idx]
        ord_i = np.argsort(-vals, axis=1)
        idx = idx[ar, ord_i]
        vals = np.maximum(vals[ar, ord_i], 1e-4)
        for li in range(s1 - s0):
            votes = np.asarray(vals[li] @ y_csr[idx[li]], dtype=np.float32).ravel()
            cols = rank(votes[None, :], min(top_k, len(vocab)))[0]
            labs = [vocab[int(c)] for c in cols if votes[int(c)] > 0.0]
            if not labs:
                labs = [vocab[int(cols[0])]]
            out.append(labs)
    return out


def _geometry_and_alpha_diagnostics(
    *,
    z_mat: sparse.csr_matrix,
    cards: Sequence[Any],
    card_probs: np.ndarray,
    vocab: Sequence[str],
    q_mat: sparse.csr_matrix,
    proj_p_cent: np.ndarray,
    card_m_cent: np.ndarray,
    sc_z_raw_direct: np.ndarray,  # q_mat @ P_Z_uncentered (shape n_q x V_Y)
    golds: Sequence[Sequence[str]],
    core_set: frozenset[str],
    rare_tail_set: frozenset[str] | None,
    task_type: str,
    top_k: int,
    use_raw_weights_in_blend: bool = False,
    allow_alpha_sweep: bool = True,
) -> dict[str, Any]:
    """Direct geometric diagnostics of Shared-Prior Collapse + optional val-only alpha sweep."""
    c = len(cards)
    z_raw = z_mat.toarray().astype(np.float64)
    z_bar = z_raw.mean(axis=0)
    z_bar_norm = float(np.linalg.norm(z_bar))
    z_cent = z_raw - z_bar[None, :]

    raw_means = np.vstack([z_raw[card.ids].mean(axis=0) for card in cards])
    delta_c = np.vstack([z_cent[card.ids].mean(axis=0) for card in cards])
    delta_norms = np.linalg.norm(delta_c, axis=1)
    ratios = z_bar_norm / np.maximum(delta_norms, 1e-8)

    m_raw = unit(raw_means)
    m_cent_full = unit(delta_c)

    def _offdiag_stats(u: np.ndarray) -> dict[str, float]:
        g = u @ u.T
        mask = ~np.eye(len(u), dtype=bool)
        vals = g[mask]
        return {
            "mean": round(float(np.mean(vals)), 4),
            "median": round(float(np.median(vals)), 4),
            "p95": round(float(np.percentile(vals, 95)), 4),
            "frac_gt_0_5": round(float(np.mean(vals > 0.5)), 4),
            "frac_gt_0_3": round(float(np.mean(vals > 0.3)), 4),
        }

    # Precompute each card's top-K label set (for Jaccard redundancy & companion-free tail rescue)
    k_card = top_k if task_type in ("tcm", "multi_label") else 1
    card_top_cols = rank(card_probs, min(k_card, card_probs.shape[1]))
    card_top_sets = [
        {vocab[int(col)] for col in card_top_cols[ci] if card_probs[ci, int(col)] > 0.0}
        for ci in range(c)
    ]
    card_top1_list = [[vocab[int(col)] for col in card_top_cols[ci] if card_probs[ci, int(col)] > 0.0] for ci in range(c)]

    # 1) Uncentered Ridge-SP Top-2 (using q @ P_Z against uncentered m_raw)
    sc_uncent = sc_z_raw_direct @ m_raw.T  # (n_q, C)
    top2_uncent = rank(sc_uncent, 2)
    s1_u = sc_uncent[np.arange(len(golds)), top2_uncent[:, 0]]
    s2_u = sc_uncent[np.arange(len(golds)), top2_uncent[:, 1]]
    w_u_raw = np.maximum(np.stack([s1_u, s2_u], axis=1), 1e-4)
    w_u_norm = w_u_raw / np.maximum(w_u_raw.sum(axis=1, keepdims=True), 1e-8)

    # 2) Centered CDM-SP scores in compiled subspace
    z_hat = np.asarray(q_mat @ proj_p_cent, dtype=np.float64)
    sc_cent = z_hat @ card_m_cent.T  # (n_q, C)
    top2_cent = rank(sc_cent, 2)
    s1_c = sc_cent[np.arange(len(golds)), top2_cent[:, 0]]
    s2_c = sc_cent[np.arange(len(golds)), top2_cent[:, 1]]
    w_c_raw = np.maximum(np.stack([s1_c, s2_c], axis=1), 1e-4)
    w_c_norm = w_c_raw / np.maximum(w_c_raw.sum(axis=1, keepdims=True), 1e-8)

    def _pair_diagnostics(ids: np.ndarray, scores_mat: np.ndarray, w_norm: np.ndarray) -> dict[str, Any]:
        n_q = len(ids)
        c1s, c2s = ids[:, 0], ids[:, 1]
        raw_cos = np.sum(m_raw[c1s] * m_raw[c2s], axis=1)
        cent_cos = np.sum(m_cent_full[c1s] * m_cent_full[c2s], axis=1)
        jacc = np.array([
            len(card_top_sets[int(a)] & card_top_sets[int(b)]) / max(1, len(card_top_sets[int(a)] | card_top_sets[int(b)]))
            for a, b in zip(c1s, c2s)
        ], dtype=np.float64)
        top2_s = np.sort(scores_mat, axis=1)[:, -2:]
        abs_margin = top2_s[:, 1] - top2_s[:, 0]
        rel_margin = abs_margin / np.maximum(np.abs(top2_s[:, 1]), 1e-8)
        w0 = w_norm[:, 0]
        return {
            "selected_pair_raw_cos_mean": round(float(np.mean(raw_cos)), 4),
            "selected_pair_cent_cos_mean": round(float(np.mean(cent_cos)), 4),
            "selected_pair_topk_jaccard": round(float(np.mean(jacc)), 4),
            "top1_top2_abs_margin_mean": round(float(np.mean(abs_margin)), 4),
            "top1_top2_rel_margin_mean": round(float(np.mean(rel_margin)), 4),
            "top1_top2_rel_margin_median": round(float(np.median(rel_margin)), 4),
            "w0_mean": round(float(np.mean(w0)), 4),
            "w0_median": round(float(np.median(w0)), 4),
            "w0_p25": round(float(np.percentile(w0, 25)), 4),
            "w0_p75": round(float(np.percentile(w0, 75)), 4),
            "weight_collapse_lt_0_55_rate": round(float(np.mean(w0 < 0.55)), 4),
            "dominant_ge_0_72_rate": round(float(np.mean(w0 >= 0.72)), 4),
        }

    def _eval_pair_predictions(ids: np.ndarray, w_blend: np.ndarray, label_tail_set: frozenset[str] | None) -> dict[str, Any]:
        n_q = len(ids)
        agg = np.zeros((n_q, card_probs.shape[1]), dtype=np.float32)
        for i in range(n_q):
            agg[i] = float(w_blend[i, 0]) * card_probs[ids[i, 0]] + float(w_blend[i, 1]) * card_probs[ids[i, 1]]
        preds = _topk_labels_from_scores(agg, vocab, top_k, require_positive=True)
        # Single-card c1-only ("companion-free") baseline on identical c1
        preds_c1 = [card_top1_list[int(ids[i, 0])][:top_k] for i in range(n_q)]

        if task_type == "tcm":
            gold_sets = [set(g) for g in golds]
            sc_all = _score_tcm_per_case(preds, gold_sets, set(core_set))["metrics"]
            sc_c1 = _score_tcm_per_case(preds_c1, gold_sets, set(core_set))["metrics"]
        else:
            sc_all = _score_general_per_case(preds, golds, task_type=task_type, core_set=core_set, rare_tail_set=label_tail_set)["metrics"]
            sc_c1 = _score_general_per_case(preds_c1, golds, task_type=task_type, core_set=core_set, rare_tail_set=label_tail_set)["metrics"]

        # Uncovered-by-c1 ("orphan" / companion-free) tail label rescue metrics:
        # For every gold tail label NOT present in primary card c1's top-K set:
        #   - card_rescue_rate: fraction covered by secondary card c2's top-K set
        #   - blend_rescue_rate: fraction actually entering final Top-K blended prediction
        #   - total_card_union_tail_recall: fraction of all gold tail labels covered by c1 U c2
        #   - total_c1_card_tail_recall: fraction of all gold tail labels covered by c1 alone
        orphan_tot = 0
        orphan_c2_hit = 0
        orphan_blend_hit = 0
        tail_tot = 0
        tail_c1_card_hit = 0
        tail_union_card_hit = 0
        tail_blend_hit = 0

        for i, g_seq in enumerate(golds):
            gs = set(g_seq)
            if task_type == "single_label":
                g_tail = {x for x in gs if (label_tail_set is None or x in label_tail_set)}
            else:
                g_tail = gs - set(core_set)
            if not g_tail:
                continue
            c1_set = card_top_sets[int(ids[i, 0])]
            c2_set = card_top_sets[int(ids[i, 1])]
            b_set = set(preds[i])
            tail_tot += len(g_tail)
            tail_c1_card_hit += len(g_tail & c1_set)
            tail_union_card_hit += len(g_tail & (c1_set | c2_set))
            tail_blend_hit += len(g_tail & b_set)
            orphans = g_tail - c1_set
            orphan_tot += len(orphans)
            orphan_c2_hit += len(orphans & c2_set)
            orphan_blend_hit += len(orphans & b_set)

        return {
            "metrics": sc_all,
            "c1_only_companion_free_metrics": sc_c1,
            "tail_recall_micro_c1_card": round(100.0 * tail_c1_card_hit / max(1, tail_tot), 4),
            "tail_recall_micro_c1_union_c2": round(100.0 * tail_union_card_hit / max(1, tail_tot), 4),
            "tail_recall_micro_blended_pred": round(100.0 * tail_blend_hit / max(1, tail_tot), 4),
            "orphan_tail_rescue_by_c2_card": round(100.0 * orphan_c2_hit / max(1, orphan_tot), 4),
            "orphan_tail_rescue_in_blended_pred": round(100.0 * orphan_blend_hit / max(1, orphan_tot), 4),
            "orphan_tail_count": int(orphan_tot),
            "tail_total_count": int(tail_tot),
        }

    # Evaluate uncentered Ridge-SP Top-2
    uncent_eval = _eval_pair_predictions(top2_uncent, w_u_norm, rare_tail_set)
    uncent_diag = _pair_diagnostics(top2_uncent, sc_uncent, w_u_norm)

    # Sweep alpha strictly when allowed (NEVER sweep alpha on locked canonical test!).
    # Always evaluate BOTH naive and NNLS weights at alpha=0.0 when sweeping so NNLS
    # weight calibration is strictly decoupled from OSP secondary-card pursuit!
    alpha_sweep: dict[str, Any] = {}
    c2_cent_top2 = top2_cent[:, 1]
    c2_uncent_top2 = top2_uncent[:, 1]
    n_q = len(golds)

    sweep_specs: list[tuple[str, float, str]] = (
        [
            ("alpha_0.0_naive", 0.0, "naive"),
            ("alpha_0.0_nnls", 0.0, "nnls"),
            ("alpha_0.4", 0.4, "nnls"),
            ("alpha_0.6", 0.6, "nnls"),
            ("alpha_0.8", 0.8, "nnls"),
            ("alpha_1.0", 1.0, "nnls"),
        ]
        if allow_alpha_sweep
        else [
            ("alpha_0.8", 0.8, "nnls"),
        ]
    )

    for key_name, alpha, weight_mode in sweep_specs:
        ids = np.zeros((n_q, 2), dtype=np.int32)
        u_wts = np.zeros((n_q, 2), dtype=np.float32)
        n_wts = np.zeros((n_q, 2), dtype=np.float32)
        if alpha == 0.0 and weight_mode == "naive":
            ids = top2_cent.astype(np.int32)
            u_wts = w_c_raw.astype(np.float32)
            n_wts = w_c_norm.astype(np.float32)
        else:
            for i in range(n_q):
                z_i = z_hat[i]
                c1 = int(top2_cent[i, 0])
                if alpha == 0.0:
                    c2 = int(top2_cent[i, 1])
                else:
                    s1 = max(0.0, float(sc_cent[i, c1]))
                    r_i = z_i - float(alpha) * s1 * card_m_cent[c1]
                    sec = card_m_cent @ r_i
                    sec[c1] = -1e18
                    c2 = int(np.argmax(sec))
                g12 = float(np.dot(card_m_cent[c1], card_m_cent[c2]))
                u1, u2 = _exact_two_card_nnls(float(sc_cent[i, c1]), float(sc_cent[i, c2]), g12)
                tot = max(1e-8, u1 + u2)
                ids[i] = [c1, c2]
                u_wts[i] = [u1, u2]
                n_wts[i] = [u1 / tot, u2 / tot]

        w_blend = u_wts if use_raw_weights_in_blend else n_wts
        pair_diag = _pair_diagnostics(ids, sc_cent, n_wts)
        ev = _eval_pair_predictions(ids, w_blend, rare_tail_set)
        diff_vs_cent_top2 = float(np.mean(ids[:, 1] != c2_cent_top2)) * 100.0
        diff_vs_uncent_top2 = float(np.mean(ids[:, 1] != c2_uncent_top2)) * 100.0
        c1_diff_vs_uncent = float(np.mean(ids[:, 0] != top2_uncent[:, 0])) * 100.0

        alpha_sweep[key_name] = {
            "alpha": alpha,
            "weight_mode": weight_mode,
            "c1_diff_vs_uncentered_pct": round(c1_diff_vs_uncent, 2),
            "c2_diff_vs_centered_top2_pct": round(diff_vs_cent_top2, 2),
            "c2_diff_vs_uncentered_top2_pct": round(diff_vs_uncent_top2, 2),
            **pair_diag,
            **ev,
        }

    # Preserve convenience alias alpha_0.0 -> alpha_0.0_naive when sweep enabled
    if "alpha_0.0_naive" in alpha_sweep:
        alpha_sweep["alpha_0.0"] = alpha_sweep["alpha_0.0_naive"]

    return {
        "n_cards": c,
        "allow_alpha_sweep": allow_alpha_sweep,
        "z_bar_norm": round(z_bar_norm, 4),
        "delta_c_norm_mean": round(float(np.mean(delta_norms)), 4),
        "delta_c_norm_median": round(float(np.median(delta_norms)), 4),
        "prior_to_excess_ratio_mean": round(float(np.mean(ratios)), 4),
        "prior_to_excess_ratio_median": round(float(np.median(ratios)), 4),
        "prior_to_excess_ratio_p25": round(float(np.percentile(ratios, 25)), 4),
        "prior_to_excess_ratio_p75": round(float(np.percentile(ratios, 75)), 4),
        "prior_to_mean_excess_ratio": round(float(z_bar_norm / max(1e-8, float(np.mean(delta_norms)))), 4),
        "inter_card_cos_uncentered": _offdiag_stats(m_raw),
        "inter_card_cos_centered_full": _offdiag_stats(m_cent_full),
        "inter_card_cos_centered_subspace": _offdiag_stats(card_m_cent),
        "uncentered_ridge_top2": {**uncent_diag, **uncent_eval},
        "alpha_sweep": alpha_sweep,
    }


def _measure_4stage_latency(
    *,
    query_texts: Sequence[str],
    tokenizer: Callable[[str], Sequence[str]],
    word2col: dict[str, int],
    idf_x: np.ndarray,
    proj_p: np.ndarray,
    card_m: np.ndarray,
    alpha: float,
    dominant_ratio: float,
    prompt_builder: Callable[[str, int, int, list[float], str], str],
    n_measure: int = 200,
    n_warmup: int = 20,
) -> dict[str, Any]:
    """Measure isolated per-query latency for Stages 1-3 (Stage 4 LLM E2E attached separately)."""
    d = len(idf_x)
    n_avail = len(query_texts)
    total_iters = min(n_avail, n_warmup + n_measure)
    t_tfidf, t_router, t_prompt = [], [], []
    prompt_chars = []

    for i in range(total_iters):
        txt = query_texts[i]

        # Stage 1: Pure case-free TF-IDF vectorization (using ONLY deployed word2col + idf_x)
        s0 = perf_counter_ns()
        toks = tokenizer(txt)
        cols = [word2col[t] for t in toks if t in word2col]
        if cols:
            vals = idf_x[cols]
            nrm = float(np.linalg.norm(vals))
            if nrm > 1e-8:
                vals = vals / np.float32(nrm)
            q_vec = sparse.csr_matrix(
                (vals.astype(np.float32, copy=False), np.asarray(cols, dtype=np.int32), np.asarray([0, len(cols)], dtype=np.int32)),
                shape=(1, d),
            )
        else:
            q_vec = sparse.csr_matrix((1, d), dtype=np.float32)
        dt1 = (perf_counter_ns() - s0) / 1e6

        # Stage 2: Pure Router Kernel (CDM-SP + OSP + closed-form 2-card NNLS)
        s1 = perf_counter_ns()
        z_i = np.asarray(q_vec @ proj_p, dtype=np.float64).ravel()
        sc = card_m @ z_i
        c1 = int(np.argmax(sc))
        s1_pos = max(0.0, float(sc[c1]))
        r_i = z_i - alpha * s1_pos * card_m[c1]
        sec = card_m @ r_i
        sec[c1] = -1e18
        c2 = int(np.argmax(sec))
        g12 = float(np.dot(card_m[c1], card_m[c2]))
        u1, u2 = _exact_two_card_nnls(float(sc[c1]), float(sc[c2]), g12)
        tot = max(1e-8, u1 + u2)
        p1, p2 = u1 / tot, u2 / tot
        mode = "dominant_primary" if p1 >= dominant_ratio else "complementary_dual"
        dt2 = (perf_counter_ns() - s1) / 1e6

        # Stage 3: Prompt Construction (Markdown rendering + JSON serialization)
        s2 = perf_counter_ns()
        p_str = prompt_builder(txt, c1, c2, [p1, p2], mode)
        dt3 = (perf_counter_ns() - s2) / 1e6

        if i >= n_warmup:
            t_tfidf.append(dt1)
            t_router.append(dt2)
            t_prompt.append(dt3)
            prompt_chars.append(len(p_str))

    def _stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "samples": int(len(a)),
            "mean_ms": round(float(np.mean(a)), 4),
            "p50_ms": round(float(np.median(a)), 4),
            "p95_ms": round(float(np.percentile(a, 95)), 4),
        }

    total_cpu = [a + b + c for a, b, c in zip(t_tfidf, t_router, t_prompt)]
    return {
        "stage1_tfidf_vectorize": _stats(t_tfidf),
        "stage2_router_kernel": _stats(t_router),
        "stage3_prompt_build": _stats(t_prompt),
        "stages1_to_3_total_cpu": _stats(total_cpu),
        "prompt_chars_mean": round(float(np.mean(prompt_chars)), 1),
    }


def _extract_llm_e2e_from_journal(journal_path: Path, stage_filter: str | None = None) -> dict[str, Any] | None:
    """Estimate live LLM throughput / latency from request journals or sealed summaries if available."""
    if not journal_path.exists():
        return None
    times = []
    prompt_toks, comp_toks = [], []
    live_n = 0
    with journal_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            ev = json.loads(ln)
            if stage_filter and stage_filter not in str(ev.get("stage", "")):
                continue
            if not ev.get("cached") and ev.get("ok"):
                live_n += 1
                times.append(float(ev.get("time", 0.0)))
                u = ev.get("usage") or {}
                if u.get("prompt_tokens"):
                    prompt_toks.append(int(u["prompt_tokens"]))
                if u.get("completion_tokens"):
                    comp_toks.append(int(u["completion_tokens"]))
    if not live_n:
        return None
    return {
        "live_calls": live_n,
        "mean_prompt_tokens": round(float(np.mean(prompt_toks)), 1) if prompt_toks else 0.0,
        "mean_completion_tokens": round(float(np.mean(comp_toks)), 1) if comp_toks else 0.0,
    }


def _load_tcm_induced_cards(stream_cards: Sequence[Any], dirs: Sequence[Path]) -> list[dict[str, Any]]:
    cmap: dict[tuple[int, int], dict[str, Any]] = {}
    for d in dirs:
        if d.is_dir():
            for p in sorted(d.glob("*.json")):
                parts = p.stem.split("_")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    obj = json.loads(p.read_text(encoding="utf-8")).get("card")
                    if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                        cmap[(int(parts[0]), int(parts[1]))] = obj
    out = []
    for idx, c in enumerate(stream_cards):
        key = (int(c.uid), int(c.refreshed))
        card = dict(cmap.get(key, {"uid": int(c.uid), "card_id": f"U{int(c.uid):04d}", "title": f"Card U{int(c.uid):04d}"}))
        card["card_id"] = f"U{int(c.uid):04d}"
        card["cluster"] = idx
        out.append(card)
    return out


def _compute_lifecycle_and_bytes(
    *,
    bench_name: str,
    n_train: int,
    x_tr: sparse.csr_matrix,
    y_tr: sparse.csr_matrix,
    z_tr: sparse.csr_matrix,
    train_texts: Sequence[str],
    train_labels: Sequence[Sequence[str]],
    words: Sequence[str],
    idf_x: np.ndarray,
    vocab: Sequence[str],
    events: Sequence[dict[str, Any]],
    n_cards: int,
    n_pool: int,
    proj_p: np.ndarray,
    card_m: np.ndarray,
    card_probs: np.ndarray,
    induced_cards: Sequence[dict[str, Any]],
    rendered_cards_md: Sequence[str],
    compile_sec_final: float,
    replay_block: int,
    growth_ledger_json_bytes: bytes,
    baseline_train_llm_calls: dict[str, int] | None = None,
) -> dict[str, Any]:
    # Lifecycle op counts
    ops = Counter(e.get("op") for e in events)
    init_cards = 0
    for e in events:
        if e.get("op") == "init":
            init_cards += int(e.get("cards", 30))
    if init_cards == 0:
        init_cards = 30
    adds = int(ops.get("add", 0))
    splits = int(ops.get("split", 0))
    refines = int(ops.get("refine", 0))
    total_created_lifetime = init_cards + adds + 2 * splits
    retired_cards = splits
    lazy_deploy_llm_calls = n_cards
    eager_online_llm_calls = total_created_lifetime + refines

    # Training-time retained structures (exact serialized UTF-8 payloads, zero fake buffers!)
    raw_texts_payload = "\n".join(train_texts).encode("utf-8")
    raw_labels_payload = "\n".join(json.dumps(list(ls), ensure_ascii=False, separators=(",", ":")) for ls in train_labels).encode("utf-8")
    raw_texts_bytes = len(raw_texts_payload)
    raw_labels_bytes = len(raw_labels_payload)
    train_x_bytes = _csr_bytes(x_tr)
    train_y_bytes = _csr_bytes(y_tr)
    train_z_bytes = _csr_bytes(z_tr)

    # Deployment artifacts (Case-Free RSME)
    p_f32_raw = int(proj_p.astype(np.float32).nbytes)
    p_f16_raw = int(proj_p.astype(np.float16).nbytes)
    p_npz_comp = _npz_bytes(True, proj_p=proj_p.astype(np.float32))
    p_f16_npz_comp = _npz_bytes(True, proj_p=proj_p.astype(np.float16))

    m_f64_raw = int(card_m.astype(np.float64).nbytes)
    m_f32_raw = int(card_m.astype(np.float32).nbytes)
    m_npz_comp = _npz_bytes(True, card_m=card_m.astype(np.float32))

    probs_sp = sparse.csr_matrix(card_probs.astype(np.float32))
    probs_raw = _csr_bytes(probs_sp)
    probs_npz_comp = _npz_bytes(True, data=probs_sp.data, indices=probs_sp.indices, indptr=probs_sp.indptr)

    tfidf_json = json.dumps({"words": list(words), "idf": [round(float(x), 5) for x in idf_x]}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    tfidf_gz = _gzip_bytes(tfidf_json)

    cards_json = json.dumps(list(induced_cards), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    cards_json_gz = _gzip_bytes(cards_json)
    cards_md_bytes = "\n\n".join(rendered_cards_md).encode("utf-8")
    cards_md_gz = _gzip_bytes(cards_md_bytes)

    growth_ledger_bytes = len(growth_ledger_json_bytes)
    growth_ledger_gz = _gzip_bytes(growth_ledger_json_bytes) if growth_ledger_bytes > 0 else 0

    total_deploy_raw = p_f32_raw + m_f32_raw + probs_raw + len(tfidf_json) + len(cards_json) + growth_ledger_bytes
    total_deploy_f16_raw = p_f16_raw + m_f32_raw + probs_raw + len(tfidf_json) + len(cards_md_bytes) + growth_ledger_bytes
    total_deploy_gzip = p_npz_comp + m_npz_comp + probs_npz_comp + tfidf_gz + cards_json_gz + growth_ledger_gz
    total_deploy_f16_gzip = p_f16_npz_comp + m_npz_comp + probs_npz_comp + tfidf_gz + cards_md_gz + growth_ledger_gz

    # Case-RAG deployment footprint (must keep real raw texts + real raw labels + sparse X_t + tfidf vocab)
    caserag_raw = raw_texts_bytes + raw_labels_bytes + train_x_bytes + len(tfidf_json)
    caserag_gz = (
        _gzip_bytes(raw_texts_payload)
        + _gzip_bytes(raw_labels_payload)
        + _npz_bytes(True, data=x_tr.data, indices=x_tr.indices, indptr=x_tr.indptr)
        + tfidf_gz
    )

    return {
        "benchmark": bench_name,
        "n_train": n_train,
        "feature_dim_D": int(x_tr.shape[1]),
        "label_vocab_VY": int(len(vocab)),
        "subspace_rank_r": int(proj_p.shape[1]),
        "active_cards_C": int(n_cards),
        "pool_remaining": int(n_pool),
        "compression_ratio": round(n_train / max(1, n_cards), 2),
        "lifecycle_ops": {
            "init_cards": int(init_cards),
            "pool_add_cards": adds,
            "split_events": splits,
            "retired_parent_cards": retired_cards,
            "refine_events": refines,
            "total_created_cards_lifetime": int(total_created_lifetime),
            "lazy_deploy_card_llm_calls": int(lazy_deploy_llm_calls),
            "eager_online_card_llm_calls": int(eager_online_llm_calls),
            "growth_ledger_audit_llm_calls": 0,
            "baseline_train_llm_calls": baseline_train_llm_calls or {},
        },
        "recompilation": {
            "static_deploy_compiles": 1,
            "final_compile_sec": round(compile_sec_final, 2),
            "online_ledger_block_size": int(replay_block),
            "online_ledger_compiles_if_full": int(max(1, (n_train - 500) // max(1, replay_block))),
        },
        "training_retained_mb": {
            "X_t_csr_mb": _mb(train_x_bytes),
            "Y_t_csr_mb": _mb(train_y_bytes),
            "Z_t_csr_mb": _mb(train_z_bytes),
            "raw_texts_utf8_mb": _mb(raw_texts_bytes),
            "raw_labels_json_mb": _mb(raw_labels_bytes),
            "tfidf_vocab_mb": _mb(len(tfidf_json)),
            "total_train_ram_mb": _mb(train_x_bytes + train_y_bytes + train_z_bytes + raw_texts_bytes + raw_labels_bytes + len(tfidf_json)),
        },
        "deployment_serialized_mb": {
            "P_star_f32_mb": _mb(p_f32_raw),
            "P_star_f16_mb": _mb(p_f16_raw),
            "P_star_f32_npz_mb": _mb(p_npz_comp),
            "P_star_f16_npz_mb": _mb(p_f16_npz_comp),
            "M_cards_f64_mb": _mb(m_f64_raw),
            "M_cards_f32_mb": _mb(m_f32_raw),
            "card_probs_sparse_mb": _mb(probs_raw),
            "tfidf_vocab_idf_mb": _mb(len(tfidf_json)),
            "cards_json_mb": _mb(len(cards_json)),
            "cards_markdown_mb": _mb(len(cards_md_bytes)),
            "cards_markdown_gz_mb": _mb(cards_md_gz),
            "growth_ledger_mb": _mb(growth_ledger_bytes),
            "growth_ledger_gz_mb": _mb(growth_ledger_gz),
            "total_rsme_deploy_f32_mb": _mb(total_deploy_raw),
            "total_rsme_deploy_f16_md_mb": _mb(total_deploy_f16_raw),
            "total_rsme_deploy_compressed_mb": _mb(total_deploy_gzip),
            "total_rsme_deploy_f16_compressed_mb": _mb(total_deploy_f16_gzip),
            "case_rag_deploy_raw_mb": _mb(caserag_raw),
            "case_rag_deploy_compressed_mb": _mb(caserag_gz),
            "raw_cases_retained_at_deploy": 0,
        },
    }


def run_tcm_benchmark(
    name: str,
    tr_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    steps: Sequence[int],
    card_dirs: Sequence[Path],
    ledger_sample_path: Path | None = None,
    journal_path: Path | None = None,
    allow_alpha_sweep: bool = True,
) -> dict[str, Any]:
    print(f"\n=== [{name}] N_train={len(tr_rows)}, N_eval={len(eval_rows)} ===", flush=True)
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256, replay_block=512)
    stream = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    for s_idx, tgt in enumerate(steps):
        target_n = min(int(tgt), len(tr_rows))
        if s_idx == len(steps) - 1 and target_n > 1012:
            stream.advance_to(tr_rows, target_n - 512, replay_counterfactual=False, flush=False)
            stream.advance_to(tr_rows, target_n, replay_counterfactual=True, flush=True)
        else:
            stream.advance_to(tr_rows, target_n, replay_counterfactual=False, flush=True)

    eval_texts = [r["text"] for r in eval_rows]
    eval_golds = [r["herbs"] for r in eval_rows]
    eval_gold_sets = [set(h) for h in eval_golds]
    df_h = Counter(h for r in tr_rows[: len(stream.state.herbs)] for h in set(r["herbs"]))
    core40 = frozenset(h for h, cnt in df_h.items() if cnt / float(len(stream.state.herbs)) >= 0.40)

    node = stream.node_cache.build(eval_texts)
    t0 = time.time()
    r_osp = compile_v4_router(node, stream.state.cards, v4_cfg)
    compile_sec = time.time() - t0
    out_osp = r_osp.route(node.q, measure_timing=True)
    preds_osp = [[node.vocab[int(c)] for c in row] for row in out_osp["pred"]]

    r_top2 = type(r_osp)(
        proj_p=r_osp.proj_p, card_m=r_osp.card_m, top30=r_osp.top30,
        card_top15=r_osp.card_top15, uids=r_osp.uids, sizes=r_osp.sizes,
        vocab=r_osp.vocab, words=r_osp.words, subspace_rank=r_osp.subspace_rank,
        n_train=r_osp.n_train, cfg=V4Config(lam=1.0, osp_alpha=0.0, use_osp=False, svd_rank=256),
    )
    out_top2 = r_top2.route(node.q)
    preds_top2 = [[node.vocab[int(c)] for c in row] for row in out_top2["pred"]]

    # v2 EB-DAMR-4
    b_v2 = _build_eb_damr_4_operator(node, stream.state.cards)
    sc_v2 = _score_eb_damr_4(node.q, b_v2)
    id_v2 = rank(sc_v2, 2)
    wt_v2 = np.maximum(np.take_along_axis(sc_v2, id_v2, 1), 1e-4)
    agg_v2 = wt_v2[:, 0:1] * b_v2["top30"][id_v2[:, 0]] + wt_v2[:, 1:2] * b_v2["top30"][id_v2[:, 1]]
    preds_v2 = [[node.vocab[int(c)] for c in row] for row in list15(agg_v2)]

    # Case-RAG-5 & kNN-10
    preds_rag5 = _knn_vote_generic(node.train, node.q, node.y, node.vocab, k=5, top_k=15)
    preds_knn10 = _knn_vote_generic(node.train, node.q, node.y, node.vocab, k=10, top_k=15)

    # 1.1 Direct Supervised TF-IDF Ridge baselines
    ridge_out = _direct_ridge_suite(node.train, node.q, node.y, node.z, node.vocab, top_k=15, lam=1.0)

    arm_preds = {
        "rsme_v4_osp": preds_osp,
        "rsme_v4_top2": preds_top2,
        "v2_eb_damr_4": preds_v2,
        "case_rag_5": preds_rag5,
        "knn_10": preds_knn10,
        "direct_ridge_z": ridge_out["direct_ridge_z"]["preds"],
        "direct_ridge_dz_plus_mean": ridge_out["direct_ridge_dz_plus_mean"]["preds"],
        "direct_ridge_dz_only": ridge_out["direct_ridge_dz_only"]["preds"],
        "direct_ridge_y_bin": ridge_out["direct_ridge_y_bin"]["preds"],
        "direct_ridge_y_cent_plus_mean": ridge_out["direct_ridge_y_cent_plus_mean"]["preds"],
    }
    scored = {k: _score_tcm_per_case(v, eval_gold_sets, set(core40)) for k, v in arm_preds.items()}

    # Paired bootstrap RSME vs Direct Ridge (Z and Y_bin and Y_cent) and vs v2
    paired = {}
    for comp in ("direct_ridge_z", "direct_ridge_dz_plus_mean", "direct_ridge_y_bin", "direct_ridge_y_cent_plus_mean", "v2_eb_damr_4", "case_rag_5"):
        p_map = {}
        for m in ("nc_f1@15", "f1@15", "p@5", "tail_recall"):
            p_map[m] = paired_bootstrap_ci(scored["rsme_v4_osp"]["per_case"][m], scored[comp]["per_case"][m])
        p_adj = holm_adjust([p_map[m]["p"] for m in ("nc_f1@15", "f1@15", "p@5")])
        for m, ph in zip(("nc_f1@15", "f1@15", "p@5"), p_adj):
            p_map[m]["p_holm"] = ph
        paired[f"rsme_vs_{comp}"] = p_map

    # 1.2 Shared-Prior Collapse geometry & alpha sweep
    geom = _geometry_and_alpha_diagnostics(
        z_mat=node.z,
        cards=stream.state.cards,
        card_probs=r_osp.top30,
        vocab=node.vocab,
        q_mat=node.q,
        proj_p_cent=r_osp.proj_p,
        card_m_cent=r_osp.card_m,
        sc_z_raw_direct=ridge_out["direct_ridge_z"]["scores"],
        golds=eval_golds,
        core_set=core40,
        rare_tail_set=None,
        task_type="tcm",
        top_k=15,
        use_raw_weights_in_blend=True,
        allow_alpha_sweep=allow_alpha_sweep,
    )

    # 1.4 Lifecycle Cost, Byte Ledger & 4-Stage Latency
    induced_cards = _load_tcm_induced_cards(stream.state.cards, card_dirs)
    rendered_md = [render_card_markdown_v4(c) for c in induced_cards]
    inv_lex = {idx: tok for tok, idx in stream.state.lex.items()}
    active_uids = [int(c.uid) for c in stream.state.cards]
    ledger_list = stream.ledger.synthesize_rule_reflections(active_uids, inv_lex=inv_lex, hvocab=stream.state.hvocab)
    ledger_by_uid = {int(x["uid"]): x for x in ledger_list}
    ledger_json_bytes = json.dumps(ledger_list, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    # Compute exact idf_x for deployed TF-IDF vectorization
    n_tr_eff = len(stream.state.herbs)
    x_raw_df = np.asarray((node.train > 0).sum(axis=0)).ravel().astype(np.float32)
    idf_x = (np.log((1.0 + n_tr_eff) / (1.0 + x_raw_df)) + 1.0).astype(np.float32)
    word2col = {w: idx for idx, w in enumerate(node.words)}

    latency = _measure_4stage_latency(
        query_texts=eval_texts,
        tokenizer=terms,
        word2col=word2col,
        idf_x=idf_x,
        proj_p=r_osp.proj_p,
        card_m=r_osp.card_m,
        alpha=v4_cfg.osp_alpha,
        dominant_ratio=v4_cfg.dominant_ratio,
        prompt_builder=lambda txt, c1, c2, nw, mode: build_v4_reader_prompt(
            txt,
            [induced_cards[c1], induced_cards[c2]],
            nw,
            mode,
            ledger_records=[ledger_by_uid.get(int(induced_cards[c1]["uid"])), ledger_by_uid.get(int(induced_cards[c2]["uid"]))],
        ),
        n_measure=200,
        n_warmup=20,
    )
    if journal_path is not None:
        latency["llm_journal_stats"] = _extract_llm_e2e_from_journal(journal_path)

    lifecycle = _compute_lifecycle_and_bytes(
        bench_name=name,
        n_train=n_tr_eff,
        x_tr=node.train,
        y_tr=node.y,
        z_tr=node.z,
        train_texts=[r["text"] for r in tr_rows[:n_tr_eff]],
        train_labels=[r["herbs"] for r in tr_rows[:n_tr_eff]],
        words=node.words,
        idf_x=idf_x,
        vocab=node.vocab,
        events=stream.state.events,
        n_cards=len(stream.state.cards),
        n_pool=len(stream.state.pool),
        proj_p=r_osp.proj_p,
        card_m=r_osp.card_m,
        card_probs=r_osp.top30,
        induced_cards=induced_cards,
        rendered_cards_md=rendered_md,
        compile_sec_final=compile_sec,
        replay_block=512,
        growth_ledger_json_bytes=ledger_json_bytes,
    )

    print(
        f"  [{name}] RSME={scored['rsme_v4_osp']['metrics']['nc_f1@15']:.2f}/{scored['rsme_v4_osp']['metrics']['f1@15']:.2f}/{scored['rsme_v4_osp']['metrics']['p@5']:.2f} | "
        f"Ridge(Z)={scored['direct_ridge_z']['metrics']['nc_f1@15']:.2f}/{scored['direct_ridge_z']['metrics']['f1@15']:.2f}/{scored['direct_ridge_z']['metrics']['p@5']:.2f} | "
        f"Ridge(Y)={scored['direct_ridge_y_bin']['metrics']['nc_f1@15']:.2f}/{scored['direct_ridge_y_bin']['metrics']['f1@15']:.2f}/{scored['direct_ridge_y_bin']['metrics']['p@5']:.2f} | "
        f"||z_bar||/||dc||={geom['prior_to_excess_ratio_median']:.2f} | cos_raw={geom['inter_card_cos_uncentered']['mean']:.3f}->cent={geom['inter_card_cos_centered_full']['mean']:.3f}",
        flush=True,
    )

    return {
        "benchmark": name,
        "task_type": "tcm",
        "n_train": n_tr_eff,
        "n_eval": len(eval_rows),
        "n_core_labels": len(core40),
        "direct_ridge_comparison": {
            "metrics": {k: v["metrics"] for k, v in scored.items()},
            "ridge_meta": {
                k: {mk: mv for mk, mv in v.items() if mk in ("fit_sec", "p_shape", "p_mb_f32")}
                for k, v in ridge_out.items()
            },
            "paired_bootstrap": paired,
        },
        "shared_prior_geometry": geom,
        "lifecycle_and_bytes": lifecycle,
        "latency_breakdown": latency,
    }


def run_general_benchmark_diag(bench_name: str) -> dict[str, Any]:
    spec = load_benchmark(bench_name, max_train=12000, n_zero_eval=1000, seed=SEED)
    train_cases = spec["train"]
    test_cases = spec["test"]
    task_type = spec["task_type"]
    target_k = spec["target_k"]
    valid_vocab = spec["valid_vocab"]
    eval_k = target_k if task_type == "multi_label" else 2

    print(f"\n=== [{bench_name}] N_train={len(train_cases)}, N_eval={len(test_cases)}, task={task_type} ===", flush=True)
    stream = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
    cur = 0
    for ckpt in sorted(set(c for c in spec["checkpoints"] if c <= len(train_cases))):
        for case in train_cases[cur:ckpt]:
            stream.observe(case.text, case.labels, "train")
        cur = ckpt
        stream.flush_pool()

    tr_freq = Counter(lab for c in train_cases for lab in c.labels)
    core_labels = frozenset(k for k, v in tr_freq.items() if v / max(1, len(train_cases)) >= 0.20)
    rare_tail_set = (
        frozenset(k for k, v in tr_freq.items() if v / max(1, len(train_cases)) < 0.01)
        if task_type == "single_label"
        else None
    )

    q_texts = [c.text for c in test_cases]
    golds = [c.labels for c in test_cases]
    node = build_general_node(stream, q_texts)

    t0 = time.time()
    r_osp = compile_general_v4_router(node, stream.cards, V4Config(use_osp=True))
    compile_sec = time.time() - t0
    out_osp = r_osp.route(node.q, top_k_labels=eval_k, measure_timing=True)

    r_top2 = type(r_osp)(
        proj_p=r_osp.proj_p, card_m=r_osp.card_m, card_probs=r_osp.card_probs,
        uids=r_osp.uids, sizes=r_osp.sizes, vocab=r_osp.vocab, words=r_osp.words,
        subspace_rank=r_osp.subspace_rank, n_train=r_osp.n_train, cfg=V4Config(use_osp=False),
    )
    out_top2 = r_top2.route(node.q, top_k_labels=eval_k)
    out_v2 = route_v2_eb_damr(node, stream.cards, top_k_labels=eval_k)
    out_rag5 = route_knn_vote(node, k=5, top_k_labels=eval_k)
    out_knn10 = route_knn_vote(node, k=10, top_k_labels=eval_k)

    # 1.1 Direct Supervised TF-IDF Ridge baselines
    ridge_out = _direct_ridge_suite(node.train, node.q, node.y, node.z, node.vocab, top_k=eval_k, lam=1.0)

    arm_preds = {
        "rsme_v4_osp": out_osp["pred_labels"],
        "rsme_v4_top2": out_top2["pred_labels"],
        "v2_eb_damr_4": out_v2["pred_labels"],
        "case_rag_5": out_rag5["pred_labels"],
        "knn_10": out_knn10["pred_labels"],
        "direct_ridge_z": ridge_out["direct_ridge_z"]["preds"],
        "direct_ridge_dz_plus_mean": ridge_out["direct_ridge_dz_plus_mean"]["preds"],
        "direct_ridge_dz_only": ridge_out["direct_ridge_dz_only"]["preds"],
        "direct_ridge_y_bin": ridge_out["direct_ridge_y_bin"]["preds"],
        "direct_ridge_y_cent_plus_mean": ridge_out["direct_ridge_y_cent_plus_mean"]["preds"],
    }
    scored = {
        k: _score_general_per_case(v, golds, task_type=task_type, core_set=core_labels, rare_tail_set=rare_tail_set)
        for k, v in arm_preds.items()
    }

    p_keys = ("acc@1", "recall@2") if task_type == "single_label" else ("sample_f1", "tail_f1", "p@k")
    paired = {}
    for comp in ("direct_ridge_z", "direct_ridge_dz_plus_mean", "direct_ridge_y_bin", "direct_ridge_y_cent_plus_mean", "v2_eb_damr_4", "case_rag_5"):
        p_map = {}
        for m in p_keys:
            p_map[m] = paired_bootstrap_ci(scored["rsme_v4_osp"]["per_case"][m], scored[comp]["per_case"][m])
        p_adj = holm_adjust([p_map[m]["p"] for m in p_keys])
        for m, ph in zip(p_keys, p_adj):
            p_map[m]["p_holm"] = ph
        paired[f"rsme_vs_{comp}"] = p_map

    # 1.2 Shared-Prior Collapse geometry & alpha sweep
    geom = _geometry_and_alpha_diagnostics(
        z_mat=node.z,
        cards=stream.cards,
        card_probs=r_osp.card_probs,
        vocab=node.vocab,
        q_mat=node.q,
        proj_p_cent=r_osp.proj_p,
        card_m_cent=r_osp.card_m,
        sc_z_raw_direct=ridge_out["direct_ridge_z"]["scores"],
        golds=golds,
        core_set=core_labels,
        rare_tail_set=rare_tail_set,
        task_type=task_type,
        top_k=eval_k,
        use_raw_weights_in_blend=False,
    )

    # 1.4 Lifecycle Cost, Byte Ledger & 4-Stage Latency
    cards_path = GEN_DIR / bench_name / "induced_cards.json"
    induced_cards_raw = json.loads(cards_path.read_text(encoding="utf-8")) if cards_path.exists() else {}
    if isinstance(induced_cards_raw, dict):
        cards_by_uid = {int(k): v for k, v in induced_cards_raw.items()}
        induced_cards = [cards_by_uid.get(int(c.uid), {"card_id": f"U{int(c.uid):04d}", "title": f"Card U{int(c.uid):04d}"}) for c in stream.cards]
    else:
        induced_cards = list(induced_cards_raw)

    from rskill.s4.general_rsme import render_general_card_markdown
    rendered_md = [render_general_card_markdown(c, tiered=True) for c in induced_cards]

    # Exact idf_x for deployed TF-IDF
    n_tr_eff = len(stream.labels)
    x_raw_df = np.asarray((node.train > 0).sum(axis=0)).ravel().astype(np.float32)
    idf_x = (np.log((1.0 + n_tr_eff) / (1.0 + x_raw_df)) + 1.0).astype(np.float32)
    word2col = {w: idx for idx, w in enumerate(node.words)}

    latency = _measure_4stage_latency(
        query_texts=q_texts,
        tokenizer=tokenize_english,
        word2col=word2col,
        idf_x=idf_x,
        proj_p=r_osp.proj_p,
        card_m=r_osp.card_m,
        alpha=0.8,
        dominant_ratio=0.72,
        prompt_builder=lambda txt, c1, c2, nw, mode: build_general_v4_reader_prompt(
            domain_name=spec["domain_name"],
            task_type=task_type,
            target_k=target_k,
            query_text=txt,
            selected_cards=[induced_cards[c1], induced_cards[c2]],
            norm_weights=nw,
            mode=mode,
            valid_vocab=valid_vocab,
        ),
        n_measure=200,
        n_warmup=20,
    )

    # Read baseline training LLM call counts from saved summary_generalization.json if present
    base_calls = {}
    sum_p = GEN_DIR / bench_name / "summary_generalization.json"
    if sum_p.exists():
        s_obj = json.loads(sum_p.read_text(encoding="utf-8"))
        base_calls = s_obj.get("train_llm_calls", {})

    lifecycle = _compute_lifecycle_and_bytes(
        bench_name=bench_name,
        n_train=n_tr_eff,
        x_tr=node.train,
        y_tr=node.y,
        z_tr=node.z,
        train_texts=[c.text for c in train_cases],
        train_labels=[c.labels for c in train_cases],
        words=node.words,
        idf_x=idf_x,
        vocab=node.vocab,
        events=stream.events,
        n_cards=len(stream.cards),
        n_pool=len(stream.pool),
        proj_p=r_osp.proj_p,
        card_m=r_osp.card_m,
        card_probs=r_osp.card_probs,
        induced_cards=induced_cards,
        rendered_cards_md=rendered_md,
        compile_sec_final=compile_sec,
        replay_block=512,
        growth_ledger_json_bytes=b"",
        baseline_train_llm_calls=base_calls,
    )

    pk = "acc@1" if task_type == "single_label" else "micro_f1"
    print(
        f"  [{bench_name}] RSME {pk}={scored['rsme_v4_osp']['metrics'][pk]:.2f} | "
        f"Ridge(Z)={scored['direct_ridge_z']['metrics'][pk]:.2f} | "
        f"Ridge(Y)={scored['direct_ridge_y_bin']['metrics'][pk]:.2f} | "
        f"||z_bar||/||dc||={geom['prior_to_excess_ratio_median']:.2f} | "
        f"cos_raw={geom['inter_card_cos_uncentered']['mean']:.3f}->cent={geom['inter_card_cos_centered_full']['mean']:.3f}",
        flush=True,
    )

    return {
        "benchmark": bench_name,
        "task_type": task_type,
        "n_train": n_tr_eff,
        "n_eval": len(test_cases),
        "n_core_labels": len(core_labels),
        "direct_ridge_comparison": {
            "metrics": {k: v["metrics"] for k, v in scored.items()},
            "ridge_meta": {
                k: {mk: mv for mk, mv in v.items() if mk in ("fit_sec", "p_shape", "p_mb_f32")}
                for k, v in ridge_out.items()
            },
            "paired_bootstrap": paired,
        },
        "shared_prior_geometry": geom,
        "lifecycle_and_bytes": lifecycle,
        "latency_breakdown": latency,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    benches = payload["benchmarks"]
    lines = [
        "# ArchSkill v4 (RSME) Pure-CPU / 0-API Reviewer Diagnostic Report (1.1, 1.2, 1.4)",
        "",
        f"> Zero network calls, zero hyperparameter tuning (`lam=1.0`, `osp_alpha=0.8`, `PolicyV2()`). Elapsed: {payload['elapsed_total_sec']:.1f}s.",
        "",
        "## 1.1 Direct Supervised TF-IDF Ridge Baseline vs. RSME Offline Routing",
        "",
        "Compares exact same prefix TF-IDF features `X_t` and ridge solver (`lam=1.0`) predicting labels directly without skill cards (`Direct Ridge Z`: `X->Z`, `Direct Ridge dZ+z̄`, `Direct Ridge Y`: `X->Y_bin`, `Direct Ridge Y_cent+ȳ`) against case-free RSME (`CDM-SP + OSP`, `CDM-SP Top-2`), `v2 (EB-DAMR-4)`, and full-case `Case-RAG-5 / kNN-10`.",
        "",
        "### TCM Benchmarks (`NC-F1@15 / F1@15 / P@5`, %)",
        "",
        "| Benchmark | `v2 EB-DAMR-4` | `Case-RAG-5` | `Direct Ridge (X→Z)` | `Direct Ridge (X→ΔZ+z̄)` | `Direct Ridge (X→Y)` | `Direct Ridge (X→Y_c+ȳ)` | **`RSME (CDM-SP+OSP)`** | `RSME − Ridge(Z)` (`NC/F1/P@5`, Holm p) | `RSME − Ridge(Y)` (`NC/F1/P@5`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for b in benches:
        if b["task_type"] != "tcm":
            continue
        ms = b["direct_ridge_comparison"]["metrics"]
        pb_z = b["direct_ridge_comparison"]["paired_bootstrap"]["rsme_vs_direct_ridge_z"]
        pb_y = b["direct_ridge_comparison"]["paired_bootstrap"]["rsme_vs_direct_ridge_y_bin"]
        fmt = lambda k: f"{ms[k]['nc_f1@15']:.2f}/{ms[k]['f1@15']:.2f}/{ms[k]['p@5']:.2f}"
        lines.append(
            f"| **{b['benchmark']}** (n={b['n_eval']}) | {fmt('v2_eb_damr_4')} | {fmt('case_rag_5')} "
            f"| {fmt('direct_ridge_z')} | {fmt('direct_ridge_dz_plus_mean')} | {fmt('direct_ridge_y_bin')} | {fmt('direct_ridge_y_cent_plus_mean')} "
            f"| **{fmt('rsme_v4_osp')}** "
            f"| `{pb_z['nc_f1@15']['delta']:+.2f}/{pb_z['f1@15']['delta']:+.2f}/{pb_z['p@5']['delta']:+.2f}` (p={pb_z['nc_f1@15']['p_holm']:.4f}) "
            f"| `{pb_y['nc_f1@15']['delta']:+.2f}/{pb_y['f1@15']['delta']:+.2f}/{pb_y['p@5']['delta']:+.2f}` |"
        )

    lines += [
        "",
        "### Cross-Domain English Benchmarks (`FiNER`: `Acc@1 / R@2`; `EUR-LEX` & `DDXPlus`: `Micro-F1 / Sample-F1 / Tail-F1`, %)",
        "",
        "| Benchmark | `v2 EB-DAMR-4` | `Case-RAG-5` | `Direct Ridge (X→Z)` | `Direct Ridge (X→ΔZ+z̄)` | `Direct Ridge (X→Y)` | `Direct Ridge (X→Y_c+ȳ)` | **`RSME (CDM-SP+OSP)`** | `RSME − Ridge(Z)` (p_holm) | `RSME − Ridge(Y)` (p_holm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for b in benches:
        if b["task_type"] == "tcm":
            continue
        ms = b["direct_ridge_comparison"]["metrics"]
        pb_z = b["direct_ridge_comparison"]["paired_bootstrap"]["rsme_vs_direct_ridge_z"]
        pb_y = b["direct_ridge_comparison"]["paired_bootstrap"]["rsme_vs_direct_ridge_y_bin"]
        if b["task_type"] == "single_label":
            fmt = lambda k: f"{ms[k]['acc@1']:.2f}/{ms[k]['recall@2']:.2f}"
            dz = f"`{pb_z['acc@1']['delta']:+.2f}/{pb_z['recall@2']['delta']:+.2f}` (p={pb_z['acc@1']['p_holm']:.4f})"
            dy = f"`{pb_y['acc@1']['delta']:+.2f}/{pb_y['recall@2']['delta']:+.2f}` (p={pb_y['acc@1']['p_holm']:.4f})"
        else:
            fmt = lambda k: f"{ms[k]['micro_f1']:.2f}/{ms[k]['sample_f1']:.2f}/{ms[k]['tail_f1']:.2f}"
            dz = f"`{pb_z['sample_f1']['delta']:+.2f}` Sample / `{pb_z['tail_f1']['delta']:+.2f}` Tail (p={pb_z['sample_f1']['p_holm']:.4f})"
            dy = f"`{pb_y['sample_f1']['delta']:+.2f}` Sample / `{pb_y['tail_f1']['delta']:+.2f}` Tail (p={pb_y['sample_f1']['p_holm']:.4f})"
        lines.append(
            f"| **{b['benchmark']}** (n={b['n_eval']}) | {fmt('v2_eb_damr_4')} | {fmt('case_rag_5')} "
            f"| {fmt('direct_ridge_z')} | {fmt('direct_ridge_dz_plus_mean')} | {fmt('direct_ridge_y_bin')} | {fmt('direct_ridge_y_cent_plus_mean')} "
            f"| **{fmt('rsme_v4_osp')}** | {dz} | {dy} |"
        )

    # 1.2 Shared-Prior Collapse geometry table
    lines += [
        "",
        "## 1.2 Direct Geometric Diagnostics of Shared-Prior Collapse",
        "",
        "### Table A: Prior-to-Excess Norm Ratio & Inter-Card Geometry (Before vs. After Centering)",
        "",
        "| Benchmark (`C`) | $\\|\\bar{z}_t\\|_2$ | $\\text{med}(\\|\\delta_c\\|_2)$ | **$\\|\\bar{z}_t\\|_2 / \\|\\delta_c\\|_2$ (med [IQR])** | Mean Card Cos (Raw → Cent) | Pairwise $>0.5$ (Raw → Cent) | Selected Top-2 Raw Cos (Uncent → Cent → OSP) | Top-2 Rel Margin (Uncent → Cent) | `w0 < 0.55` Collapse Rate (Uncent → Cent → OSP-NNLS) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in benches:
        g = b["shared_prior_geometry"]
        u = g["uncentered_ridge_top2"]
        a0 = g["alpha_sweep"].get("alpha_0.0_naive")
        a8 = g["alpha_sweep"]["alpha_0.8"]
        a0_pair = f"{a0['selected_pair_raw_cos_mean']:.3f} → " if a0 else ""
        a0_mgn = f"{a0['top1_top2_rel_margin_median']:.3f}" if a0 else f"{a8['top1_top2_rel_margin_median']:.3f}"
        a0_col = f"{a0['weight_collapse_lt_0_55_rate']*100:.1f}% → " if a0 else ""
        lines.append(
            f"| **{b['benchmark']}** ({g['n_cards']}) | {g['z_bar_norm']:.3f} | {g['delta_c_norm_median']:.3f} "
            f"| **{g['prior_to_excess_ratio_median']:.2f}** [{g['prior_to_excess_ratio_p25']:.2f}, {g['prior_to_excess_ratio_p75']:.2f}] "
            f"| {g['inter_card_cos_uncentered']['mean']:.3f} → **{g['inter_card_cos_centered_full']['mean']:+.3f}** "
            f"| {g['inter_card_cos_uncentered']['frac_gt_0_5']*100:.1f}% → **{g['inter_card_cos_centered_full']['frac_gt_0_5']*100:.1f}%** "
            f"| {u['selected_pair_raw_cos_mean']:.3f} → {a0_pair}**{a8['selected_pair_raw_cos_mean']:.3f}** "
            f"| {u['top1_top2_rel_margin_median']:.3f} → **{a0_mgn}** "
            f"| {u['weight_collapse_lt_0_55_rate']*100:.1f}% → {a0_col}**{a8['weight_collapse_lt_0_55_rate']*100:.1f}%** |"
        )

    lines += [
        "",
        "### Table B: Decoupled Weight & $\\alpha$ Sweep (`alpha=0 naive` vs `alpha=0 NNLS` vs `alpha=0.8/1.0 NNLS` — Strictly Val / Non-Locked-Blind-Test Only)",
        "",
        "| Benchmark | Config | `$c_2 \\ne c_2^{\\text{cent-top2}}$` | `$c_2 \\ne c_2^{\\text{uncent-top2}}$` | Pair Cent Cos | Pair Top-K Jaccard | Primary Metric | `c1`-Only Tail Recall | Blended Tail Recall | Card-Union Tail Recall | **Orphan Tail Rescue by $c_2$** |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in benches:
        g = b["shared_prior_geometry"]
        if not g.get("allow_alpha_sweep", True):
            continue
        for ak in ("alpha_0.0_naive", "alpha_0.0_nnls", "alpha_0.8", "alpha_1.0"):
            if ak not in g["alpha_sweep"]:
                continue
            st = g["alpha_sweep"][ak]
            if b["task_type"] == "tcm":
                pm = f"{st['metrics']['nc_f1@15']:.2f} NC / {st['metrics']['p@5']:.2f} P@5"
            elif b["task_type"] == "single_label":
                pm = f"{st['metrics']['acc@1']:.2f} Acc / {st['metrics']['recall@2']:.2f} R@2"
            else:
                pm = f"{st['metrics']['micro_f1']:.2f} uF1 / {st['metrics']['tail_f1']:.2f} Tail"
            lines.append(
                f"| {b['benchmark']} | `{ak}` | {st['c2_diff_vs_centered_top2_pct']:.1f}% | {st['c2_diff_vs_uncentered_top2_pct']:.1f}% "
                f"| {st['selected_pair_cent_cos_mean']:+.3f} | {st['selected_pair_topk_jaccard']:.3f} | {pm} "
                f"| {st['tail_recall_micro_c1_card']:.2f}% | {st['tail_recall_micro_blended_pred']:.2f}% "
                f"| {st['tail_recall_micro_c1_union_c2']:.2f}% | **{st['orphan_tail_rescue_by_c2_card']:.2f}%** |"
            )

    # 1.4 Lifecycle Cost & Byte Ledger
    lines += [
        "",
        "## 1.4 Complete Lifecycle Cost, Byte Ledger & 4-Stage Latency Breakdown",
        "",
        "### Table C: Lifecycle Operations, Training Memory & Serialized Deployment Footprint (MB)",
        "",
        "| Benchmark (`N → C`, `D × r`) | Ops (`init/add/split/ref`) | Card LLM Calls (Deploy / Eager / Audit) | Train RAM (MB) | `P*` f32/f16 (MB) | `M` + Probs (MB) | Cards JSON/MD (MB) | **RSME Total Deploy (f32 / f16+MD / gz, MB)** | `Case-RAG` Deploy (Raw / gz, MB) | Compile CPU (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in benches:
        if b["benchmark"] == "Gancao-EMR (test 5K)":
            continue  # Identical training artifact to Gancao-EMR (val 2K)
        lc = b["lifecycle_and_bytes"]
        op = lc["lifecycle_ops"]
        dm = lc["deployment_serialized_mb"]
        tm = lc["training_retained_mb"]
        lines.append(
            f"| **{b['benchmark']}** ({lc['n_train']}→{lc['active_cards_C']}, {lc['feature_dim_D']}×{lc['subspace_rank_r']}) "
            f"| {op['init_cards']}/{op['pool_add_cards']}/{op['split_events']}/{op['refine_events']} "
            f"| {op['lazy_deploy_card_llm_calls']} / {op['eager_online_card_llm_calls']} / 0 "
            f"| {tm['total_train_ram_mb']:.2f} "
            f"| {dm['P_star_f32_mb']:.2f} / {dm['P_star_f16_mb']:.2f} "
            f"| {dm['M_cards_f32_mb'] + dm['card_probs_sparse_mb']:.2f} "
            f"| {dm['cards_json_mb']:.2f} / {dm['cards_markdown_mb']:.2f} "
            f"| **{dm['total_rsme_deploy_f32_mb']:.2f} / {dm['total_rsme_deploy_f16_md_mb']:.2f} / {dm['total_rsme_deploy_compressed_mb']:.2f}** "
            f"| {dm['case_rag_deploy_raw_mb']:.2f} / {dm['case_rag_deploy_compressed_mb']:.2f} "
            f"| {lc['recompilation']['final_compile_sec']:.2f} |"
        )

    lines += [
        "",
        "### Table D: 4-Stage Per-Query Latency Breakdown (ms; Stage 1–3 exact CPU p50/p95, n=200 queries)",
        "",
        "| Benchmark | Stage 1: TF-IDF Vectorize (p50 / p95 ms) | Stage 2: Router Kernel (p50 / p95 ms) | Stage 3: Prompt Build (p50 / p95 ms) | **Total CPU Overhead (p50 / p95 ms)** | Mean Prompt Chars |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for b in benches:
        if b["benchmark"] == "Gancao-EMR (test 5K)":
            continue
        lb = b["latency_breakdown"]
        s1, s2, s3, tot = lb["stage1_tfidf_vectorize"], lb["stage2_router_kernel"], lb["stage3_prompt_build"], lb["stages1_to_3_total_cpu"]
        lines.append(
            f"| **{b['benchmark']}** | {s1['p50_ms']:.3f} / {s1['p95_ms']:.3f} "
            f"| {s2['p50_ms']:.3f} / {s2['p95_ms']:.3f} "
            f"| {s3['p50_ms']:.3f} / {s3['p95_ms']:.3f} "
            f"| **{tot['p50_ms']:.3f} / {tot['p95_ms']:.3f}** | {lb['prompt_chars_mean']:.0f} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # Load Gancao-EMR (exact Tier-2 18K stream matching v4_1_llm & v4_3_canonical_blind_test)
    g_tr_raw, g_va_raw, _ = engine.load_isolated_gancao(norm)
    g_tr_ord, _ = engine.get_tier2_gancao_split(g_tr_raw, g_va_raw, val_per_doc=50, seed=42)

    def _fmt(rows):
        return [
            {
                "case_id": str(r["case_id"]),
                "text_key": str(r.get("text_key", "")),
                "doctor_id": str(r.get("doctor_id", "")),
                "split": str(r["split"]),
                "text": str(r["text"]),
                "herbs": tuple(norm.normalize_list(r["herbs"])),
            }
            for r in rows
        ]

    g_tr = _fmt(g_tr_ord)
    g_va_all = _fmt(sorted(g_va_raw, key=lambda r: (r["doctor_id"], r["case_id"])))

    # Also load canonical Gancao-EMR test (5,000 cases, read-only locked evaluation matching v4_3)
    cases, golds_map = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    splits = apply_saved_splits(cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    assert_split_isolation(splits)
    g_te_5k = [
        {
            "case_id": c.case_id,
            "text_key": c.text_key,
            "doctor_id": c.doctor_id,
            "split": "test",
            "text": c.text,
            "herbs": tuple(norm.normalize_list(golds_map[c.case_id].herbs)),
        }
        for c in sorted(splits["test"], key=lambda c: (c.doctor_id, c.case_id))
    ]

    # Load PTM-Unique (exact Tier-2 15K stream matching v4_1_llm)
    p_tr_raw, p_va_raw = engine.load_isolated_ptm(norm)
    p_tr_ord, _ = engine.get_tier2_ptm_split(p_tr_raw, p_va_raw, val_n=500, seed=42)
    p_tr = _fmt(p_tr_ord[:15000])
    p_va = _fmt(sorted(p_va_raw, key=lambda r: r["case_id"]))

    def _cached(tag: str, fn):
        cp = OUT_DIR / f"cpu_diag_cache_{tag}.json"
        if cp.exists():
            print(f"  [CACHE] Reusing {cp.name}", flush=True)
            return json.loads(cp.read_text(encoding="utf-8"))
        res = fn()
        engine.atomic_write_json(cp, res)
        return res

    results = []
    results.append(
        _cached("gancao_val", lambda: run_tcm_benchmark(
            "Gancao-EMR (val 2K)",
            g_tr,
            g_va_all,
            steps=(500, 2000, 6000, 18000),
            card_dirs=(S3_LLM_DIR / "tier2" / "Gancao" / "cards", V4_LLM_DIR / "tier2_gancao" / "Gancao" / "cards"),
            journal_path=V4_LLM_DIR / "workbuddy_requests.jsonl",
        ))
    )
    results.append(
        _cached("gancao_test", lambda: run_tcm_benchmark(
            "Gancao-EMR (test 5K)",
            g_tr,
            g_te_5k,
            steps=(500, 2000, 6000, 18000),
            card_dirs=(S3_LLM_DIR / "tier2" / "Gancao" / "cards", V4_LLM_DIR / "tier2_gancao" / "Gancao" / "cards"),
            journal_path=ROOT / "runs" / "scaling_v4" / "v4_3_canonical_blind_test" / "workbuddy_requests.jsonl",
            allow_alpha_sweep=False,
        ))
    )
    results.append(
        _cached("ptm", lambda: run_tcm_benchmark(
            "PTM-Unique (val 693)",
            p_tr,
            p_va,
            steps=(500, 2000, 5000, 15000),
            card_dirs=(V4_LLM_DIR / "tier2_ptm" / "PTM" / "cards",),
            journal_path=V4_LLM_DIR / "workbuddy_requests_ptm.jsonl",
        ))
    )
    for bname in ("finer", "eurlex", "ddxplus"):
        results.append(_cached(bname, lambda b=bname: run_general_benchmark_diag(b)))

    payload = {
        "protocol": "archskill_v4_cpu_reviewer_diagnostics",
        "v4_cfg": asdict(V4Config()),
        "policy": asdict(PolicyV2()),
        "network_calls": 0,
        "elapsed_total_sec": round(time.time() - t_all, 2),
        "benchmarks": results,
    }
    engine.atomic_write_json(OUT_DIR / "cpu_diagnostics.json", payload)
    md = render_markdown_report(payload)
    (OUT_DIR / "cpu_diagnostics.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
