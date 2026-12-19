#!/usr/bin/env python3
"""Zero-API, Zero-Test-Peeking Decision Experiments (E1, E2, Local E3) for H-LFFY v6.

All experiments run strictly on `val` or twin-isolated internal splits inside `train[0:3000]`
(NEVER loads `splits["test"]`). Supports BOTH provisional cached v4 rollouts AND clean
zero-memory Track-1 rollouts via CLI paths.

Experiments:
  E1  Head/Tail Pareto Frontier & Standard RecSys Long-Tail Metrics
      - Standard metrics: Macro-averaged Herb Recall@5 (`Macro_R@5`, `Macro_R@5_ge5`),
        Catalog Coverage@5 (`Cov@5`), and Inverse-Propensity-Scored Precision@5 (`IPS_P@5`,
        train-propensity weighted, supporting paired clustered bootstrap + Holm-Bonferroni).
      - Frontiers swept:
          A: `Ridge + gamma * LLMDraft` (`gamma in [0, 20]`)
          B: Direct score interpolation `(1 - lam) * norm(Ridge) + lam * LLMDraft` (`lam in [0, 1]`)
          C: `Ridge + gamma * LLMDraft + 0.5*gamma * LLMDiag`
          D1: Standard RecSys Popularity Debiasing `s_flat - beta * log(p_train(h))` on strongest
              `CV_Ridge_Plus_LLMDraft` (`beta in [0, 0.30]`)
          D2: Standard RecSys Popularity Debiasing `s_flat - beta * log(p_train(h))` on strongest
              `CV_Residual_Ridge_LLMDraft` (`beta in [0, 0.30]`)
      - Evaluates Pareto dominance on BOTH `(Tail P@5, Overall P@5)` AND `(Macro_R@5, Overall P@5)`.
  E2  Small-Sample Learning Curve (N = 100, 250, 500, 1000, ...)
      Compares `H-LFFY_1Call` against expressive train-CV flat baselines that CAN express
      "trust the LLM prior" even at N=100:
        - `TFIDF_Ridge` (text-only)
        - `TFIDF_Ridge_Plus_LLMDraft` (feature concatenation)
        - `ScoreInterp_Ridge_LLMDraft` (CV-selected `(alpha, lam)` direct fusion)
        - `Residual_Ridge_LLMDraft` (CV-selected `(alpha, beta0)` identity-prior residual Ridge)
        - `Residual_Ridge_Stack` (CV-selected residual Ridge over `[X_txt, X_llm]`)
  E3  Local Leave-One-Specialty-Out OOD Generalization (inside `PTM-FULL train[0:3000]`)
      Holds out each block in `configs/blocks.yaml` (`咳喘`, `脾胃`, `头面五官`) with strict
      `text_key` isolation and compares `H-LFFY_1Call` against ALL strong flat baselines above.
"""
from __future__ import annotations

import argparse
import collections
import copy
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import _bootstrap  # noqa: F401
from tcm_evo.cli import resources_from_config
from tcm_evo.data.dataset import text_key
from tcm_evo.dual_skill.agent import score_prediction, summarize_metrics
from tcm_evo.dual_skill.baselines import (
    _assign_tkey_folds,
    _dual_ridge_predict,
    _encode_llm_draft_matrix,
    _p5_from_scores,
    apply_safety_filter,
)
from tcm_evo.dual_skill.hlffy import CANONICAL_FA_SPECS, HLFFYMemory
from tcm_evo.dual_skill.io_utils import hydrate_kb_pharmacopoeia, load_dual_config, read_json, save_json
from tcm_evo.dual_skill.schema import DeliberativeOutput
from verify_skill_contribution import clustered_paired_bootstrap


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _pp(v: float) -> str:
    return f"{v * 100:+.2f}pp"


def _ci(b: dict | None) -> str:
    if not b or not b.get("n"):
        return "N/A"
    lo, hi = b["ci95"]
    if "p_holm" in b:
        return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.4f}, p_holm={b['p_holm']:.4f})"
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.4f})"


def _apply_holm(contrasts: list[dict], metric_keys: tuple[str, ...]) -> None:
    for mk in metric_keys:
        items = [(i, float(ct[mk]["p_value"])) for i, ct in enumerate(contrasts) if ct.get(mk) and ct[mk].get("n")]
        m = len(items)
        if m == 0:
            continue
        items.sort(key=lambda kv: (kv[1], kv[0]))
        running = 0.0
        for rank, (idx, p) in enumerate(items):
            running = max(running, min(1.0, p * (m - rank)))
            contrasts[idx][mk]["p_holm"] = round(running, 4)


def _top20(cases: list) -> set[str]:
    hc = collections.Counter(h for c in cases for h in set(c.herbs))
    return {h for h, _ in hc.most_common(20)}


def _train_herb_stats(train_cases: list, vocab: list[str]) -> tuple[np.ndarray, dict[str, float], int]:
    """Compute strictly train-only herb probabilities, mild IPS weights, and active vocab count."""
    n_tr = max(1, len(train_cases))
    cnt = collections.Counter(h for c in train_cases for h in set(c.herbs))
    p_vec = np.array([(cnt.get(h, 0) + 1.0) / (n_tr + 2.0) for h in vocab], dtype=np.float64)
    # Mild IPS weight: 1 / sqrt(count_train + 5), normalized so mean over train occurrences == 1.0
    raw_w = {h: 1.0 / math.sqrt(cnt.get(h, 0) + 5.0) for h in vocab}
    occ_vals = [raw_w[h] for c in train_cases for h in set(c.herbs) if h in raw_w]
    mean_occ = float(np.mean(occ_vals)) if occ_vals else 1.0
    ips_w = {h: raw_w[h] / max(1e-9, mean_occ) for h in vocab}
    active_vocab = sum(1 for h in vocab if cnt.get(h, 0) >= 1)
    return p_vec, ips_w, max(1, active_vocab)


def _hlffy_kwargs(cfg) -> dict:
    sec = getattr(cfg, "hlffy", None)
    if sec is None:
        return {"seed": getattr(cfg, "seed", 42)}
    return {
        "max_learned_signs": getattr(sec, "max_learned_signs", 3800),
        "min_sign_df": getattr(sec, "min_sign_df", 3),
        "max_named_cards": getattr(sec, "max_named_cards", 85),
        "macro_clusters": getattr(sec, "macro_clusters", 24),
        "max_micro_clusters": getattr(sec, "max_micro_clusters", 180),
        "phase1_epochs": getattr(sec, "phase1_epochs", 7),
        "phase2_epochs": getattr(sec, "phase2_epochs", 9),
        "lr": getattr(sec, "lr", 0.20),
        "l2": getattr(sec, "l2", 0.015),
        "episodic_k": getattr(sec, "episodic_k", 30),
        "episodic_power": getattr(sec, "episodic_power", 3.0),
        "episodic_floor_ratio": getattr(sec, "episodic_floor_ratio", 0.40),
        "li_mode": getattr(sec, "li_mode", "autonomous"),
        "seed": getattr(cfg, "seed", 42),
    }


def _load_hydrated(cfg_path: str):
    cfg = load_dual_config(cfg_path)
    kb, splits, _ = resources_from_config(cfg)
    hydrate_kb_pharmacopoeia(kb, fa_specs=CANONICAL_FA_SPECS)
    return cfg, kb, splits


def _load_delibs_source(src_path: str | Path, cases: list) -> dict[str, dict]:
    """Load `deliberative` dicts from EITHER a `state.json` OR a rollouts directory."""
    p = Path(src_path)
    if p.is_file():
        raw = read_json(p)
        m = raw["memory"] if "memory" in raw else raw
        out = {ep["cid"]: ep["delib"] for ep in m.get("episodes", []) if "cid" in ep and "delib" in ep}
        return out
    rdir = (p / "rollouts") if (p / "rollouts").is_dir() else p
    out = {}
    for c in cases:
        rf = rdir / f"{c.cid}.json"
        if not rf.exists():
            raise FileNotFoundError(f"Missing rollout {rf}")
        saved = read_json(rf)
        if saved.get("case") != c.public():
            raise ValueError(f"Case mismatch for {c.cid} in {rf}")
        out[c.cid] = saved["deliberative"]
    return out


def _build_hlffy_memory(train_cases: list, train_delibs: dict[str, dict], kb, cfg) -> HLFFYMemory:
    vocab = sorted(kb.lexicon.labels)
    mem = HLFFYMemory(vocab, **_hlffy_kwargs(cfg))
    mem.episodes = []
    for c in train_cases:
        d_raw = copy.deepcopy(train_delibs[c.cid])
        gold = list(c.herbs)
        gold_idx = sorted({mem.h2i[h] for h in gold if h in mem.h2i})
        mem.episodes.append({
            "cid": c.cid,
            "text": c.text,
            "text_key": getattr(c, "text_key", "") or text_key(c.text),
            "gold": gold,
            "gold_idx": gold_idx,
            "delib": d_raw,
            "delib_obj": DeliberativeOutput.from_dict(d_raw),
        })
    mem._revealed_cids = {e["cid"] for e in mem.episodes}
    mem.n_cases = len(mem.episodes)
    if mem.n_cases >= 4:
        mem.consolidate_hierarchy(kb)
    return mem


def _score_predictions_with_tail_metrics(
    preds_by_cid: dict[str, list[str]],
    eval_cases: list,
    kb,
    top20: set[str],
    ips_w: dict[str, float],
    active_vocab: int,
    raw_safe_hits: int,
) -> dict:
    per_case: dict[str, dict] = {}
    gold_herb_cnt: collections.Counter[str] = collections.Counter()
    hit_herb_cnt: collections.Counter[str] = collections.Counter()
    rec_top5_herbs: set[str] = set()

    for c in eval_cases:
        pred = preds_by_cid[c.cid]
        gold = list(c.herbs)
        gset = set(gold)
        top5 = set(pred[:5])
        rec_top5_herbs.update(top5)
        for h in gset:
            gold_herb_cnt[h] += 1
            if h in top5:
                hit_herb_cnt[h] += 1
        sc = score_prediction(pred, gold, kb, top20=top20)
        sc["ips_p@5"] = sum(ips_w.get(h, 1.0) for h in (top5 & gset)) / 5.0
        per_case[c.cid] = sc

    summ = summarize_metrics(list(per_case.values()))
    summ["ips_p@5"] = round(float(np.mean([r["ips_p@5"] for r in per_case.values()])), 4)
    macro_all = [hit_herb_cnt[h] / cnt for h, cnt in gold_herb_cnt.items() if cnt >= 1]
    macro_ge5 = [hit_herb_cnt[h] / cnt for h, cnt in gold_herb_cnt.items() if cnt >= 5]
    summ["macro_r@5"] = round(float(np.mean(macro_all)) if macro_all else 0.0, 4)
    summ["macro_r@5_ge5"] = round(float(np.mean(macro_ge5)) if macro_ge5 else 0.0, 4)
    summ["cov@5"] = round(len(rec_top5_herbs) / max(1, active_vocab), 4)
    summ["unique_herbs@5"] = len(rec_top5_herbs)
    summ["raw_safety"] = round(raw_safe_hits / max(1, len(eval_cases)), 4)
    return {"summary": summ, "per_case": per_case}


def _eval_hlffy(
    mem: HLFFYMemory,
    eval_cases: list,
    eval_delibs: dict[str, dict],
    kb,
    top20: set[str],
    ips_w: dict[str, float],
    active_vocab: int,
) -> dict:
    preds: dict[str, list[str]] = {}
    raw_safe = 0
    for c in eval_cases:
        d_obj = DeliberativeOutput.from_dict(eval_delibs[c.cid])
        pred, trace = mem.predict_with_trace(c.text, d_obj, kb, top_k=10, exclude_cid=c.cid)
        if not getattr(trace, "safety_blocked", None):
            raw_safe += 1
        preds[c.cid] = pred
    res = _score_predictions_with_tail_metrics(preds, eval_cases, kb, top20, ips_w, active_vocab, raw_safe)
    res["ep_weight_oof"] = float(getattr(mem, "ep_weight", 0.0))
    return res


def _eval_llm_draft_only(
    eval_cases: list,
    eval_delibs: dict[str, dict],
    kb,
    top20: set[str],
    ips_w: dict[str, float],
    active_vocab: int,
) -> dict:
    preds: dict[str, list[str]] = {}
    raw_safe = 0
    for c in eval_cases:
        d_obj = DeliberativeOutput.from_dict(eval_delibs[c.cid])
        raw_h = list(d_obj.herbs) if d_obj.ok else []
        if not kb.safety.violations(raw_h[:10]):
            raw_safe += 1
        preds[c.cid] = apply_safety_filter(raw_h, kb, top_k=10)[0]
    return _score_predictions_with_tail_metrics(preds, eval_cases, kb, top20, ips_w, active_vocab, raw_safe)


def _eval_score_matrix(
    scores: np.ndarray,
    vocab: list[str],
    eval_cases: list,
    kb,
    top20: set[str],
    ips_w: dict[str, float],
    active_vocab: int,
) -> dict:
    preds: dict[str, list[str]] = {}
    raw_safe = 0
    for i, c in enumerate(eval_cases):
        ranked = [vocab[int(j)] for j in np.argsort(-scores[i])[:20]]
        if not kb.safety.violations(ranked[:10]):
            raw_safe += 1
        preds[c.cid] = apply_safety_filter(ranked, kb, top_k=10)[0]
    return _score_predictions_with_tail_metrics(preds, eval_cases, kb, top20, ips_w, active_vocab, raw_safe)


def _llm_rank_score_matrix(cases: list, delibs: dict[str, dict], h2i: dict[str, int]) -> np.ndarray:
    """Dense [n, H] score matrix strictly preserving `d1.herbs` order in [0, 1]."""
    H = len(h2i)
    S = np.zeros((len(cases), H), dtype=np.float32)
    for i, c in enumerate(cases):
        d = DeliberativeOutput.from_dict(delibs[c.cid])
        if not d.ok:
            continue
        for rnk, h in enumerate(d.herbs):
            hi = h2i.get(h)
            if hi is not None and S[i, hi] == 0.0:
                S[i, hi] = 1.0 / (1.0 + 0.12 * rnk)
        for rnk, h in enumerate(d.alt_herbs):
            hi = h2i.get(h)
            if hi is not None and S[i, hi] == 0.0:
                S[i, hi] = 0.25 / (1.0 + 0.15 * rnk)
    return S


def _row_norm_pos(mat: np.ndarray) -> np.ndarray:
    pos = np.maximum(mat, 0.0)
    mx = np.maximum(pos.max(axis=1, keepdims=True), 1e-6)
    return pos / mx


def _fit_ridge_features(
    train_cases: list,
    eval_cases: list,
    train_delibs: dict[str, dict],
    eval_delibs: dict[str, dict],
    kb,
):
    vocab = sorted(kb.lexicon.labels)
    h2i = {h: i for i, h in enumerate(vocab)}
    H = len(vocab)
    Y_tr = np.zeros((len(train_cases), H), dtype=np.float32)
    for i, c in enumerate(train_cases):
        for h in set(c.herbs):
            if h in h2i:
                Y_tr[i, h2i[h]] = 1.0
    vec_txt = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=20000)
    X_txt_tr = vec_txt.fit_transform([c.text for c in train_cases])
    X_txt_ev = vec_txt.transform([c.text for c in eval_cases])
    X_llm_tr, tr_diag = _encode_llm_draft_matrix(train_cases, train_delibs, h2i)
    X_llm_ev, ev_diag = _encode_llm_draft_matrix(eval_cases, eval_delibs, h2i)
    vec_diag = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=2, max_features=8000)
    if any(tr_diag):
        X_diag_tr = vec_diag.fit_transform(tr_diag)
        X_diag_ev = vec_diag.transform(ev_diag)
    else:
        X_diag_tr = sp.csr_matrix((len(train_cases), 1), dtype=np.float32)
        X_diag_ev = sp.csr_matrix((len(eval_cases), 1), dtype=np.float32)
    S_llm_tr = _llm_rank_score_matrix(train_cases, train_delibs, h2i)
    S_llm_ev = _llm_rank_score_matrix(eval_cases, eval_delibs, h2i)
    return vocab, h2i, Y_tr, X_txt_tr, X_txt_ev, X_llm_tr, X_llm_ev, X_diag_tr, X_diag_ev, S_llm_tr, S_llm_ev


def _fold_eigs_for_kernel(K_all: np.ndarray, Y_tr: np.ndarray, S_llm_tr: np.ndarray | None, folds: np.ndarray):
    uniq_f = sorted(set(int(f) for f in folds))
    out = []
    for f in uniq_f:
        tr_m = folds != f
        va_m = folds == f
        if not np.any(tr_m) or not np.any(va_m):
            continue
        evals, evecs = np.linalg.eigh(K_all[np.ix_(tr_m, tr_m)])
        evals = np.maximum(evals, 0.0)
        vt_y = evecs.T @ Y_tr[tr_m].astype(np.float64)
        vt_s = (evecs.T @ S_llm_tr[tr_m].astype(np.float64)) if S_llm_tr is not None else None
        k_va_v = K_all[np.ix_(va_m, tr_m)] @ evecs
        out.append((va_m, evals, vt_y, vt_s, k_va_v))
    return out


def _cv_alpha_from_eigs(fold_eigs, Y_tr: np.ndarray, alphas: tuple[float, ...]) -> tuple[float, float, dict[float, np.ndarray]]:
    n_tr, H = Y_tr.shape
    best_a, best_p5 = alphas[0], -1.0
    oof_map: dict[float, np.ndarray] = {}
    for alpha in alphas:
        oof = np.zeros((n_tr, H), dtype=np.float32)
        for va_m, evals, vt_y, _, k_va_v in fold_eigs:
            oof[va_m] = (k_va_v @ (vt_y / (evals[:, None] + alpha))).astype(np.float32)
        p5 = _p5_from_scores(oof, Y_tr)
        oof_map[alpha] = oof
        if p5 > best_p5:
            best_p5 = p5
            best_a = alpha
    return best_a, round(best_p5, 4), oof_map


def _cv_residual_ridge_from_eigs(
    fold_eigs,
    Y_tr: np.ndarray,
    S_llm_tr: np.ndarray,
    alphas: tuple[float, ...],
    beta0_grid: tuple[float, ...],
) -> tuple[float, float, float]:
    """Exact algebraic OOF CV for `beta0 * S_llm + Ridge(X -> Y - beta0 * S_llm)`."""
    n_tr, H = Y_tr.shape
    best_a, best_b0, best_p5 = alphas[0], beta0_grid[0], -1.0
    for alpha in alphas:
        p_y = np.zeros((n_tr, H), dtype=np.float32)
        p_s = np.zeros((n_tr, H), dtype=np.float32)
        for va_m, evals, vt_y, vt_s, k_va_v in fold_eigs:
            inv_d = 1.0 / (evals[:, None] + alpha)
            p_y[va_m] = (k_va_v @ (vt_y * inv_d)).astype(np.float32)
            p_s[va_m] = (k_va_v @ (vt_s * inv_d)).astype(np.float32)
        diff_s = S_llm_tr - p_s
        for b0 in beta0_grid:
            oof = p_y + b0 * diff_s
            p5 = _p5_from_scores(oof, Y_tr)
            if p5 > best_p5:
                best_p5 = p5
                best_a = alpha
                best_b0 = b0
    return best_a, best_b0, round(best_p5, 4)


def _fit_all_flat_baselines(
    train_cases: list,
    eval_cases: list,
    train_delibs: dict[str, dict],
    eval_delibs: dict[str, dict],
    kb,
    top20: set[str],
    ips_w: dict[str, float],
    active_vocab: int,
    *,
    w_llm_grid: tuple[float, ...] = (0.5, 0.9, 1.3, 1.8, 3.0),
    alphas: tuple[float, ...] = (1.5, 3.0, 6.0, 12.0, 25.0),
    include_full: bool = False,
    include_lr: bool = False,
    return_scores: bool = False,
) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    vocab, _, Y_tr, X_txt_tr, X_txt_ev, X_llm_tr, X_llm_ev, X_diag_tr, X_diag_ev, S_llm_tr, S_llm_ev = _fit_ridge_features(
        train_cases, eval_cases, train_delibs, eval_delibs, kb
    )
    folds = _assign_tkey_folds(train_cases, n_folds=3)
    G_txt = (X_txt_tr @ X_txt_tr.T).toarray().astype(np.float64)
    G_llm = (X_llm_tr @ X_llm_tr.T).toarray().astype(np.float64)
    eigs_txt = _fold_eigs_for_kernel(G_txt, Y_tr, S_llm_tr, folds)

    out: dict[str, dict] = {}
    score_mats: dict[str, np.ndarray] = {}

    # 1. Pure text TFIDF_Ridge
    a_txt, p5_txt, oof_txt_map = _cv_alpha_from_eigs(eigs_txt, Y_tr, alphas)
    s_txt = _dual_ridge_predict(X_txt_tr, Y_tr, X_txt_ev, alpha=a_txt)
    out["TFIDF_Ridge"] = _eval_score_matrix(s_txt, vocab, eval_cases, kb, top20, ips_w, active_vocab)
    out["TFIDF_Ridge"]["meta"] = {"cv_alpha": a_txt, "oof_p5": p5_txt}
    if return_scores:
        score_mats["TFIDF_Ridge"] = s_txt

    # 2. Expressive Baseline A: Direct Score Interpolation `(1 - lam) * norm(Ridge) + lam * S_llm` (train CV over alpha, lam)
    lam_grid = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    best_si = (a_txt, 0.3)
    best_si_p5 = -1.0
    for alpha in alphas:
        rn = _row_norm_pos(oof_txt_map[alpha])
        for lam in lam_grid:
            oof_m = (1.0 - lam) * rn + lam * S_llm_tr
            p5_m = _p5_from_scores(oof_m, Y_tr)
            if p5_m > best_si_p5:
                best_si_p5 = p5_m
                best_si = (alpha, lam)
    a_si, lam_si = best_si
    s_txt_si = s_txt if a_si == a_txt else _dual_ridge_predict(X_txt_tr, Y_tr, X_txt_ev, alpha=a_si)
    if lam_si == 1.0:
        s_si = S_llm_ev
    else:
        s_si = (1.0 - lam_si) * _row_norm_pos(s_txt_si) + lam_si * S_llm_ev
    out["ScoreInterp_Ridge_LLMDraft"] = _eval_score_matrix(s_si, vocab, eval_cases, kb, top20, ips_w, active_vocab)
    out["ScoreInterp_Ridge_LLMDraft"]["meta"] = {"cv_alpha": a_si, "cv_lam": lam_si, "oof_p5": round(best_si_p5, 4)}
    if return_scores:
        score_mats["ScoreInterp_Ridge_LLMDraft"] = s_si

    # 3. Expressive Baseline B: Residual Ridge on Text `beta0 * S_llm + Ridge(X_txt -> Y - beta0 * S_llm)`
    beta0_grid = (0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.00)
    a_rt, b0_rt, p5_rt = _cv_residual_ridge_from_eigs(eigs_txt, Y_tr, S_llm_tr, alphas, beta0_grid)
    R_tr_t = (Y_tr - b0_rt * S_llm_tr).astype(np.float32)
    s_resid_txt = (b0_rt * S_llm_ev + _dual_ridge_predict(X_txt_tr, R_tr_t, X_txt_ev, alpha=a_rt)).astype(np.float32)
    out["Residual_Ridge_LLMDraft"] = _eval_score_matrix(s_resid_txt, vocab, eval_cases, kb, top20, ips_w, active_vocab)
    out["Residual_Ridge_LLMDraft"]["meta"] = {"cv_alpha": a_rt, "cv_beta0": b0_rt, "oof_p5": p5_rt}
    if return_scores:
        score_mats["Residual_Ridge_LLMDraft"] = s_resid_txt

    # 4. Feature-concatenation Ridge + LLM Draft (with train CV over w_llm, alpha)
    best_cfg = (alphas[0], w_llm_grid[0])
    best_p5 = -1.0
    best_eigs = None
    for wl in w_llm_grid:
        eigs_c = _fold_eigs_for_kernel(G_txt + (wl * wl) * G_llm, Y_tr, S_llm_tr, folds)
        a_cur, p5_cur, _ = _cv_alpha_from_eigs(eigs_c, Y_tr, alphas)
        if p5_cur > best_p5:
            best_p5 = p5_cur
            best_cfg = (a_cur, wl)
            best_eigs = eigs_c
    a_d, wl_d = best_cfg
    X_st_tr = sp.hstack([X_txt_tr, wl_d * X_llm_tr], format="csr")
    X_st_ev = sp.hstack([X_txt_ev, wl_d * X_llm_ev], format="csr")
    s_draft = _dual_ridge_predict(X_st_tr, Y_tr, X_st_ev, alpha=a_d)
    out["TFIDF_Ridge_Plus_LLMDraft"] = _eval_score_matrix(s_draft, vocab, eval_cases, kb, top20, ips_w, active_vocab)
    out["TFIDF_Ridge_Plus_LLMDraft"]["meta"] = {"cv_alpha": a_d, "cv_w_llm": wl_d, "oof_p5": best_p5}
    if return_scores:
        score_mats["TFIDF_Ridge_Plus_LLMDraft"] = s_draft

    # 5. Expressive Baseline C: Residual Ridge on Stacked `[X_txt, w_llm * X_llm]`
    assert best_eigs is not None
    a_rs, b0_rs, p5_rs = _cv_residual_ridge_from_eigs(best_eigs, Y_tr, S_llm_tr, alphas, beta0_grid)
    R_tr_s = (Y_tr - b0_rs * S_llm_tr).astype(np.float32)
    s_resid_st = (b0_rs * S_llm_ev + _dual_ridge_predict(X_st_tr, R_tr_s, X_st_ev, alpha=a_rs)).astype(np.float32)
    out["Residual_Ridge_Stack"] = _eval_score_matrix(s_resid_st, vocab, eval_cases, kb, top20, ips_w, active_vocab)
    out["Residual_Ridge_Stack"]["meta"] = {"cv_alpha": a_rs, "cv_beta0": b0_rs, "w_llm": wl_d, "oof_p5": p5_rs}
    if return_scores:
        score_mats["Residual_Ridge_Stack"] = s_resid_st

    if include_full:
        G_diag = (X_diag_tr @ X_diag_tr.T).toarray().astype(np.float64)
        best_f = (alphas[0], 1.1, 0.5)
        best_fp5 = -1.0
        for wl in (0.7, 1.1, 1.8, 3.0):
            for wd in (0.35, 0.70):
                eigs_f = _fold_eigs_for_kernel(G_txt + (wl * wl) * G_llm + (wd * wd) * G_diag, Y_tr, None, folds)
                a_c, p5_c, _ = _cv_alpha_from_eigs(eigs_f, Y_tr, alphas)
                if p5_c > best_fp5:
                    best_fp5 = p5_c
                    best_f = (a_c, wl, wd)
        af, wlf, wdf = best_f
        Xf_tr = sp.hstack([X_txt_tr, wlf * X_llm_tr, wdf * X_diag_tr], format="csr")
        Xf_ev = sp.hstack([X_txt_ev, wlf * X_llm_ev, wdf * X_diag_ev], format="csr")
        s_full = _dual_ridge_predict(Xf_tr, Y_tr, Xf_ev, alpha=af)
        out["TFIDF_Ridge_Plus_LLMFull"] = _eval_score_matrix(s_full, vocab, eval_cases, kb, top20, ips_w, active_vocab)
        out["TFIDF_Ridge_Plus_LLMFull"]["meta"] = {"cv_alpha": af, "cv_w_llm": wlf, "cv_w_diag": wdf, "oof_p5": best_fp5}
        if return_scores:
            score_mats["TFIDF_Ridge_Plus_LLMFull"] = s_full

    if include_lr:
        freq_vec = Y_tr.mean(axis=0)
        lr_scores = np.tile(freq_vec * 0.01, (len(eval_cases), 1)).astype(np.float32)
        active_h = np.where(Y_tr.sum(axis=0) >= 3)[0]
        for hi in active_h:
            y_col = Y_tr[:, hi].astype(int)
            if y_col.sum() == len(y_col):
                lr_scores[:, hi] = 1.0
                continue
            clf = LogisticRegression(C=2.0, max_iter=300, solver="liblinear")
            clf.fit(X_txt_tr, y_col)
            lr_scores[:, hi] = clf.predict_proba(X_txt_ev)[:, 1]
        out["TFIDF_LR"] = _eval_score_matrix(lr_scores, vocab, eval_cases, kb, top20, ips_w, active_vocab)
        if return_scores:
            score_mats["TFIDF_LR"] = lr_scores

    return out, score_mats


def _pareto_upper_envelope(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    by_x: dict[float, float] = {}
    for x, y in points:
        xr = round(x, 6)
        if xr not in by_x or y > by_x[xr]:
            by_x[xr] = y
    xs = sorted(by_x.items())
    hull: list[tuple[float, float]] = []
    for p in xs:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = p
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross >= 0.0:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def _interp_frontier(hull: list[tuple[float, float]], target_x: float) -> float | None:
    if not hull or target_x < hull[0][0] or target_x > hull[-1][0]:
        return None
    for (x1, y1), (x2, y2) in zip(hull[:-1], hull[1:]):
        if x1 <= target_x <= x2:
            if abs(x2 - x1) < 1e-12:
                return max(y1, y2)
            t = (target_x - x1) / (x2 - x1)
            return y1 + t * (y2 - y1)
    return hull[-1][1]


def _bootstrap_contrast(left_pc: dict, right_pc: dict, group_by_cid: dict, *, samples: int = 10000) -> dict:
    cids = sorted(left_pc)
    out = {}
    for mk in ("p@5", "f1@5", "f1@1", "ndcg@5", "tail_p@5", "ips_p@5"):
        out[mk] = clustered_paired_bootstrap(
            {c: left_pc[c][mk] for c in cids},
            {c: right_pc[c][mk] for c in cids},
            group_by_cid,
            samples=samples,
            seed=42,
        )
    return out


# ============================================================================
# E1: Head / Tail & Macro-Recall Pareto Frontiers (incl. Standard PopDebias)
# ============================================================================

def run_e1_dataset(
    tag: str,
    train_cases: list,
    eval_cases: list,
    train_delibs: dict[str, dict],
    eval_delibs: dict[str, dict],
    kb,
    cfg,
    *,
    bootstrap_samples: int = 10000,
) -> dict:
    t0 = time.time()
    vocab = sorted(kb.lexicon.labels)
    top20 = _top20(train_cases)
    p_train, ips_w, active_vocab = _train_herb_stats(train_cases, vocab)
    log_p = np.log(np.maximum(p_train, 1e-9)).astype(np.float32)
    group_by_cid = {c.cid: (getattr(c, "text_key", "") or text_key(c.text)) for c in eval_cases}

    print(f"\n[E1:{tag}] n_train={len(train_cases)}, n_eval={len(eval_cases)}, groups={len(set(group_by_cid.values()))}", flush=True)
    hmem = _build_hlffy_memory(train_cases, train_delibs, kb, cfg)
    hlffy_res = _eval_hlffy(hmem, eval_cases, eval_delibs, kb, top20, ips_w, active_vocab)
    llm_only_res = _eval_llm_draft_only(eval_cases, eval_delibs, kb, top20, ips_w, active_vocab)
    hs = hlffy_res["summary"]
    ls = llm_only_res["summary"]
    print(
        f"  H-LFFY_1Call (ep_w={hlffy_res['ep_weight_oof']:.1f}) : P@5={_pct(hs['p@5'])} Tail={_pct(hs['tail_p@5'])} "
        f"MacroR@5={_pct(hs['macro_r@5'])} IPS_P@5={_pct(hs['ips_p@5'])} Cov@5={_pct(hs['cov@5'])} RawSafe={_pct(hs['raw_safety'])}",
        flush=True,
    )

    flat_res, flat_scores = _fit_all_flat_baselines(
        train_cases,
        eval_cases,
        train_delibs,
        eval_delibs,
        kb,
        top20,
        ips_w,
        active_vocab,
        include_full=True,
        return_scores=True,
    )
    for k, v in flat_res.items():
        s = v["summary"]
        print(
            f"  {k:28s}: P@5={_pct(s['p@5'])} Tail={_pct(s['tail_p@5'])} MacroR@5={_pct(s['macro_r@5'])} IPS_P@5={_pct(s['ips_p@5'])} Cov@5={_pct(s['cov@5'])}",
            flush=True,
        )

    # Also build Frontier B (direct score interpolation) across full lambda in [0, 1]
    _, h2i, _, _, _, _, _, _, _, _, S_llm_ev = _fit_ridge_features(train_cases, eval_cases, train_delibs, eval_delibs, kb)
    s_ridge_norm = _row_norm_pos(flat_scores["TFIDF_Ridge"])
    frontier_b: list[dict] = []
    for lam in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        ev = llm_only_res if lam == 1.0 else _eval_score_matrix((1.0 - lam) * s_ridge_norm + lam * S_llm_ev, vocab, eval_cases, kb, top20, ips_w, active_vocab)
        frontier_b.append({"param": lam, "summary": ev["summary"], "per_case": ev["per_case"]})

    # Standard RecSys Popularity Debiasing Frontiers: s_flat - beta * log(p_train(h))
    betas = (0.0, 0.005, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.13, 0.17, 0.22, 0.30)

    def _sweep_popdebias(base_name: str, base_scores: np.ndarray) -> list[dict]:
        pts = []
        for beta in betas:
            s_db = base_scores - beta * log_p[None, :]
            ev = _eval_score_matrix(s_db, vocab, eval_cases, kb, top20, ips_w, active_vocab)
            pts.append({"param": beta, "base": base_name, "summary": ev["summary"], "per_case": ev["per_case"]})
            s = ev["summary"]
            if beta in (0.0, 0.02, 0.045, 0.08, 0.13, 0.22):
                print(
                    f"  [PopDebias:{base_name} beta={beta:5.3f}] P@5={_pct(s['p@5'])} Tail={_pct(s['tail_p@5'])} "
                    f"MacroR@5={_pct(s['macro_r@5'])} IPS_P@5={_pct(s['ips_p@5'])} Cov@5={_pct(s['cov@5'])}",
                    flush=True,
                )
        return pts

    frontier_d_draft = _sweep_popdebias("Ridge+LLMDraft", flat_scores["TFIDF_Ridge_Plus_LLMDraft"])
    frontier_d_resid = _sweep_popdebias("ResidRidge_Stack", flat_scores["Residual_Ridge_Stack"])
    frontier_d_full = _sweep_popdebias("Ridge+LLMFull", flat_scores["TFIDF_Ridge_Plus_LLMFull"])

    all_frontiers = frontier_b + frontier_d_draft + frontier_d_resid + frontier_d_full
    hull_tail_all = _pareto_upper_envelope([(x["summary"]["tail_p@5"], x["summary"]["p@5"]) for x in all_frontiers])
    hull_tail_pd = _pareto_upper_envelope([(x["summary"]["tail_p@5"], x["summary"]["p@5"]) for x in (frontier_d_draft + frontier_d_resid + frontier_d_full)])
    hull_macro_all = _pareto_upper_envelope([(x["summary"]["macro_r@5"], x["summary"]["p@5"]) for x in all_frontiers])
    hull_macro_pd = _pareto_upper_envelope([(x["summary"]["macro_r@5"], x["summary"]["p@5"]) for x in (frontier_d_draft + frontier_d_resid + frontier_d_full)])

    interp_tail_all = _interp_frontier(hull_tail_all, hs["tail_p@5"])
    interp_tail_pd = _interp_frontier(hull_tail_pd, hs["tail_p@5"])
    interp_macro_all = _interp_frontier(hull_macro_all, hs["macro_r@5"])
    interp_macro_pd = _interp_frontier(hull_macro_pd, hs["macro_r@5"])

    # Pick strongest matched comparators across standard PopDebias & expressive flat baselines
    pd_all = frontier_d_draft + frontier_d_resid + frontier_d_full
    best_pd_p5 = max(pd_all, key=lambda x: x["summary"]["p@5"])
    tail_m_pd_draft = min(frontier_d_draft, key=lambda x: abs(x["summary"]["tail_p@5"] - hs["tail_p@5"]))
    tail_m_pd_resid = min(frontier_d_resid, key=lambda x: abs(x["summary"]["tail_p@5"] - hs["tail_p@5"]))
    tail_m_pd_full = min(frontier_d_full, key=lambda x: abs(x["summary"]["tail_p@5"] - hs["tail_p@5"]))
    macro_m_pd_all = min(pd_all, key=lambda x: abs(x["summary"]["macro_r@5"] - hs["macro_r@5"]))
    tail_m_b = min(frontier_b, key=lambda x: abs(x["summary"]["tail_p@5"] - hs["tail_p@5"]))

    compare_targets = [
        ("CV_Ridge_Plus_LLMDraft", flat_res["TFIDF_Ridge_Plus_LLMDraft"]),
        ("CV_Residual_Ridge_Stack", flat_res["Residual_Ridge_Stack"]),
        ("CV_ScoreInterp_Ridge_LLMDraft", flat_res["ScoreInterp_Ridge_LLMDraft"]),
        (f"BestP5_PopDebias({best_pd_p5['base']},b={best_pd_p5['param']})", best_pd_p5),
        (f"TailMatched_PopDebias_Draft(b={tail_m_pd_draft['param']})", tail_m_pd_draft),
        (f"TailMatched_PopDebias_Resid(b={tail_m_pd_resid['param']})", tail_m_pd_resid),
        (f"TailMatched_PopDebias_Full(b={tail_m_pd_full['param']})", tail_m_pd_full),
        (f"MacroR5Matched_PopDebias({macro_m_pd_all['base']},b={macro_m_pd_all['param']})", macro_m_pd_all),
        (f"TailMatched_ScoreInterp(lam={tail_m_b['param']})", tail_m_b),
    ]
    contrasts = []
    seen: set[str] = set()
    for cname, item in compare_targets:
        if cname in seen:
            continue
        seen.add(cname)
        bt = _bootstrap_contrast(hlffy_res["per_case"], item["per_case"], group_by_cid, samples=bootstrap_samples)
        bt["right"] = cname
        bt["right_summary"] = item["summary"]
        contrasts.append(bt)
    _apply_holm(contrasts, ("p@5", "f1@5", "f1@1", "ndcg@5", "tail_p@5", "ips_p@5"))

    gap_t = (hs["p@5"] - interp_tail_all) if interp_tail_all is not None else None
    gap_m = (hs["p@5"] - interp_macro_all) if interp_macro_all is not None else None
    print(
        f"[E1:{tag}] DONE in {time.time() - t0:.1f}s | vs PopDebias+All Hull @Tail={_pct(hs['tail_p@5'])}: "
        f"{_pp(gap_t) if gap_t is not None else 'N/A'} | @MacroR5={_pct(hs['macro_r@5'])}: {_pp(gap_m) if gap_m is not None else 'N/A'}",
        flush=True,
    )
    return {
        "tag": tag,
        "n_train": len(train_cases),
        "n_eval": len(eval_cases),
        "n_groups": len(set(group_by_cid.values())),
        "hlffy_summary": hs,
        "hlffy_ep_weight_oof": hlffy_res["ep_weight_oof"],
        "llm_only_summary": ls,
        "flat_summaries": {k: v["summary"] for k, v in flat_res.items()},
        "frontier_b": [{"param": x["param"], "summary": x["summary"]} for x in frontier_b],
        "frontier_d_draft": [{"param": x["param"], "summary": x["summary"]} for x in frontier_d_draft],
        "frontier_d_resid": [{"param": x["param"], "summary": x["summary"]} for x in frontier_d_resid],
        "frontier_d_full": [{"param": x["param"], "summary": x["summary"]} for x in frontier_d_full],
        "hull_tail_all": hull_tail_all,
        "hull_tail_pd": hull_tail_pd,
        "hull_macro_all": hull_macro_all,
        "hull_macro_pd": hull_macro_pd,
        "interp_tail_all": interp_tail_all,
        "interp_tail_pd": interp_tail_pd,
        "interp_macro_all": interp_macro_all,
        "interp_macro_pd": interp_macro_pd,
        "gap_tail_all": gap_t,
        "gap_macro_all": gap_m,
        "contrasts": contrasts,
    }


def _plot_e1(e1_results: list[dict], out_png: Path) -> None:
    fig, axes = plt.subplots(2, len(e1_results), figsize=(6.8 * len(e1_results), 9.6), dpi=160)
    if len(e1_results) == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for col, r in enumerate(e1_results):
        hs = r["hlffy_summary"]
        for row_i, (xk, xlabel, hull_k) in enumerate([
            ("tail_p@5", "Tail P@5 (%) [non-top-20 herbs]", "hull_tail_all"),
            ("macro_r@5", "Macro-Averaged Herb Recall@5 (%)", "hull_macro_all"),
        ]):
            ax = axes[row_i, col]
            for pts, fmt, col_c, lbl in [
                (r["frontier_d_draft"], "-o", "#1f77b4", "PopDebias: Ridge+LLMDraft - beta*log p(h)"),
                (r["frontier_d_resid"], "-D", "#9467bd", "PopDebias: ResidRidge_Stack - beta*log p(h)"),
                (r["frontier_d_full"], ":^", "#2ca02c", "PopDebias: Ridge+LLMFull - beta*log p(h)"),
                (r["frontier_b"], "--s", "#ff7f0e", "ScoreInterp: (1-lam)*Ridge + lam*LLMDraft"),
            ]:
                ax.plot([x["summary"][xk] * 100 for x in pts], [x["summary"]["p@5"] * 100 for x in pts], fmt, color=col_c, lw=1.7, ms=4.2, label=lbl)
            hull = r[hull_k]
            ax.plot([p[0] * 100 for p in hull], [p[1] * 100 for p in hull], "-", color="#333333", lw=1.2, alpha=0.55, label="Flat Upper Convex Hull")
            ax.scatter([hs[xk] * 100], [hs["p@5"] * 100], marker="*", s=220, color="#d62728", zorder=10, label="H-LFFY_1Call (v6)")
            ax.annotate(
                f"H-LFFY\n({hs[xk]*100:.2f}%, {hs['p@5']*100:.2f}%)",
                xy=(hs[xk] * 100, hs["p@5"] * 100),
                xytext=(8, -24),
                textcoords="offset points",
                fontsize=8.2,
                color="#d62728",
                fontweight="bold",
            )
            y_lo, y_hi = ax.get_ylim()
            ax.set_ylim(y_lo, max(y_hi, hs["p@5"] * 100 + 0.9))
            ax.set_title(f"E1 ({'Tail P@5' if row_i == 0 else 'Macro R@5'}): {r['tag']} (n={r['n_eval']})", fontsize=10.2)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Overall P@5 (%)")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(fontsize=7.3, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


# ============================================================================
# E2: Small-Sample Learning Curve (with Expressive ScoreInterp & Residual Ridge)
# ============================================================================

def run_e2_dataset(
    tag: str,
    train_cases: list,
    eval_cases: list,
    train_delibs: dict[str, dict],
    eval_delibs: dict[str, dict],
    kb,
    cfg,
    n_grid: list[int],
    *,
    bootstrap_samples: int = 10000,
) -> dict:
    t0 = time.time()
    vocab = sorted(kb.lexicon.labels)
    top20_full = _top20(train_cases)
    _, ips_w_full, active_vocab_full = _train_herb_stats(train_cases, vocab)
    group_by_cid = {c.cid: (getattr(c, "text_key", "") or text_key(c.text)) for c in eval_cases}
    llm_only = _eval_llm_draft_only(eval_cases, eval_delibs, kb, top20_full, ips_w_full, active_vocab_full)
    print(f"\n[E2:{tag}] n_eval={len(eval_cases)} | LLM_Draft_Only P@5={_pct(llm_only['summary']['p@5'])}", flush=True)

    rows: list[dict] = []
    contrasts_vs_bestflat: list[dict] = []
    contrasts_vs_resid: list[dict] = []
    contrasts_vs_interp: list[dict] = []

    flat_keys = ("TFIDF_Ridge", "TFIDF_Ridge_Plus_LLMDraft", "ScoreInterp_Ridge_LLMDraft", "Residual_Ridge_LLMDraft", "Residual_Ridge_Stack")

    for n in n_grid:
        n_eff = min(n, len(train_cases))
        n_win = 3 if (n_eff <= 500 and 3 * n_eff <= len(train_cases)) else 1
        win_records: list[dict] = []
        prefix_objs: dict[str, dict] = {}
        for w_i in range(n_win):
            sub_tr = train_cases[w_i * n_eff : (w_i + 1) * n_eff]
            hmem = _build_hlffy_memory(sub_tr, train_delibs, kb, cfg)
            h_res = _eval_hlffy(hmem, eval_cases, eval_delibs, kb, top20_full, ips_w_full, active_vocab_full)
            f_res, _ = _fit_all_flat_baselines(
                sub_tr,
                eval_cases,
                train_delibs,
                eval_delibs,
                kb,
                top20_full,
                ips_w_full,
                active_vocab_full,
                w_llm_grid=(0.5, 0.9, 1.3, 1.8, 3.0, 5.0),
                alphas=(1.5, 3.0, 6.0, 12.0, 25.0),
            )
            rec = {"window": w_i, "H-LFFY_1Call": h_res["summary"]["p@5"]}
            for fk in flat_keys:
                rec[fk] = f_res[fk]["summary"]["p@5"]
            win_records.append(rec)
            if w_i == 0:
                prefix_objs["H-LFFY_1Call"] = h_res
                for fk in flat_keys:
                    prefix_objs[fk] = f_res[fk]

        best_flat_k = max(flat_keys, key=lambda fk: float(np.mean([w[fk] for w in win_records])))
        bt_best = _bootstrap_contrast(prefix_objs["H-LFFY_1Call"]["per_case"], prefix_objs[best_flat_k]["per_case"], group_by_cid, samples=bootstrap_samples)
        bt_best["right"] = best_flat_k
        bt_resid = _bootstrap_contrast(prefix_objs["H-LFFY_1Call"]["per_case"], prefix_objs["Residual_Ridge_Stack"]["per_case"], group_by_cid, samples=bootstrap_samples)
        bt_interp = _bootstrap_contrast(prefix_objs["H-LFFY_1Call"]["per_case"], prefix_objs["ScoreInterp_Ridge_LLMDraft"]["per_case"], group_by_cid, samples=bootstrap_samples)
        contrasts_vs_bestflat.append(bt_best)
        contrasts_vs_resid.append(bt_resid)
        contrasts_vs_interp.append(bt_interp)

        means = {k: round(float(np.mean([w[k] for w in win_records])), 4) for k in ("H-LFFY_1Call",) + flat_keys}
        stds = {k: round(float(np.std([w[k] for w in win_records])), 4) for k in ("H-LFFY_1Call",) + flat_keys}
        rows.append({
            "N": n_eff,
            "n_windows": n_win,
            "best_flat_name": best_flat_k,
            "win_means": means,
            "win_stds": stds,
            "prefix_summaries": {k: v["summary"] for k, v in prefix_objs.items()},
            "prefix_metas": {fk: prefix_objs[fk].get("meta", {}) for fk in flat_keys},
            "contrast_vs_bestflat": bt_best,
            "contrast_vs_resid_stack": bt_resid,
            "contrast_vs_scoreinterp": bt_interp,
            "windows": win_records,
        })
        print(
            f"  [N={n_eff:4d}, win={n_win}] H-LFFY={_pct(means['H-LFFY_1Call'])} | "
            f"ScoreInterp={_pct(means['ScoreInterp_Ridge_LLMDraft'])} | ResidText={_pct(means['Residual_Ridge_LLMDraft'])} | "
            f"ResidStack={_pct(means['Residual_Ridge_Stack'])} | ConcatRidge={_pct(means['TFIDF_Ridge_Plus_LLMDraft'])} | "
            f"BestFlat={best_flat_k} ({_pp(means['H-LFFY_1Call'] - means[best_flat_k])})",
            flush=True,
        )

    _apply_holm(contrasts_vs_bestflat, ("p@5", "f1@5", "f1@1", "ndcg@5", "ips_p@5"))
    _apply_holm(contrasts_vs_resid, ("p@5", "f1@5", "f1@1", "ndcg@5", "ips_p@5"))
    _apply_holm(contrasts_vs_interp, ("p@5", "f1@5", "f1@1", "ndcg@5", "ips_p@5"))
    print(f"[E2:{tag}] DONE in {time.time() - t0:.1f}s", flush=True)
    return {
        "tag": tag,
        "n_eval": len(eval_cases),
        "n_groups": len(set(group_by_cid.values())),
        "llm_only_summary": llm_only["summary"],
        "rows": rows,
    }


def _plot_e2(e2_results: list[dict], out_png: Path) -> None:
    fig, axes = plt.subplots(1, len(e2_results), figsize=(6.8 * len(e2_results), 4.9), dpi=160)
    if len(e2_results) == 1:
        axes = [axes]
    for ax, r in zip(axes, e2_results):
        ns = [x["N"] for x in r["rows"]]
        specs = [
            ("H-LFFY_1Call", "-o", "#d62728", 2.1, "H-LFFY_1Call (v6)"),
            ("Residual_Ridge_Stack", "-D", "#9467bd", 1.8, "Residual_Ridge_Stack (CV)"),
            ("Residual_Ridge_LLMDraft", "--^", "#2ca02c", 1.7, "Residual_Ridge_Text (CV)"),
            ("ScoreInterp_Ridge_LLMDraft", "-.s", "#ff7f0e", 1.7, "ScoreInterp_Ridge_LLMDraft (CV)"),
            ("TFIDF_Ridge_Plus_LLMDraft", ":v", "#1f77b4", 1.5, "Concat Ridge+LLMDraft (CV)"),
        ]
        for k, fmt, col, lw, lbl in specs:
            y = [x["win_means"][k] * 100 for x in r["rows"]]
            sd = [x["win_stds"][k] * 100 for x in r["rows"]]
            ax.errorbar(ns, y, yerr=sd, fmt=fmt, color=col, lw=lw, capsize=2.8, ms=4.5, label=lbl)
        ly = r["llm_only_summary"]["p@5"] * 100
        ax.axhline(ly, color="#666666", linestyle="--", lw=1.1, label=f"LLM_Draft_Only ({ly:.2f}%)")
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(f"E2 Learning Curve (Strong Flat Baselines): {r['tag']} (n={r['n_eval']})", fontsize=10.2)
        ax.set_xlabel("Training Stream Size N (log scale)")
        ax.set_ylabel("P@5 (%)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


# ============================================================================
# E3: Local Leave-One-Specialty-Out OOD Generalization
# ============================================================================

def _matches_block(case, keywords: list[str]) -> bool:
    txt = case.text or ""
    syms = set(getattr(case, "symptoms", []) or [])
    return any((kw in txt) or (kw in syms) for kw in keywords)


def run_e3_leave_one_specialty_out(
    pool_cases: list,
    pool_delibs: dict[str, dict],
    kb,
    cfg,
    blocks_yaml_path: str = "configs/blocks.yaml",
    *,
    bootstrap_samples: int = 10000,
) -> dict:
    t0 = time.time()
    vocab = sorted(kb.lexicon.labels)
    blocks_raw = yaml.safe_load(Path(blocks_yaml_path).read_text(encoding="utf-8"))
    blocks = {k: list(v) for k, v in blocks_raw.items() if v}

    print(f"\n[E3:LOSO] Pool size={len(pool_cases)}, blocks={list(blocks.keys())}", flush=True)
    block_results: list[dict] = []
    pooled_pc: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    pooled_groups: dict[str, str] = {}

    for bname, kws in blocks.items():
        ood_eval = [c for c in pool_cases if _matches_block(c, kws)]
        eval_tkeys = {getattr(c, "text_key", "") or text_key(c.text) for c in ood_eval}
        ood_train = [
            c for c in pool_cases
            if (not _matches_block(c, kws)) and ((getattr(c, "text_key", "") or text_key(c.text)) not in eval_tkeys)
        ]
        top20 = _top20(ood_train)
        _, ips_w, active_vocab = _train_herb_stats(ood_train, vocab)
        group_by_cid = {c.cid: (getattr(c, "text_key", "") or text_key(c.text)) for c in ood_eval}

        hmem = _build_hlffy_memory(ood_train, pool_delibs, kb, cfg)
        h_res = _eval_hlffy(hmem, ood_eval, pool_delibs, kb, top20, ips_w, active_vocab)
        llm_res = _eval_llm_draft_only(ood_eval, pool_delibs, kb, top20, ips_w, active_vocab)
        base_res, _ = _fit_all_flat_baselines(
            ood_train,
            ood_eval,
            pool_delibs,
            pool_delibs,
            kb,
            top20,
            ips_w,
            active_vocab,
            w_llm_grid=(0.5, 0.9, 1.3, 1.8, 3.0, 5.0),
            alphas=(1.5, 3.0, 6.0, 12.0, 25.0),
            include_full=True,
            include_lr=True,
        )
        methods = {
            "LLM_Draft_Only": llm_res,
            "TFIDF_Ridge": base_res["TFIDF_Ridge"],
            "TFIDF_LR": base_res["TFIDF_LR"],
            "TFIDF_Ridge_Plus_LLMDraft": base_res["TFIDF_Ridge_Plus_LLMDraft"],
            "ScoreInterp_Ridge_LLMDraft": base_res["ScoreInterp_Ridge_LLMDraft"],
            "Residual_Ridge_LLMDraft": base_res["Residual_Ridge_LLMDraft"],
            "Residual_Ridge_Stack": base_res["Residual_Ridge_Stack"],
            "TFIDF_Ridge_Plus_LLMFull": base_res["TFIDF_Ridge_Plus_LLMFull"],
            "H-LFFY_1Call": h_res,
        }
        contrasts = []
        for mname, mobj in methods.items():
            for cid, sc in mobj["per_case"].items():
                pooled_pc[mname][f"{bname}::{cid}"] = sc
            if mname == "H-LFFY_1Call":
                continue
            bt = _bootstrap_contrast(h_res["per_case"], mobj["per_case"], group_by_cid, samples=bootstrap_samples)
            bt["right"] = mname
            contrasts.append(bt)
        for cid, g in group_by_cid.items():
            pooled_groups[f"{bname}::{cid}"] = g
        _apply_holm(contrasts, ("p@5", "f1@5", "f1@1", "ndcg@5", "tail_p@5", "ips_p@5"))

        print(
            f"  [LOSO:{bname}] n_tr={len(ood_train)}, n_ev={len(ood_eval)} | H-LFFY={_pct(h_res['summary']['p@5'])} | "
            f"ScoreInterp={_pct(base_res['ScoreInterp_Ridge_LLMDraft']['summary']['p@5'])} | "
            f"ResidText={_pct(base_res['Residual_Ridge_LLMDraft']['summary']['p@5'])} | "
            f"ResidStack={_pct(base_res['Residual_Ridge_Stack']['summary']['p@5'])} | "
            f"ConcatFull={_pct(base_res['TFIDF_Ridge_Plus_LLMFull']['summary']['p@5'])}",
            flush=True,
        )
        block_results.append({
            "block": bname,
            "keywords": kws,
            "n_train": len(ood_train),
            "n_eval": len(ood_eval),
            "n_groups": len(set(group_by_cid.values())),
            "hlffy_ep_weight_oof": h_res["ep_weight_oof"],
            "summaries": {k: v["summary"] for k, v in methods.items()},
            "contrasts": contrasts,
        })

    pooled_summaries = {}
    for k, pc in pooled_pc.items():
        sm = summarize_metrics(list(pc.values()))
        sm["ips_p@5"] = round(float(np.mean([r["ips_p@5"] for r in pc.values()])), 4)
        pooled_summaries[k] = sm
    pooled_contrasts = []
    for mname, pc in pooled_pc.items():
        if mname == "H-LFFY_1Call":
            continue
        bt = _bootstrap_contrast(pooled_pc["H-LFFY_1Call"], pc, pooled_groups, samples=bootstrap_samples)
        bt["right"] = mname
        pooled_contrasts.append(bt)
    _apply_holm(pooled_contrasts, ("p@5", "f1@5", "f1@1", "ndcg@5", "tail_p@5", "ips_p@5"))

    print(f"[E3:LOSO] DONE in {time.time() - t0:.1f}s", flush=True)
    return {
        "blocks": block_results,
        "pooled_n": len(pooled_groups),
        "pooled_groups": len(set(pooled_groups.values())),
        "pooled_summaries": pooled_summaries,
        "pooled_contrasts": pooled_contrasts,
    }


# ============================================================================
# Markdown Report Writer
# ============================================================================

def _write_report(e1_list: list[dict], e2_list: list[dict], e3_res: dict, out_dir: Path, provenance: str) -> Path:
    prov_note = (
        "**PROVISIONAL DIAGNOSTIC ONLY**: Uses cached v4 rollouts whose prompts included dynamically accumulated syndrome skills & playbook rules (so E2/E3 are confounded by prompt-memory leakage; must be re-run with clean zero-memory Track-1 drafts)."
        if "provisional" in provenance or "v4" in provenance
        else f"**CLEAN ZERO-MEMORY TRACK-1 DRAFTS** (`{provenance}`): All LLM drafts generated independently with zero memory/cards/playbook."
    )
    lines: list[str] = [
        "# H-LFFY v6 Decision Experiments Report (Upgraded E1, E2, Local E3)",
        "",
        f"> **Draft Provenance**: {prov_note}",
        "> **Zero Test-Set Peeking**: Never loads `splits[\"test\"]`. Note that `KECHUAN val[100:747]` is the legacy `blind647` development slice; `PTM_FULL_dev1000` (`train[2000:3000]`, `text_key`-isolated) is strictly cleaner.",
        "",
        "---",
        "",
        "## E1. Head / Tail & Macro-Recall Pareto Frontiers (with Standard Popularity Debiasing `s − β·log p(h)`)",
        "",
    ]
    for r in e1_list:
        hs = r["hlffy_summary"]
        gt = r["gap_tail_all"]
        gm = r["gap_macro_all"]
        lines.extend([
            f"### E1 — `{r['tag']}` (`n_train={r['n_train']}`, `n_eval={r['n_eval']}`, `{r['n_groups']}` text groups)",
            "",
            f"- **H-LFFY_1Call** (`ep_w_oof={r['hlffy_ep_weight_oof']:.1f}`): `P@5={_pct(hs['p@5'])}`, `Tail P@5={_pct(hs['tail_p@5'])}`, `Macro_R@5={_pct(hs['macro_r@5'])}` (`ge5={_pct(hs['macro_r@5_ge5'])}`), `IPS_P@5={_pct(hs['ips_p@5'])}`, `Cov@5={_pct(hs['cov@5'])}` (`{hs['unique_herbs@5']}` herbs), true pre-filter `RawSafe={_pct(hs['raw_safety'])}`.",
            f"- **vs Combined Flat Upper Convex Hull (incl. PopDebias)**:",
            f"  - At matched `Tail P@5={_pct(hs['tail_p@5'])}`: Flat Hull `P@5={_pct(r['interp_tail_all']) if r['interp_tail_all'] is not None else 'N/A'}` (`ΔP@5 = {_pp(gt) if gt is not None else 'N/A'}`).",
            f"  - At matched `Macro_R@5={_pct(hs['macro_r@5'])}`: Flat Hull `P@5={_pct(r['interp_macro_all']) if r['interp_macro_all'] is not None else 'N/A'}` (`ΔP@5 = {_pp(gm) if gm is not None else 'N/A'}`).",
            "",
            "| Method / PopDebias Point | P@5 | Head P@5 | Tail P@5 | Macro_R@5 | Macro_R@5(≥5) | IPS_P@5 | Cov@5 | F1@1 | NDCG@5 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| **`H-LFFY_1Call` (v6)** | **{_pct(hs['p@5'])}** | {_pct(hs['head_p@5'])} | **{_pct(hs['tail_p@5'])}** | **{_pct(hs['macro_r@5'])}** | {_pct(hs['macro_r@5_ge5'])} | **{_pct(hs['ips_p@5'])}** | {_pct(hs['cov@5'])} | {_pct(hs['f1@1'])} | {_pct(hs['ndcg@5'])} |",
        ])
        for fn in ("TFIDF_Ridge", "TFIDF_Ridge_Plus_LLMDraft", "ScoreInterp_Ridge_LLMDraft", "Residual_Ridge_LLMDraft", "Residual_Ridge_Stack", "TFIDF_Ridge_Plus_LLMFull"):
            s = r["flat_summaries"][fn]
            lines.append(
                f"| `{fn}` | {_pct(s['p@5'])} | {_pct(s['head_p@5'])} | {_pct(s['tail_p@5'])} | {_pct(s['macro_r@5'])} | {_pct(s['macro_r@5_ge5'])} | {_pct(s['ips_p@5'])} | {_pct(s['cov@5'])} | {_pct(s['f1@1'])} | {_pct(s['ndcg@5'])} |"
            )
        for lbl, pts in [("PopDebias(Ridge+Draft)", r["frontier_d_draft"]), ("PopDebias(ResidStack)", r["frontier_d_resid"])]:
            for it in pts:
                if it["param"] in (0.02, 0.045, 0.08, 0.13, 0.22):
                    s = it["summary"]
                    lines.append(
                        f"| `{lbl} β={it['param']}` | {_pct(s['p@5'])} | {_pct(s['head_p@5'])} | {_pct(s['tail_p@5'])} | {_pct(s['macro_r@5'])} | {_pct(s['macro_r@5_ge5'])} | {_pct(s['ips_p@5'])} | {_pct(s['cov@5'])} | {_pct(s['f1@1'])} | {_pct(s['ndcg@5'])} |"
                    )
        lines.extend([
            "",
            "**Paired Clustered Bootstrap with Holm-Bonferroni (`H-LFFY_1Call − Flat / PopDebias Comparator`)**:",
            "",
            "| Comparison | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔF1@1 (p / p_holm) | ΔNDCG@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) | ΔTail P@5 (p / p_holm) |",
            "|---|---|---|---|---|---|---|",
        ])
        for ct in r["contrasts"]:
            lines.append(
                f"| `H-LFFY − {ct['right']}` | {_pp(ct['p@5']['mean_difference'])} {_ci(ct['p@5'])} | "
                f"{_pp(ct['f1@5']['mean_difference'])} {_ci(ct['f1@5'])} | "
                f"{_pp(ct['f1@1']['mean_difference'])} {_ci(ct['f1@1'])} | "
                f"{_pp(ct['ndcg@5']['mean_difference'])} {_ci(ct['ndcg@5'])} | "
                f"{_pp(ct['ips_p@5']['mean_difference'])} {_ci(ct['ips_p@5'])} | "
                f"{_pp(ct['tail_p@5']['mean_difference'])} {_ci(ct['tail_p@5'])} |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## E2. Small-Sample Learning Curve with Expressive Flat Baselines (`ScoreInterp` & `Residual Ridge`)",
        "",
    ])
    for r in e2_list:
        lines.extend([
            f"### E2 — `{r['tag']}` (`n_eval={r['n_eval']}`, `LLM_Draft_Only P@5={_pct(r['llm_only_summary']['p@5'])}`)",
            "",
            "| N | Win | H-LFFY | ScoreInterp (CV) | ResidRidge_Text (CV) | ResidRidge_Stack (CV) | Concat Ridge+LLM | Strongest Flat | Mean ΔP@5 vs BestFlat | Prefix ΔP@5 vs BestFlat (p / p_holm) |",
            "|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
        ])
        for row in r["rows"]:
            m = row["win_means"]
            bf = row["best_flat_name"]
            bt = row["contrast_vs_bestflat"]["p@5"]
            lines.append(
                f"| {row['N']} | {row['n_windows']} | **{_pct(m['H-LFFY_1Call'])}** | {_pct(m['ScoreInterp_Ridge_LLMDraft'])} | "
                f"{_pct(m['Residual_Ridge_LLMDraft'])} | {_pct(m['Residual_Ridge_Stack'])} | {_pct(m['TFIDF_Ridge_Plus_LLMDraft'])} | "
                f"`{bf}` | {_pp(m['H-LFFY_1Call'] - m[bf])} | {_pp(bt['mean_difference'])} {_ci(bt)} |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## E3. Local Leave-One-Specialty-Out OOD Generalization (with `ScoreInterp` & `Residual Ridge`)",
        "",
        "| Held-out Block | n_tr | n_ev | LLM_Only | Ridge | ConcatDraft | ScoreInterp | ResidText | ResidStack | ConcatFull | **H-LFFY** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for br in e3_res["blocks"]:
        sm = br["summaries"]
        lines.append(
            f"| `{br['block']}` | {br['n_train']} | {br['n_eval']} | {_pct(sm['LLM_Draft_Only']['p@5'])} | {_pct(sm['TFIDF_Ridge']['p@5'])} | "
            f"{_pct(sm['TFIDF_Ridge_Plus_LLMDraft']['p@5'])} | {_pct(sm['ScoreInterp_Ridge_LLMDraft']['p@5'])} | "
            f"{_pct(sm['Residual_Ridge_LLMDraft']['p@5'])} | {_pct(sm['Residual_Ridge_Stack']['p@5'])} | "
            f"{_pct(sm['TFIDF_Ridge_Plus_LLMFull']['p@5'])} | **{_pct(sm['H-LFFY_1Call']['p@5'])}** |"
        )
    ps = e3_res["pooled_summaries"]
    lines.extend([
        "",
        f"### Pooled Leave-One-Specialty-Out (`n={e3_res['pooled_n']}`, `{e3_res['pooled_groups']}` unique text groups)",
        "",
        "| Method | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | IPS_P@5 | Tail P@5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mname in (
        "LLM_Draft_Only", "TFIDF_Ridge", "TFIDF_LR",
        "TFIDF_Ridge_Plus_LLMDraft", "ScoreInterp_Ridge_LLMDraft",
        "Residual_Ridge_LLMDraft", "Residual_Ridge_Stack",
        "TFIDF_Ridge_Plus_LLMFull", "H-LFFY_1Call",
    ):
        s = ps[mname]
        lines.append(
            f"| `{mname}` | **{_pct(s['p@5'])}** | {_pct(s['r@5'])} | {_pct(s['f1@5'])} | {_pct(s['f1@1'])} | {_pct(s['ndcg@5'])} | {_pct(s['ips_p@5'])} | {_pct(s['tail_p@5'])} |"
        )
    lines.extend([
        "",
        "| Pooled OOD Comparison | ΔP@5 (p / p_holm) | ΔF1@5 (p / p_holm) | ΔF1@1 (p / p_holm) | ΔNDCG@5 (p / p_holm) | ΔIPS_P@5 (p / p_holm) |",
        "|---|---|---|---|---|---|",
    ])
    for ct in e3_res["pooled_contrasts"]:
        lines.append(
            f"| `H-LFFY_1Call − {ct['right']}` | {_pp(ct['p@5']['mean_difference'])} {_ci(ct['p@5'])} | "
            f"{_pp(ct['f1@5']['mean_difference'])} {_ci(ct['f1@5'])} | "
            f"{_pp(ct['f1@1']['mean_difference'])} {_ci(ct['f1@1'])} | "
            f"{_pp(ct['ndcg@5']['mean_difference'])} {_ci(ct['ndcg@5'])} | "
            f"{_pp(ct['ips_p@5']['mean_difference'])} {_ci(ct['ips_p@5'])} |"
        )

    md_path = out_dir / "decision_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-API, zero-test-peeking E1/E2/E3 decision experiments")
    parser.add_argument("--out", default="runs/v6_decision_e1_e2_e3_v2")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--kechuan_train_delibs", default="runs/dp_ase_v4_kechuan_full/state.json")
    parser.add_argument("--kechuan_val_delibs", default="runs/bench_v4b_kechuan_3556_valrest/dp_ase_eval/rollouts")
    parser.add_argument("--full_pool_delibs", default="runs/dp_ase_v4_full_3000/state.json")
    parser.add_argument("--draft_provenance", default="cached_v4_with_memory_provisional")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load KECHUAN val[100:747] (n=647) + train[0:3556]
    cfg_kc, kb_kc, splits_kc = _load_hydrated("configs/hlffy_kechuan.yaml")
    kc_train = splits_kc["train"][:3556]
    kc_val = splits_kc["val"][100:747]
    kc_tr_delibs = _load_delibs_source(args.kechuan_train_delibs, kc_train)
    kc_val_delibs = _load_delibs_source(args.kechuan_val_delibs, kc_val)

    # 2. Load PTM-FULL train[0:3000] ONLY (NEVER loads splits["val"] or splits["test"])
    cfg_full, kb_full, splits_full = _load_hydrated("configs/hlffy.yaml")
    full_pool = splits_full["train"][:3000]
    full_delibs = _load_delibs_source(args.full_pool_delibs, full_pool)
    full_pool = [c for c in full_pool if c.cid in full_delibs]

    # Twin-isolated internal dev split inside train[0:3000]
    dev_val = full_pool[2000:3000]
    dev_val_tkeys = {getattr(c, "text_key", "") or text_key(c.text) for c in dev_val}
    dev_train = [c for c in full_pool[:2000] if (getattr(c, "text_key", "") or text_key(c.text)) not in dev_val_tkeys]

    e1_kc = run_e1_dataset("KECHUAN_val647", kc_train, kc_val, kc_tr_delibs, kc_val_delibs, kb_kc, cfg_kc, bootstrap_samples=args.bootstrap)
    e1_full = run_e1_dataset("PTM_FULL_dev1000", dev_train, dev_val, full_delibs, full_delibs, kb_full, cfg_full, bootstrap_samples=args.bootstrap)
    _plot_e1([e1_kc, e1_full], out_dir / "e1_pareto_frontier.png")

    e2_kc = run_e2_dataset("KECHUAN_val647", kc_train, kc_val, kc_tr_delibs, kc_val_delibs, kb_kc, cfg_kc, [100, 250, 500, 1000, 2000, 3556], bootstrap_samples=args.bootstrap)
    e2_full = run_e2_dataset("PTM_FULL_dev1000", dev_train, dev_val, full_delibs, full_delibs, kb_full, cfg_full, [100, 250, 500, 1000, len(dev_train)], bootstrap_samples=args.bootstrap)
    _plot_e2([e2_kc, e2_full], out_dir / "e2_learning_curve.png")

    e3_res = run_e3_leave_one_specialty_out(full_pool, full_delibs, kb_full, cfg_full, bootstrap_samples=args.bootstrap)

    save_json(
        out_dir / "decision_report.json",
        {"provenance": args.draft_provenance, "e1": [e1_kc, e1_full], "e2": [e2_kc, e2_full], "e3": e3_res},
    )
    md_path = _write_report([e1_kc, e1_full], [e2_kc, e2_full], e3_res, out_dir, args.draft_provenance)
    print(f"\n[decision] ALL DONE -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
