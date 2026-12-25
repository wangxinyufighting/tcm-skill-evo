"""v4.9 P0 Pure-CPU Polish Computations (0 LLM API calls).

Covers all four P0 pure-CPU reviewer items cleanly and without gold leakage:
  1. Equal-Capacity Batch k-Means Control (`k = C(N)`) on identical zero-flush checkpoints
     for Gancao-EMR (val 2K), DDXPlus (1K), EUR-LEX (1K), and FiNER-139 (1K), alongside
     Online Evolving RSME (LOO-OSL, C(N)), Frozen Initial Cards (C_0=30), and Direct Ridge,
     plus card-ID survival stability metrics between consecutive checkpoints.
  2. Table 5 Exhaustive All-Pairs 2-Card NNLS Oracle (`n=300`) downstream F1 & R^2 gap
     consolidated directly from `tier1_cpu_rebuttal.json`.
  3. NNLS Gating (`rho_1 = u1* / (u1* + u2*)`) Diagnostic testing whether lower `rho_1`
     (higher secondary weight `1 - rho_1`, especially `complementary_dual` rho_1 < 0.72)
     actually predicts larger 2-card vs 1-card gain `Delta_i = Score(c1+c2) - Score(c1)`
     and higher orphan-tail rescue across Gancao (val 2K & test 5K LOCKED), DDXPlus (1K),
     and EUR-LEX (1K): Spearman r/p, AUROC, threshold split, and quartile profile.
  4. Cross-Benchmark Macro Average Confidence Intervals (task-stratified paired case-level
     bootstrap B=10,000, equal task weight 1/T):
       - 4-Task Primary Multi-Domain Avg (Gancao-EMR 1K F1@15, FiNER Acc@1, EUR-LEX SF1, DDXPlus SF1)
       - 4-Task External Core Avg (FiNER Acc@1, EUR-LEX SF1, DDXPlus SF1, ChemProt Acc@1)
       - 5-Task All-External Avg (adding Aegis 2.0 Sample-F1 & Harm Macro-F1)

Outputs saved to `runs/scaling_v4/v4_9_polish/p0_cpu_polish.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

from collections import Counter
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_s2_final as s2
from archskill_scaling import SEED, kmeans, rank, unit
from archskill_scaling_v2 import PolicyV2
from archskill_v4 import ArchSkillV4Stream, V4Config, _exact_two_card_nnls, compile_v4_router
from rskill.data import HerbNormalizer, apply_saved_splits, assert_split_isolation, load_gancao_emr
from rskill.s2 import engine
from rskill.s3.archskill_v3_llm import clean, read, score
from rskill.s4.general_rsme import (
    GeneralIncrementalV2,
    build_general_node,
    compile_general_v4_router,
    score_multilabel,
)
from run_v4_cpu_rebuttal_suite import _score_predictions
from run_v4_final_blind_test import OUT as BLIND_DIR
from run_v4_generalization import _holm_bonferroni, load_benchmark

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_9_polish"
GEN_DIR = ROOT / "runs" / "scaling_v4" / "v4_4_generalization"
RIDGE_DIR = ROOT / "runs" / "scaling_v4" / "v4_6_ridge_stress"
BLIND_REB_DIR = ROOT / "runs" / "scaling_v4" / "v4_7_rebuttal" / "blind_test_1k"
TIER1_JSON = ROOT / "runs" / "scaling_v4" / "v4_8_final_rebuttal" / "tier1_cpu_rebuttal.json"


# ---------------------------------------------------------------------------
# Helpers: Batch k-Means Cards, AUROC, Task-Stratified Bootstrap
# ---------------------------------------------------------------------------
class _BatchCard:
    """Minimal card container compatible with compile_v4_router & compile_general_v4_router."""
    def __init__(self, uid: int, ids: list[int], labels_seq: Sequence[Sequence[str]]):
        self.uid = int(uid)
        self.ids = list(ids)
        self.y = Counter()
        for i in self.ids:
            for lab in set(labels_seq[i]):
                self.y[lab] += 1


def build_equal_capacity_kmeans_cards(z_tr, train_labels: Sequence[Sequence[str]], k: int, seed: int = SEED) -> list[_BatchCard]:
    """Run offline spherical batch k-means with exact capacity k = C(N) on prefix unit label vectors Z_tr."""
    labs, _ = kmeans(z_tr, int(k), seed=seed, rounds=12)
    buckets: dict[int, list[int]] = {j: [] for j in range(int(k))}
    for idx, cid in enumerate(labs.tolist()):
        buckets[int(cid)].append(idx)
    return [_BatchCard(j, buckets[j], train_labels) for j in range(int(k)) if buckets[j]]


def binary_auroc(scores: np.ndarray, labels_bin: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U) without sklearn dependency quirks."""
    y = np.asarray(labels_bin, dtype=bool)
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y]))
    u = sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0
    return round(u / (n_pos * n_neg), 4)


def task_stratified_macro_bootstrap(
    per_task_arm_scores: dict[str, dict[str, np.ndarray]],
    arms: Sequence[str],
    ref_arm: str = "archskill_v4",
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Task-stratified case-level bootstrap 95% CI for equal-weight macro average across tasks."""
    tasks = list(per_task_arm_scores.keys())
    rng = np.random.default_rng(seed)
    boot_indices = {t: rng.integers(0, len(next(iter(per_task_arm_scores[t].values()))), size=(n_boot, len(next(iter(per_task_arm_scores[t].values()))))) for t in tasks}

    arm_boots: dict[str, np.ndarray] = {}
    arm_summary: dict[str, Any] = {}
    for arm in arms:
        b_mat = np.zeros(n_boot, dtype=np.float64)
        per_t_means = {}
        for t in tasks:
            arr = np.asarray(per_task_arm_scores[t][arm], dtype=np.float64)
            per_t_means[t] = round(float(arr.mean()), 2)
            b_mat += arr[boot_indices[t]].mean(axis=1)
        b_mat /= len(tasks)
        arm_boots[arm] = b_mat
        obs = float(np.mean([per_task_arm_scores[t][arm].mean() for t in tasks]))
        lo, hi = np.percentile(b_mat, [2.5, 97.5])
        arm_summary[arm] = {
            "per_task_means": per_t_means,
            "macro_avg": round(obs, 2),
            "ci95_lo": round(float(lo), 2),
            "ci95_hi": round(float(hi), 2),
        }

    paired_vs_ref: dict[str, Any] = {}
    other_arms = [a for a in arms if a != ref_arm]
    pvals = []
    for arm in other_arms:
        diff_b = arm_boots[ref_arm] - arm_boots[arm]
        obs_d = float(np.mean([per_task_arm_scores[t][ref_arm].mean() - per_task_arm_scores[t][arm].mean() for t in tasks]))
        lo, hi = np.percentile(diff_b, [2.5, 97.5])
        centered = diff_b - obs_d
        p_val = float((np.sum(np.abs(centered) >= abs(obs_d)) + 1.0) / (n_boot + 1.0))
        paired_vs_ref[f"{ref_arm}_minus_{arm}"] = {
            "delta_pp": round(obs_d, 2),
            "ci95_lo": round(float(lo), 2),
            "ci95_hi": round(float(hi), 2),
            "p": round(p_val, 6),
        }
        pvals.append(p_val)
    for k, ph in zip(paired_vs_ref.keys(), _holm_bonferroni(pvals)):
        paired_vs_ref[k]["p_holm"] = round(float(ph), 6)

    return {
        "tasks": tasks,
        "n_tasks": len(tasks),
        "n_cases_per_task": {t: int(len(next(iter(per_task_arm_scores[t].values())))) for t in tasks},
        "resampling_unit": "case, stratified within each task with equal macro weight 1/T (B=10,000)",
        "arm_macro_avg_ci95": arm_summary,
        "paired_vs_ref": paired_vs_ref,
    }


# ---------------------------------------------------------------------------
# Item 1: Equal-Capacity Batch k-Means Control (k = C(N))
# ---------------------------------------------------------------------------
def run_item1_equal_capacity_kmeans(
    g_tr_rows: list[dict],
    g_va_rows: list[dict],
    core40: frozenset[str],
    tier1_scaling: dict[str, Any],
) -> dict[str, Any]:
    print("\n================ [P0-1: EQUAL-CAPACITY BATCH K-MEANS CONTROL (k = C(N))] ================", flush=True)
    out: dict[str, Any] = {}

    # 1a. Gancao-EMR (val 2K, N = 500, 2000, 6000, 12000, 18000)
    ckpts_g = (500, 2000, 6000, 12000, 18000)
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256)
    st_g = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    va_texts = [r["text"] for r in g_va_rows]
    va_golds = [r["herbs"] for r in g_va_rows]
    g_rows: list[dict[str, Any]] = []
    prev_uids: set[int] = set()
    ref_g = {r["n"]: r for r in tier1_scaling["gancao_val_2k"]}

    for tgt in ckpts_g:
        st_g.advance_to(g_tr_rows, tgt, replay_counterfactual=False, flush=False)
        node = st_g.node_cache.build(va_texts)
        c_n = len(st_g.state.cards)
        cur_uids = {int(c.uid) for c in st_g.state.cards}
        uid_surv = round(100.0 * len(prev_uids & cur_uids) / max(1, len(prev_uids)), 1) if prev_uids else 100.0
        prev_uids = cur_uids

        t_km = time.time()
        km_cards = build_equal_capacity_kmeans_cards(node.z, [r["herbs"] for r in g_tr_rows[:tgt]], k=c_n, seed=SEED)
        r_km = compile_v4_router(node, km_cards, v4_cfg)
        km_out = r_km.route(node.q)
        km_preds = [[node.vocab[int(c)] for c in row] for row in km_out["pred"]]
        m_km = _score_predictions(km_preds, va_golds, task_type="tcm", core_set=core40)
        ev = ref_g[tgt]["rsme_evolving"]
        fr = ref_g[tgt]["rsme_frozen_n0_cards"]
        ry = ref_g[tgt]["direct_ridge_yc"]
        g_rows.append({
            "n": tgt,
            "k_capacity": c_n,
            "km_elapsed_s": round(time.time() - t_km, 2),
            "loo_osl_uid_survival_pct": uid_surv,
            "batch_kmeans_uid_survival_pct": 0.0 if tgt > 500 else 100.0,
            "rsme_online_evolving": ev,
            "batch_kmeans_equal_cap": m_km,
            "rsme_frozen_n0": fr,
            "direct_ridge_yc": ry,
            "online_minus_kmeans_nc_pp": round(ev["nc_f1@15"] - m_km["nc_f1@15"], 3),
            "online_minus_kmeans_f1_pp": round(ev["f1@15"] - m_km["f1@15"], 3),
            "online_minus_kmeans_p5_pp": round(ev["p@5"] - m_km["p@5"], 3),
        })
        print(
            f"  [Gancao N={tgt:5d} k={c_n:3d}] Online-OSL={ev['nc_f1@15']:.2f}/{ev['f1@15']:.2f}/{ev['p@5']:.2f} "
            f"| Batch-kMeans={m_km['nc_f1@15']:.2f}/{m_km['f1@15']:.2f}/{m_km['p@5']:.2f} "
            f"(Δ={ev['nc_f1@15']-m_km['nc_f1@15']:+.2f}/{ev['f1@15']-m_km['f1@15']:+.2f}pp) | UID_surv={uid_surv:.1f}% vs 0.0%",
            flush=True,
        )
    out["gancao_val_2k"] = g_rows

    # 1b. General benchmarks: DDXPlus, EUR-LEX, FiNER-139
    for bench in ("ddxplus", "eurlex", "finer"):
        spec = load_benchmark(bench, max_train=12000, n_zero_eval=1000, seed=SEED)
        tr_c, ev_c = spec["train"], spec["test"]
        ev_texts = [c.text for c in ev_c]
        ev_labels = [c.labels for c in ev_c]
        task_type, target_k = spec["task_type"], spec["target_k"]
        top_k_out = 2 if task_type == "single_label" else target_k
        cnt = Counter(l for c in tr_c for l in set(c.labels))
        cset = frozenset(l for l, ct in cnt.items() if ct / max(1, len(tr_c)) >= 0.20)
        st = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
        ref_b = {r["n"]: r for r in tier1_scaling[f"{bench}_1k"]}

        def _eval_g(preds: list[list[str]]) -> dict[str, float]:
            if task_type == "single_label":
                acc1 = 100.0 * float(np.mean([1.0 if (p and p[0] == g[0]) else 0.0 for p, g in zip(preds, ev_labels)]))
                r2 = 100.0 * float(np.mean([1.0 if (g[0] in p[:2]) else 0.0 for p, g in zip(preds, ev_labels)]))
                return {"acc@1": round(acc1, 3), "recall@2": round(r2, 3)}
            return _score_predictions(preds, ev_labels, task_type="multi_label", core_set=cset)

        cur = 0
        prev_u: set[int] = set()
        b_rows: list[dict[str, Any]] = []
        pk = "acc@1" if task_type == "single_label" else "sample_f1"
        for tgt in spec["checkpoints"]:
            for c in tr_c[cur:tgt]:
                st.observe(c.text, c.labels, "train")
            cur = tgt
            node = build_general_node(st, ev_texts)
            c_n = len(st.cards)
            cur_u = {int(c.uid) for c in st.cards}
            uid_surv = round(100.0 * len(prev_u & cur_u) / max(1, len(prev_u)), 1) if prev_u else 100.0
            prev_u = cur_u

            t_km = time.time()
            km_cards = build_equal_capacity_kmeans_cards(node.z, [c.labels for c in tr_c[:tgt]], k=c_n, seed=SEED)
            r_km = compile_general_v4_router(node, km_cards, cfg=v4_cfg)
            km_out = r_km.route(node.q, top_k_labels=top_k_out)
            m_km = _eval_g(km_out["pred_labels"])
            ev = ref_b[tgt]["rsme_evolving"]
            fr = ref_b[tgt]["rsme_frozen_n0_cards"]
            ry = ref_b[tgt]["direct_ridge_yc"]
            b_rows.append({
                "n": tgt,
                "k_capacity": c_n,
                "km_elapsed_s": round(time.time() - t_km, 2),
                "loo_osl_uid_survival_pct": uid_surv,
                "batch_kmeans_uid_survival_pct": 0.0 if tgt > spec["checkpoints"][0] else 100.0,
                "rsme_online_evolving": ev,
                "batch_kmeans_equal_cap": m_km,
                "rsme_frozen_n0": fr,
                "direct_ridge_yc": ry,
                f"online_minus_kmeans_{pk}_pp": round(ev[pk] - m_km[pk], 3),
            })
            print(
                f"  [{bench.upper():7s} N={tgt:5d} k={c_n:3d}] Online-OSL={ev[pk]:.2f} "
                f"| Batch-kMeans={m_km[pk]:.2f} (Δ={ev[pk]-m_km[pk]:+.2f}pp) | UID_surv={uid_surv:.1f}% vs 0.0%",
                flush=True,
            )
        out[f"{bench}_1k"] = b_rows
    return out


# ---------------------------------------------------------------------------
# Item 3: NNLS Gating (rho_1) Diagnostic Predicting c_2 Effectiveness
# ---------------------------------------------------------------------------
def _nnls_gating_diagnostic_one(
    name: str,
    router,
    q_mat,
    vocab: Sequence[str],
    golds: Sequence[Sequence[str]],
    card_probs: np.ndarray,
    *,
    task_type: str,
    top_k: int,
    core_set: frozenset[str],
) -> dict[str, Any]:
    """Test whether lower rho_1 (higher secondary weight 1-rho_1) predicts positive c2 utility."""
    if task_type == "tcm":
        out = router.route(q_mat)
        idx = out["indices"]
        nw = out["norm_weights"]
        preds_2 = [[vocab[int(c)] for c in row] for row in out["pred"]]
    else:
        out = router.route(q_mat, top_k_labels=top_k)
        idx = out["indices"]
        nw = out["norm_weights"]
        preds_2 = out["pred_labels"]

    n_q = idx.shape[0]
    rho1 = nw[:, 0].astype(np.float64)
    w2 = 1.0 - rho1

    # c1-only predictions & per-query scores vs 2-card NNLS predictions
    c1_probs = card_probs[idx[:, 0]]
    c1_top = rank(c1_probs, min(top_k, len(vocab)))
    preds_1 = [[vocab[int(c)] for c in row] for row in c1_top]

    card_top_sets = [set(int(c) for c in row) for row in rank(card_probs, min(top_k, len(vocab)))]
    v2i = {w: i for i, w in enumerate(vocab)}

    s1_arr = np.zeros(n_q, dtype=np.float64)
    s2_arr = np.zeros(n_q, dtype=np.float64)
    orphan_rescued = np.zeros(n_q, dtype=np.float64)
    orphan_total = np.zeros(n_q, dtype=np.float64)

    for i in range(n_q):
        g = golds[i]
        if task_type == "tcm":
            s1_arr[i] = score(preds_1[i], g, core_set)[0] * 100.0  # NC-F1@15
            s2_arr[i] = score(preds_2[i], g, core_set)[0] * 100.0
        else:
            p1s, p2s, gs = set(preds_1[i]), set(preds_2[i]), set(g)
            s1_arr[i] = (200.0 * len(p1s & gs) / (len(p1s) + len(gs))) if (p1s or gs) else 0.0
            s2_arr[i] = (200.0 * len(p2s & gs) / (len(p2s) + len(gs))) if (p2s or gs) else 0.0
        c1_s = card_top_sets[int(idx[i, 0])]
        c2_s = card_top_sets[int(idx[i, 1])]
        o_tot = 0
        o_res = 0
        for lab in g:
            if lab in core_set or lab not in v2i:
                continue
            code = v2i[lab]
            if code not in c1_s:
                o_tot += 1
                if code in c2_s:
                    o_res += 1
        orphan_total[i] = o_tot
        orphan_rescued[i] = o_res

    delta = s2_arr - s1_arr
    dual_mask = rho1 < 0.72
    dom_mask = ~dual_mask

    sp_delta = spearmanr(w2, delta)
    sp_orphan = spearmanr(w2, orphan_rescued)
    auroc_gain = binary_auroc(w2, delta > 1e-9)
    auroc_orphan = binary_auroc(w2, orphan_rescued > 0)

    # Quartiles of secondary weight w2 = 1 - rho1
    qs = np.quantile(w2, [0.0, 0.25, 0.50, 0.75, 1.0])
    quartiles = []
    for qi in range(4):
        lo, hi = float(qs[qi]), float(qs[qi + 1])
        m = (w2 >= lo) & (w2 <= hi if qi == 3 else w2 < hi)
        if not np.any(m):
            continue
        o_rate = 100.0 * float(orphan_rescued[m].sum() / max(1.0, orphan_total[m].sum()))
        quartiles.append({
            "quartile": f"Q{qi+1}",
            "w2_range": [round(lo, 4), round(hi, 4)],
            "n": int(np.sum(m)),
            "mean_c1_only": round(float(s1_arr[m].mean()), 2),
            "mean_c1_c2": round(float(s2_arr[m].mean()), 2),
            "mean_delta_pp": round(float(delta[m].mean()), 3),
            "pct_helped_c2": round(float(np.mean(delta[m] > 1e-9)) * 100.0, 1),
            "pct_hurt_c2": round(float(np.mean(delta[m] < -1e-9)) * 100.0, 1),
            "orphan_rescue_pct": round(o_rate, 1),
        })

    def _bin_stats(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {"n": 0}
        return {
            "n": int(np.sum(mask)),
            "pct_queries": round(float(np.mean(mask)) * 100.0, 1),
            "mean_rho1": round(float(rho1[mask].mean()), 4),
            "mean_c1_only": round(float(s1_arr[mask].mean()), 2),
            "mean_c1_c2": round(float(s2_arr[mask].mean()), 2),
            "mean_delta_pp": round(float(delta[mask].mean()), 3),
            "pct_helped_c2": round(float(np.mean(delta[mask] > 1e-9)) * 100.0, 1),
            "pct_hurt_c2": round(float(np.mean(delta[mask] < -1e-9)) * 100.0, 1),
            "orphan_rescue_pct": round(100.0 * float(orphan_rescued[mask].sum() / max(1.0, orphan_total[mask].sum())), 1),
        }

    # Bootstrap 95% CI on difference: mean(delta | dual) - mean(delta | dominant)
    rng = np.random.default_rng(42)
    d_dual = delta[dual_mask]
    d_dom = delta[dom_mask]
    diff_obs = float(d_dual.mean() - d_dom.mean()) if (len(d_dual) and len(d_dom)) else 0.0
    if len(d_dual) and len(d_dom):
        b_dual = d_dual[rng.integers(0, len(d_dual), size=(5000, len(d_dual)))].mean(axis=1)
        b_dom = d_dom[rng.integers(0, len(d_dom), size=(5000, len(d_dom)))].mean(axis=1)
        b_diff = b_dual - b_dom
        lo, hi = np.percentile(b_diff, [2.5, 97.5])
        p_perm = float((np.sum(np.abs(b_diff - diff_obs) >= abs(diff_obs)) + 1.0) / 5001.0)
    else:
        lo, hi, p_perm = 0.0, 0.0, 1.0

    res = {
        "benchmark": name,
        "metric": "NC-F1@15" if task_type == "tcm" else "Sample-F1",
        "n_queries": n_q,
        "overall_mean_delta_pp": round(float(delta.mean()), 3),
        "complementary_dual_rho1_lt_072": _bin_stats(dual_mask),
        "dominant_primary_rho1_ge_072": _bin_stats(dom_mask),
        "dual_minus_dominant_delta_pp": {"mean": round(diff_obs, 3), "ci95_lo": round(float(lo), 3), "ci95_hi": round(float(hi), 3), "p": round(p_perm, 6)},
        "spearman_w2_vs_delta": {"r": round(float(sp_delta.statistic), 4), "p": float(sp_delta.pvalue)},
        "spearman_w2_vs_orphan_rescued": {"r": round(float(sp_orphan.statistic), 4), "p": float(sp_orphan.pvalue)},
        "auroc_w2_predicts_c2_helps": auroc_gain,
        "auroc_w2_predicts_orphan_rescue": auroc_orphan,
        "quartiles_of_w2": quartiles,
    }
    print(
        f"  [NNLS Gating {name:24s}] overall Δ(c1+c2 - c1)={res['overall_mean_delta_pp']:+.3f}pp | "
        f"Dual(ρ1<0.72) Δ={res['complementary_dual_rho1_lt_072']['mean_delta_pp']:+.3f}pp (n={res['complementary_dual_rho1_lt_072']['n']}) "
        f"vs Dom(ρ1≥0.72) Δ={res['dominant_primary_rho1_ge_072']['mean_delta_pp']:+.3f}pp (diff={diff_obs:+.3f}pp, p={p_perm:.4f}) | "
        f"Spearman(w2,Δ)={res['spearman_w2_vs_delta']['r']:+.4f} (p={res['spearman_w2_vs_delta']['p']:.2e}) | "
        f"AUROC(helps)={auroc_gain:.3f}, AUROC(orphan)={auroc_orphan:.3f}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Item 4: Cross-Benchmark 4-Task & 5-Task Macro Avg Paired Bootstrap 95% CIs
# ---------------------------------------------------------------------------
def run_item4_cross_benchmark_macro_cis(norm: HerbNormalizer) -> dict[str, Any]:
    print("\n================ [P0-4: CROSS-BENCHMARK 4-TASK & 5-TASK MACRO AVG 95% CIs] ================", flush=True)
    # Load per-case primary scores across Gancao 1K blind test + 5 external benchmarks (300 each)
    cases, golds_map = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    iso_tr, iso_va, _ = engine.load_isolated_gancao(norm)
    iso_tr_ord, _ = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    core40 = s2.core_herbs([{"herbs": tuple(norm.normalize_list(r["herbs"]))} for r in iso_tr_ord], threshold=0.40)

    v4_gc_rows = engine.read_jsonl(BLIND_DIR / "archskill_v4_predictions.jsonl")
    gc_cids = [r["case_id"] for r in v4_gc_rows]
    gc_arm_files = {
        "zero_shot": BLIND_DIR / "zero_shot_llm_predictions.jsonl",
        "case_rag_5": BLIND_DIR / "case_rag_5_predictions.jsonl",
        "archskill_v2": BLIND_DIR / "archskill_v2_predictions.jsonl",
        "direct_ridge_llm": BLIND_REB_DIR / "A1_direct_ridge_llm_predictions.jsonl",
        "archskill_v4": BLIND_DIR / "archskill_v4_predictions.jsonl",
    }
    gc_scores_f1: dict[str, np.ndarray] = {}
    for arm, fp in gc_arm_files.items():
        mp = {r["case_id"]: r for r in engine.read_jsonl(fp)}
        gc_scores_f1[arm] = np.array([score(mp[c]["herbs"], golds_map[c].herbs, core40)[1] * 100.0 for c in gc_cids], dtype=np.float64)

    ext_arms = ("zero_shot", "reasoning_bank", "faithful_ace", "archskill_v2", "case_rag_5", "expel", "direct_ridge_llm", "archskill_v4")
    ext_scores: dict[str, dict[str, np.ndarray]] = {}
    for bname in ("finer", "eurlex", "ddxplus", "aegis2", "chemprot"):
        spec = load_benchmark(bname, max_train=12000, n_zero_eval=1000, seed=SEED)
        eval_cases = spec["test"][:300]
        golds = [c.labels for c in eval_cases]
        tr_freq = Counter(lab for c in spec["train"] for lab in c.labels)
        cset = frozenset(k for k, v in tr_freq.items() if v / max(1, len(spec["train"])) >= 0.20)
        ext_scores[bname] = {}
        for arm in ext_arms:
            fp = (RIDGE_DIR / bname / "direct_ridge_llm_sealed.json") if arm == "direct_ridge_llm" else (GEN_DIR / bname / f"{arm}_sealed.json")
            recs = read(fp)["records"]
            assert [r["cid"] for r in recs] == [c.cid for c in eval_cases], f"CID mismatch on {bname}/{arm}"
            preds = [list(r["labels"]) for r in recs]
            if spec["task_type"] == "single_label":
                ext_scores[bname][arm] = np.array([100.0 if (p and p[0] == g[0]) else 0.0 for p, g in zip(preds, golds)], dtype=np.float64)
            else:
                sc = score_multilabel(preds, golds, core_labels=cset, eval_k=5)
                ext_scores[bname][arm] = np.array([r["sample_f1"] for r in sc["per_case"]], dtype=np.float64)

    # Suite A: 4-Task Primary Multi-Domain Avg (Gancao-EMR F1@15, FiNER Acc@1, EUR-LEX Sample-F1, DDXPlus Sample-F1)
    suite_primary4 = task_stratified_macro_bootstrap(
        {
            "gancao_f1@15": gc_scores_f1,
            "finer_acc@1": {a: ext_scores["finer"][a] for a in gc_arm_files},
            "eurlex_sample_f1": {a: ext_scores["eurlex"][a] for a in gc_arm_files},
            "ddxplus_sample_f1": {a: ext_scores["ddxplus"][a] for a in gc_arm_files},
        },
        arms=("zero_shot", "case_rag_5", "archskill_v2", "direct_ridge_llm", "archskill_v4"),
    )

    # Suite B: 4-Task External Core Avg (FiNER Acc@1, EUR-LEX Sample-F1, DDXPlus Sample-F1, ChemProt Acc@1) — ALL 8 ARMS!
    suite_ext4_chem = task_stratified_macro_bootstrap(
        {
            "finer_acc@1": ext_scores["finer"],
            "eurlex_sample_f1": ext_scores["eurlex"],
            "ddxplus_sample_f1": ext_scores["ddxplus"],
            "chemprot_acc@1": ext_scores["chemprot"],
        },
        arms=ext_arms,
    )

    # Suite C: 5-Task All-External Avg (FiNER, EUR-LEX, DDXPlus, Aegis 2.0 Sample-F1, ChemProt) — ALL 8 ARMS!
    suite_ext5 = task_stratified_macro_bootstrap(
        {
            "finer_acc@1": ext_scores["finer"],
            "eurlex_sample_f1": ext_scores["eurlex"],
            "ddxplus_sample_f1": ext_scores["ddxplus"],
            "aegis2_sample_f1": ext_scores["aegis2"],
            "chemprot_acc@1": ext_scores["chemprot"],
        },
        arms=ext_arms,
    )

    for title, s in (
        ("4-Task Primary (Gancao+FiNER+EUR-LEX+DDXPlus)", suite_primary4),
        ("4-Task External (FiNER+EUR-LEX+DDXPlus+ChemProt)", suite_ext4_chem),
        ("5-Task All-External (+Aegis2 Sample-F1)", suite_ext5),
    ):
        print(f"  [{title}]", flush=True)
        for arm, d in s["arm_macro_avg_ci95"].items():
            print(f"    {arm:18s}: {d['macro_avg']:5.2f}% [{d['ci95_lo']:5.2f}, {d['ci95_hi']:5.2f}]", flush=True)
        for k, d in s["paired_vs_ref"].items():
            print(f"    Δ {k:34s}: {d['delta_pp']:+6.2f}pp [{d['ci95_lo']:+6.2f}, {d['ci95_hi']:+6.2f}] (p_holm={d['p_holm']:.4f})", flush=True)

    return {
        "primary_4task_gancao_finer_eurlex_ddxplus": suite_primary4,
        "external_4task_finer_eurlex_ddxplus_chemprot": suite_ext4_chem,
        "external_5task_all": suite_ext5,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    tier1_data = read(TIER1_JSON)

    # Load Gancao-EMR train 18K, val 2K, test 5K
    cases, golds_map = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    splits = apply_saved_splits(cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    assert_split_isolation(splits)
    iso_tr, iso_va, _ = engine.load_isolated_gancao(norm)
    iso_tr_ord, _ = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    g_tr_rows = [{"case_id": r["case_id"], "doctor_id": r["doctor_id"], "text": clean(r["text"]), "herbs": tuple(norm.normalize_list(r["herbs"])), "split": "train"} for r in iso_tr_ord]
    g_va_rows = [{"case_id": r["case_id"], "doctor_id": r["doctor_id"], "text": clean(r["text"]), "herbs": tuple(norm.normalize_list(r["herbs"])), "split": "val"} for r in iso_va]
    te_cases = sorted(splits["test"], key=lambda c: (c.doctor_id, c.case_id))
    g_te_rows = [{"case_id": c.case_id, "doctor_id": c.doctor_id, "text": clean(c.text), "herbs": golds_map[c.case_id].herbs} for c in te_cases]
    core40 = frozenset(s2.core_herbs(g_tr_rows, threshold=0.40))

    # --- Item 1: Equal-Capacity Batch k-Means Control ---
    item1 = run_item1_equal_capacity_kmeans(g_tr_rows, g_va_rows, core40, tier1_data["parallel_scaling_control"])

    # --- Item 2: Table 5 Exhaustive Oracle (n=300) Consolidated Summary ---
    item2: dict[str, Any] = {}
    for bkey in ("gancao_val_2k", "ddxplus_1k", "eurlex_1k"):
        sub = tier1_data["q2_q3_benchmarks"][bkey]["q3_subset300_vs_exhaustive_oracle"]
        rsme = sub["rsme_damped_pursuit_a0.8"]
        exh = sub["exhaustive_allpairs_nnls_oracle"]
        item2[bkey] = {
            "selectors_n300": sub,
            "rsme_r2_capture_pct_of_exhaustive": round(100.0 * rsme["mean_recon_r2"] / max(1e-9, exh["mean_recon_r2"]), 2),
            "rsme_speedup_vs_exhaustive": round(exh["ms_per_query"] / max(1e-6, rsme["ms_per_query"]), 1),
            "rsme_minus_exhaustive_metrics": {k: round(rsme["metrics"][k] - exh["metrics"][k], 2) for k in rsme["metrics"]},
        }

    # --- Item 3: NNLS Gating (rho_1) Diagnostic ---
    print("\n================ [P0-3: NNLS GATING (rho_1) DIAGNOSTIC PREDICTING c2 UTILITY] ================", flush=True)
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256)
    st_gc = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    for tgt in (500, 2000, 6000, 18000):
        st_gc.advance_to(g_tr_rows, tgt, replay_counterfactual=False, flush=True)
    nd_gc_va = st_gc.node_cache.build([r["text"] for r in g_va_rows])
    rt_gc_va = compile_v4_router(nd_gc_va, st_gc.state.cards, v4_cfg)
    y_gc = nd_gc_va.y.toarray().astype(np.float32)
    cp_gc = np.vstack([y_gc[c.ids].mean(axis=0) for c in st_gc.state.cards])

    nd_gc_te = st_gc.node_cache.build([r["text"] for r in g_te_rows])
    rt_gc_te = compile_v4_router(nd_gc_te, st_gc.state.cards, v4_cfg)

    item3 = {
        "gancao_val_2k": _nnls_gating_diagnostic_one("Gancao-EMR (val 2K)", rt_gc_va, nd_gc_va.q, nd_gc_va.vocab, [r["herbs"] for r in g_va_rows], cp_gc, task_type="tcm", top_k=15, core_set=core40),
        "gancao_test_5k": _nnls_gating_diagnostic_one("Gancao-EMR (test 5K)", rt_gc_te, nd_gc_te.q, nd_gc_te.vocab, [r["herbs"] for r in g_te_rows], cp_gc, task_type="tcm", top_k=15, core_set=core40),
    }
    for bench in ("ddxplus", "eurlex"):
        spec = load_benchmark(bench, max_train=12000, n_zero_eval=1000, seed=SEED)
        tr_c, ev_c = spec["train"], spec["test"]
        cnt = Counter(l for c in tr_c for l in set(c.labels))
        cset = frozenset(l for l, ct in cnt.items() if ct / max(1, len(tr_c)) >= 0.20)
        st_b = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
        cur = 0
        for ck in spec["checkpoints"]:
            for c in tr_c[cur:ck]:
                st_b.observe(c.text, c.labels, "train")
            cur = ck
            st_b.flush_pool()
        nd_b = build_general_node(st_b, [c.text for c in ev_c])
        rt_b = compile_general_v4_router(nd_b, st_b.cards, cfg=v4_cfg)
        yb = nd_b.y.toarray().astype(np.float32)
        cp_b = np.vstack([yb[c.ids].mean(axis=0) for c in st_b.cards])
        item3[f"{bench}_1k"] = _nnls_gating_diagnostic_one(f"{bench.upper()} (1K)", rt_b, nd_b.q, nd_b.vocab, [c.labels for c in ev_c], cp_b, task_type="multi_label", top_k=spec["target_k"], core_set=cset)

    # --- Item 4: Cross-Benchmark 4-Task & 5-Task Macro Avg CIs ---
    item4 = run_item4_cross_benchmark_macro_cis(norm)

    elapsed = round(time.time() - t0, 2)
    payload = {
        "elapsed_sec": elapsed,
        "item1_equal_capacity_batch_kmeans": item1,
        "item2_table5_exhaustive_oracle_n300": item2,
        "item3_nnls_gating_rho1_diagnostic": item3,
        "item4_cross_benchmark_macro_avg_ci95": item4,
    }
    engine.atomic_write_json(OUT_DIR / "p0_cpu_polish.json", payload)

    # --- Render Crisp Markdown Report ---
    lines = [
        "# v4.9 P0 Pure-CPU Polish Diagnostics (0 LLM API Calls)",
        "",
        f"> Elapsed: {elapsed}s. Equal-capacity Batch k-Means control, Table 5 Exhaustive Oracle downstream F1, NNLS gating (`rho_1`) diagnostic, and cross-benchmark 4-Task/5-Task macro-average 95% CIs.",
        "",
        "## P0-① Equal-Capacity Batch k-Means Control (`k = C(N)`) vs Online Evolving RSME (`LOO-OSL`)",
        "",
        "> At every checkpoint $N$, offline spherical batch k-means is re-clustered from scratch with the EXACT same card count $k = C(N)$ as online LOO-OSL and compiled with the identical `CDM-SP + OSP + NNLS` router. Unlike batch k-means (`0.0%` card-ID survival across checkpoints, invalidating all human-edited cards and requiring full re-induction), online LOO-OSL preserves card identities across stream growth.",
        "",
    ]
    for bkey, rows in item1.items():
        lines.append(f"### `{bkey}`")
        if bkey.startswith("gancao"):
            lines.append("| $N$ | Capacity $k=C(N)$ | **Online LOO-OSL** (`NC / F1 / P@5`) | Offline Batch k-Means (`NC / F1 / P@5`) | Δ (`Online − kMeans`) | Frozen $C_0$ (`NC`) | Direct Ridge `Y_c` (`NC`) | UID Survival (`OSL` vs `kMeans`) |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                ev, km, fr, ry = r["rsme_online_evolving"], r["batch_kmeans_equal_cap"], r["rsme_frozen_n0"], r["direct_ridge_yc"]
                lines.append(
                    f"| {r['n']} | {r['k_capacity']} | **{ev['nc_f1@15']:.2f} / {ev['f1@15']:.2f} / {ev['p@5']:.2f}** | "
                    f"{km['nc_f1@15']:.2f} / {km['f1@15']:.2f} / {km['p@5']:.2f} | "
                    f"`{r['online_minus_kmeans_nc_pp']:+.2f} / {r['online_minus_kmeans_f1_pp']:+.2f}pp` | "
                    f"{fr['nc_f1@15']:.2f} | {ry['nc_f1@15']:.2f} | **{r['loo_osl_uid_survival_pct']:.1f}%** vs {r['batch_kmeans_uid_survival_pct']:.1f}% |"
                )
        elif bkey.startswith("finer"):
            lines.append("| $N$ | Capacity $k=C(N)$ | **Online LOO-OSL** (`Acc@1 / R@2`) | Offline Batch k-Means (`Acc@1 / R@2`) | Δ (`Online − kMeans`) | Frozen $C_0$ (`Acc@1`) | Direct Ridge `Y_c` (`Acc@1`) | UID Survival (`OSL` vs `kMeans`) |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                ev, km, fr, ry = r["rsme_online_evolving"], r["batch_kmeans_equal_cap"], r["rsme_frozen_n0"], r["direct_ridge_yc"]
                lines.append(
                    f"| {r['n']} | {r['k_capacity']} | **{ev['acc@1']:.2f} / {ev['recall@2']:.2f}** | "
                    f"{km['acc@1']:.2f} / {km['recall@2']:.2f} | `{r['online_minus_kmeans_acc@1_pp']:+.2f}pp` | "
                    f"{fr['acc@1']:.2f} | {ry['acc@1']:.2f} | **{r['loo_osl_uid_survival_pct']:.1f}%** vs {r['batch_kmeans_uid_survival_pct']:.1f}% |"
                )
        else:
            lines.append("| $N$ | Capacity $k=C(N)$ | **Online LOO-OSL** (`SF1 / MF1 / Tail`) | Offline Batch k-Means (`SF1 / MF1 / Tail`) | Δ (`Online − kMeans` SF1) | Frozen $C_0$ (`SF1`) | Direct Ridge `Y_c` (`SF1`) | UID Survival (`OSL` vs `kMeans`) |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                ev, km, fr, ry = r["rsme_online_evolving"], r["batch_kmeans_equal_cap"], r["rsme_frozen_n0"], r["direct_ridge_yc"]
                lines.append(
                    f"| {r['n']} | {r['k_capacity']} | **{ev['sample_f1']:.2f} / {ev['micro_f1']:.2f} / {ev['tail_f1']:.2f}** | "
                    f"{km['sample_f1']:.2f} / {km['micro_f1']:.2f} / {km['tail_f1']:.2f} | `{r['online_minus_kmeans_sample_f1_pp']:+.2f}pp` | "
                    f"{fr['sample_f1']:.2f} | {ry['sample_f1']:.2f} | **{r['loo_osl_uid_survival_pct']:.1f}%** vs {r['batch_kmeans_uid_survival_pct']:.1f}% |"
                )
        lines.append("")

    lines += [
        "## P0-② Table 5 Exhaustive All-Pairs $\\binom{C}{2}$ 2-Card NNLS Oracle Downstream F1 (`n=300` Subset)",
        "",
        "| Benchmark (`n=300`) | **RSME (`α=0.8`)** | Exhaustive $\\binom{C}{2}$ NNLS Oracle | Δ (`RSME − Oracle`) | $R^2$ Capture (%) | Speedup (`ms/q`) |",
        "|---|---|---|---|---:|---:|",
    ]
    for bkey, d in item2.items():
        rm = d["selectors_n300"]["rsme_damped_pursuit_a0.8"]
        ex = d["selectors_n300"]["exhaustive_allpairs_nnls_oracle"]
        if bkey.startswith("gancao"):
            s_r = f"{rm['metrics']['nc_f1@15']:.2f} NC / {rm['metrics']['f1@15']:.2f} F1 / {rm['metrics']['p@5']:.2f} P@5"
            s_e = f"{ex['metrics']['nc_f1@15']:.2f} NC / {ex['metrics']['f1@15']:.2f} F1 / {ex['metrics']['p@5']:.2f} P@5"
            dl = f"{d['rsme_minus_exhaustive_metrics']['nc_f1@15']:+.2f} / {d['rsme_minus_exhaustive_metrics']['f1@15']:+.2f} / {d['rsme_minus_exhaustive_metrics']['p@5']:+.2f}pp"
        else:
            s_r = f"{rm['metrics']['micro_f1']:.2f} MF1 / {rm['metrics']['sample_f1']:.2f} SF1 / {rm['metrics']['tail_f1']:.2f} Tail"
            s_e = f"{ex['metrics']['micro_f1']:.2f} MF1 / {ex['metrics']['sample_f1']:.2f} SF1 / {ex['metrics']['tail_f1']:.2f} Tail"
            dl = f"{d['rsme_minus_exhaustive_metrics']['micro_f1']:+.2f} / {d['rsme_minus_exhaustive_metrics']['sample_f1']:+.2f} / {d['rsme_minus_exhaustive_metrics']['tail_f1']:+.2f}pp"
        lines.append(
            f"| `{bkey}` | {s_r} (`R²={rm['mean_recon_r2']:.4f}`) | {s_e} (`R²={ex['mean_recon_r2']:.4f}`) | `{dl}` | "
            f"**{d['rsme_r2_capture_pct_of_exhaustive']:.1f}%** | **{d['rsme_speedup_vs_exhaustive']:.0f}×** (`{rm['ms_per_query']:.3f}` vs `{ex['ms_per_query']:.3f}`) |"
        )

    lines += [
        "",
        "## P0-③ NNLS Gating (`ρ_1 = u_1* / (u_1* + u_2*)`) Diagnostic Predicting Secondary-Card (`c_2`) Effectiveness",
        "",
        "| Benchmark | Metric | Overall $\\Delta(c_1+c_2 - c_1)$ | Dual Mode ($\\rho_1 < 0.72$) $\\Delta$ / Orphan | Dominant ($\\rho_1 \\ge 0.72$) $\\Delta$ / Orphan | Dual − Dom $\\Delta$ `[95% CI]` (`p`) | Spearman $(1-\\rho_1, \\Delta)$ (`p`) | AUROC (Helps / Orphan) |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for bkey, d in item3.items():
        du = d["complementary_dual_rho1_lt_072"]
        dm = d["dominant_primary_rho1_ge_072"]
        dd = d["dual_minus_dominant_delta_pp"]
        sp = d["spearman_w2_vs_delta"]
        lines.append(
            f"| `{bkey}` | `{d['metric']}` | `{d['overall_mean_delta_pp']:+.3f}pp` | "
            f"`{du['mean_delta_pp']:+.3f}pp` / {du['orphan_rescue_pct']:.1f}% ({du['pct_queries']:.0f}%) | "
            f"`{dm['mean_delta_pp']:+.3f}pp` / {dm['orphan_rescue_pct']:.1f}% ({dm['pct_queries']:.0f}%) | "
            f"`{dd['mean']:+.3f}pp [{dd['ci95_lo']:+.3f}, {dd['ci95_hi']:+.3f}]` (`{dd['p']:.4f}`) | "
            f"`{sp['r']:+.4f}` (`{sp['p']:.2e}`) | `{d['auroc_w2_predicts_c2_helps']:.3f}` / `{d['auroc_w2_predicts_orphan_rescue']:.3f}` |"
        )

    lines += [
        "",
        "## P0-④ Cross-Benchmark 4-Task & 5-Task Macro-Average Confidence Intervals (Task-Stratified Case Bootstrap, B=10,000)",
        "",
    ]
    for title, skey in (
        ("4-Task Primary Multi-Domain Avg (`Gancao F1@15 + FiNER Acc@1 + EUR-LEX SF1 + DDXPlus SF1`)", "primary_4task_gancao_finer_eurlex_ddxplus"),
        ("4-Task External Core Avg (`FiNER Acc@1 + EUR-LEX SF1 + DDXPlus SF1 + ChemProt Acc@1`)", "external_4task_finer_eurlex_ddxplus_chemprot"),
        ("5-Task All-External Avg (`FiNER + EUR-LEX + DDXPlus + Aegis2 SF1 + ChemProt`)", "external_5task_all"),
    ):
        s = item4[skey]
        lines += [
            f"### {title}",
            "| Arm | Macro Avg (%) `[95% CI]` | `RSME − Arm` Δ (pp) `[95% CI]` | Holm `p` |",
            "|---|---:|---:|---:|",
        ]
        for arm, d in s["arm_macro_avg_ci95"].items():
            if arm == "archskill_v4":
                lines.append(f"| **`{arm}`** | **{d['macro_avg']:.2f} `[{d['ci95_lo']:.2f}, {d['ci95_hi']:.2f}]`** | — | — |")
            else:
                pd = s["paired_vs_ref"][f"archskill_v4_minus_{arm}"]
                lines.append(
                    f"| `{arm}` | {d['macro_avg']:.2f} `[{d['ci95_lo']:.2f}, {d['ci95_hi']:.2f}]` | "
                    f"**`{pd['delta_pp']:+.2f} [{pd['ci95_lo']:+.2f}, {pd['ci95_hi']:+.2f}]`** | **{pd['p_holm']:.4f}** |"
                )
        lines.append("")

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "p0_cpu_polish.md").write_text(md, encoding="utf-8")
    print(f"\n[P0 CPU POLISH DONE] Saved -> {OUT_DIR / 'p0_cpu_polish.md'}", flush=True)


if __name__ == "__main__":
    main()
