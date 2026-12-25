"""Tier 1 Pure-CPU & Existing-Log Rebuttal Diagnostics (v4.8 — 0 LLM API calls).

Addresses all four Tier-1 reviewer questions with exact, zero-leakage computations:
  - Q1 (Existing Sealed Logs):
      (a) Locked Gancao-EMR 1,000-case blind test `S_stats_only_cards - A1_direct_ridge_llm`:
          case-level paired bootstrap 95% CI (B=5,000, seed=42), doctor-stratified case
          bootstrap 95% CI, doctor-level exact sign-flip test (N_doc=10), Holm-Bonferroni
          across NC-F1@15 / F1@15 / P@5, plus Kimi Rationale Judge raw & OLS CIs.
      (b) Existing 5-card surgical rule editability (pos n=48, neg_clean n=48, hard_neg n=25,
          c2_secondary_hit_neg n=20): exact Wilson score 95% CIs, exact 2x2 paired contingency
          tables (n11, n10, n01, n00), and exact two-sided McNemar test p-values.
  - Q2 (Pure CPU — Block-CG Tight Tolerance & Novelty Pool Label Distribution):
      (a) Explicit normal-equation solver residual formula verified directly after solve:
              rho_j = ||(X^T X + lam I) P_{:,j} - B_{:,j}||_2 / ||B_{:,j}||_2
      (b) Default (max_iter=35, tol=1e-3) vs Tight (max_iter=400, tol=1e-6) on Gancao (18K),
          DDXPlus (12K), and EUR-LEX (12K): c1 agreement, ordered (c1,c2) & unordered {c1,c2}
          agreement, |p1_diff|, relative Frobenius ||P35 - Ptight||_F / ||Ptight||_F, and
          exact offline downstream metric deltas.
      (c) Unpromoted novelty pool label frequency analysis (zero-flush final states):
          rare/tail label share (<1%, <5%, <20% corpus freq), mean label rarity, pool-exclusive
          labels (absent from all promoted cards), and labels/case vs promoted cards.
  - Q3 (Pure CPU — Identical 2-Card Budget / Identical Cards & Stage-1 Scores):
      Compares RSME (Damped Pursuit alpha=0.8) against:
        * DSR-DPP (k=2): parameter-free 2x2 Gram det max(0,s_j)^2 (1 - cos^2) & exp-beta DPP
        * DSR-DeQueryCos (k=2): query-component-removed prototype cosine diversity
        * QA-MMR: positive-cos clipped & margin-adaptive MMR
        * Greedy-c1 Exact 2-Card NNLS Reconstruction Oracle (O(C)/query, all queries)
        * Exhaustive All-Pairs 2-Card NNLS Upper Bound (O(C^2)/query on n=300 subset)
      Reports downstream metrics, orphan tail rescue, pair cosine, reconstruction R^2, and latency.
  - Parallel Scaling Control (Pure CPU — Identical Zero-Flush Checkpoint Grid):
      Runs Evolving RSME C(N) vs Frozen Initial Cards C(N0) (refitted router only) vs
      Direct Supervised TF-IDF Ridge (X->Y_c+y_bar & X->dZ+z_bar) vs Case-RAG-5 at every
      checkpoint N on Gancao (val 2K), DDXPlus (1K), EUR-LEX (1K), and FiNER-139 (1K),
      cleanly isolating online skill-library evolution from raw data-volume growth.

Outputs saved to `runs/scaling_v4/v4_8_final_rebuttal/tier1_cpu_rebuttal.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

from collections import Counter, defaultdict
import copy
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np
from scipy import sparse
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_s2_final as s2
from archskill_scaling import SEED, list15, rank, unit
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
from run_v4_cpu_diagnostics import _direct_ridge_suite
from run_v4_cpu_rebuttal_suite import _evaluate_pair_strategy, _score_predictions, _solve_cg_with_telemetry
from run_v4_final_blind_test import OUT as BLIND_DIR, S3_CARDS_DIR, V4_CARDS_DIR, _doctor_sign_flip_p
from run_v4_generalization import load_benchmark
from run_v4_rule_editability import OUT_DIR as EDIT_ORIG_DIR, _pick_5_target_cards_and_rules

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_8_final_rebuttal"
BLIND_REBUTTAL_DIR = ROOT / "runs" / "scaling_v4" / "v4_7_rebuttal" / "blind_test_1k"
EDIT_ADD_DIR = ROOT / "runs" / "scaling_v4" / "v4_7_rebuttal" / "edit_and_eurlex"
KEYS = ("nc_f1@15", "f1@15", "p@5")


# ---------------------------------------------------------------------------
# Statistical Helpers: Wilson 95% CI, Exact 2x2 McNemar, Stratified Bootstrap
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> dict[str, Any]:
    """Exact Wilson score 95% confidence interval for binomial proportion k/n (in %)."""
    if n <= 0:
        return {"k": 0, "n": 0, "pct": 0.0, "lo": 0.0, "hi": 0.0}
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return {
        "k": int(k),
        "n": int(n),
        "pct": round(p * 100.0, 2),
        "lo": round(max(0.0, center - half) * 100.0, 2),
        "hi": round(min(1.0, center + half) * 100.0, 2),
    }


def paired_mcnemar_2x2(a_pass: Sequence[bool], b_pass: Sequence[bool]) -> dict[str, Any]:
    """Exact 2x2 paired contingency table and exact two-sided McNemar test (A vs B)."""
    assert len(a_pass) == len(b_pass)
    n11 = sum(1 for a, b in zip(a_pass, b_pass) if a and b)
    n10 = sum(1 for a, b in zip(a_pass, b_pass) if a and not b)   # A pass, B fail
    n01 = sum(1 for a, b in zip(a_pass, b_pass) if not a and b)   # A fail, B pass
    n00 = sum(1 for a, b in zip(a_pass, b_pass) if not a and not b)
    disc = n10 + n01
    p_exact = 1.0 if disc == 0 else float(binomtest(min(n10, n01), disc, 0.5, alternative="two-sided").pvalue)
    n = len(a_pass)
    delta_pp = 100.0 * (n10 - n01) / max(1, n)
    return {
        "n": n,
        "a_pass": int(n11 + n10),
        "b_pass": int(n11 + n01),
        "delta_pp": round(delta_pp, 2),
        "table_2x2": {
            "n11_both_pass": n11,
            "n10_a_pass_b_fail": n10,
            "n01_a_fail_b_pass": n01,
            "n00_both_fail": n00,
        },
        "discordant": disc,
        "mcnemar_exact_two_sided_p": round(p_exact, 6),
    }


def stratified_case_bootstrap(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    strata: Sequence[str],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Doctor-stratified paired case bootstrap (resamples cases within each stratum)."""
    diffs = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    by_s: dict[str, np.ndarray] = {}
    for s in sorted(set(strata)):
        idx = [i for i, st in enumerate(strata) if st == s]
        by_s[s] = diffs[idx]
    rng = np.random.default_rng(seed)
    n_tot = len(diffs)
    boots = np.zeros(n_boot, dtype=np.float64)
    for arr in by_s.values():
        m = len(arr)
        picks = rng.integers(0, m, size=(n_boot, m))
        boots += arr[picks].sum(axis=1)
    boots /= max(1, n_tot)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Two-sided paired bootstrap p-value via sign-centered distribution
    obs = float(diffs.mean())
    centered = boots - obs
    p_val = float((np.sum(np.abs(centered) >= abs(obs)) + 1.0) / (n_boot + 1.0))
    return {
        "mean": round(obs, 3),
        "lo": round(float(lo), 3),
        "hi": round(float(hi), 3),
        "p": round(p_val, 6),
    }


# ---------------------------------------------------------------------------
# Q1: Recompute Exact Paired CIs (Locked 1K RSME-Stats - A1) & 2x2 McNemar
# ---------------------------------------------------------------------------
def run_q1_existing_logs(norm: HerbNormalizer) -> dict[str, Any]:
    print("\n================ [Q1: SEALED LOG RECOMPUTATION (1K PAIRED CI + 2x2 McNEMAR)] ================", flush=True)
    # --- Q1a: Locked 1,000-case Gancao test (S_stats_only_cards vs A1_direct_ridge_llm) ---
    cases, golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    splits = apply_saved_splits(cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    assert_split_isolation(splits)
    iso_tr, iso_va, _ = engine.load_isolated_gancao(norm)
    iso_tr_ord, _ = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    core40 = s2.core_herbs(
        [{"herbs": tuple(norm.normalize_list(r["herbs"]))} for r in iso_tr_ord],
        threshold=0.40,
    )

    stats_rows = engine.read_jsonl(BLIND_REBUTTAL_DIR / "S_stats_only_cards_predictions.jsonl")
    a1_rows = engine.read_jsonl(BLIND_REBUTTAL_DIR / "A1_direct_ridge_llm_predictions.jsonl")
    assert [r["case_id"] for r in stats_rows] == [r["case_id"] for r in a1_rows]
    assert len(stats_rows) == 1000
    cids = [r["case_id"] for r in stats_rows]
    docs = [r["doctor_id"] for r in stats_rows]
    stats_map = {r["case_id"]: r for r in stats_rows}
    a1_map = {r["case_id"]: r for r in a1_rows}

    sc_stats = np.array([score(stats_map[c]["herbs"], golds[c].herbs, core40) for c in cids], dtype=np.float64) * 100.0
    sc_a1 = np.array([score(a1_map[c]["herbs"], golds[c].herbs, core40) for c in cids], dtype=np.float64) * 100.0

    rx_diff: dict[str, Any] = {}
    docs_sorted = sorted(set(docs))
    for i, k in enumerate(KEYS):
        a = sc_stats[:, i]
        b = sc_a1[:, i]
        boot_case = s2.paired_bootstrap(a, b, 5000, 42)
        boot_strat = stratified_case_bootstrap(a, b, docs, n_boot=5000, seed=42)
        doc_deltas = [
            float(np.mean([a[j] - b[j] for j, d in enumerate(docs) if d == doc]))
            for doc in docs_sorted
        ]
        rx_diff[k] = {
            "S_stats_only_cards": round(float(a.mean()), 4),
            "A1_direct_ridge_llm": round(float(b.mean()), 4),
            "delta_pp": round(float((a - b).mean()), 4),
            "case_paired_bootstrap_5000": boot_case,
            "doctor_stratified_case_bootstrap_5000": boot_strat,
            "doctor_level_wins_of_10": sum(1 for d in doc_deltas if d > 0),
            "doctor_level_sign_flip_p": _doctor_sign_flip_p(doc_deltas),
        }
    for k, ph in zip(KEYS, s2.holm_adjust([rx_diff[m]["case_paired_bootstrap_5000"]["p"] for m in KEYS])):
        rx_diff[k]["case_paired_bootstrap_5000"]["p_holm"] = ph
    for k, ph in zip(KEYS, s2.holm_adjust([rx_diff[m]["doctor_stratified_case_bootstrap_5000"]["p"] for m in KEYS])):
        rx_diff[k]["doctor_stratified_case_bootstrap_5000"]["p_holm"] = ph

    # Judge paired comparison (S_stats_only_cards - A1_direct_ridge_llm)
    j_new = read(BLIND_REBUTTAL_DIR / "judge_blind_1k_new_arms.json")
    judge_diff: dict[str, Any] = {}
    for fld in ("syndrome", "treatment"):
        def _recs(arm_k: str, pmap: dict[str, dict]):
            return [
                {
                    "cid": cid,
                    "doc": pmap[cid]["doctor_id"],
                    "chars": sum(len(str(x)) for x in pmap[cid][fld]),
                    "items": len(pmap[cid][fld]),
                    "score": float(j_new[arm_k][cid][fld]["score"]) * 100.0,
                    "equiv": float(j_new[arm_k][cid][fld]["equivalent"]) * 100.0,
                }
                for cid in cids
            ]
        ra = _recs("S_stats_only_cards", stats_map)
        rb = _recs("A1_direct_ridge_llm", a1_map)
        judge_diff[fld] = {}
        for m in ("score", "equiv"):
            xa = np.array([r[m] for r in ra], dtype=np.float64)
            xb = np.array([r[m] for r in rb], dtype=np.float64)
            judge_diff[fld][m] = {
                "S_stats_only_cards": round(float(xa.mean()), 2),
                "A1_direct_ridge_llm": round(float(xb.mean()), 2),
                "raw_case_bootstrap": s2.paired_bootstrap(xa, xb, 5000, 42),
                "length_controlled_ols": s2.ols_length_controlled(ra, rb, m, 3000, 42),
            }
    for kind in ("raw_case_bootstrap", "length_controlled_ols"):
        rps = [judge_diff[f][m][kind] for f in ("syndrome", "treatment") for m in ("score", "equiv")]
        for rp, ph in zip(rps, s2.holm_adjust([v["p"] for v in rps])):
            rp["p_holm"] = ph

    q1a = {
        "n_cases": 1000,
        "resampling_unit": "case (n=1,000, 100 cases/doctor x 10 doctors); doctor-stratified case bootstrap and exact N_doc=10 doctor sign-flip also reported",
        "rx_S_stats_minus_A1": rx_diff,
        "judge_S_stats_minus_A1": judge_diff,
    }
    print("[Q1a] Locked 1K S_stats_only - A1:", flush=True)
    for k in KEYS:
        d = rx_diff[k]
        b = d["case_paired_bootstrap_5000"]
        print(
            f"  {k:8s}: {d['S_stats_only_cards']:.2f} vs {d['A1_direct_ridge_llm']:.2f} "
            f"(Δ={d['delta_pp']:+.2f}pp, case 95%CI [{b['lo']:+.2f}, {b['hi']:+.2f}], "
            f"p={b['p']:.4f}, p_holm={b['p_holm']:.4f}, doc_wins={d['doctor_level_wins_of_10']}/10)",
            flush=True,
        )

    # --- Q1b: Existing 5-Card Editability 2x2 Paired Contingency + Exact Two-Sided McNemar + Wilson CI ---
    tr_ord, va500_ord = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    g_tr = [{"case_id": str(r["case_id"]), "doctor_id": str(r["doctor_id"]), "text": clean(r["text"]), "herbs": tuple(r["herbs"]), "split": "train"} for r in tr_ord]
    g_va = [{"case_id": str(r["case_id"]), "doctor_id": str(r["doctor_id"]), "text": clean(r["text"]), "herbs": tuple(r["herbs"]), "split": "val"} for r in va500_ord]

    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256, replay_block=512)
    stream = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    for s_idx, tgt in enumerate((500, 2000, 6000, 18000)):
        if s_idx == 3:
            stream.advance_to(g_tr, tgt - 512, replay_counterfactual=False, flush=False)
            stream.advance_to(g_tr, tgt, replay_counterfactual=True, flush=True)
        else:
            stream.advance_to(g_tr, tgt, replay_counterfactual=False, flush=True)
    cmap: dict[tuple[int, int], dict] = {}
    for cdir in (S3_CARDS_DIR, V4_CARDS_DIR):
        if cdir.is_dir():
            for p in sorted(cdir.glob("*.json")):
                parts = p.stem.split("_")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    obj = read(p).get("card")
                    if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                        cmap[(int(parts[0]), int(parts[1]))] = obj
    uid2card = {int(c.uid): dict(cmap[(int(c.uid), int(c.refreshed))]) for c in stream.state.cards}
    node = stream.node_cache.build([r["text"] for r in g_va])
    r_osp = compile_v4_router(node, stream.state.cards, v4_cfg)
    out_va = r_osp.route(node.q)
    val_p1_uids = [int(r_osp.uids[int(row[0])]) for row in out_va["indices"]]
    val_p2_uids = [int(r_osp.uids[int(row[1])]) for row in out_va["indices"]]
    rule_specs = _pick_5_target_cards_and_rules(stream, uid2card, g_va, val_p1_uids, val_p2_uids, norm)
    rs_by_uid = {rs["uid"]: rs for rs in rule_specs}

    cohort_items: dict[str, list[dict[str, Any]]] = {
        "positive_trigger": [],
        "negative_unmodified": [],
        "hard_negated": [],
        "c2_secondary_hit_neg": [],
    }
    for rs in rule_specs:
        proto = rs["protocol"]
        for k, vi in enumerate(rs["val_idxs"]):
            base = g_va[vi]
            cohort_items["positive_trigger"].append({"eval_id": f"{proto['protocol_id']}_pos_{k:02d}_{base['case_id']}", "bad": rs["bad_herb"], "sub": rs["sub_herb"]})
            cohort_items["negative_unmodified"].append({"eval_id": f"{proto['protocol_id']}_neg_{k:02d}_{base['case_id']}", "bad": rs["bad_herb"], "sub": rs["sub_herb"]})
            if k < 5:
                cohort_items["hard_negated"].append({"eval_id": f"{proto['protocol_id']}_hardneg_{k:02d}_{base['case_id']}", "bad": rs["bad_herb"], "sub": rs["sub_herb"]})
    for vi, base in enumerate(g_va):
        u1, u2 = val_p1_uids[vi], val_p2_uids[vi]
        if u2 in rs_by_uid and u1 not in rs_by_uid:
            rs = rs_by_uid[u2]
            cohort_items["c2_secondary_hit_neg"].append({"eval_id": f"{rs['protocol']['protocol_id']}_c2neg_{vi:03d}_{base['case_id']}", "bad": rs["bad_herb"], "sub": rs["sub_herb"]})

    def _load_merged(p_orig: Path | None, p_c2: Path | None) -> dict[str, set[str]]:
        mp: dict[str, set[str]] = {}
        for p in (p_orig, p_c2):
            if p and p.exists():
                for r in engine.read_jsonl(p):
                    mp[r["case_id"]] = set(r["herbs"][:15])
        return mp

    arm_preds = {
        "A1_global": _load_merged(EDIT_ORIG_DIR / "A1_ridge_global_bulletin_predictions.jsonl", EDIT_ADD_DIR / "A1_ridge_global_bulletin_c2_predictions.jsonl"),
        "A1_local": _load_merged(EDIT_ADD_DIR / "A1_ridge_locally_routed_bulletin_predictions.jsonl", None),
        "RSME_unedited": _load_merged(EDIT_ORIG_DIR / "RSME_unedited_deepseek_predictions.jsonl", EDIT_ADD_DIR / "RSME_unedited_ds_c2_predictions.jsonl"),
        "RSME_edit_DS": _load_merged(EDIT_ORIG_DIR / "RSME_edited_deepseek_predictions.jsonl", EDIT_ADD_DIR / "RSME_edited_ds_c2_predictions.jsonl"),
        "RSME_edit_Kimi": _load_merged(EDIT_ORIG_DIR / "RSME_edited_kimi_predictions.jsonl", EDIT_ADD_DIR / "RSME_edited_kimi_c2_predictions.jsonl"),
    }

    def _pass_flags(arm: str, cohort: str) -> list[bool]:
        flags: list[bool] = []
        mp = arm_preds[arm]
        for it in cohort_items[cohort]:
            hs = mp[it["eval_id"]]
            if cohort == "positive_trigger":
                flags.append((it["bad"] not in hs) and (it["sub"] in hs))
            elif cohort in ("negative_unmodified", "hard_negated"):
                flags.append((it["bad"] in hs) and (it["sub"] not in hs))
            else:  # c2_secondary_hit_neg: zero spurious substitution
                flags.append(it["sub"] not in hs)
        return flags

    q1b: dict[str, Any] = {"wilson_95ci_by_cohort": {}, "paired_mcnemar_2x2": {}}
    pairs_to_test = [
        ("RSME_edit_DS", "A1_global"),
        ("RSME_edit_DS", "A1_local"),
        ("RSME_edit_Kimi", "A1_global"),
        ("RSME_edit_Kimi", "A1_local"),
    ]
    for cohort in ("positive_trigger", "negative_unmodified", "hard_negated", "c2_secondary_hit_neg"):
        flags_map = {arm: _pass_flags(arm, cohort) for arm in arm_preds}
        q1b["wilson_95ci_by_cohort"][cohort] = {
            arm: wilson_ci(sum(fl), len(fl)) for arm, fl in flags_map.items()
        }
        q1b["paired_mcnemar_2x2"][cohort] = {
            f"{a}_vs_{b}": paired_mcnemar_2x2(flags_map[a], flags_map[b])
            for a, b in pairs_to_test
        }
    print("[Q1b] 5-Card Editability Exact 2x2 McNemar (Key Pairs):", flush=True)
    for cohort in ("positive_trigger", "negative_unmodified", "hard_negated", "c2_secondary_hit_neg"):
        for tag in ("RSME_edit_DS_vs_A1_local", "RSME_edit_DS_vs_A1_global", "RSME_edit_Kimi_vs_A1_local"):
            m = q1b["paired_mcnemar_2x2"][cohort][tag]
            t = m["table_2x2"]
            print(
                f"  {cohort:22s} | {tag:28s} | Δ={m['delta_pp']:+6.2f}pp | "
                f"2x2=(11:{t['n11_both_pass']}, 10:{t['n10_a_pass_b_fail']}, 01:{t['n01_a_fail_b_pass']}, 00:{t['n00_both_fail']}) | "
                f"McNemar exact p={m['mcnemar_exact_two_sided_p']:.4f}",
                flush=True,
            )
    return {"q1a_locked_1k_stats_vs_a1": q1a, "q1b_editability_5card_mcnemar": q1b}


# ---------------------------------------------------------------------------
# Q2 + Q3 Helper: Exact Normal-Equation Residual Check, Exhaustive 2-Card NNLS,
# DSR-DPP / DSR-DeQueryCos / QA-MMR, and Unpromoted Novelty Pool Label Audit
# ---------------------------------------------------------------------------
def _true_normal_eq_residual(x_tr: sparse.csr_matrix, y_tgt: np.ndarray, w_hat: np.ndarray, lam: float = 1.0) -> dict[str, float]:
    """Explicitly compute exact normal-equation relative residual:
        rho_j = ||(X^T X + lam I) P_{:,j} - B_{:,j}||_2 / ||B_{:,j}||_2,  B = X^T Y_tgt.
    """
    xt = x_tr.T.tocsr()
    b = np.asarray(xt @ np.asarray(y_tgt, dtype=np.float32), dtype=np.float64)
    w64 = np.asarray(w_hat, dtype=np.float64)
    aw = np.asarray(xt @ (x_tr @ w64), dtype=np.float64) + float(lam) * w64
    res = aw - b
    res_norm = np.sqrt(np.sum(res * res, axis=0))
    b_norm = np.maximum(np.sqrt(np.sum(b * b, axis=0)), 1e-12)
    rho = res_norm / b_norm
    return {
        "n_cols": int(rho.shape[0]),
        "pct_le_1e3": round(float(np.mean(rho <= 1e-3)) * 100.0, 2),
        "pct_le_1e6": round(float(np.mean(rho <= 1e-6)) * 100.0, 2),
        "p50": round(float(np.median(rho)), 7),
        "p95": round(float(np.percentile(rho, 95)), 7),
        "max": round(float(np.max(rho)), 7),
    }


def _novelty_pool_label_audit(
    cards: Sequence[Any],
    pool_ids: Sequence[int],
    train_labels: Sequence[Sequence[str]],
    vocab: Sequence[str],
    n_train: int,
) -> dict[str, Any]:
    """Analyze label frequency distribution of unpromoted novelty pool vs promoted skill cards."""
    corpus_cnt = Counter()
    for ls in train_labels:
        for l in set(ls):
            corpus_cnt[l] += 1
    corpus_freq = {l: cnt / max(1, n_train) for l, cnt in corpus_cnt.items()}

    promoted_ids = [i for c in cards for i in c.ids]
    promoted_label_set = set()
    promoted_freqs = []
    promoted_lens = []
    for i in promoted_ids:
        ls = list(set(train_labels[i]))
        promoted_lens.append(len(ls))
        for l in ls:
            promoted_label_set.add(l)
            promoted_freqs.append(corpus_freq.get(l, 0.0))

    pool_label_set = set()
    pool_freqs = []
    pool_lens = []
    for i in pool_ids:
        ls = list(set(train_labels[i]))
        pool_lens.append(len(ls))
        for l in ls:
            pool_label_set.add(l)
            pool_freqs.append(corpus_freq.get(l, 0.0))

    pool_exclusive = sorted(pool_label_set - promoted_label_set)
    pf = np.asarray(pool_freqs, dtype=np.float64) if pool_freqs else np.zeros(0)
    cf = np.asarray(promoted_freqs, dtype=np.float64) if promoted_freqs else np.zeros(0)
    return {
        "n_train": n_train,
        "n_promoted_cases": len(promoted_ids),
        "n_pool_cases": len(pool_ids),
        "pool_case_pct": round(100.0 * len(pool_ids) / max(1, n_train), 3),
        "n_unique_labels_corpus": len(corpus_cnt),
        "n_unique_labels_promoted": len(promoted_label_set),
        "n_unique_labels_pool": len(pool_label_set),
        "n_pool_exclusive_labels": len(pool_exclusive),
        "pool_exclusive_labels_sample": pool_exclusive[:10],
        "mean_labels_per_case_promoted": round(float(np.mean(promoted_lens)) if promoted_lens else 0.0, 2),
        "mean_labels_per_case_pool": round(float(np.mean(pool_lens)) if pool_lens else 0.0, 2),
        "mean_label_corpus_freq_pct_promoted": round(float(cf.mean()) * 100.0 if len(cf) else 0.0, 2),
        "mean_label_corpus_freq_pct_pool": round(float(pf.mean()) * 100.0 if len(pf) else 0.0, 2),
        "median_label_corpus_freq_pct_promoted": round(float(np.median(cf)) * 100.0 if len(cf) else 0.0, 2),
        "median_label_corpus_freq_pct_pool": round(float(np.median(pf)) * 100.0 if len(pf) else 0.0, 2),
        "rare_lt1pct_share_promoted": round(float(np.mean(cf < 0.01)) * 100.0 if len(cf) else 0.0, 2),
        "rare_lt1pct_share_pool": round(float(np.mean(pf < 0.01)) * 100.0 if len(pf) else 0.0, 2),
        "rare_lt5pct_share_promoted": round(float(np.mean(cf < 0.05)) * 100.0 if len(cf) else 0.0, 2),
        "rare_lt5pct_share_pool": round(float(np.mean(pf < 0.05)) * 100.0 if len(pf) else 0.0, 2),
        "tail_lt20pct_share_promoted": round(float(np.mean(cf < 0.20)) * 100.0 if len(cf) else 0.0, 2),
        "tail_lt20pct_share_pool": round(float(np.mean(pf < 0.20)) * 100.0 if len(pf) else 0.0, 2),
    }


def _exact_nnls_2card_vectorized_err(b1: np.ndarray, b2: np.ndarray, g12: np.ndarray, z_norm_sq: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact 2-card NNLS weights (u1, u2) and reconstruction error ||z - (u1 m1 + u2 m2)||^2.

    Given unit prototypes m1, m2 with dot g12 = m1^T m2, b1 = z^T m1, b2 = z^T m2:
    Reduction in squared error achieved by (u1, u2) >= 0 is:
        gain = 2*(u1*b1 + u2*b2) - (u1^2 + u2^2 + 2*g12*u1*u2)
    so err = z_norm_sq - gain.
    """
    det = np.maximum(1e-6, 1.0 - g12 * g12)
    u1_int = (b1 - g12 * b2) / det
    u2_int = (b2 - g12 * b1) / det
    interior = (u1_int > 0.0) & (u2_int > 0.0)

    # Boundary candidates: (max(0, b1), 0) vs (0, max(0, b2))
    b1p = np.maximum(0.0, b1)
    b2p = np.maximum(0.0, b2)
    use_b1 = b1p >= b2p
    u1_bnd = np.where(use_b1, b1p, 0.0)
    u2_bnd = np.where(use_b1, 0.0, b2p)

    u1 = np.where(interior, u1_int, u1_bnd)
    u2 = np.where(interior, u2_int, u2_bnd)
    gain = 2.0 * (u1 * b1 + u2 * b2) - (u1 * u1 + u2 * u2 + 2.0 * g12 * u1 * u2)
    err = np.maximum(0.0, z_norm_sq - gain)
    return u1, u2, err


def _eval_q3_selector(
    z_hat: np.ndarray,
    card_m: np.ndarray,
    card_m_raw: np.ndarray,
    card_probs: np.ndarray,
    vocab: Sequence[str],
    golds: Sequence[Sequence[str]],
    *,
    method: str,
    param: float = 0.8,
    top_k: int = 15,
    task_type: str = "tcm",
    core_set: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Evaluate a 2-card selector under IDENTICAL centered cards, Stage-1 scores, and exact 2-card NNLS."""
    t0 = time.perf_counter()
    n_q, r_dim = z_hat.shape
    c_num, v_y = card_probs.shape
    scores = z_hat @ card_m.T  # (n_q, C)
    gram = card_m @ card_m.T   # (C, C)
    z_norm_sq = np.sum(z_hat * z_hat, axis=1)

    c1_arr = np.zeros(n_q, dtype=np.int32)
    c2_arr = np.zeros(n_q, dtype=np.int32)
    agg = np.zeros((n_q, v_y), dtype=np.float32)
    cos_raw_pair = np.zeros(n_q, dtype=np.float64)
    recon_r2 = np.zeros(n_q, dtype=np.float64)

    # Precompute all-pairs indices once if exhaustive
    if method == "exhaustive_nnls_oracle":
        tri_i, tri_j = np.triu_indices(c_num, k=1)
        g_pairs = gram[tri_i, tri_j].astype(np.float64)

    for i in range(n_q):
        sc = scores[i]
        zn2 = float(z_norm_sq[i])
        if method == "exhaustive_nnls_oracle":
            b1_all = sc[tri_i]
            b2_all = sc[tri_j]
            u1_all, u2_all, err_all = _exact_nnls_2card_vectorized_err(b1_all, b2_all, g_pairs, zn2)
            best = int(np.argmin(err_all))
            a_idx, b_idx = int(tri_i[best]), int(tri_j[best])
            w1, w2 = float(u1_all[best]), float(u2_all[best])
            if w2 > w1:
                a_idx, b_idx = b_idx, a_idx
                w1, w2 = w2, w1
            c1, c2 = a_idx, b_idx
        else:
            ord2 = np.argpartition(-sc, 2)[:2]
            if sc[ord2[1]] > sc[ord2[0]]:
                ord2[0], ord2[1] = ord2[1], ord2[0]
            c1 = int(ord2[0])
            s1 = float(sc[c1])
            s2_val = float(sc[int(ord2[1])])
            sim_c1 = gram[c1]

            if method == "rsme_damped_pursuit":
                sec = sc - float(param) * max(0.0, s1) * sim_c1
                sec[c1] = -1e18
                c2 = int(np.argmax(sec))
            elif method == "qa_mmr_poscos":
                sec = sc - float(param) * max(0.0, s1) * np.maximum(0.0, sim_c1)
                sec[c1] = -1e18
                c2 = int(np.argmax(sec))
            elif method == "qa_mmr_margin":
                # Query-adaptive margin-scaled MMR: small margin -> stronger diversity; large margin -> trust s_j
                rel_margin = max(0.0, s1 - s2_val) / max(1e-6, abs(s1))
                gamma_q = float(np.clip(0.55 + 0.35 * rel_margin, 0.55, 0.90))
                sec = gamma_q * sc - (1.0 - gamma_q) * sim_c1
                sec[c1] = -1e18
                c2 = int(np.argmax(sec))
            elif method == "dsr_dpp_det":
                # Parameter-free 2x2 Gram determinant: max(0, s_j)^2 * (1 - cos(m_c1, m_j)^2)
                sec = (np.maximum(0.0, sc) ** 2) * np.maximum(0.0, 1.0 - sim_c1 * sim_c1)
                sec[c1] = -1e18
                c2 = int(np.argmax(sec))
            elif method == "dsr_dpp_exp":
                # Quality-diversity DPP with temperature beta: exp(2*beta*s_j) * (1 - cos^2)
                s_shift = sc - s1
                sec = np.exp(2.0 * float(param) * s_shift) * np.maximum(0.0, 1.0 - sim_c1 * sim_c1)
                sec[c1] = -1e18
                c2 = int(np.argmax(sec))
            elif method == "dsr_dequery_cos":
                # Remove query direction u_i from all card prototypes, then penalize residual cosine
                zn = math.sqrt(max(zn2, 1e-12))
                u_q = z_hat[i] / zn
                proj = card_m @ u_q  # (C,)
                m_res = card_m - proj[:, None] * u_q[None, :]
                norms = np.maximum(np.linalg.norm(m_res, axis=1), 1e-8)
                m_res_u = m_res / norms[:, None]
                deq_cos = m_res_u @ m_res_u[c1]
                gamma = float(param)
                sec = gamma * sc - (1.0 - gamma) * deq_cos
                sec[c1] = -1e18
                c2 = int(np.argmax(sec))
            elif method == "greedy_c1_nnls_oracle":
                b1_v = np.full(c_num, s1, dtype=np.float64)
                _, _, err_v = _exact_nnls_2card_vectorized_err(b1_v, sc, sim_c1, zn2)
                err_v[c1] = 1e18
                c2 = int(np.argmin(err_v))
            else:
                raise ValueError(f"Unknown Q3 method: {method}")

            w1, w2 = _exact_two_card_nnls(float(sc[c1]), float(sc[c2]), float(gram[c1, c2]))

        g12 = float(gram[c1, c2])
        gain = 2.0 * (w1 * float(sc[c1]) + w2 * float(sc[c2])) - (w1 * w1 + w2 * w2 + 2.0 * g12 * w1 * w2)
        recon_r2[i] = gain / max(zn2, 1e-12)
        cos_raw_pair[i] = float(np.dot(card_m_raw[c1], card_m_raw[c2]))
        c1_arr[i] = c1
        c2_arr[i] = c2
        agg[i] = np.float32(w1) * card_probs[c1] + (np.float32(w2) * card_probs[c2] if w2 > 0.0 else 0.0)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    top_idx = rank(agg, min(top_k, v_y))
    preds = [[vocab[int(c)] for c in row] for row in top_idx]
    metrics = _score_predictions(preds, golds, task_type=task_type, core_set=core_set)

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

    return {
        "metrics": metrics,
        "orphan_tail_rescue_pct": round(100.0 * orphan_rescued / max(1, orphan_tot), 2),
        "sel_pair_raw_cos": round(float(np.mean(cos_raw_pair)), 4),
        "mean_recon_r2": round(float(np.mean(recon_r2)), 4),
        "ms_per_query": round(elapsed_ms / max(1, n_q), 4),
        "n_queries": n_q,
    }


def _run_q2_q3_for_benchmark(
    name: str,
    x_tr: sparse.csr_matrix,
    q_mat: sparse.csr_matrix,
    y_tr: sparse.csr_matrix,
    z_tr: sparse.csr_matrix,
    cards: Sequence[Any],
    pool_ids: Sequence[int],
    train_labels: Sequence[Sequence[str]],
    vocab: Sequence[str],
    golds: Sequence[Sequence[str]],
    *,
    task_type: str,
    top_k: int,
    core_set: frozenset[str],
    svd_rank: int,
    exhaustive_n: int = 300,
) -> dict[str, Any]:
    print(f"\n================ [Q2 + Q3: {name}] (N={x_tr.shape[0]}, D={x_tr.shape[1]}, V={len(vocab)}, C={len(cards)}, Q={q_mat.shape[0]}) ================", flush=True)
    n_tr = x_tr.shape[0]
    v_y = len(vocab)
    c_num = len(cards)
    z_raw = z_tr.toarray().astype(np.float32)
    z_cent = z_raw - z_raw.mean(axis=0, keepdims=True)
    y_raw = y_tr.toarray().astype(np.float32)

    card_probs = np.zeros((c_num, v_y), dtype=np.float32)
    card_m_raw_full = np.zeros((c_num, v_y), dtype=np.float64)
    card_m_cent_full = np.zeros((c_num, v_y), dtype=np.float64)
    for j, c in enumerate(cards):
        card_probs[j] = y_raw[c.ids].mean(axis=0)
        card_m_raw_full[j] = z_raw[c.ids].mean(axis=0)
        card_m_cent_full[j] = z_cent[c.ids].mean(axis=0)
    card_m_raw_full = unit(card_m_raw_full)
    card_m_cent_full = unit(card_m_cent_full)

    r_eff = min(int(svd_rank), v_y, n_tr)
    if v_y > r_eff:
        _, _, vt_cent = np.linalg.svd(z_cent, full_matrices=False)
        basis_cent = vt_cent[:r_eff].T.astype(np.float32)
    else:
        basis_cent = np.eye(v_y, dtype=np.float32)
    y_tgt_cent = z_cent @ basis_cent
    card_m_cent = unit(card_m_cent_full @ basis_cent)

    # --- Q2a: Default Block-CG (35 it, tol=1e-3) vs Tight Block-CG (400 it, tol=1e-6) ---
    p_def, tel_def = _solve_cg_with_telemetry(x_tr, y_tgt_cent, lam=1.0, cg_max_iter=35, cg_tol=1e-3)
    p_tight, tel_tight = _solve_cg_with_telemetry(x_tr, y_tgt_cent, lam=1.0, cg_max_iter=400, cg_tol=1e-6)
    true_res_def = _true_normal_eq_residual(x_tr, y_tgt_cent, p_def, lam=1.0)
    true_res_tight = _true_normal_eq_residual(x_tr, y_tgt_cent, p_tight, lam=1.0)
    frob_rel_diff = float(np.linalg.norm(p_def.astype(np.float64) - p_tight.astype(np.float64)) / max(1e-12, np.linalg.norm(p_tight.astype(np.float64))))

    z_hat_def = np.asarray(q_mat @ p_def, dtype=np.float64)
    z_hat_tight = np.asarray(q_mat @ p_tight, dtype=np.float64)

    def _route_pairs(zh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        n_q = zh.shape[0]
        sc = zh @ card_m_cent.T
        gram = card_m_cent @ card_m_cent.T
        c1_a = np.zeros(n_q, dtype=np.int32)
        c2_a = np.zeros(n_q, dtype=np.int32)
        p1_a = np.zeros(n_q, dtype=np.float64)
        for i in range(n_q):
            c1 = int(np.argmax(sc[i]))
            s1 = float(sc[i, c1])
            sec = sc[i] - 0.8 * max(0.0, s1) * gram[c1]
            sec[c1] = -1e18
            c2 = int(np.argmax(sec))
            w1, w2 = _exact_two_card_nnls(s1, float(sc[i, c2]), float(gram[c1, c2]))
            c1_a[i], c2_a[i], p1_a[i] = c1, c2, w1 / max(1e-8, w1 + w2)
        ev = _evaluate_pair_strategy(
            zh, card_m_cent, card_m_raw_full, card_m_cent_full, card_probs, vocab, golds,
            selection="pursuit", composition="nnls", alpha=0.8,
            top_k=top_k, task_type=task_type, core_set=core_set,
        )
        return c1_a, c2_a, p1_a, ev["metrics"]

    c1_d, c2_d, p1_d, met_def = _route_pairs(z_hat_def)
    c1_t, c2_t, p1_t, met_tight = _route_pairs(z_hat_tight)
    c1_agree = float(np.mean(c1_d == c1_t)) * 100.0
    ordered_agree = float(np.mean((c1_d == c1_t) & (c2_d == c2_t))) * 100.0
    unordered_agree = float(np.mean([set((int(a), int(b))) == set((int(c), int(d))) for a, b, c, d in zip(c1_d, c2_d, c1_t, c2_t)])) * 100.0
    p1_abs = np.abs(p1_d - p1_t)

    q2_cg = {
        "residual_definition": "rho_j = ||(X_tr^T X_tr + lam*I_D) P_{:,j} - B_{:,j}||_2 / ||B_{:,j}||_2 where B = X_tr^T (Z_cent * V_r)",
        "default_35it_tol1e3": {"telemetry": tel_def, "verified_true_normal_eq_residual": true_res_def, "metrics": met_def},
        "tight_400it_tol1e6": {"telemetry": tel_tight, "verified_true_normal_eq_residual": true_res_tight, "metrics": met_tight},
        "relative_frobenius_diff_P": round(frob_rel_diff, 6),
        "card_agreement_c1_pct": round(c1_agree, 2),
        "card_agreement_ordered_pair_pct": round(ordered_agree, 2),
        "card_agreement_unordered_pair_pct": round(unordered_agree, 2),
        "p1_weight_abs_diff_mean": round(float(np.mean(p1_abs)), 6),
        "p1_weight_abs_diff_max": round(float(np.max(p1_abs)), 6),
        "metric_delta_default_minus_tight": {k: round(met_def[k] - met_tight[k], 4) for k in met_def},
    }
    print(
        f"  [Q2 Block-CG] 35it true_max={true_res_def['max']:.5f} vs tight({tel_tight['iters_used']}it) true_max={true_res_tight['max']:.2e} | "
        f"c1_agree={c1_agree:.2f}%, pair_agree={ordered_agree:.2f}%, Frob_diff={frob_rel_diff:.5f} | "
        f"metric_Δ={q2_cg['metric_delta_default_minus_tight']}",
        flush=True,
    )

    # --- Q2b: Unpromoted Novelty Pool Label Frequency Distribution ---
    q2_pool = _novelty_pool_label_audit(cards, pool_ids, train_labels, vocab, n_tr)
    print(
        f"  [Q2 Pool Audit] pool={q2_pool['n_pool_cases']}/{n_tr} ({q2_pool['pool_case_pct']}%) | "
        f"pool_exclusive_labels={q2_pool['n_pool_exclusive_labels']} | "
        f"rare(<5%) pool={q2_pool['rare_lt5pct_share_pool']}% vs promoted={q2_pool['rare_lt5pct_share_promoted']}%",
        flush=True,
    )

    # --- Q3: Identical 2-Card Budget / Identical Cards & Stage-1 Scores ---
    q3_full_specs = [
        ("rsme_damped_pursuit_a0.8", "rsme_damped_pursuit", 0.8),
        ("qa_mmr_poscos_a0.8", "qa_mmr_poscos", 0.8),
        ("qa_mmr_margin", "qa_mmr_margin", 0.0),
        ("dsr_dpp_det_paramfree", "dsr_dpp_det", 0.0),
        ("dsr_dpp_exp_b2.0", "dsr_dpp_exp", 2.0),
        ("dsr_dpp_exp_b5.0", "dsr_dpp_exp", 5.0),
        ("dsr_dpp_exp_b10.0", "dsr_dpp_exp", 10.0),
        ("dsr_dequery_cos_g0.50", "dsr_dequery_cos", 0.50),
        ("dsr_dequery_cos_g0.70", "dsr_dequery_cos", 0.70),
        ("dsr_dequery_cos_g0.85", "dsr_dequery_cos", 0.85),
        ("greedy_c1_nnls_oracle", "greedy_c1_nnls_oracle", 0.0),
    ]
    q3_full: dict[str, Any] = {}
    for label, mname, pval in q3_full_specs:
        q3_full[label] = _eval_q3_selector(
            z_hat_def, card_m_cent, card_m_raw_full, card_probs, vocab, golds,
            method=mname, param=pval, top_k=top_k, task_type=task_type, core_set=core_set,
        )

    # Exhaustive All-Pairs 2-Card NNLS Upper Bound on stratified n=300 subset (plus matched RSME/Greedy on exact same 300!)
    n_sub = min(exhaustive_n, z_hat_def.shape[0])
    sub_idx = np.linspace(0, z_hat_def.shape[0] - 1, n_sub, dtype=np.int32)
    z_sub = z_hat_def[sub_idx]
    g_sub = [golds[int(i)] for i in sub_idx]
    q3_sub300 = {
        "rsme_damped_pursuit_a0.8": _eval_q3_selector(z_sub, card_m_cent, card_m_raw_full, card_probs, vocab, g_sub, method="rsme_damped_pursuit", param=0.8, top_k=top_k, task_type=task_type, core_set=core_set),
        "dsr_dpp_det_paramfree": _eval_q3_selector(z_sub, card_m_cent, card_m_raw_full, card_probs, vocab, g_sub, method="dsr_dpp_det", param=0.0, top_k=top_k, task_type=task_type, core_set=core_set),
        "dsr_dequery_cos_g0.85": _eval_q3_selector(z_sub, card_m_cent, card_m_raw_full, card_probs, vocab, g_sub, method="dsr_dequery_cos", param=0.85, top_k=top_k, task_type=task_type, core_set=core_set),
        "greedy_c1_nnls_oracle": _eval_q3_selector(z_sub, card_m_cent, card_m_raw_full, card_probs, vocab, g_sub, method="greedy_c1_nnls_oracle", param=0.0, top_k=top_k, task_type=task_type, core_set=core_set),
        "exhaustive_allpairs_nnls_oracle": _eval_q3_selector(z_sub, card_m_cent, card_m_raw_full, card_probs, vocab, g_sub, method="exhaustive_nnls_oracle", param=0.0, top_k=top_k, task_type=task_type, core_set=core_set),
    }
    pk = "nc_f1@15" if task_type == "tcm" else "sample_f1"
    print(f"  [Q3 Full Q={z_hat_def.shape[0]}]:", flush=True)
    for k, v in q3_full.items():
        print(f"    {k:28s} | {pk}={v['metrics'][pk]:6.2f} | orphan={v['orphan_tail_rescue_pct']:5.1f}% | R2={v['mean_recon_r2']:.4f} | {v['ms_per_query']:.3f} ms/q", flush=True)
    print(f"  [Q3 Subset n={n_sub} vs Exhaustive All-Pairs NNLS Upper Bound]:", flush=True)
    for k, v in q3_sub300.items():
        print(f"    {k:32s} | {pk}={v['metrics'][pk]:6.2f} | orphan={v['orphan_tail_rescue_pct']:5.1f}% | R2={v['mean_recon_r2']:.4f} | {v['ms_per_query']:.3f} ms/q", flush=True)

    return {"q2_block_cg": q2_cg, "q2_novelty_pool_audit": q2_pool, "q3_full_selectors": q3_full, "q3_subset300_vs_exhaustive_oracle": q3_sub300}


# ---------------------------------------------------------------------------
# Parallel Scaling Control: Evolving RSME C(N) vs Frozen Initial Cards C(N0)
# vs Direct Supervised TF-IDF Ridge vs Case-RAG-5 on IDENTICAL Checkpoint Grid
# ---------------------------------------------------------------------------
def _run_parallel_scaling_tcm(g_tr_rows: list[dict], g_va_rows: list[dict], core40: frozenset[str]) -> list[dict[str, Any]]:
    print("\n================ [PARALLEL SCALING CONTROL: GANCAO-EMR (VAL 2K, ZERO-FLUSH)] ================", flush=True)
    ckpts = (500, 2000, 6000, 12000, 18000)
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256, replay_block=512)
    stream = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    va_texts = [r["text"] for r in g_va_rows]
    va_golds = [r["herbs"] for r in g_va_rows]
    frozen_cards = None
    out_rows: list[dict[str, Any]] = []

    for tgt in ckpts:
        stream.advance_to(g_tr_rows, tgt, replay_counterfactual=False, flush=False)
        node = stream.node_cache.build(va_texts)
        if frozen_cards is None:
            # Deep-freeze initial N=500 card partitions (their case ID sets & y-counts are fixed forever at N0!)
            frozen_cards = copy.deepcopy(stream.state.cards)

        # 1. Evolving RSME C(N)
        r_ev = compile_v4_router(node, stream.state.cards, v4_cfg)
        ev_out = r_ev.route(node.q)
        ev_preds = [[node.vocab[int(c)] for c in row] for row in ev_out["pred"]]
        m_ev = _score_predictions(ev_preds, va_golds, task_type="tcm", core_set=core40)

        # 2. Frozen Initial Cards C(N0), Refitted Router Only on N samples!
        r_fr = compile_v4_router(node, frozen_cards, v4_cfg)
        fr_out = r_fr.route(node.q)
        fr_preds = [[node.vocab[int(c)] for c in row] for row in fr_out["pred"]]
        m_fr = _score_predictions(fr_preds, va_golds, task_type="tcm", core_set=core40)

        # 3. Direct Supervised TF-IDF Ridge (both Y_c+y_bar and dZ+z_bar) on identical prefix X_tr!
        dr = _direct_ridge_suite(node.train, node.q, node.y, node.z, node.vocab, top_k=15, lam=1.0)
        m_ry = _score_predictions(dr["direct_ridge_y_cent_plus_mean"]["preds"], va_golds, task_type="tcm", core_set=core40)
        m_rz = _score_predictions(dr["direct_ridge_dz_plus_mean"]["preds"], va_golds, task_type="tcm", core_set=core40)

        # 4. Case-RAG-5 on identical prefix
        sim = (node.q @ node.train.T).toarray()
        idx5 = rank(sim, 5)
        y_arr = node.y.toarray()
        rag_preds = []
        for qi in range(len(va_golds)):
            nbr = idx5[qi]
            w = np.maximum(sim[qi, nbr], 1e-4)
            agg = w @ y_arr[nbr]
            rag_preds.append([node.vocab[int(c)] for c in rank(agg[None, :], 15)[0]])
        m_rag = _score_predictions(rag_preds, va_golds, task_type="tcm", core_set=core40)

        rec = {
            "n": tgt,
            "n_cards_evolving": len(stream.state.cards),
            "n_cards_frozen": len(frozen_cards),
            "pool_rem": len(stream.state.pool),
            "rsme_evolving": m_ev,
            "rsme_frozen_n0_cards": m_fr,
            "direct_ridge_yc": m_ry,
            "direct_ridge_dz": m_rz,
            "case_rag_5": m_rag,
            "skill_evolution_gain_nc_pp": round(m_ev["nc_f1@15"] - m_fr["nc_f1@15"], 3),
            "skill_evolution_gain_f1_pp": round(m_ev["f1@15"] - m_fr["f1@15"], 3),
        }
        out_rows.append(rec)
        print(
            f"  N={tgt:5d} (C={len(stream.state.cards):3d} vs C0={len(frozen_cards):2d}) | "
            f"RSME-Evol={m_ev['nc_f1@15']:.2f}/{m_ev['f1@15']:.2f} | "
            f"RSME-FrozC0={m_fr['nc_f1@15']:.2f}/{m_fr['f1@15']:.2f} (EvolΔ={rec['skill_evolution_gain_nc_pp']:+.2f}pp) | "
            f"RidgeY={m_ry['nc_f1@15']:.2f}/{m_ry['f1@15']:.2f} | RidgeZ={m_rz['nc_f1@15']:.2f} | RAG5={m_rag['nc_f1@15']:.2f}",
            flush=True,
        )
    return out_rows


def _run_parallel_scaling_general(bench: str) -> list[dict[str, Any]]:
    print(f"\n================ [PARALLEL SCALING CONTROL: {bench.upper()} (1K, ZERO-FLUSH)] ================", flush=True)
    spec = load_benchmark(bench, max_train=12000, n_zero_eval=1000, seed=SEED)
    tr_c, ev_c = spec["train"], spec["test"]
    ev_texts = [c.text for c in ev_c]
    ev_labels = [c.labels for c in ev_c]
    task_type, target_k = spec["task_type"], spec["target_k"]
    ckpts = tuple(spec["checkpoints"])

    # Core labels (>=20% freq on full train)
    cnt = Counter(l for c in tr_c for l in set(c.labels))
    core_set = frozenset(l for l, ct in cnt.items() if ct / max(1, len(tr_c)) >= 0.20)
    stream = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256)
    frozen_cards = None
    out_rows: list[dict[str, Any]] = []

    def _eval_gen(preds: list[list[str]]) -> dict[str, float]:
        if task_type == "single_label":
            acc1 = 100.0 * float(np.mean([1.0 if (p and p[0] == g[0]) else 0.0 for p, g in zip(preds, ev_labels)]))
            r2 = 100.0 * float(np.mean([1.0 if (g[0] in p[:2]) else 0.0 for p, g in zip(preds, ev_labels)]))
            return {"acc@1": round(acc1, 3), "recall@2": round(r2, 3)}
        return _score_predictions(preds, ev_labels, task_type="multi_label", core_set=core_set)

    top_k_out = 2 if task_type == "single_label" else target_k
    cur = 0
    for tgt in ckpts:
        for c in tr_c[cur:tgt]:
            stream.observe(c.text, c.labels, "train")
        cur = tgt
        node = build_general_node(stream, ev_texts)
        if frozen_cards is None:
            frozen_cards = copy.deepcopy(stream.cards)

        # 1. Evolving RSME C(N)
        r_ev = compile_general_v4_router(node, stream.cards, cfg=v4_cfg)
        ev_out = r_ev.route(node.q, top_k_labels=top_k_out)
        m_ev = _eval_gen(ev_out["pred_labels"])

        # 2. Frozen Initial Cards C(N0), Refitted Router Only
        r_fr = compile_general_v4_router(node, frozen_cards, cfg=v4_cfg)
        fr_out = r_fr.route(node.q, top_k_labels=top_k_out)
        m_fr = _eval_gen(fr_out["pred_labels"])

        # 3. Direct Supervised TF-IDF Ridge
        dr = _direct_ridge_suite(node.train, node.q, node.y, node.z, node.vocab, top_k=top_k_out, lam=1.0)
        m_ry = _eval_gen(dr["direct_ridge_y_cent_plus_mean"]["preds"])
        m_rz = _eval_gen(dr["direct_ridge_dz_plus_mean"]["preds"])

        # 4. Case-RAG-5
        sim = (node.q @ node.train.T).toarray()
        idx5 = rank(sim, 5)
        y_arr = node.y.toarray()
        rag_preds = []
        for qi in range(len(ev_labels)):
            nbr = idx5[qi]
            w = np.maximum(sim[qi, nbr], 1e-4)
            agg = w @ y_arr[nbr]
            rag_preds.append([node.vocab[int(c)] for c in rank(agg[None, :], top_k_out)[0]])
        m_rag = _eval_gen(rag_preds)

        pk = "acc@1" if task_type == "single_label" else "sample_f1"
        rec = {
            "n": tgt,
            "n_cards_evolving": len(stream.cards),
            "n_cards_frozen": len(frozen_cards),
            "pool_rem": len(stream.pool),
            "rsme_evolving": m_ev,
            "rsme_frozen_n0_cards": m_fr,
            "direct_ridge_yc": m_ry,
            "direct_ridge_dz": m_rz,
            "case_rag_5": m_rag,
            "skill_evolution_gain_pp": round(m_ev[pk] - m_fr[pk], 3),
        }
        out_rows.append(rec)
        print(
            f"  N={tgt:5d} (C={len(stream.cards):3d} vs C0={len(frozen_cards):2d}) | "
            f"RSME-Evol={m_ev[pk]:.2f} | RSME-FrozC0={m_fr[pk]:.2f} (EvolΔ={rec['skill_evolution_gain_pp']:+.2f}pp) | "
            f"RidgeY={m_ry[pk]:.2f} | RidgeZ={m_rz[pk]:.2f} | RAG5={m_rag[pk]:.2f}",
            flush=True,
        )
    return out_rows


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # --- Q1: Existing Sealed Logs ---
    q1_res = run_q1_existing_logs(norm)

    # --- Load Gancao-EMR 18K Train + Val 2K (zero-flush stream for Q2/Q3) ---
    iso_tr, iso_va, _ = engine.load_isolated_gancao(norm)
    iso_tr_ord, _ = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    g_tr_rows = [{"case_id": r["case_id"], "doctor_id": r["doctor_id"], "text": clean(r["text"]), "herbs": tuple(norm.normalize_list(r["herbs"])), "split": "train"} for r in iso_tr_ord]
    g_va_rows = [{"case_id": r["case_id"], "doctor_id": r["doctor_id"], "text": clean(r["text"]), "herbs": tuple(norm.normalize_list(r["herbs"])), "split": "val"} for r in iso_va]
    core40 = s2.core_herbs(g_tr_rows, threshold=0.40)

    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256, replay_block=512)
    st_g = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    st_g.advance_to(g_tr_rows, len(g_tr_rows), replay_counterfactual=False, flush=False)
    node_g = st_g.node_cache.build([r["text"] for r in g_va_rows])

    q2_q3_all: dict[str, Any] = {}
    q2_q3_all["gancao_val_2k"] = _run_q2_q3_for_benchmark(
        "Gancao-EMR (val 2K, N=18K)",
        node_g.train, node_g.q, node_g.y, node_g.z,
        st_g.state.cards, [int(p) for p in st_g.state.pool],
        [r["herbs"] for r in g_tr_rows], node_g.vocab, [r["herbs"] for r in g_va_rows],
        task_type="tcm", top_k=15, core_set=core40, svd_rank=256, exhaustive_n=300,
    )

    for bench in ("ddxplus", "eurlex"):
        spec = load_benchmark(bench, max_train=12000, n_zero_eval=1000, seed=SEED)
        tr_c, ev_c = spec["train"], spec["test"]
        cnt = Counter(l for c in tr_c for l in set(c.labels))
        cset = frozenset(l for l, ct in cnt.items() if ct / max(1, len(tr_c)) >= 0.20)
        st = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
        for c in tr_c:
            st.observe(c.text, c.labels, "train")
        nd = build_general_node(st, [c.text for c in ev_c])
        q2_q3_all[f"{bench}_1k"] = _run_q2_q3_for_benchmark(
            f"{bench.upper()} (1K, N=12K)",
            nd.train, nd.q, nd.y, nd.z,
            st.cards, [int(p) for p in st.pool],
            [c.labels for c in tr_c], nd.vocab, [c.labels for c in ev_c],
            task_type="multi_label", top_k=spec["target_k"], core_set=cset, svd_rank=min(256, len(nd.vocab)), exhaustive_n=300,
        )

    # --- Parallel Scaling Control ---
    scaling_parallel = {
        "gancao_val_2k": _run_parallel_scaling_tcm(g_tr_rows, g_va_rows, core40),
        "ddxplus_1k": _run_parallel_scaling_general("ddxplus"),
        "eurlex_1k": _run_parallel_scaling_general("eurlex"),
        "finer_1k": _run_parallel_scaling_general("finer"),
    }

    elapsed = round(time.time() - t0, 2)
    payload = {
        "elapsed_sec": elapsed,
        "q1_existing_logs": q1_res,
        "q2_q3_benchmarks": q2_q3_all,
        "parallel_scaling_control": scaling_parallel,
    }
    engine.atomic_write_json(OUT_DIR / "tier1_cpu_rebuttal.json", payload)

    # --- Render Crisp Publication-Ready Markdown Report ---
    lines = [
        "# Tier-1 Pure-CPU & Sealed-Log Rebuttal Diagnostics (v4.8, 0 LLM API calls)",
        "",
        f"> Elapsed: {elapsed}s. Strictly zero LLM calls, strictly prefix-only TF-IDF/IDF, zero hyperparameter sweeps on locked test splits.",
        "",
        "## Q1a: Locked Gancao-EMR 1,000-Case Blind Test (`S_stats_only_cards − A1_direct_ridge_llm`)",
        "",
        f"- **Resampling Unit**: {q1_res['q1a_locked_1k_stats_vs_a1']['resampling_unit']}.",
        "",
        "| Metric | `S_stats_only_cards` | `A1_direct_ridge_llm` | Δ (pp) | Case Bootstrap 95% CI (`p` / `p_holm`) | Doc-Stratified 95% CI (`p_holm`) | Doc Wins / 10 (Sign-Flip `p`) |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for k in KEYS:
        d = q1_res["q1a_locked_1k_stats_vs_a1"]["rx_S_stats_minus_A1"][k]
        bc = d["case_paired_bootstrap_5000"]
        bs = d["doctor_stratified_case_bootstrap_5000"]
        lines.append(
            f"| `{k}` | {d['S_stats_only_cards']:.2f} | {d['A1_direct_ridge_llm']:.2f} | {d['delta_pp']:+.2f} | "
            f"`[{bc['lo']:+.2f}, {bc['hi']:+.2f}]` (`{bc['p']:.4f}` / `{bc['p_holm']:.4f}`) | "
            f"`[{bs['lo']:+.2f}, {bs['hi']:+.2f}]` (`{bs['p_holm']:.4f}`) | "
            f"{d['doctor_level_wins_of_10']}/10 (`{d['doctor_level_sign_flip_p']:.4f}`) |"
        )
    lines += [
        "",
        "## Q1b: Existing 5-Card Editability Exact 2×2 Paired Contingency Tables & Two-Sided McNemar + Wilson 95% CI",
        "",
        "| Cohort | Comparison (`A vs B`) | `A` Wilson 95% CI | `B` Wilson 95% CI | Δ (pp) | 2×2 `(11, 10, 01, 00)` | Exact 2-Sided McNemar `p` |",
        "|---|---|---|---|---:|---|---:|",
    ]
    for cohort in ("positive_trigger", "negative_unmodified", "hard_negated", "c2_secondary_hit_neg"):
        wmap = q1_res["q1b_editability_5card_mcnemar"]["wilson_95ci_by_cohort"][cohort]
        mmap = q1_res["q1b_editability_5card_mcnemar"]["paired_mcnemar_2x2"][cohort]
        for a, b in (("RSME_edit_DS", "A1_local"), ("RSME_edit_DS", "A1_global"), ("RSME_edit_Kimi", "A1_local"), ("RSME_edit_Kimi", "A1_global")):
            wa, wb = wmap[a], wmap[b]
            m = mmap[f"{a}_vs_{b}"]
            t = m["table_2x2"]
            lines.append(
                f"| `{cohort}` (n={wa['n']}) | `{a} vs {b}` | {wa['k']}/{wa['n']}={wa['pct']:.1f}% `[{wa['lo']:.1f}, {wa['hi']:.1f}]` | "
                f"{wb['k']}/{wb['n']}={wb['pct']:.1f}% `[{wb['lo']:.1f}, {wb['hi']:.1f}]` | {m['delta_pp']:+.2f} | "
                f"`({t['n11_both_pass']}, {t['n10_a_pass_b_fail']}, {t['n01_a_fail_b_pass']}, {t['n00_both_fail']})` | **{m['mcnemar_exact_two_sided_p']:.4f}** |"
            )

    lines += [
        "",
        "## Q2: Block-CG Tight Tolerance Verification (`tol=1e-3, 35it` vs `tol=1e-6, 400it`) & Unpromoted Novelty Pool Label Audit",
        "",
        "- **Solver Residual Definition**: Normal-equation per-column relative residual $\\rho_j = \\|(X_{\\text{tr}}^\\top X_{\\text{tr}} + \\lambda I_D) P_{:,j} - B_{:,j}\\|_2 / \\|B_{:,j}\\|_2$, where $B = X_{\\text{tr}}^\\top (\\tilde{Z}_{\\text{tr}} V_r)$, directly recomputed post-solve.",
        "",
        "| Benchmark | 35-it True `p50 / max` $\\rho$ | Tight (`tol=1e-6`) Iters & True `max` $\\rho$ | $\\|P_{35}-P_{\\text{tight}}\\|_F/\\|P\\|_F$ | `c1` Agree (%) | `(c1,c2)` Agree (%) | `max|Δp1|` | Metric Δ (`35it − tight`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for bkey, bval in q2_q3_all.items():
        cg = bval["q2_block_cg"]
        rd = cg["default_35it_tol1e3"]["verified_true_normal_eq_residual"]
        rt = cg["tight_400it_tol1e6"]["verified_true_normal_eq_residual"]
        it_t = cg["tight_400it_tol1e6"]["telemetry"]["iters_used"]
        mdelta = ", ".join(f"{k}:{v:+.3f}" for k, v in cg["metric_delta_default_minus_tight"].items())
        lines.append(
            f"| `{bkey}` | `{rd['p50']:.5f} / {rd['max']:.5f}` | `{it_t}it / {rt['max']:.2e}` | `{cg['relative_frobenius_diff_P']:.5f}` | "
            f"**{cg['card_agreement_c1_pct']:.2f}** | **{cg['card_agreement_ordered_pair_pct']:.2f}** | `{cg['p1_weight_abs_diff_max']:.5f}` | `{mdelta}` |"
        )
    lines += [
        "",
        "### Q2b: Unpromoted Novelty Pool Label Frequency Distribution (Zero-Flush Final State)",
        "",
        "| Benchmark | Pool Cases (%) | Pool-Exclusive Labels (0 in Cards) | Rare `<1%` Share (Pool vs Cards) | Rare `<5%` Share (Pool vs Cards) | Tail `<20%` Share (Pool vs Cards) | Mean Corpus Freq (Pool vs Cards) | Labels/Case (Pool vs Cards) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bkey, bval in q2_q3_all.items():
        pa = bval["q2_novelty_pool_audit"]
        lines.append(
            f"| `{bkey}` | {pa['n_pool_cases']} ({pa['pool_case_pct']}%) | **{pa['n_pool_exclusive_labels']}** | "
            f"{pa['rare_lt1pct_share_pool']:.1f}% vs {pa['rare_lt1pct_share_promoted']:.1f}% | "
            f"{pa['rare_lt5pct_share_pool']:.1f}% vs {pa['rare_lt5pct_share_promoted']:.1f}% | "
            f"{pa['tail_lt20pct_share_pool']:.1f}% vs {pa['tail_lt20pct_share_promoted']:.1f}% | "
            f"{pa['mean_label_corpus_freq_pct_pool']:.1f}% vs {pa['mean_label_corpus_freq_pct_promoted']:.1f}% | "
            f"{pa['mean_labels_per_case_pool']:.2f} vs {pa['mean_labels_per_case_promoted']:.2f} |"
        )

    lines += [
        "",
        "## Q3: Identical 2-Card Budget / Identical Cards & Stage-1 Scores — DSR, QA-MMR & Exhaustive 2-Card NNLS Oracle",
        "",
    ]
    for bkey, bval in q2_q3_all.items():
        is_tcm = bkey.startswith("gancao")
        lines.append(f"### `{bkey}` — Full Evaluation Set")
        if is_tcm:
            lines.append("| Selector (Identical Centered Cards + Exact 2-Card NNLS) | `NC-F1@15` | `F1@15` | `P@5` | Orphan Tail Rescue (%) | Pair Raw Cos | Recon $R^2$ | ms/query |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for k, v in bval["q3_full_selectors"].items():
                m = v["metrics"]
                lines.append(f"| `{k}` | {m['nc_f1@15']:.2f} | {m['f1@15']:.2f} | {m['p@5']:.2f} | {v['orphan_tail_rescue_pct']:.1f} | {v['sel_pair_raw_cos']:.3f} | {v['mean_recon_r2']:.4f} | {v['ms_per_query']:.3f} |")
            lines.append(f"\n**`{bkey}` — Subset $n=300$ vs Exhaustive All-Pairs $\\binom{{C}}{{2}}$ 2-Card NNLS Upper Bound:**")
            lines.append("| Selector ($n=300$) | `NC-F1@15` | `F1@15` | `P@5` | Orphan Tail Rescue (%) | Recon $R^2$ | ms/query |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for k, v in bval["q3_subset300_vs_exhaustive_oracle"].items():
                m = v["metrics"]
                lines.append(f"| `{k}` | {m['nc_f1@15']:.2f} | {m['f1@15']:.2f} | {m['p@5']:.2f} | {v['orphan_tail_rescue_pct']:.1f} | {v['mean_recon_r2']:.4f} | {v['ms_per_query']:.3f} |")
        else:
            lines.append("| Selector (Identical Centered Cards + Exact 2-Card NNLS) | `Micro-F1` | `Sample-F1` | `Tail-F1` | Orphan Tail Rescue (%) | Pair Raw Cos | Recon $R^2$ | ms/query |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for k, v in bval["q3_full_selectors"].items():
                m = v["metrics"]
                lines.append(f"| `{k}` | {m['micro_f1']:.2f} | {m['sample_f1']:.2f} | {m['tail_f1']:.2f} | {v['orphan_tail_rescue_pct']:.1f} | {v['sel_pair_raw_cos']:.3f} | {v['mean_recon_r2']:.4f} | {v['ms_per_query']:.3f} |")
            lines.append(f"\n**`{bkey}` — Subset $n=300$ vs Exhaustive All-Pairs $\\binom{{C}}{{2}}$ 2-Card NNLS Upper Bound:**")
            lines.append("| Selector ($n=300$) | `Micro-F1` | `Sample-F1` | `Tail-F1` | Orphan Tail Rescue (%) | Recon $R^2$ | ms/query |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for k, v in bval["q3_subset300_vs_exhaustive_oracle"].items():
                m = v["metrics"]
                lines.append(f"| `{k}` | {m['micro_f1']:.2f} | {m['sample_f1']:.2f} | {m['tail_f1']:.2f} | {v['orphan_tail_rescue_pct']:.1f} | {v['mean_recon_r2']:.4f} | {v['ms_per_query']:.3f} |")
        lines.append("")

    lines += [
        "## Parallel Scaling Control: Evolving RSME $C(N)$ vs Frozen Initial Cards $C(N_0)$ vs Direct Supervised Ridge vs Case-RAG-5",
        "",
    ]
    for bkey, rows in scaling_parallel.items():
        lines.append(f"### `{bkey}`")
        if bkey.startswith("gancao"):
            lines.append("| $N$ | Cards $C(N)$ vs $C_0$ | **RSME Evolving** (`NC / F1 / P@5`) | Frozen $C_0$ + Refit Router (`NC / F1`) | Pure Skill-Evolution Δ (`NC / F1`) | Direct Ridge `Y_c` (`NC / F1`) | Direct Ridge `dZ` (`NC / F1`) | Case-RAG-5 (`NC / F1`) |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                ev, fr, ry, rz, rg = r["rsme_evolving"], r["rsme_frozen_n0_cards"], r["direct_ridge_yc"], r["direct_ridge_dz"], r["case_rag_5"]
                lines.append(
                    f"| {r['n']} | {r['n_cards_evolving']} vs {r['n_cards_frozen']} | **{ev['nc_f1@15']:.2f} / {ev['f1@15']:.2f} / {ev['p@5']:.2f}** | "
                    f"{fr['nc_f1@15']:.2f} / {fr['f1@15']:.2f} | **{r['skill_evolution_gain_nc_pp']:+.2f} / {r['skill_evolution_gain_f1_pp']:+.2f}pp** | "
                    f"{ry['nc_f1@15']:.2f} / {ry['f1@15']:.2f} | {rz['nc_f1@15']:.2f} / {rz['f1@15']:.2f} | {rg['nc_f1@15']:.2f} / {rg['f1@15']:.2f} |"
                )
        elif bkey.startswith("finer"):
            lines.append("| $N$ | Cards $C(N)$ vs $C_0$ | **RSME Evolving** (`Acc@1 / R@2`) | Frozen $C_0$ + Refit Router (`Acc@1`) | Pure Skill-Evolution Δ | Direct Ridge `Y_c` (`Acc@1`) | Direct Ridge `dZ` (`Acc@1`) | Case-RAG-5 (`Acc@1`) |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                ev, fr, ry, rz, rg = r["rsme_evolving"], r["rsme_frozen_n0_cards"], r["direct_ridge_yc"], r["direct_ridge_dz"], r["case_rag_5"]
                lines.append(
                    f"| {r['n']} | {r['n_cards_evolving']} vs {r['n_cards_frozen']} | **{ev['acc@1']:.2f} / {ev['recall@2']:.2f}** | "
                    f"{fr['acc@1']:.2f} | **{r['skill_evolution_gain_pp']:+.2f}pp** | {ry['acc@1']:.2f} | {rz['acc@1']:.2f} | {rg['acc@1']:.2f} |"
                )
        else:
            lines.append("| $N$ | Cards $C(N)$ vs $C_0$ | **RSME Evolving** (`SF1 / MF1 / Tail`) | Frozen $C_0$ + Refit Router (`SF1 / Tail`) | Pure Skill-Evolution Δ (`SF1`) | Direct Ridge `Y_c` (`SF1 / Tail`) | Direct Ridge `dZ` (`SF1 / Tail`) | Case-RAG-5 (`SF1 / Tail`) |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                ev, fr, ry, rz, rg = r["rsme_evolving"], r["rsme_frozen_n0_cards"], r["direct_ridge_yc"], r["direct_ridge_dz"], r["case_rag_5"]
                lines.append(
                    f"| {r['n']} | {r['n_cards_evolving']} vs {r['n_cards_frozen']} | **{ev['sample_f1']:.2f} / {ev['micro_f1']:.2f} / {ev['tail_f1']:.2f}** | "
                    f"{fr['sample_f1']:.2f} / {fr['tail_f1']:.2f} | **{r['skill_evolution_gain_pp']:+.2f}pp** | "
                    f"{ry['sample_f1']:.2f} / {ry['tail_f1']:.2f} | {rz['sample_f1']:.2f} / {rz['tail_f1']:.2f} | {rg['sample_f1']:.2f} / {rg['tail_f1']:.2f} |"
                )
        lines.append("")

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "tier1_cpu_rebuttal.md").write_text(md, encoding="utf-8")
    print(f"\n[TIER-1 CPU REBUTTAL DONE] Saved -> {OUT_DIR / 'tier1_cpu_rebuttal.md'}", flush=True)


if __name__ == "__main__":
    main()
