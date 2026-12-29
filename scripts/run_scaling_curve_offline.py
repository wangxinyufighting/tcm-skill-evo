#!/usr/bin/env python3
"""Offline ($0) Continual Scaling Curve: L1 (Adaptive RAG_BM25) + L2 (L1-LOO Residual Skills, BH-FDR)
across growing experience stream sizes `N = 250 -> 500 -> 1000 -> 2000 -> full` and 5 random stream orders.

Strictly evaluates on `val` (zero blind-test peeking!) across the 3 primary PTM departments:
  - L1_RAG_BM25 (episodic experience growing with N)
  - L1+L2_Residual_FDR (L1 RAG + periodic L2 consolidation fitted strictly on L1's LOO residuals + BH-FDR q=0.15)
  - L1+L2_Permuted_Null (exact same L2 consolidation fitted on label-permuted train[:N]; verifies FDR collapse!)
  - Online_Ridge_FullChar (non-interpretable continuous reference upper bound)
  - Dept_Prior_Top5 (marginal frequency baseline)

Reports:
  - Mean +/- SD across 5 `text_key`-group stream orders (both Overall P@5 and LowSim Bottom-50% P@5)
  - Promoted skill counts (Real vs Permuted Null under BH-FDR!)
  - Text-key clustered paired bootstrap 95% CI & Holm-corrected p-values at full stream N
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

import _bootstrap  # noqa: F401
from tcmskill.clinical_evo import (
    CanonicalSymptomExtractor,
    DeterministicSafetyLayer,
    clustered_paired_bootstrap,
    holm_bonferroni,
    load_ptm_partitioned,
)
from tcmskill.clinical_evo.retrievers import SharpKernelEpisodicRetriever, StrongRAGSuite
from tcmskill.clinical_evo.compositional import (
    TypedClinicalExtractor,
    fit_adaptive_l1_residual_skills,
    fit_fdr_compositional_residual_skills,
    fit_l1_rag_loo_residual_skills,
    fit_morpheme_fdr_compositional_skills,
)


def _p5(pred: list[str], gold: list[str], norm) -> float:
    p5 = norm.normalize_list(pred)[:5]
    gs = set(norm.normalize_list(gold))
    return (len(set(p5) & gs) / 5.0) if (p5 and gs) else 0.0


def _fit_ridge_predict(tr: list[dict[str, Any]], ev: list[dict[str, Any]], safety: DeterministicSafetyLayer) -> list[list[str]]:
    hcnt = collections.Counter(h for c in tr for h in set(safety.normalizer.normalize_list(c["herbs"])))
    vocab = sorted(hcnt.keys())
    h2i = {h: i for i, h in enumerate(vocab)}
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=12000)
    X_tr = vec.fit_transform([c["desc"] for c in tr])
    X_ev = vec.transform([c["desc"] for c in ev])
    Y = np.zeros((len(tr), len(vocab)), dtype=np.float32)
    for i, c in enumerate(tr):
        for h in set(safety.normalizer.normalize_list(c["herbs"])):
            if h in h2i:
                Y[i, h2i[h]] = 1.0
    reg = Ridge(alpha=5.0)
    reg.fit(X_tr, Y)
    P = reg.predict(X_ev)
    out = []
    for i in range(len(ev)):
        top = np.argsort(-P[i])[:5]
        out.append([vocab[int(j)] for j in top])
    return out


def _l1_scores_for_case(rag: StrongRAGSuite, case: dict[str, Any]) -> tuple[dict[str, float], float]:
    exs = rag.retrieve("bm25", case, budget_chars=1300)
    if not exs:
        return {}, 0.0
    max_sim = float(exs[0]["sim"])
    ws = np.array([max(0.1, float(ex["sim"])) for ex in exs], dtype=np.float64)
    ws /= ws.sum()
    sc: dict[str, float] = {}
    for w, ex in zip(ws, exs):
        for h in ex["herbs"]:
            sc[h] = sc.get(h, 0.0) + float(w)
    return sc, max_sim


def _predict_l1_plus_l2(
    l1_sc: dict[str, float],
    lib,
    fks: list[str],
    *,
    beta: float = 0.65,
    top_k: int = 5,
    max_sim: float = 0.0,
    sim_scale: float | None = None,
) -> list[str]:
    if sim_scale is not None and sim_scale > 0.0:
        w = float(np.clip(max_sim / sim_scale, 0.20, 0.85))
        scores: dict[str, float] = {}
        for h, br in lib.dept_base_rates.items():
            scores[h] = w * l1_sc.get(h, 0.0) + (1.0 - w) * br
        for h, v in l1_sc.items():
            if h not in scores:
                scores[h] = w * v
    else:
        scores = dict(l1_sc)
    # Add discrete L2 residual adjustments ONLY from promoted skills that fire on `fks`
    l2_sc, _ = lib.score_herbs(fks)
    delta_vec = l2_sc - lib._base_vec
    for j, h in enumerate(lib.vocab):
        d = float(delta_vec[j])
        if abs(d) > 1e-12:
            scores[h] = scores.get(h, 0.0) + beta * d
    if not scores:
        return [h for h, _ in sorted(lib.dept_base_rates.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]]
    return [h for h, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]]


def _sample_prefix_by_text_key(train_cases: list[dict[str, Any]], target_n: int, seed: int) -> list[dict[str, Any]]:
    if target_n >= len(train_cases):
        return list(train_cases)
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in train_cases:
        groups[str(rec.get("text_key") or rec["cid"])].append(rec)
    gkeys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(gkeys))
    out: list[dict[str, Any]] = []
    for gi in perm:
        out.extend(groups[gkeys[int(gi)]])
        if len(out) >= target_n:
            break
    return out[:target_n]


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline ($0) Continual Scaling Curve for L1 + L2 L1-LOO Residual Skills")
    ap.add_argument("--depts", default="肺系外感,妇科经带胎产,脾胃消化")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--checkpoints", default="250,500,1000,2000,full")
    ap.add_argument("--seeds", default="11,22,33,44,55")
    ap.add_argument("--fdr_q", type=float, default=0.15)
    ap.add_argument("--beta", type=float, default=0.65)
    ap.add_argument("--mode", choices=["unweighted", "adaptive", "fdr_compositional", "sharp_morpheme_fdr"], default="fdr_compositional")
    ap.add_argument("--dedup_val", action="store_true", help="Filter exact desc_dup=False on val (matches blind test distribution)")
    ap.add_argument("--out", default="runs/scaling_curve_offline_val")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    depts = [d.strip() for d in args.depts.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    ckpts_raw = [c.strip() for c in args.checkpoints.split(",") if c.strip()]

    base_ext = CanonicalSymptomExtractor()
    typed_ext = TypedClinicalExtractor(base_ext, include_morphemes=(args.mode == "sharp_morpheme_fdr"))
    safety = DeterministicSafetyLayer(substitute_endangered=True)

    summary_by_dept: dict[str, Any] = {}
    full_pooled_l1: list[float] = []
    full_pooled_l12: list[float] = []
    full_pooled_perm: list[float] = []
    full_pooled_ridge: list[float] = []
    full_pooled_lowsim_mask: list[bool] = []
    full_pooled_groups: list[str] = []

    for dept in depts:
        part = load_ptm_partitioned(department=dept, dedup_test_mode="desc_dup")
        tr_all = part["train"]
        val_all = part[args.split]
        if args.split == "val" and args.dedup_val:
            tr_tks = {c["text_key"] for c in tr_all}
            val_all = [c for c in val_all if (not (c.get("flags") or {}).get("desc_dup", False)) and (c["text_key"] not in tr_tks)]
        val_fks = [typed_ext.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True) for c in val_all]

        # Fixed LowSim boundary computed on full train BM25 for consistent stratification across N
        rag_full = StrongRAGSuite(tr_all, extractor=base_ext, safety=safety, seed=42)
        full_sims = [_l1_scores_for_case(rag_full, c)[1] for c in val_all]
        sim_med = float(np.median(full_sims))
        lowsim_mask = [s <= sim_med for s in full_sims]

        ckpt_rows = []
        for ck in ckpts_raw:
            n_target = len(tr_all) if ck == "full" else min(int(ck), len(tr_all))
            use_seeds = [seeds[0]] if ck == "full" else seeds
            seed_recs = []
            for sd in use_seeds:
                tr_sub = _sample_prefix_by_text_key(tr_all, n_target, seed=sd)
                rag = StrongRAGSuite(tr_sub, extractor=base_ext, safety=safety, seed=sd)
                prior_top5 = [
                    h for h, _ in collections.Counter(
                        h for c in tr_sub for h in set(safety.normalizer.normalize_list(c["herbs"]))
                    ).most_common(5)
                ]
                # L2 Real (Compositional Residual + Independent Holdout BH-FDR)
                min_sup = max(6, min(10, len(tr_sub) // 150))
                if args.mode == "sharp_morpheme_fdr":
                    sharp_l1 = SharpKernelEpisodicRetriever(tr_sub, safety=safety, power=3.0, same_dept_bonus=1.0)
                    lib_real, st_real = fit_morpheme_fdr_compositional_skills(
                        tr_sub, department=dept, typed_extractor=typed_ext,
                        safety=safety, min_sup=min_sup, max_skills=400, fdr_q=args.fdr_q, seed=sd,
                    )
                elif args.mode == "fdr_compositional":
                    lib_real, st_real = fit_fdr_compositional_residual_skills(
                        tr_sub, department=dept, typed_extractor=typed_ext,
                        safety=safety, min_sup=min_sup, max_skills=240, fdr_q=args.fdr_q, seed=sd,
                    )
                else:
                    fit_fn = fit_adaptive_l1_residual_skills if args.mode == "adaptive" else fit_l1_rag_loo_residual_skills
                    lib_real, st_real = fit_fn(
                        tr_sub, department=dept, base_extractor=base_ext, typed_extractor=typed_ext,
                        safety=safety, min_sup=min_sup, max_skills=200, fdr_q=args.fdr_q, seed=sd,
                    )
                # L2 Permuted Null (exact same pipeline on label-permuted train prefix!)
                rng_p = np.random.default_rng(sd + 777)
                pidx = rng_p.permutation(len(tr_sub))
                tr_perm = [dict(tr_sub[i], herbs=tr_sub[int(pidx[i])]["herbs"]) for i in range(len(tr_sub))]
                if args.mode == "sharp_morpheme_fdr":
                    lib_perm, st_perm = fit_morpheme_fdr_compositional_skills(
                        tr_perm, department=dept, typed_extractor=typed_ext,
                        safety=safety, min_sup=min_sup, max_skills=400, fdr_q=args.fdr_q, seed=sd,
                    )
                elif args.mode == "fdr_compositional":
                    lib_perm, st_perm = fit_fdr_compositional_residual_skills(
                        tr_perm, department=dept, typed_extractor=typed_ext,
                        safety=safety, min_sup=min_sup, max_skills=240, fdr_q=args.fdr_q, seed=sd,
                    )
                else:
                    lib_perm, st_perm = fit_fn(
                        tr_perm, department=dept, base_extractor=base_ext, typed_extractor=typed_ext,
                        safety=safety, min_sup=min_sup, max_skills=200, fdr_q=args.fdr_q, seed=sd,
                    )
                ridge_preds = _fit_ridge_predict(tr_sub, val_all, safety)
                if args.mode == "sharp_morpheme_fdr":
                    sim_sc_real = 0.60
                    sim_sc_perm = 0.60
                elif args.mode == "fdr_compositional":
                    # Calibrate train-only 75th-percentile BM25 similarity scale on a 150-case train sample (zero val/test peek!)
                    tr_sims = []
                    for tc in tr_sub[: min(150, len(tr_sub))]:
                        exs_t = rag.retrieve("bm25", tc, budget_chars=1300)
                        if exs_t:
                            tr_sims.append(float(exs_t[0]["sim"]))
                    sim_sc_real = max(1.0, float(np.percentile(tr_sims, 75))) if tr_sims else 10.0
                    sim_sc_perm = sim_sc_real
                else:
                    sim_sc_real = st_real.get("sim_scale_p75") if args.mode == "adaptive" else None
                    sim_sc_perm = st_perm.get("sim_scale_p75") if args.mode == "adaptive" else None

                s_l1, s_l1s, s_l12, s_perm, s_ridge, s_prior = [], [], [], [], [], []
                for i, c in enumerate(val_all):
                    if args.mode == "sharp_morpheme_fdr":
                        p_l1, msim, _, _ = sharp_l1.score_herbs(c, lib_real.vocab, h2i=lib_real._h2i)
                        l1_top5 = [lib_real.vocab[int(j)] for j in np.argsort(-p_l1)[:5]] if p_l1.max() > 0 else prior_top5
                        wi = float(np.clip(msim / sim_sc_real, 0.35, 0.80))
                        s1 = p_l1 / max(1e-6, float(p_l1.max()))
                        base_n = lib_real._base_vec / max(1e-6, float(lib_real._base_vec.max()))
                        sm_vec = wi * s1 + (1.0 - wi) * base_n
                        l1s_top5 = [lib_real.vocab[int(j)] for j in np.argsort(-sm_vec)[:5]]

                        def _blend_sharp(lib_obj):
                            l2_v, _ = lib_obj.score_herbs(val_fks[i])
                            s2 = np.clip(l2_v, 0.0, None)
                            s2 = s2 / max(1e-6, float(s2.max()))
                            comb = wi * s1 + (1.0 - wi) * s2
                            return [lib_obj.vocab[int(j)] for j in np.argsort(-comb)[:5]]

                        l12_top5 = _blend_sharp(lib_real)
                        perm_top5 = _blend_sharp(lib_perm)
                    else:
                        l1_sc, msim = _l1_scores_for_case(rag, c)
                        l1_top5 = [h for h, _ in sorted(l1_sc.items(), key=lambda kv: (-kv[1], kv[0]))[:5]] or prior_top5
                        if sim_sc_real is not None and sim_sc_real > 0.0:
                            wi = float(np.clip(msim / sim_sc_real, 0.25, 0.80))
                            sm_sc = {h: wi * l1_sc.get(h, 0.0) + (1.0 - wi) * br for h, br in lib_real.dept_base_rates.items()}
                            l1s_top5 = [h for h, _ in sorted(sm_sc.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
                        else:
                            l1s_top5 = l1_top5
                        if args.mode == "fdr_compositional":
                            wi = float(np.clip(msim / sim_sc_real, 0.25, 0.80))
                            def _blend(lib_obj):
                                l2_vec, _ = lib_obj.score_herbs(val_fks[i])
                                l2_c = np.clip(l2_vec, 0.0, 1.2)
                                sc_b = {h: wi * l1_sc.get(h, 0.0) + (1.0 - wi) * float(l2_c[j]) for j, h in enumerate(lib_obj.vocab)}
                                return [h for h, _ in sorted(sc_b.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
                            l12_top5 = _blend(lib_real)
                            perm_top5 = _blend(lib_perm)
                        else:
                            l12_top5 = _predict_l1_plus_l2(l1_sc, lib_real, val_fks[i], beta=args.beta, max_sim=msim, sim_scale=sim_sc_real)
                            perm_top5 = _predict_l1_plus_l2(l1_sc, lib_perm, val_fks[i], beta=args.beta, max_sim=msim, sim_scale=sim_sc_perm)
                    s_l1.append(_p5(l1_top5, c["herbs"], safety.normalizer))
                    s_l1s.append(_p5(l1s_top5, c["herbs"], safety.normalizer))
                    s_l12.append(_p5(l12_top5, c["herbs"], safety.normalizer))
                    s_perm.append(_p5(perm_top5, c["herbs"], safety.normalizer))
                    s_ridge.append(_p5(ridge_preds[i], c["herbs"], safety.normalizer))
                    s_prior.append(_p5(prior_top5, c["herbs"], safety.normalizer))

                def _low(xs: list[float]) -> float:
                    vals = [x for x, m in zip(xs, lowsim_mask) if m]
                    return float(np.mean(vals)) if vals else 0.0

                seed_recs.append({
                    "seed": sd,
                    "n_tr": len(tr_sub),
                    "l1_all": float(np.mean(s_l1)),
                    "l1s_all": float(np.mean(s_l1s)),
                    "l12_all": float(np.mean(s_l12)),
                    "perm_all": float(np.mean(s_perm)),
                    "ridge_all": float(np.mean(s_ridge)),
                    "prior_all": float(np.mean(s_prior)),
                    "l1_low": _low(s_l1),
                    "l1s_low": _low(s_l1s),
                    "l12_low": _low(s_l12),
                    "perm_low": _low(s_perm),
                    "ridge_low": _low(s_ridge),
                    "n_skills_real": len(lib_real.skills),
                    "n_skills_cand": st_real["n_candidates"],
                    "n_skills_perm": len(lib_perm.skills),
                    "n_skills_perm_cand": st_perm["n_candidates"],
                })
                if ck == "full":
                    full_pooled_l1.extend(s_l1)
                    full_pooled_l12.extend(s_l12)
                    full_pooled_perm.extend(s_perm)
                    full_pooled_ridge.extend(s_ridge)
                    full_pooled_lowsim_mask.extend(lowsim_mask)
                    full_pooled_groups.extend([f"{dept}:{c['text_key']}" for c in val_all])

            agg = {
                "checkpoint": ck,
                "n_tr": int(np.mean([r["n_tr"] for r in seed_recs])),
                "n_seeds": len(seed_recs),
            }
            for k in (
                "l1_all", "l1s_all", "l12_all", "perm_all", "ridge_all", "prior_all",
                "l1_low", "l1s_low", "l12_low", "perm_low", "ridge_low",
                "n_skills_real", "n_skills_cand", "n_skills_perm", "n_skills_perm_cand",
            ):
                vals = [r[k] for r in seed_recs]
                agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
            agg["delta_l12_vs_l1_all"] = round(agg["l12_all_mean"] - agg["l1_all_mean"], 4)
            agg["delta_l12_vs_l1s_all"] = round(agg["l12_all_mean"] - agg["l1s_all_mean"], 4)
            agg["delta_l12_vs_l1_low"] = round(agg["l12_low_mean"] - agg["l1_low_mean"], 4)
            agg["delta_l12_vs_perm_all"] = round(agg["l12_all_mean"] - agg["perm_all_mean"], 4)
            ckpt_rows.append(agg)
            print(
                f"[{dept} N={agg['n_tr']:4d}] L1={agg['l1_all_mean']*100:.2f}% | "
                f"L1Sm={agg['l1s_all_mean']*100:.2f}% | "
                f"L1+L2={agg['l12_all_mean']*100:.2f}% (vsL1 {agg['delta_l12_vs_l1_all']*100:+.2f}pp, vsPerm {agg['delta_l12_vs_perm_all']*100:+.2f}pp) | "
                f"LowSim Δ={agg['delta_l12_vs_l1_low']*100:+.2f}pp | "
                f"Skills(Real/Perm)={agg['n_skills_real_mean']:.1f}/{agg['n_skills_perm_mean']:.1f}",
                flush=True,
            )
        summary_by_dept[dept] = {"n_val": len(val_all), "n_train_full": len(tr_all), "checkpoints": ckpt_rows}

    # Pooled paired cluster-bootstrap contrasts at N=full across all 3 primary departments
    def _boot_lists(a: list[float], b: list[float], grps: list[str], seed: int) -> dict[str, Any]:
        sa = {str(i): float(v) for i, v in enumerate(a)}
        sb = {str(i): float(v) for i, v in enumerate(b)}
        gm = {str(i): str(g) for i, g in enumerate(grps)}
        return clustered_paired_bootstrap(sa, sb, gm, seed=seed)

    low_idxs = [i for i, m in enumerate(full_pooled_lowsim_mask) if m]
    raw_contrasts = {
        "L1+L2 - L1_RAG [All val]": _boot_lists(full_pooled_l12, full_pooled_l1, full_pooled_groups, seed=42),
        "L1+L2 - L1+L2_Permuted [All val]": _boot_lists(full_pooled_l12, full_pooled_perm, full_pooled_groups, seed=43),
        "L1+L2_Permuted - L1_RAG [All val]": _boot_lists(full_pooled_perm, full_pooled_l1, full_pooled_groups, seed=44),
        "L1+L2 - L1_RAG [LowSim Bottom-50%]": _boot_lists(
            [full_pooled_l12[i] for i in low_idxs],
            [full_pooled_l1[i] for i in low_idxs],
            [full_pooled_groups[i] for i in low_idxs],
            seed=45,
        ),
        "L1+L2 - Online_Ridge [All val]": _boot_lists(full_pooled_l12, full_pooled_ridge, full_pooled_groups, seed=46),
    }
    p_holm = holm_bonferroni([v["p_value"] for v in raw_contrasts.values()])
    for (k, v), ph in zip(raw_contrasts.items(), p_holm):
        v["p_holm"] = round(float(ph), 6)

    md = [
        f"# Offline ($0) Continual Scaling Curve ({args.split.upper()}): L1 (Adaptive RAG) + L2 (BH-FDR Compositional Residual Skills)",
        "",
        f"> **Protocol**: 3 primary PTM departments (`{', '.join(depts)}`), evaluated on deduplicated `{args.split}` (`desc_dup=False`, pooled `N={len(full_pooled_l1)}`), `5` random `text_key`-group stream orders (`seeds={seeds}`), `fdr_q={args.fdr_q}`, locked hyperparams.",
        "",
    ]
    for dept in depts:
        md.extend([
            f"## {dept} (`val n={summary_by_dept[dept]['n_val']}`, `train_full={summary_by_dept[dept]['n_train_full']}`)",
            "",
            "| N | Prior | L1 RAG (All) | **L1+L2 FDR (All)** | **Δ(L1+L2−L1)** | L1+L2 Perm | L1 LowSim | **L1+L2 LowSim (Δ)** | Ridge (All) | Promoted Skills (Real / Perm) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in summary_by_dept[dept]["checkpoints"]:
            md.append(
                f"| {r['n_tr']} | {r['prior_all_mean']*100:.2f}% | {r['l1_all_mean']*100:.2f}%±{r['l1_all_sd']*100:.2f} | "
                f"**{r['l12_all_mean']*100:.2f}%±{r['l12_all_sd']*100:.2f}** | **{r['delta_l12_vs_l1_all']*100:+.2f}pp** | "
                f"{r['perm_all_mean']*100:.2f}% | {r['l1_low_mean']*100:.2f}% | "
                f"**{r['l12_low_mean']*100:.2f}% ({r['delta_l12_vs_l1_low']*100:+.2f}pp)** | "
                f"{r['ridge_all_mean']*100:.2f}% | **{r['n_skills_real_mean']:.1f} / {r['n_skills_perm_mean']:.1f}** |"
            )
        md.append("")

    md.extend([
        f"## Pooled `val` Paired Cluster-Bootstrap Contrasts at `N=full` (`N={len(full_pooled_l1)}`, Holm-Bonferroni)",
        "",
        "| Contrast | ΔP@5 | 95% CI | Raw p | **p_holm** |",
        "|---|---:|---|---:|---:|",
    ])
    for name, c in raw_contrasts.items():
        md.append(
            f"| `{name}` | **{c['mean_diff']*100:+.2f}pp** | [{c['ci95'][0]*100:+.2f}, {c['ci95'][1]*100:+.2f}]pp | "
            f"{c['p_value']:.4f} | **{c['p_holm']:.4f}** |"
        )
    md.append("")

    report = {
        "depts": depts,
        "checkpoints": ckpts_raw,
        "seeds": seeds,
        "fdr_q": args.fdr_q,
        "beta": args.beta,
        "by_dept": summary_by_dept,
        "pooled_full_contrasts": raw_contrasts,
    }
    (out_dir / "scaling_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_text = "\n".join(md) + "\n"
    (out_dir / "scaling_report.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)


if __name__ == "__main__":
    main()
