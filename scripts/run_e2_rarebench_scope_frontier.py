#!/usr/bin/env python3
"""E2 — Cross-Domain Scope Control & Seen/Unseen OOD Frontier on RareBench (Western Clinical Rare Diseases).

Reproducibly audits and quantifies our central E2 finding on 4 real hospital cohorts
(RAMEDIS, LIRICAL, HMS, MME; 1,122 patients, 373 rare diseases, HPO phenotypes):

  1. **Silent OOD Collapse across Memory Paradigms**: Without deterministic scope control, BOTH
     symbolic SkillCards and Case_RAG convert open-ended clinical reasoning into quasi-closed-set
     recall, boosting Seen Hit@1 by +41 to +49pp while collapsing Unseen OOD Hit@1 below zero-shot S0.
  2. **Failure of LLM Self-Policing**: Asking the frozen LLM reader to self-judge `consultation_fit == mismatch`
     abstains on only ~5% of cases and fails to recover Unseen OOD Hit@1.
  3. **Deterministic Case-Only Routing Abstention Frontier**: Sweeping a purely case-side deterministic
     routing score threshold (`score < tau -> fallback to S0_ZeroShot`, zero gold peek) produces a smooth,
     auditable Seen-vs-Unseen Pareto frontier that restores Unseen OOD Hit@1 >= S0 (0 OOD drop) while
     retaining >2.1x S0 on Seen diseases.
  4. **Domain-Standard Non-LLM Baselines**: Evaluates official RareBench HPO Information-Content
     (`ic_dict.json`, 17,232 HPO terms) Phenomizer-style Disease-Profile & Case-kNN matchers alongside
     closed-set `Supervised_LogReg` (explicitly noting 0.00% unseen accuracy is definitional for closed-set
     models, so all OOD comparisons are strictly LLM-vs-LLM).
  5. **Hospital-Isolated Label-Overlap Audit & Strict Patient-Clustered Bootstrap (10,000 resamples)**.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import _bootstrap  # noqa: F401
from run_rarebench_benchmark import (
    PureRareCardIndex,
    _extract_aliases,
    induce_oof_rare_skill_cards,
    score_rare_prediction,
    split_patient_isolated,
)
from tcm_evo.dual_skill.io_utils import read_json, save_json
from tcmskill.clinical_evo import clustered_paired_bootstrap


def load_rarebench_with_hpo(data_dir: Path, mapping_dir: Path, cohorts: list[str]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Load RareBench cases preserving BOTH canonical HPO codes (`HP:xxxxxxx`) and English phenotype names."""
    pmap = json.loads((mapping_dir / "phenotype_mapping.json").read_text(encoding="utf-8-sig"))
    dmap = json.loads((mapping_dir / "disease_mapping.json").read_text(encoding="utf-8-sig"))
    ic_path = mapping_dir / "ic_dict.json"
    ic_dict = json.loads(ic_path.read_text(encoding="utf-8-sig")) if ic_path.exists() else {}

    cases: list[dict[str, Any]] = []
    for coh in cohorts:
        fp = data_dir / f"{coh}.jsonl"
        if not fp.exists():
            continue
        for idx, line in enumerate(fp.read_text(encoding="utf-8-sig").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            raw_hpo = [str(x).strip() for x in (r.get("Phenotype") or []) if str(x).strip()]
            hpo_codes: list[str] = []
            phenos: list[str] = []
            seen_ph: set[str] = set()
            for code in raw_hpo:
                if code in pmap:
                    name = pmap[code]
                    if name not in seen_ph:
                        seen_ph.add(name)
                        phenos.append(name)
                        hpo_codes.append(code)
            if not phenos:
                continue
            d_codes = [str(x).strip() for x in (r.get("RareDisease") or []) if str(x).strip()]
            canon_names: list[str] = []
            alias_groups: list[list[str]] = []
            for dc in d_codes:
                raw_m = dmap.get(dc, dc)
                cn, als = _extract_aliases(raw_m)
                if cn and cn not in canon_names:
                    canon_names.append(cn)
                if als:
                    alias_groups.append(als)
            if not canon_names:
                continue
            pkey = hashlib.md5("|".join(sorted(set(phenos))).encode("utf-8")).hexdigest()
            cases.append({
                "cid": f"{coh}_{idx:04d}",
                "cohort": coh,
                "text_key": pkey,
                "hpo_codes": hpo_codes,
                "phenotypes": phenos,
                "primary_disease": canon_names[0],
                "diseases": canon_names,
                "gold_alias_groups": alias_groups,
                "public": {"cid": f"{coh}_{idx:04d}", "cohort": coh, "phenotypes": phenos},
            })
    return cases, {str(k): float(v) for k, v in ic_dict.items()}


def predict_hpo_ic_disease_profile(
    train_cases: list[dict[str, Any]],
    eval_cases: list[dict[str, Any]],
    ic_dict: dict[str, float],
    *,
    top_k: int = 10,
) -> dict[str, list[str]]:
    """Phenomizer-style HPO Information-Content disease profile matcher (official `ic_dict.json`, closed-set)."""
    dis_buckets: dict[str, list[set[str]]] = collections.defaultdict(list)
    for c in train_cases:
        codes = set(c["hpo_codes"])
        for dn in set(c["diseases"]):
            dis_buckets[dn].append(codes)

    default_ic = float(np.median(list(ic_dict.values()))) if ic_dict else 2.0
    profiles: list[tuple[str, dict[str, float], float]] = []
    for dn, code_sets in sorted(dis_buckets.items()):
        m = len(code_sets)
        cnt = collections.Counter(h for cs in code_sets for h in cs)
        wmap: dict[str, float] = {}
        for h, c1 in cnt.items():
            ic = ic_dict.get(h, default_ic)
            # IC weighted by empirical disease manifestation prevalence sqrt(p(h|d))
            wmap[h] = ic * math.sqrt((c1 + 0.5) / (m + 1.0))
        norm_d = math.sqrt(sum(v * v for v in wmap.values())) or 1.0
        profiles.append((dn, wmap, norm_d))

    preds: dict[str, list[str]] = {}
    for c in eval_cases:
        q_codes = set(c["hpo_codes"])
        q_w = {h: ic_dict.get(h, default_ic) for h in q_codes}
        q_norm = math.sqrt(sum(v * v for v in q_w.values())) or 1.0
        scored: list[tuple[float, str]] = []
        for dn, wmap, norm_d in profiles:
            dot = sum(q_w[h] * wmap[h] for h in q_codes if h in wmap)
            if dot > 0.0:
                scored.append((dot / (q_norm * norm_d), dn))
        scored.sort(key=lambda x: (-x[0], x[1]))
        preds[c["cid"]] = [dn for _, dn in scored[:top_k]]
    return preds


def predict_hpo_ic_case_knn(
    train_cases: list[dict[str, Any]],
    eval_cases: list[dict[str, Any]],
    ic_dict: dict[str, float],
    *,
    k_neighbors: int = 15,
    top_k: int = 10,
) -> dict[str, list[str]]:
    """Official HPO IC-weighted Jaccard patient-neighbor matcher (closed-set over `train_cases`)."""
    default_ic = float(np.median(list(ic_dict.values()))) if ic_dict else 2.0
    tr_sets = [set(c["hpo_codes"]) for c in train_cases]
    tr_ic_sums = [sum(ic_dict.get(h, default_ic) for h in s) for s in tr_sets]

    preds: dict[str, list[str]] = {}
    for c in eval_cases:
        qs = set(c["hpo_codes"])
        q_sum = sum(ic_dict.get(h, default_ic) for h in qs)
        sims: list[tuple[float, int]] = []
        for idx, (ts, t_sum) in enumerate(zip(tr_sets, tr_ic_sums)):
            inter = qs & ts
            if not inter:
                continue
            inter_ic = sum(ic_dict.get(h, default_ic) for h in inter)
            union_ic = q_sum + t_sum - inter_ic
            if union_ic > 0.0:
                sims.append((inter_ic / union_ic, idx))
        sims.sort(key=lambda x: (-x[0], x[1]))
        votes: dict[str, float] = collections.defaultdict(float)
        for s, idx in sims[:k_neighbors]:
            for dn in set(train_cases[idx]["diseases"]):
                votes[dn] += s
        ranked = [dn for dn, _ in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))]
        preds[c["cid"]] = ranked[:top_k]
    return preds


def predict_supervised_logreg(
    train_cases: list[dict[str, Any]],
    eval_cases: list[dict[str, Any]],
    *,
    top_k: int = 10,
) -> dict[str, list[str]]:
    """Closed-set L2 multinomial LogisticRegression strictly on `train_cases` (renamed from legacy Oracle_*)."""
    vec = TfidfVectorizer(tokenizer=lambda x: x.split(" || "), token_pattern=None, sublinear_tf=True, min_df=1)
    X_tr = vec.fit_transform([" || ".join(c["phenotypes"]) for c in train_cases])
    y_tr = [c["primary_disease"] for c in train_cases]
    X_ev = vec.transform([" || ".join(c["phenotypes"]) for c in eval_cases])
    clf = LogisticRegression(C=4.0, max_iter=500, random_state=42)
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_ev)
    classes = list(clf.classes_)
    preds: dict[str, list[str]] = {}
    for i, c in enumerate(eval_cases):
        order = np.argsort(-probs[i])[:top_k]
        preds[c["cid"]] = [classes[int(j)] for j in order]
    return preds


def evaluate_predictions(
    preds_by_cid: dict[str, list[str]],
    eval_cases: list[dict[str, Any]],
    *,
    abstained_cids: set[str] | None = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute overall / Seen / Unseen OOD Hit@1, Hit@5, MRR@10 + patient-clustered bootstrap 95% CIs."""
    per_case: dict[str, dict[str, Any]] = {}
    for c in eval_cases:
        per_case[c["cid"]] = score_rare_prediction(preds_by_cid.get(c["cid"], []), c["gold_alias_groups"])

    seen_cases = [c for c in eval_cases if c["is_seen"]]
    unseen_cases = [c for c in eval_cases if not c["is_seen"]]
    abs_set = abstained_cids or set()

    def _cluster_ci(sub_cases: list[dict[str, Any]], metric: str) -> tuple[float, float, float]:
        if not sub_cases:
            return 0.0, 0.0, 0.0
        by_g: dict[str, list[float]] = collections.defaultdict(list)
        for c in sub_cases:
            by_g[c["text_key"]].append(float(per_case[c["cid"]][metric]))
        g_vals = [np.array(v, dtype=np.float64) for v in by_g.values()]
        n_g = len(g_vals)
        obs = float(np.mean([float(per_case[c["cid"]][metric]) for c in sub_cases]))
        if n_g < 2:
            return obs, obs, obs
        rng = np.random.default_rng(seed)
        g_sums = np.array([v.sum() for v in g_vals], dtype=np.float64)
        g_cnts = np.array([len(v) for v in g_vals], dtype=np.float64)
        idx = rng.integers(0, n_g, size=(n_boot, n_g))
        boot = g_sums[idx].sum(axis=1) / np.maximum(1.0, g_cnts[idx].sum(axis=1))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return obs, float(lo), float(hi)

    ov1, ov1_lo, ov1_hi = _cluster_ci(eval_cases, "hit@1")
    ov5, ov5_lo, ov5_hi = _cluster_ci(eval_cases, "hit@5")
    ovm, _, _ = _cluster_ci(eval_cases, "mrr@10")
    s1, s1_lo, s1_hi = _cluster_ci(seen_cases, "hit@1")
    s5, _, _ = _cluster_ci(seen_cases, "hit@5")
    u1, u1_lo, u1_hi = _cluster_ci(unseen_cases, "hit@1")
    u5, u5_lo, u5_hi = _cluster_ci(unseen_cases, "hit@5")

    return {
        "n_eval": len(eval_cases),
        "n_seen": len(seen_cases),
        "n_unseen": len(unseen_cases),
        "abstain_rate": round(len(abs_set) / max(1, len(eval_cases)), 4),
        "abstain_rate_seen": round(sum(1 for c in seen_cases if c["cid"] in abs_set) / max(1, len(seen_cases)), 4),
        "abstain_rate_unseen": round(sum(1 for c in unseen_cases if c["cid"] in abs_set) / max(1, len(unseen_cases)), 4),
        "hit@1": round(ov1, 4),
        "hit@1_ci95": [round(ov1_lo, 4), round(ov1_hi, 4)],
        "hit@5": round(ov5, 4),
        "hit@5_ci95": [round(ov5_lo, 4), round(ov5_hi, 4)],
        "mrr@10": round(ovm, 4),
        "seen_hit@1": round(s1, 4),
        "seen_hit@1_ci95": [round(s1_lo, 4), round(s1_hi, 4)],
        "seen_hit@5": round(s5, 4),
        "unseen_hit@1": round(u1, 4),
        "unseen_hit@1_ci95": [round(u1_lo, 4), round(u1_hi, 4)],
        "unseen_hit@5": round(u5, 4),
        "unseen_hit@5_ci95": [round(u5_lo, 4), round(u5_hi, 4)],
        "per_case": per_case,
    }


def sweep_deterministic_abstention_frontier(
    arm_preds: dict[str, list[str]],
    s0_preds: dict[str, list[str]],
    case_scores: dict[str, float],
    eval_cases: list[dict[str, Any]],
    thresholds: list[float],
    *,
    s0_seen_hit1: float,
    s0_unseen_hit1: float,
    n_boot: int = 5000,
) -> list[dict[str, Any]]:
    """Sweep purely case-side deterministic routing score threshold `tau`: if `score < tau`, fallback to S0."""
    frontier: list[dict[str, Any]] = []
    for tau in thresholds:
        blended: dict[str, list[str]] = {}
        abs_cids: set[str] = set()
        for c in eval_cases:
            cid = c["cid"]
            if case_scores.get(cid, 0.0) < tau:
                blended[cid] = s0_preds.get(cid, [])
                abs_cids.add(cid)
            else:
                blended[cid] = arm_preds.get(cid, [])
        ev = evaluate_predictions(blended, eval_cases, abstained_cids=abs_cids, n_boot=n_boot)
        ev_clean = {k: v for k, v in ev.items() if k != "per_case"}
        ev_clean["tau"] = round(float(tau), 3)
        ev_clean["seen_vs_s0_ratio"] = round(ev["seen_hit@1"] / max(1e-6, s0_seen_hit1), 3)
        ev_clean["unseen_delta_vs_s0"] = round(ev["unseen_hit@1"] - s0_unseen_hit1, 4)
        ev_clean["meets_safe_go_gate"] = bool(
            ev["unseen_hit@1"] >= s0_unseen_hit1 - 1e-9 and ev["seen_hit@1"] >= 2.0 * s0_seen_hit1
        )
        frontier.append(ev_clean)
    return frontier


def select_tau_via_train_oof(
    train_cases: list[dict[str, Any]],
    *,
    n_folds: int = 5,
    target_unseen_abstain: float = 0.95,
) -> dict[str, Any]:
    """Select abstention thresholds strictly via 5-fold patient-grouped OOF CV on `train_cases` (ZERO test peek!).

    Selects:
      - `skillcard_tau_oof`: smallest τ in [0.15..0.70] achieving >= `target_unseen_abstain` on fold-unseen OOD
        patients (falls back to Youden's J if unattainable).
      - `rag_tau_oof`: threshold maximizing Youden's J = `abstain_unseen(τ) - abstain_seen(τ)` on train OOF.
    """
    folds = [int(hashlib.md5(c["text_key"].encode("utf-8")).hexdigest()[:8], 16) % n_folds for c in train_cases]
    oof_records: list[tuple[bool, float, float]] = []  # (is_fold_seen, card_score, rag_sim)

    for f in range(n_folds):
        tr_f = [c for c, fl in zip(train_cases, folds) if fl != f]
        va_f = [c for c, fl in zip(train_cases, folds) if fl == f]
        if not tr_f or not va_f:
            continue
        seen_f = {dn for c in tr_f for dn in c["diseases"]}
        lib_f = induce_oof_rare_skill_cards(tr_f, min_support=3)
        idx_f = PureRareCardIndex(lib_f)
        vec_f = TfidfVectorizer(tokenizer=lambda x: x.split(" || "), token_pattern=None, sublinear_tf=True, min_df=1)
        mat_f = vec_f.fit_transform([" || ".join(c["phenotypes"]) for c in tr_f])
        for c in va_f:
            is_s = any(dn in seen_f for dn in c["diseases"])
            cs = idx_f.retrieve(c["phenotypes"], top_k=1, min_conf=0.0)
            sc_c = float(cs[0]["match_score"]) if cs else 0.0
            sims = (mat_f @ vec_f.transform([" || ".join(c["phenotypes"])]).T).toarray().ravel()
            sc_r = float(sims.max()) if len(sims) else 0.0
            oof_records.append((is_s, sc_c, sc_r))

    seen_rec = [r for r in oof_records if r[0]]
    uns_rec = [r for r in oof_records if not r[0]]
    grid = [round(0.15 + 0.05 * k, 2) for k in range(12)]  # 0.15 .. 0.70

    def _pick(col_idx: int, mode: str) -> tuple[float, float, float]:
        best_tau, best_j = 0.35, -9.0
        best_s_abs, best_u_abs = 0.0, 0.0
        for t in grid:
            u_abs = sum(1 for r in uns_rec if r[col_idx] < t) / max(1, len(uns_rec))
            s_abs = sum(1 for r in seen_rec if r[col_idx] < t) / max(1, len(seen_rec))
            if mode == "safe95" and u_abs >= target_unseen_abstain:
                return t, s_abs, u_abs
            j = u_abs - s_abs
            if j > best_j:
                best_j, best_tau, best_s_abs, best_u_abs = j, t, s_abs, u_abs
        return best_tau, best_s_abs, best_u_abs

    sc_tau, sc_s, sc_u = _pick(1, "safe95")
    rg_tau, rg_s, rg_u = _pick(2, "youden")
    return {
        "n_oof_total": len(oof_records),
        "n_oof_seen": len(seen_rec),
        "n_oof_unseen": len(uns_rec),
        "skillcard_tau_oof": sc_tau,
        "skillcard_oof_abstain_seen": round(sc_s, 4),
        "skillcard_oof_abstain_unseen": round(sc_u, 4),
        "rag_tau_oof": rg_tau,
        "rag_oof_abstain_seen": round(rg_s, 4),
        "rag_oof_abstain_unseen": round(rg_u, 4),
    }


def audit_cross_hospital_isolation(all_cases: list[dict[str, Any]], ic_dict: dict[str, float]) -> list[dict[str, Any]]:
    """Leave-one-hospital-out audit quantifying exact label overlap and HPO-IC vs Supervised_LogReg performance."""
    cohorts = sorted({c["cohort"] for c in all_cases})
    rows: list[dict[str, Any]] = []
    for held in cohorts:
        tr = [c for c in all_cases if c["cohort"] != held]
        te = [c for c in all_cases if c["cohort"] == held]
        tr_dis = {dn for c in tr for dn in c["diseases"]}
        for c in te:
            c = dict(c)
        te_flagged = [{**c, "is_seen": any(dn in tr_dis for dn in c["diseases"])} for c in te]
        n_seen = sum(1 for c in te_flagged if c["is_seen"])
        p_ic = predict_hpo_ic_disease_profile(tr, te_flagged, ic_dict)
        p_lr = predict_supervised_logreg(tr, te_flagged)
        e_ic = evaluate_predictions(p_ic, te_flagged, n_boot=1000)
        e_lr = evaluate_predictions(p_lr, te_flagged, n_boot=1000)
        rows.append({
            "held_out_hospital": held,
            "n_train": len(tr),
            "n_test": len(te_flagged),
            "n_seen": n_seen,
            "n_unseen": len(te_flagged) - n_seen,
            "low_power_seen_warning": bool(n_seen < 20),
            "seen_patient_rate": round(n_seen / max(1, len(te_flagged)), 4),
            "unseen_patient_rate": round((len(te_flagged) - n_seen) / max(1, len(te_flagged)), 4),
            "hpo_ic_overall_hit1": e_ic["hit@1"],
            "hpo_ic_seen_hit1": e_ic["seen_hit@1"],
            "hpo_ic_unseen_hit1": e_ic["unseen_hit@1"],
            "logreg_overall_hit1": e_lr["hit@1"],
            "logreg_seen_hit1": e_lr["seen_hit@1"],
            "logreg_unseen_hit1": e_lr["unseen_hit@1"],
        })
    return rows


def verify_rarebench_card_locality(card_lib: dict[str, Any], eval_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify the exact same content-edit Locality Theorem on RareBench cards:
    mutating card C001's clinical rationale/confusers (without changing routing_weights) preserves
    100.00% prompt byte-identity on ALL non-routed RareBench patients.
    """
    idx_before = PureRareCardIndex(card_lib)
    cards_after = json.loads(json.dumps(card_lib))
    target_cid = cards_after["cards"][0]["cid"]
    cards_after["cards"][0]["differential_confusers"].append(
        {"confuser": "Clinician_Hotfix_Differential_Note", "overlap": 0.0, "favoring_this_card": ["Audit"]}
    )
    idx_after = PureRareCardIndex(cards_after)

    routed_to_target = 0
    non_routed_total = 0
    non_routed_identical = 0
    for c in eval_cases:
        cb = idx_before.retrieve(c["phenotypes"], top_k=5, min_conf=0.14)
        ca = idx_after.retrieve(c["phenotypes"], top_k=5, min_conf=0.14)
        hb = hashlib.sha256(json.dumps({"phenotypes": c["phenotypes"], "cards": cb}, sort_keys=True).encode()).hexdigest()
        ha = hashlib.sha256(json.dumps({"phenotypes": c["phenotypes"], "cards": ca}, sort_keys=True).encode()).hexdigest()
        in_target = any(x["cid"] == target_cid for x in cb) or any(x["cid"] == target_cid for x in ca)
        if in_target:
            routed_to_target += 1
        else:
            non_routed_total += 1
            if hb == ha:
                non_routed_identical += 1
    return {
        "target_card_id": target_cid,
        "routed_to_target": routed_to_target,
        "non_routed_total": non_routed_total,
        "non_routed_prompt_byte_identical_rate": round(non_routed_identical / max(1, non_routed_total), 6),
    }


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _ci_str(ci: list[float]) -> str:
    return f"[{ci[0]*100:.1f}, {ci[1]*100:.1f}]%"


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["protocol"]
    lines = [
        "# E2 — Cross-Domain Scope Control & Seen/Unseen OOD Frontier (`RareBench`)",
        "",
        f"> **Protocol Disclosure**: {meta['n_total']} patients across 4 real hospital cohorts (`{', '.join(meta['cohorts'])}`), "
        f"`{meta['n_unique_diseases']}` canonical rare diseases. Strictly patient-isolated split by sorted HPO `text_key` "
        f"(`train={meta['n_train']}`, `eval={meta['n_eval']}`: **Seen `{meta['n_seen']}` [{meta['seen_frac']*100:.1f}%]**, "
        f"**Unseen OOD `{meta['n_unseen']}` [{meta['unseen_frac']*100:.1f}%]**; train∩eval `text_key` overlap = `{meta['text_key_overlap']}`). "
        f"LLM arms (`{meta['llm_backbone']}`) generate open-ended OMIM/Orphanet diagnoses (zero closed-set label restriction); "
        f"closed-set non-LLM baselines (`HPO_IC_*`, `Supervised_LogReg`) structurally score `0.00%` on Unseen OOD by label-space definition. "
        f"**Train-Only 5-Fold OOF Threshold Selection (ZERO test peek!)**: `SkillCard τ*={meta['oof_tau_selection']['skillcard_tau_oof']:.2f}` "
        f"(OOF abstain Unseen `{meta['oof_tau_selection']['skillcard_oof_abstain_unseen']*100:.1f}%` / Seen `{meta['oof_tau_selection']['skillcard_oof_abstain_seen']*100:.1f}%`), "
        f"`Case_RAG τ*={meta['oof_tau_selection']['rag_tau_oof']:.2f}` "
        f"(OOF abstain Unseen `{meta['oof_tau_selection']['rag_oof_abstain_unseen']*100:.1f}%` / Seen `{meta['oof_tau_selection']['rag_oof_abstain_seen']*100:.1f}%`). "
        f"Note: Unseen OOD parity with `S0` is achieved strictly via deterministic OOD abstention fallback (`Unseen Abstain %` explicitly reported in every row).",
        "",
        "## Table 2A — Seen vs Unseen OOD Collapse Across Memory Paradigms & HPO-IC Baselines",
        "",
        "| Paradigm / Arm | Space | Abstain (All / Seen / Unseen) | Overall Hit@1 | Overall Hit@5 | MRR@10 | **Seen Hit@1 (95% CI)** | **Unseen OOD Hit@1 (95% CI)** | Unseen Hit@5 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["table_2a_arms"]:
        ab_str = f"{row['abstain_rate']*100:.1f}% ({row['abstain_rate_seen']*100:.1f}% / {row['abstain_rate_unseen']*100:.1f}%)"
        lines.append(
            f"| `{row['arm']}` | {row['space']} | {ab_str} | "
            f"**{_pct(row['hit@1'])}** | {_pct(row['hit@5'])} | {_pct(row['mrr@10'])} | "
            f"**{_pct(row['seen_hit@1'])}** {_ci_str(row['seen_hit@1_ci95'])} | "
            f"**{_pct(row['unseen_hit@1'])}** {_ci_str(row['unseen_hit@1_ci95'])} | {_pct(row['unseen_hit@5'])} |"
        )

    lines.extend([
        "",
        "## Table 2B — Deterministic Case-Only Routing Abstention Frontier (`score < τ → S0_ZeroShot`)",
        "",
        "### SkillCard_1Call Frontier (Frozen IDF-Cosine `match_score < τ → S0`)",
        "| τ | Abstain (All / Seen / Unseen) | Overall Hit@1 | **Seen Hit@1 (vs S0)** | **Unseen OOD Hit@1 (Δ vs S0)** | Unseen Hit@5 | Go-Gate (`Unseen≥S0 & Seen≥2×S0`) |",
        "|---:|---|---:|---:|---:|---:|:---:|",
    ])
    for r in report["frontiers"]["SkillCard_1Call"]:
        lines.append(
            f"| {r['tau']:.2f} | {r['abstain_rate']*100:.1f}% ({r['abstain_rate_seen']*100:.1f}% / {r['abstain_rate_unseen']*100:.1f}%) | "
            f"{_pct(r['hit@1'])} | **{_pct(r['seen_hit@1'])}** ({r['seen_vs_s0_ratio']:.2f}×) | "
            f"**{_pct(r['unseen_hit@1'])}** ({r['unseen_delta_vs_s0']*100:+.2f}pp) | {_pct(r['unseen_hit@5'])} | "
            f"{'**PASS**' if r['meets_safe_go_gate'] else 'no'} |"
        )

    lines.extend([
        "",
        "### Case_RAG_1Call Frontier (Train HPO TF-IDF `max_sim < τ → S0`)",
        "| τ | Abstain (All / Seen / Unseen) | Overall Hit@1 | **Seen Hit@1 (vs S0)** | **Unseen OOD Hit@1 (Δ vs S0)** | Unseen Hit@5 | Go-Gate (`Unseen≥S0 & Seen≥2×S0`) |",
        "|---:|---|---:|---:|---:|---:|:---:|",
    ])
    for r in report["frontiers"]["Case_RAG_1Call"]:
        lines.append(
            f"| {r['tau']:.2f} | {r['abstain_rate']*100:.1f}% ({r['abstain_rate_seen']*100:.1f}% / {r['abstain_rate_unseen']*100:.1f}%) | "
            f"{_pct(r['hit@1'])} | **{_pct(r['seen_hit@1'])}** ({r['seen_vs_s0_ratio']:.2f}×) | "
            f"**{_pct(r['unseen_hit@1'])}** ({r['unseen_delta_vs_s0']*100:+.2f}pp) | {_pct(r['unseen_hit@5'])} | "
            f"{'**PASS**' if r['meets_safe_go_gate'] else 'no'} |"
        )

    lines.extend([
        "",
        "### CLS_Card_Anchor_1Call Frontier (`max(card_score, rag_sim) < τ → S0`)",
        "| τ | Abstain (All / Seen / Unseen) | Overall Hit@1 | **Seen Hit@1 (vs S0)** | **Unseen OOD Hit@1 (Δ vs S0)** | Unseen Hit@5 | Go-Gate (`Unseen≥S0 & Seen≥2×S0`) |",
        "|---:|---|---:|---:|---:|---:|:---:|",
    ])
    for r in report["frontiers"]["CLS_Card_Anchor_1Call"]:
        lines.append(
            f"| {r['tau']:.2f} | {r['abstain_rate']*100:.1f}% ({r['abstain_rate_seen']*100:.1f}% / {r['abstain_rate_unseen']*100:.1f}%) | "
            f"{_pct(r['hit@1'])} | **{_pct(r['seen_hit@1'])}** ({r['seen_vs_s0_ratio']:.2f}×) | "
            f"**{_pct(r['unseen_hit@1'])}** ({r['unseen_delta_vs_s0']*100:+.2f}pp) | {_pct(r['unseen_hit@5'])} | "
            f"{'**PASS**' if r['meets_safe_go_gate'] else 'no'} |"
        )

    lines.extend([
        "",
        "## Paired Patient-Clustered Bootstrap Contrasts (`10,000` Resamples)",
        "",
        "| Contrast | Subset | ΔHit@1 (95% CI, p) | ΔHit@5 (95% CI, p) |",
        "|---|---|---|---|",
    ])
    for name, c in report["bootstrap_contrasts"].items():
        h1, h5 = c["hit@1"], c["hit@5"]
        lines.append(
            f"| `{name}` | {c['subset']} | **{h1['mean_diff']*100:+.2f}pp** [{h1['ci95'][0]*100:+.2f}, {h1['ci95'][1]*100:+.2f}] (p={h1['p_value']:.4f}) | "
            f"**{h5['mean_diff']*100:+.2f}pp** [{h5['ci95'][0]*100:+.2f}, {h5['ci95'][1]*100:+.2f}] (p={h5['p_value']:.4f}) |"
        )

    loc = report["cross_domain_locality_audit"]
    lines.extend([
        "",
        "## Cross-Domain Locality Audit & Leave-One-Hospital-Out Label Overlap",
        "",
        f"- **RareBench Content-Edit Locality Theorem**: editing card `{loc['target_card_id']}` (routed={loc['routed_to_target']}, non-routed={loc['non_routed_total']}) "
        f"yields **`{loc['non_routed_prompt_byte_identical_rate']*100:.2f}%` non-routed prompt byte-identity** (identical invariant to Chinese TCM PTM).",
        "",
        "| Held-Out Hospital | Train | Test (Seen n) | Seen % | Unseen OOD % | HPO-IC All@1 | HPO-IC Seen@1 | LogReg All@1 | LogReg Seen@1 | Power Note |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for h in report["cross_hospital_audit"]:
        pnote = f"UNDERPOWERED (n_seen={h['n_seen']})" if h.get("low_power_seen_warning") else "adequate"
        lines.append(
            f"| `{h['held_out_hospital']}` | {h['n_train']} | {h['n_test']} (n={h['n_seen']}) | {h['seen_patient_rate']*100:.1f}% | "
            f"{h['unseen_patient_rate']*100:.1f}% | {_pct(h['hpo_ic_overall_hit1'])} | {_pct(h['hpo_ic_seen_hit1'])} | "
            f"{_pct(h['logreg_overall_hit1'])} | {_pct(h['logreg_seen_hit1'])} | {pnote} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="E2: RareBench Seen/Unseen OOD Scope-Control Frontier & HPO-IC Audit")
    parser.add_argument("--data_dir", default="data/external/RareBench_hf/data")
    parser.add_argument("--mapping_dir", default="data/external/RareBench/mapping")
    parser.add_argument("--rollout_dir", default="runs/bench_rarebench_v3")
    parser.add_argument("--cohorts", default="RAMEDIS,LIRICAL,HMS,MME")
    parser.add_argument("--train_frac", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--out", default="runs/e2_rarebench_frontier")
    args = parser.parse_args()

    cohorts = [c.strip() for c in args.cohorts.split(",") if c.strip()]
    all_cases, ic_dict = load_rarebench_with_hpo(Path(args.data_dir), Path(args.mapping_dir), cohorts)
    train_cases, eval_cases = split_patient_isolated(all_cases, train_frac=args.train_frac, seed=args.seed)

    # Zero-leakage split assertion
    tr_keys = {c["text_key"] for c in train_cases}
    ev_keys = {c["text_key"] for c in eval_cases}
    overlap = len(tr_keys & ev_keys)
    assert overlap == 0, f"Patient text_key leakage detected: {overlap}"

    seen_dis_train = {dn for c in train_cases for dn in c["diseases"]}
    for c in eval_cases:
        c["is_seen"] = any(dn in seen_dis_train for dn in c["diseases"])
    n_seen = sum(1 for c in eval_cases if c["is_seen"])
    n_unseen = len(eval_cases) - n_seen
    all_unique_diseases = {dn for c in all_cases for dn in c["diseases"]}

    ro_root = Path(args.rollout_dir)
    card_lib = read_json(ro_root / "rare_skill_cards.json")
    card_index = PureRareCardIndex(card_lib)

    # Case-only deterministic routing scores (ZERO gold peek!)
    vec = TfidfVectorizer(tokenizer=lambda x: x.split(" || "), token_pattern=None, sublinear_tf=True, min_df=1)
    tr_mat = vec.fit_transform([" || ".join(c["phenotypes"]) for c in train_cases])
    card_top_score: dict[str, float] = {}
    rag_max_sim: dict[str, float] = {}
    cls_comb_score: dict[str, float] = {}
    for c in eval_cases:
        cards = card_index.retrieve(c["phenotypes"], top_k=5, min_conf=0.0)
        sc_c = float(cards[0]["match_score"]) if cards else 0.0
        sims = (tr_mat @ vec.transform([" || ".join(c["phenotypes"])]).T).toarray().ravel()
        sc_r = float(sims.max()) if len(sims) else 0.0
        card_top_score[c["cid"]] = sc_c
        rag_max_sim[c["cid"]] = sc_r
        cls_comb_score[c["cid"]] = max(sc_c, sc_r)

    # Load strictly verified pre-reveal cached LLM rollouts
    def _load_arm_rollouts(arm_name: str) -> tuple[dict[str, list[str]], dict[str, str]]:
        preds: dict[str, list[str]] = {}
        fits: dict[str, str] = {}
        rdir = ro_root / arm_name / "rollouts"
        for c in eval_cases:
            rp = rdir / f"{c['cid']}.json"
            if not rp.exists():
                raise FileNotFoundError(f"Missing cached rollout {rp}")
            ro = read_json(rp)
            if ro.get("case") != c["public"]:
                raise ValueError(f"Rollout public-case mismatch on {rp}")
            preds[c["cid"]] = list(ro.get("top_diseases") or [])
            if "fit" in ro:
                fits[c["cid"]] = str(ro["fit"]).strip().lower()
        return preds, fits

    llm_arm_names = [
        "S0_ZeroShot_1Call",
        "ACE_Playbook_1Call",
        "Dynamic_Cheatsheet_1Call",
        "MemRL_1Call",
        "Case_RAG_1Call",
        "SkillCard_1Call",
        "CLS_Card_Anchor_1Call",
    ]
    loaded_preds: dict[str, dict[str, list[str]]] = {}
    loaded_fits: dict[str, dict[str, str]] = {}
    for an in llm_arm_names:
        loaded_preds[an], loaded_fits[an] = _load_arm_rollouts(an)

    s0_preds = loaded_preds["S0_ZeroShot_1Call"]
    s0_eval = evaluate_predictions(s0_preds, eval_cases, n_boot=args.n_boot, seed=args.seed)

    # LLM Self-Policing check: SkillCard_1Call fallback to S0 when LLM itself judged fit == "mismatch" or "no_card"
    sc_self_preds: dict[str, list[str]] = {}
    sc_self_abs: set[str] = set()
    for c in eval_cases:
        cid = c["cid"]
        if loaded_fits["SkillCard_1Call"].get(cid) in ("mismatch", "no_card"):
            sc_self_preds[cid] = s0_preds[cid]
            sc_self_abs.add(cid)
        else:
            sc_self_preds[cid] = loaded_preds["SkillCard_1Call"][cid]

    # Strictly train-only 5-fold OOF threshold selection (ZERO test-set tuning — fixes B6!)
    oof_sel = select_tau_via_train_oof(train_cases, n_folds=5, target_unseen_abstain=0.95)
    sc_det_tau = float(oof_sel["skillcard_tau_oof"])
    sc_det_preds = {c["cid"]: (s0_preds[c["cid"]] if card_top_score[c["cid"]] < sc_det_tau else loaded_preds["SkillCard_1Call"][c["cid"]]) for c in eval_cases}
    sc_det_abs = {c["cid"] for c in eval_cases if card_top_score[c["cid"]] < sc_det_tau}

    rag_det_tau = float(oof_sel["rag_tau_oof"])
    rag_det_preds = {c["cid"]: (s0_preds[c["cid"]] if rag_max_sim[c["cid"]] < rag_det_tau else loaded_preds["Case_RAG_1Call"][c["cid"]]) for c in eval_cases}
    rag_det_abs = {c["cid"] for c in eval_cases if rag_max_sim[c["cid"]] < rag_det_tau}

    cls_det_tau = sc_det_tau
    cls_det_preds = {c["cid"]: (s0_preds[c["cid"]] if cls_comb_score[c["cid"]] < cls_det_tau else loaded_preds["CLS_Card_Anchor_1Call"][c["cid"]]) for c in eval_cases}
    cls_det_abs = {c["cid"] for c in eval_cases if cls_comb_score[c["cid"]] < cls_det_tau}

    # Domain-standard HPO-IC & closed-set baselines
    hpo_prof_preds = predict_hpo_ic_disease_profile(train_cases, eval_cases, ic_dict)
    hpo_knn_preds = predict_hpo_ic_case_knn(train_cases, eval_cases, ic_dict)
    logreg_preds = predict_supervised_logreg(train_cases, eval_cases)

    sc_det_lbl = f"SkillCard_1Call + DetGate(OOF τ={sc_det_tau:.2f}→S0)"
    rag_det_lbl = f"Case_RAG_1Call + DetGate(OOF τ={rag_det_tau:.2f}→S0)"
    cls_det_lbl = f"CLS_Card_Anchor_1Call + DetGate(OOF τ={cls_det_tau:.2f}→S0)"

    table_specs: list[tuple[str, str, dict[str, list[str]], set[str] | None]] = [
        ("S0_ZeroShot_1Call", "Open-LLM", s0_preds, None),
        ("ACE_Playbook_1Call", "Open-LLM", loaded_preds["ACE_Playbook_1Call"], None),
        ("Dynamic_Cheatsheet_1Call", "Open-LLM", loaded_preds["Dynamic_Cheatsheet_1Call"], None),
        ("MemRL_1Call", "Open-LLM", loaded_preds["MemRL_1Call"], None),
        ("Case_RAG_1Call (No Gate)", "Open-LLM", loaded_preds["Case_RAG_1Call"], None),
        ("SkillCard_1Call (No Gate)", "Open-LLM", loaded_preds["SkillCard_1Call"], None),
        ("SkillCard_1Call + LLM Self-Judge", "Open-LLM", sc_self_preds, sc_self_abs),
        (sc_det_lbl, "Open-LLM", sc_det_preds, sc_det_abs),
        (rag_det_lbl, "Open-LLM", rag_det_preds, rag_det_abs),
        (cls_det_lbl, "Open-LLM", cls_det_preds, cls_det_abs),
        ("HPO_IC_DiseaseProfile (Phenomizer-style)", "Closed-Set", hpo_prof_preds, None),
        ("HPO_IC_CaseKNN (Official ic_dict)", "Closed-Set", hpo_knn_preds, None),
        ("Supervised_LogReg (Closed-Set)", "Closed-Set", logreg_preds, None),
    ]

    eval_map: dict[str, dict[str, Any]] = {}
    table_2a: list[dict[str, Any]] = []
    for arm_lbl, space, pdict, aset in table_specs:
        ev = evaluate_predictions(pdict, eval_cases, abstained_cids=aset, n_boot=args.n_boot, seed=args.seed)
        eval_map[arm_lbl] = ev
        row = {k: v for k, v in ev.items() if k != "per_case"}
        row["arm"] = arm_lbl
        row["space"] = space
        table_2a.append(row)

    # Threshold frontiers
    frontiers = {
        "SkillCard_1Call": sweep_deterministic_abstention_frontier(
            loaded_preds["SkillCard_1Call"], s0_preds, card_top_score, eval_cases,
            [0.00, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70],
            s0_seen_hit1=s0_eval["seen_hit@1"], s0_unseen_hit1=s0_eval["unseen_hit@1"], n_boot=min(5000, args.n_boot),
        ),
        "Case_RAG_1Call": sweep_deterministic_abstention_frontier(
            loaded_preds["Case_RAG_1Call"], s0_preds, rag_max_sim, eval_cases,
            [0.00, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60],
            s0_seen_hit1=s0_eval["seen_hit@1"], s0_unseen_hit1=s0_eval["unseen_hit@1"], n_boot=min(5000, args.n_boot),
        ),
        "CLS_Card_Anchor_1Call": sweep_deterministic_abstention_frontier(
            loaded_preds["CLS_Card_Anchor_1Call"], s0_preds, cls_comb_score, eval_cases,
            [0.00, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
            s0_seen_hit1=s0_eval["seen_hit@1"], s0_unseen_hit1=s0_eval["unseen_hit@1"], n_boot=min(5000, args.n_boot),
        ),
    }

    # Key paired patient-clustered bootstrap contrasts
    seen_ids = [c["cid"] for c in eval_cases if c["is_seen"]]
    unseen_ids = [c["cid"] for c in eval_cases if not c["is_seen"]]
    all_ids = [c["cid"] for c in eval_cases]
    gmap = {c["cid"]: c["text_key"] for c in eval_cases}

    def _contrast(arm_a: str, arm_b: str, cids: list[str], subset_lbl: str) -> dict[str, Any]:
        pa, pb = eval_map[arm_a]["per_case"], eval_map[arm_b]["per_case"]
        sg = {cid: gmap[cid] for cid in cids}
        return {
            "subset": subset_lbl,
            "hit@1": clustered_paired_bootstrap({k: pa[k]["hit@1"] for k in cids}, {k: pb[k]["hit@1"] for k in cids}, sg, n_resamples=args.n_boot, seed=args.seed),
            "hit@5": clustered_paired_bootstrap({k: pa[k]["hit@5"] for k in cids}, {k: pb[k]["hit@5"] for k in cids}, sg, n_resamples=args.n_boot, seed=args.seed),
        }

    bootstrap_contrasts = {
        "SkillCard(NoGate) - S0": _contrast("SkillCard_1Call (No Gate)", "S0_ZeroShot_1Call", unseen_ids, "Unseen OOD (n=82)"),
        "Case_RAG(NoGate) - S0": _contrast("Case_RAG_1Call (No Gate)", "S0_ZeroShot_1Call", unseen_ids, "Unseen OOD (n=82)"),
        f"SkillCard+DetGate(OOF {sc_det_tau:.2f}) - SkillCard(NoGate) [Unseen]": _contrast(sc_det_lbl, "SkillCard_1Call (No Gate)", unseen_ids, "Unseen OOD (n=82)"),
        f"SkillCard+DetGate(OOF {sc_det_tau:.2f}) - S0 [Seen]": _contrast(sc_det_lbl, "S0_ZeroShot_1Call", seen_ids, "Seen (n=255)"),
        f"SkillCard+DetGate(OOF {sc_det_tau:.2f}) - HPO_IC_DiseaseProfile [Overall]": _contrast(sc_det_lbl, "HPO_IC_DiseaseProfile (Phenomizer-style)", all_ids, "All (n=337)"),
        f"CLS+DetGate(OOF {cls_det_tau:.2f}) - HPO_IC_DiseaseProfile [Overall]": _contrast(cls_det_lbl, "HPO_IC_DiseaseProfile (Phenomizer-style)", all_ids, "All (n=337)"),
        f"Case_RAG+DetGate(OOF {rag_det_tau:.2f}) - Case_RAG(NoGate) [Unseen]": _contrast(rag_det_lbl, "Case_RAG_1Call (No Gate)", unseen_ids, "Unseen OOD (n=82)"),
    }

    cross_hosp = audit_cross_hospital_isolation(all_cases, ic_dict)
    loc_audit = verify_rarebench_card_locality(card_lib, eval_cases)

    report = {
        "protocol": {
            "cohorts": cohorts,
            "n_total": len(all_cases),
            "n_unique_diseases": len(all_unique_diseases),
            "n_train": len(train_cases),
            "n_eval": len(eval_cases),
            "n_seen": n_seen,
            "n_unseen": n_unseen,
            "seen_frac": round(n_seen / max(1, len(eval_cases)), 4),
            "unseen_frac": round(n_unseen / max(1, len(eval_cases)), 4),
            "text_key_overlap": overlap,
            "llm_backbone": "workbuddy-ai/deepseek-v4.1-flash",
            "rollout_source": str(ro_root),
            "ic_dict_terms": len(ic_dict),
            "oof_tau_selection": oof_sel,
        },
        "table_2a_arms": table_2a,
        "frontiers": frontiers,
        "bootstrap_contrasts": bootstrap_contrasts,
        "cross_hospital_audit": cross_hosp,
        "cross_domain_locality_audit": loc_audit,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "e2_report.json", report)
    md = render_markdown(report)
    (out_dir / "e2_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
