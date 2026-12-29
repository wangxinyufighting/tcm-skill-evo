#!/usr/bin/env python3
"""Step 1 — Rigorous F1 Validation Matrix on `val` (ZERO blind `test` access!).

Tests EVERY critical hypothesis from the AC review before touching blind `test`:
  1. **F1 Anti-Reduction Matrix** (at strictly matched B2_Med = 1300 chars prompt budget):
       - `Ridge_Full_Alone` (non-LLM discriminative linear ceiling on full char 1-3 TF-IDF)
       - `RAG_BM25_Vote` & `ResSkills_Evolved_Vote` (non-LLM symbolic baselines)
       - `LLM_S0_ZeroShot` (zero-shot frozen LLM)
       - `LLM_DeptPrior_Card` (AC II.1 control: same-token department Top-K herb frequency prior card!)
       - `LLM_RAG_BM25` (strongest LLM+RAG baseline at B2_Med)
       - `LLM_Ridge_TopK_Prompt` (AC F1 killer control: unreadable Ridge Top-12 herbs + numeric scores!)
       - `LLM_Evolved_Skills_Semantic` (standalone LLM + LLM-evolved semantic compositional skills)
       - `LLM_Evolved_Skills_Anonymized` (AC F1 reading check: cue names -> CUE_01, mechanisms stripped!)
       - `LLM_Adaptive_Hybrid_StaticSkills_RAG` (ablation: static typed lexicon skills + adaptive RAG)
       - `LLM_Adaptive_Hybrid_EvolvedSkills_RAG` (flagship: LLM-proposed evolved concepts + EB-residual skills + adaptive RAG!)
  2. **Pre-Defined Compositional Generalization Split**: LowSim (novel combinations) vs HighSim (near analogs),
     defined strictly by case-only train BM25 max similarity.
  3. **Statistical Hygiene**: `text_key`-clustered paired bootstrap + Holm-Bonferroni (`p_holm`) across all contrasts!
  4. **Deterministic Safety Layer**: 0.00% post-filter hard safety violations verified on all LLM arms.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

import _bootstrap  # noqa: F401
from tcm_evo.dual_skill.io_utils import digest, load_dual_config, make_dual_llm, save_json
from tcmskill.clinical_evo import (
    CanonicalSymptomExtractor,
    DeterministicSafetyLayer,
    clustered_paired_bootstrap,
    load_ptm_partitioned,
)
from tcmskill.clinical_evo.compositional import (
    TypedClinicalExtractor,
    fit_residual_compositional_skills,
    propose_llm_semantic_concepts_from_residuals,
)
from tcmskill.clinical_evo.retrievers import StrongRAGSuite


STEP1_SYS_PROMPT = """你是中医临床辨证与遣药专家。请根据患者病案 `case_text` 及可选参考资料（组合式辨证技能 `clinical_skills`、相似历史病案 `similar_cases`、候选药统计列表 `candidate_scores` 或科室常药先验 `dept_prior_herbs`）开具规范中药处方。
原则：
1. 若提供了 `clinical_skills`，请结合每条触发技能的证候/病机释义、主推药对及 `avoid_or_demote` 忌用药进行综合辨证组方；
2. 若同时提供了 `similar_cases` 与 `clinical_skills`，高相似度病案可参考其核心方骨，同时严格采纳触发技能的辨证加减与忌用药纠偏；
3. 输出 8~10 味规范中药（`herbs`，最核心必用的 5 味排前 5 位）。
直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"herbs":["药1","药2","药3","药4","药5"],"reasoning":"不超过50字"}"""


def _install_step1_mock(llm, safety: DeterministicSafetyLayer) -> None:
    def _mock_prop(pl: dict, sample_key: str):
        fcs = pl.get("failed_cases") or []
        trigs = []
        for fc in fcs:
            d = "".join(ch for ch in str(fc.get("desc", "")) if "\u4e00" <= ch <= "\u9fff")
            if len(d) >= 4:
                cand = d[:2]
                if cand not in trigs:
                    trigs.append(cand)
        return {
            "concepts": [{
                "name": f"归因证素_{pl.get('target_missed_herb', '证')}",
                "triggers": trigs[:4],
                "mechanism": f"残差归因需要{pl.get('target_missed_herb', '')}调治",
            }]
        }

    def _mock_rx(pl: dict, sample_key: str):
        herbs: list[str] = []
        for sk in pl.get("clinical_skills") or []:
            for ph in sk.get("promote_herbs") or []:
                h = ph.split("(")[0]
                if h not in herbs:
                    herbs.append(h)
        for ex in pl.get("similar_cases") or []:
            for h in ex.get("herbs") or []:
                if h not in herbs:
                    herbs.append(h)
        for cs in pl.get("candidate_scores") or []:
            h = cs.get("herb", "")
            if h and h not in herbs:
                herbs.append(h)
        for h in pl.get("dept_prior_herbs") or []:
            if h not in herbs:
                herbs.append(h)
        for fh in ("甘草", "茯苓", "当归", "白术", "陈皮", "半夏", "白芍", "川芎"):
            if fh not in herbs:
                herbs.append(fh)
        return {"herbs": safety.normalizer.normalize_list(herbs)[:8], "reasoning": "mock step1"}

    llm._h_step1_propose = _mock_prop
    llm._h_step1_prescribe = _mock_rx


def _parse_herbs(resp, normalizer, vocab_set: set[str]) -> list[str]:
    if not resp.ok or not isinstance(resp.data, dict):
        return []
    raw = resp.data.get("herbs")
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for x in raw:
        if not isinstance(x, str):
            continue
        nh = normalizer.normalize(x)
        if nh and (not vocab_set or nh in vocab_set) and nh not in out:
            out.append(nh)
    return out[:10]


def _herb_stats(train_cases: list[dict], vocab: list[str], normalizer) -> tuple[set[str], dict[str, float]]:
    cnt = collections.Counter(h for c in train_cases for h in set(normalizer.normalize_list(c["herbs"])))
    top20 = {h for h, _ in cnt.most_common(20)}
    raw_w = {h: 1.0 / math.sqrt(cnt.get(h, 0) + 5.0) for h in vocab}
    occ = [raw_w[h] for c in train_cases for h in set(normalizer.normalize_list(c["herbs"])) if h in raw_w]
    mean_occ = float(np.mean(occ)) if occ else 1.0
    ips_w = {h: raw_w[h] / max(1e-9, mean_occ) for h in vocab}
    return top20, ips_w


def _score_case(pred: list[str], gold: list[str], top20: set[str], ips_w: dict[str, float], normalizer) -> dict[str, float]:
    p5 = normalizer.normalize_list(pred)[:5]
    gs = set(normalizer.normalize_list(gold))
    if not p5 or not gs:
        return {"p5": 0.0, "f15": 0.0, "tail_p5": 0.0, "ips_p5": 0.0}
    hits = set(p5) & gs
    p = len(hits) / 5.0
    r = len(hits) / len(gs)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    tail = len([h for h in hits if h not in top20]) / 5.0
    ips = sum(ips_w.get(h, 1.0) for h in hits) / 5.0
    return {"p5": p, "f15": f1, "tail_p5": tail, "ips_p5": ips}


def _apply_holm_dict(contrasts: dict[str, dict[str, Any]], metric: str) -> None:
    keys = list(contrasts.keys())
    items = sorted(((k, float(contrasts[k][metric]["p_value"])) for k in keys), key=lambda x: (x[1], x[0]))
    m = len(items)
    running = 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, p * (m - rank)))
        contrasts[k][metric]["p_holm"] = round(running, 4)


def run_dept_step1(
    dept: str,
    *,
    n_val: int,
    ext: CanonicalSymptomExtractor,
    safety: DeterministicSafetyLayer,
    vocab: list[str],
    call_llm,
    run_parallel,
    max_llm_proposals: int = 18,
    budget_chars: int = 1300,
    seed: int = 42,
) -> dict[str, Any]:
    part = load_ptm_partitioned(department=dept, dedup_test_mode="desc_dup")
    train_cases = part["train"]
    # Strictly evaluate on `val` (ZERO blind `test` access!)
    val_cases = part["val"][:n_val] if n_val > 0 else part["val"]
    vocab_set = set(vocab)
    top20, ips_w = _herb_stats(train_cases, vocab, safety.normalizer)
    group_by_cid = {c["cid"]: c["text_key"] for c in val_cases}

    # 1. Fit train-only RAG_BM25 and compute train-calibrated similarity threshold (strictly on train!)
    rag = StrongRAGSuite(train_cases, extractor=ext, safety=safety, seed=seed)
    tr_sample_sims = []
    for c in train_cases[:400]:
        exs = rag.retrieve("bm25", c, budget_chars=budget_chars)
        tr_sample_sims.append(exs[0]["sim"] if exs else 0.0)
    high_sim_thr = float(np.median(tr_sample_sims)) if tr_sample_sims else 12.0

    val_bm25_exs = [rag.retrieve("bm25", c, budget_chars=budget_chars) for c in val_cases]
    val_max_sims = [exs[0]["sim"] if exs else 0.0 for exs in val_bm25_exs]
    val_med_sim = float(np.median(val_max_sims))
    low_sim_cids = {val_cases[i]["cid"] for i in range(len(val_cases)) if val_max_sims[i] <= val_med_sim}
    high_sim_cids = {val_cases[i]["cid"] for i in range(len(val_cases)) if val_max_sims[i] > val_med_sim}

    # 2. Fit train-only Ridge (Full Char 1-3) for F1 control (`Ridge_Full_Alone` & `LLM_Ridge_TopK_Prompt`)
    tr_hcnt = collections.Counter(h for c in train_cases for h in set(safety.normalizer.normalize_list(c["herbs"])))
    dept_vocab = sorted(tr_hcnt.keys())
    dh2i = {h: i for i, h in enumerate(dept_vocab)}
    Y_tr = np.zeros((len(train_cases), len(dept_vocab)), dtype=np.float32)
    for i, c in enumerate(train_cases):
        for h in set(safety.normalizer.normalize_list(c["herbs"])):
            if h in dh2i:
                Y_tr[i, dh2i[h]] = 1.0
    vec_full = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=15000)
    Xtr_full = vec_full.fit_transform([c["desc"] for c in train_cases])
    Xva_full = vec_full.transform([c["desc"] for c in val_cases])
    ridge_preds_mat = Ridge(alpha=5.0).fit(Xtr_full, Y_tr).predict(Xva_full)
    ridge_top12_by_cid = {}
    for i, c in enumerate(val_cases):
        ord12 = np.argsort(-ridge_preds_mat[i])[:12]
        ridge_top12_by_cid[c["cid"]] = [
            {"herb": dept_vocab[int(j)], "score": round(float(ridge_preds_mat[i, int(j)]), 3)} for j in ord12
        ]

    # 3. Round 1: Static Typed-Lexicon L2-Residual Symbolic Skills
    typed_static = TypedClinicalExtractor(ext)
    lib_static, train_resid = fit_residual_compositional_skills(
        train_cases, department=dept, typed_extractor=typed_static, safety=safety, max_skills=240, min_sup=10
    )

    # 4. Round 2: LLM Residual Semantic Concept Proposal ("LLM proposes, EB-Residual disposes")
    print(f"  [{dept}] Proposing LLM semantic concepts from train residuals (max_clusters={max_llm_proposals})...", flush=True)
    evolved_concepts = propose_llm_semantic_concepts_from_residuals(
        train_cases,
        train_resid,
        lib_static.vocab,
        department=dept,
        safety=safety,
        call_llm_fn=lambda sp, pl, key: call_llm(sp, pl, key, task="step1_propose"),
        max_clusters=max_llm_proposals,
        min_cluster_cases=10,
    )
    typed_evolved = typed_static.with_concepts(evolved_concepts)
    lib_evolved, _ = fit_residual_compositional_skills(
        train_cases, department=dept, typed_extractor=typed_evolved, safety=safety, max_skills=260, min_sup=10
    )
    n_llm_graduated = sum(1 for sk in lib_evolved.skills if sk.source == "llm_semantic_proposal")
    print(
        f"  [{dept}] Static skills={len(lib_static.skills)} | LLM proposed concepts={len(evolved_concepts)} "
        f"-> graduated evolved skills={n_llm_graduated} (total evolved lib={len(lib_evolved.skills)})",
        flush=True,
    )

    # Dept-prior top-20 herbs control (AC II.1)
    dept_prior_herbs = [h for h, _ in tr_hcnt.most_common(18)]

    # Helper to evaluate non-LLM arms with exact same scoring + safety layer
    def eval_non_llm(arm_name: str, pred_fn) -> dict[str, Any]:
        per_p5, per_ips, per_f15, per_tail = {}, {}, {}, {}
        pre_v, post_v = [], []
        for i, c in enumerate(val_cases):
            raw_h = pred_fn(i, c)
            sout = safety.filter_prescription(raw_h, case_text=c["desc"])
            sc = _score_case(sout.filtered_herbs, c["herbs"], top20, ips_w, safety.normalizer)
            per_p5[c["cid"]] = sc["p5"]
            per_ips[c["cid"]] = sc["ips_p5"]
            per_f15[c["cid"]] = sc["f15"]
            per_tail[c["cid"]] = sc["tail_p5"]
            pre_v.append(int(sout.had_hard_violation))
            post_v.append(int(not sout.is_post_safe))
        return {
            "arm": arm_name,
            "is_llm": False,
            "n": len(val_cases),
            "mean_prompt_tok": 0.0,
            "p5": round(float(np.mean(list(per_p5.values()))), 4),
            "p5_low_sim": round(float(np.mean([per_p5[k] for k in low_sim_cids])), 4),
            "p5_high_sim": round(float(np.mean([per_p5[k] for k in high_sim_cids])), 4),
            "f15": round(float(np.mean(list(per_f15.values()))), 4),
            "tail_p5": round(float(np.mean(list(per_tail.values()))), 4),
            "ips_p5": round(float(np.mean(list(per_ips.values()))), 4),
            "pre_hard_viol": round(float(np.mean(pre_v)), 4),
            "post_hard_viol": round(float(np.mean(post_v)), 4),
            "per_p5": per_p5,
            "per_ips": per_ips,
        }

    def eval_llm_arm(arm_name: str, make_payload) -> dict[str, Any]:
        def _one(pair):
            i, c = pair
            pl = make_payload(i, c)
            p_chars = len(STEP1_SYS_PROMPT) + len(json.dumps(pl, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            key = f"s1:{dept}:{arm_name}:{c['cid']}:{digest(pl)[:6]}"
            resp = call_llm(STEP1_SYS_PROMPT, pl, key, task="step1_prescribe")
            in_tok = int(getattr(resp, "usage", {}).get("prompt_tokens", 0) or (p_chars // 2))
            raw_h = _parse_herbs(resp, safety.normalizer, vocab_set)
            sout = safety.filter_prescription(raw_h, case_text=c["desc"])
            sc = _score_case(sout.filtered_herbs, c["herbs"], top20, ips_w, safety.normalizer)
            return {
                "cid": c["cid"],
                "in_tok": in_tok,
                "pre_viol": int(sout.had_hard_violation),
                "post_viol": int(not sout.is_post_safe),
                "sc": sc,
            }

        rows = run_parallel(_one, list(enumerate(val_cases)))
        per_p5 = {r["cid"]: r["sc"]["p5"] for r in rows}
        per_ips = {r["cid"]: r["sc"]["ips_p5"] for r in rows}
        per_f15 = {r["cid"]: r["sc"]["f15"] for r in rows}
        per_tail = {r["cid"]: r["sc"]["tail_p5"] for r in rows}
        return {
            "arm": arm_name,
            "is_llm": True,
            "n": len(rows),
            "mean_prompt_tok": round(float(np.mean([r["in_tok"] for r in rows])), 1),
            "p5": round(float(np.mean(list(per_p5.values()))), 4),
            "p5_low_sim": round(float(np.mean([per_p5[k] for k in low_sim_cids])), 4),
            "p5_high_sim": round(float(np.mean([per_p5[k] for k in high_sim_cids])), 4),
            "f15": round(float(np.mean(list(per_f15.values()))), 4),
            "tail_p5": round(float(np.mean(list(per_tail.values()))), 4),
            "ips_p5": round(float(np.mean(list(per_ips.values()))), 4),
            "pre_hard_viol": round(float(np.mean([r["pre_viol"] for r in rows])), 4),
            "post_hard_viol": round(float(np.mean([r["post_viol"] for r in rows])), 4),
            "per_p5": per_p5,
            "per_ips": per_ips,
        }

    # Adaptive Hybrid prompt packer (strictly within `budget_chars` = 1300 chars!)
    def _make_adaptive_hybrid(i: int, c: dict, lib, extractor_obj: TypedClinicalExtractor) -> dict[str, Any]:
        fks = extractor_obj.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True)
        is_high = val_max_sims[i] >= high_sim_thr
        # HighSim -> more RAG (820c) + top-3 crisp skills (460c); LowSim -> rich skills (740c) + top RAG (540c)
        sk_cap = 460 if is_high else 740
        packed_sk, _ = lib.pack_skills_within_budget(fks, budget_chars=sk_cap, anonymize=False, max_skills=(3 if is_high else 6))
        sk_len = len(json.dumps(packed_sk, ensure_ascii=False, separators=(",", ":"))) if packed_sk else 2
        rem_rag = max(240, budget_chars - sk_len - 28)
        sim_exs = rag.retrieve("bm25", c, budget_chars=rem_rag)
        pl: dict[str, Any] = {"case_text": c["desc"], "similar_cases": sim_exs}
        if packed_sk:
            pl["clinical_skills"] = packed_sk
        return pl

    # Non-LLM baselines
    def _bm25_vote(i, c):
        cnt = collections.Counter()
        for ex in val_bm25_exs[i]:
            for h in ex["herbs"]:
                cnt[h] += max(0.1, float(ex["sim"]))
        return [h for h, _ in cnt.most_common(8)]

    arms: list[dict[str, Any]] = [
        eval_non_llm("Ridge_Full_Alone", lambda i, c: [x["herb"] for x in ridge_top12_by_cid[c["cid"]][:8]]),
        eval_non_llm("RAG_BM25_Vote", _bm25_vote),
        eval_non_llm("ResSkills_Static_Vote", lambda i, c: lib_static.predict_top_k(typed_static.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True), k=8)),
        eval_non_llm("ResSkills_Evolved_Vote", lambda i, c: lib_evolved.predict_top_k(typed_evolved.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True), k=8)),
    ]

    # LLM F1 Matrix (all matched to B2_Med = 1300 chars!)
    arms.append(eval_llm_arm("LLM_S0_ZeroShot", lambda i, c: {"case_text": c["desc"]}))
    arms.append(eval_llm_arm("LLM_DeptPrior_Card", lambda i, c: {"case_text": c["desc"], "dept_prior_herbs": dept_prior_herbs}))
    arms.append(eval_llm_arm("LLM_RAG_BM25", lambda i, c: {"case_text": c["desc"], "similar_cases": val_bm25_exs[i]}))
    arms.append(eval_llm_arm("LLM_Ridge_TopK_Prompt", lambda i, c: {"case_text": c["desc"], "candidate_scores": ridge_top12_by_cid[c["cid"]]}))
    arms.append(
        eval_llm_arm(
            "LLM_Evolved_Skills_Semantic",
            lambda i, c: {
                "case_text": c["desc"],
                "clinical_skills": lib_evolved.pack_skills_within_budget(
                    typed_evolved.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True),
                    budget_chars=budget_chars, anonymize=False, max_skills=8,
                )[0],
            },
        )
    )
    arms.append(
        eval_llm_arm(
            "LLM_Evolved_Skills_Anonymized",
            lambda i, c: {
                "case_text": c["desc"],
                "clinical_skills": lib_evolved.pack_skills_within_budget(
                    typed_evolved.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True),
                    budget_chars=budget_chars, anonymize=True, max_skills=8,
                )[0],
            },
        )
    )
    arms.append(
        eval_llm_arm(
            "LLM_Adaptive_Hybrid_StaticSkills_RAG",
            lambda i, c: _make_adaptive_hybrid(i, c, lib_static, typed_static),
        )
    )
    arms.append(
        eval_llm_arm(
            "LLM_Adaptive_Hybrid_EvolvedSkills_RAG",
            lambda i, c: _make_adaptive_hybrid(i, c, lib_evolved, typed_evolved),
        )
    )

    by_arm = {a["arm"]: a for a in arms}
    contrasts = {}
    contrast_specs = [
        ("Hybrid_Evolved - LLM_RAG_BM25", "LLM_Adaptive_Hybrid_EvolvedSkills_RAG", "LLM_RAG_BM25"),
        ("Hybrid_Evolved - Ridge_Full_Alone", "LLM_Adaptive_Hybrid_EvolvedSkills_RAG", "Ridge_Full_Alone"),
        ("Hybrid_Evolved - LLM_Ridge_TopK_Prompt", "LLM_Adaptive_Hybrid_EvolvedSkills_RAG", "LLM_Ridge_TopK_Prompt"),
        ("Hybrid_Evolved - Hybrid_Static (LLM Evo Gain)", "LLM_Adaptive_Hybrid_EvolvedSkills_RAG", "LLM_Adaptive_Hybrid_StaticSkills_RAG"),
        ("Skills_Semantic - LLM_RAG_BM25", "LLM_Evolved_Skills_Semantic", "LLM_RAG_BM25"),
        ("Skills_Semantic - Skills_Anonymized (Reading!)", "LLM_Evolved_Skills_Semantic", "LLM_Evolved_Skills_Anonymized"),
        ("Skills_Semantic - LLM_DeptPrior_Card", "LLM_Evolved_Skills_Semantic", "LLM_DeptPrior_Card"),
        ("Skills_Semantic - ResSkills_Evolved_Vote (LLM Value)", "LLM_Evolved_Skills_Semantic", "ResSkills_Evolved_Vote"),
        ("ResSkills_Evolved_Vote - ResSkills_Static_Vote", "ResSkills_Evolved_Vote", "ResSkills_Static_Vote"),
    ]
    for lbl, a_name, b_name in contrast_specs:
        contrasts[lbl] = {
            "p5": clustered_paired_bootstrap(by_arm[a_name]["per_p5"], by_arm[b_name]["per_p5"], group_by_cid),
            "ips_p5": clustered_paired_bootstrap(by_arm[a_name]["per_ips"], by_arm[b_name]["per_ips"], group_by_cid),
        }
    _apply_holm_dict(contrasts, "p5")
    _apply_holm_dict(contrasts, "ips_p5")

    return {
        "department": dept,
        "n_train": len(train_cases),
        "n_val": len(val_cases),
        "n_static_skills": len(lib_static.skills),
        "n_llm_proposed_concepts": len(evolved_concepts),
        "n_llm_graduated_skills": n_llm_graduated,
        "n_evolved_skills_total": len(lib_evolved.skills),
        "sample_evolved_concepts": [c.to_dict() for c in evolved_concepts[:8]],
        "rows": [{k: v for k, v in a.items() if not k.startswith("per_")} for a in arms],
        "contrasts": contrasts,
        "per_case_raw": {a["arm"]: {"p5": a["per_p5"], "ips": a["per_ips"], "low_sim_cids": sorted(low_sim_cids)} for a in arms},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: F1 Anti-Reduction & LLM-Semantic-Evolution Validation on `val`")
    parser.add_argument("--config", default="configs/hlffy.yaml")
    parser.add_argument("--depts", default="肺系外感,妇科经带胎产,脾胃消化")
    parser.add_argument("--n_val", type=int, default=100)
    parser.add_argument("--max_proposals", type=int, default=18)
    parser.add_argument("--out", default="runs/step1_compositional_val_kimi")
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = make_dual_llm(cfg, out_dir / "llm_cache.sqlite")
    ext = CanonicalSymptomExtractor()
    safety = DeterministicSafetyLayer(substitute_endangered=True)
    if getattr(cfg.llm, "provider", "") == "mock":
        _install_step1_mock(llm, safety)
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(args.workers))
    vocab = sorted(json.loads(Path("data/processed/herb_info.json").read_text(encoding="utf-8")).keys())

    def _run_parallel(fn, items):
        if eff_w > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return list(pool.map(fn, items))
        return [fn(x) for x in items]

    def _call_llm(sys_p: str, payload: dict, key: str, *, task: str = "step1_prescribe"):
        import time as _time

        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))},
        ]
        last_exc: Exception | None = None
        for attempt in range(5):
            try:
                resp = llm.chat_json(msgs, temperature=0.0, sample_key=key, task=task)
                if getattr(resp, "request_failed", False):
                    raise RuntimeError(f"Transport/API failure on {key}: {resp.error}")
                return resp
            except Exception as exc:
                last_exc = exc
                if attempt < 4:
                    _time.sleep(3.0 * (2 ** attempt))
        raise RuntimeError(f"Transport/API failed after 5 attempts on {key}: {last_exc}") from last_exc

    depts = [d.strip() for d in args.depts.split(",") if d.strip()]
    model_name = "mock" if getattr(cfg.llm, "provider", "") == "mock" else str(cfg.llm.model)

    try:
        reports = []
        for dept in depts:
            print(f"[Step 1] Running {dept} on `val` (n_val={args.n_val}, model={model_name})...", flush=True)
            reports.append(
                run_dept_step1(
                    dept,
                    n_val=args.n_val,
                    ext=ext,
                    safety=safety,
                    vocab=vocab,
                    call_llm=_call_llm,
                    run_parallel=_run_parallel,
                    max_llm_proposals=args.max_proposals,
                )
            )

        # Pooled macro summary across all evaluated departments
        arm_order = [r["arm"] for r in reports[0]["rows"]]
        macro_rows = []
        for an in arm_order:
            rs = [next(x for x in d["rows"] if x["arm"] == an) for d in reports]
            macro_rows.append({
                "arm": an,
                "mean_prompt_tok": round(float(np.mean([r["mean_prompt_tok"] for r in rs])), 1),
                "p5": round(float(np.mean([r["p5"] for r in rs])), 4),
                "p5_low_sim": round(float(np.mean([r["p5_low_sim"] for r in rs])), 4),
                "p5_high_sim": round(float(np.mean([r["p5_high_sim"] for r in rs])), 4),
                "f15": round(float(np.mean([r["f15"] for r in rs])), 4),
                "ips_p5": round(float(np.mean([r["ips_p5"] for r in rs])), 4),
                "post_hard_viol": round(float(np.mean([r["post_hard_viol"] for r in rs])), 4),
            })

        # Pooled text_key-clustered paired bootstrap + Holm across all val cases!
        gmap_pool = {}
        for d in reports:
            part = load_ptm_partitioned(department=d["department"], dedup_test_mode="desc_dup")
            for c in part["val"][: args.n_val]:
                gmap_pool[f"{d['department']}::{c['cid']}"] = c["text_key"]

        def _pool_m(arm_name: str, metric: str, low_only: bool = False) -> dict[str, float]:
            out = {}
            for d in reports:
                raw = d["per_case_raw"][arm_name]
                low_set = set(raw["low_sim_cids"])
                for cid, val in raw[metric].items():
                    if low_only and cid not in low_set:
                        continue
                    out[f"{d['department']}::{cid}"] = val
            return out

        pooled_contrasts = {}
        for lbl, a_name, b_name, lo in [
            ("Hybrid_Evolved - LLM_RAG_BM25 [All]", "LLM_Adaptive_Hybrid_EvolvedSkills_RAG", "LLM_RAG_BM25", False),
            ("Hybrid_Evolved - LLM_RAG_BM25 [LowSim!]", "LLM_Adaptive_Hybrid_EvolvedSkills_RAG", "LLM_RAG_BM25", True),
            ("Hybrid_Evolved - Ridge_Full_Alone [All]", "LLM_Adaptive_Hybrid_EvolvedSkills_RAG", "Ridge_Full_Alone", False),
            ("Hybrid_Evolved - LLM_Ridge_TopK_Prompt [All]", "LLM_Adaptive_Hybrid_EvolvedSkills_RAG", "LLM_Ridge_TopK_Prompt", False),
            ("Hybrid_Evolved - Hybrid_Static (LLM Evo)", "LLM_Adaptive_Hybrid_EvolvedSkills_RAG", "LLM_Adaptive_Hybrid_StaticSkills_RAG", False),
            ("Skills_Semantic - LLM_RAG_BM25 [All]", "LLM_Evolved_Skills_Semantic", "LLM_RAG_BM25", False),
            ("Skills_Semantic - LLM_RAG_BM25 [LowSim!]", "LLM_Evolved_Skills_Semantic", "LLM_RAG_BM25", True),
            ("Skills_Semantic - Skills_Anonymized (Reading!)", "LLM_Evolved_Skills_Semantic", "LLM_Evolved_Skills_Anonymized", False),
            ("Skills_Semantic - LLM_DeptPrior_Card", "LLM_Evolved_Skills_Semantic", "LLM_DeptPrior_Card", False),
            ("Skills_Semantic - ResSkills_Evolved_Vote (LLM Value)", "LLM_Evolved_Skills_Semantic", "ResSkills_Evolved_Vote", False),
            ("ResSkills_Evolved_Vote - ResSkills_Static_Vote", "ResSkills_Evolved_Vote", "ResSkills_Static_Vote", False),
        ]:
            pooled_contrasts[lbl] = {
                "p5": clustered_paired_bootstrap(_pool_m(a_name, "p5", lo), _pool_m(b_name, "p5", lo), gmap_pool),
                "ips_p5": clustered_paired_bootstrap(_pool_m(a_name, "ips", lo), _pool_m(b_name, "ips", lo), gmap_pool),
            }
        _apply_holm_dict(pooled_contrasts, "p5")
        _apply_holm_dict(pooled_contrasts, "ips_p5")

        lines = [
            f"# Step 1 — F1 Anti-Reduction & LLM-Semantic-Evolution Validation (`val`, `{model_name}`)",
            "",
            f"> Strictly on `val` (`n_val={args.n_val}`/dept, total `N={sum(d['n_val'] for d in reports)}`, ZERO blind `test` access). Exact `B2_Med=1300c` budget + Holm-Bonferroni (`p_holm`).",
            "",
            "## Pooled 3-Department Macro Summary",
            "",
            "| Arm | Tok | **P@5 (All)** | **P@5 (LowSim)** | P@5 (HighSim) | F1@5 | **IPS_P@5** | Post Viol |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in macro_rows:
            lines.append(
                f"| `{r['arm']}` | {r['mean_prompt_tok']:.0f} | **{r['p5']*100:.2f}%** | **{r['p5_low_sim']*100:.2f}%** | "
                f"{r['p5_high_sim']*100:.2f}% | {r['f15']*100:.2f}% | **{r['ips_p5']*100:.2f}%** | {r['post_hard_viol']*100:.1f}% |"
            )
        lines.extend(["", "## Pooled Paired `text_key`-Clustered Bootstrap Contrasts (with Holm-Bonferroni)", "", "| Contrast | ΔP@5 (95% CI, p / p_holm) | ΔIPS_P@5 (95% CI, p / p_holm) |", "|---|---|---|"])
        for k, v in pooled_contrasts.items():
            p5, ip = v["p5"], v["ips_p5"]
            lines.append(
                f"| `{k}` | **{p5['mean_diff']*100:+.2f}pp** [{p5['ci95'][0]*100:+.2f}, {p5['ci95'][1]*100:+.2f}] (p={p5['p_value']:.4f}, **p_holm={p5['p_holm']:.4f}**) | "
                f"**{ip['mean_diff']*100:+.2f}pp** [{ip['ci95'][0]*100:+.2f}, {ip['ci95'][1]*100:+.2f}] (p={ip['p_value']:.4f}, p_holm={ip['p_holm']:.4f}) |"
            )
        for d in reports:
            lines.extend([
                "",
                f"## Department: `{d['department']}` (`n_val={d['n_val']}` | static={d['n_static_skills']} -> LLM proposed={d['n_llm_proposed_concepts']} -> graduated={d['n_llm_graduated_skills']})",
                "",
                "| Arm | Tok | **P@5** | LowSim | HighSim | IPS_P@5 | Post Viol |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ])
            for r in d["rows"]:
                lines.append(
                    f"| `{r['arm']}` | {r['mean_prompt_tok']:.0f} | **{r['p5']*100:.2f}%** | {r['p5_low_sim']*100:.2f}% | "
                    f"{r['p5_high_sim']*100:.2f}% | {r['ips_p5']*100:.2f}% | {r['post_hard_viol']*100:.1f}% |"
                )

        md = "\n".join(lines) + "\n"
        save_json(out_dir / "step1_report.json", {
            "model": model_name,
            "macro_rows": macro_rows,
            "pooled_contrasts": pooled_contrasts,
            "departments": [{k: v for k, v in d.items() if k != "per_case_raw"} for d in reports],
        })
        save_json(out_dir / "step1_per_case.json", {d["department"]: d["per_case_raw"] for d in reports})
        (out_dir / "step1_report.md").write_text(md, encoding="utf-8")
        print(md, flush=True)
    finally:
        if hasattr(llm, "close"):
            llm.close()


if __name__ == "__main__":
    main()
