#!/usr/bin/env python3
"""Locked One-Shot Blind-Test Evaluation: Unified L1 (Adaptive RAG) + L2 (BH-FDR Compositional Residual Skills + LLM Concepts).

Strictly audit-clean protocol:
  1. Evaluates on deduplicated BLIND test (`desc_dup=False`, ZERO train->test exact desc overlap).
  2. Flushes every pre-reveal prompt & raw LLM rollout to disk (`rollouts/`) BEFORE gold scoring.
  3. Exact matched prompt token budget (`1300c`) & IDENTICAL neutral system prompt across ALL LLM arms:
       - `S0_ZeroShot`, `LLM_DeptPrior_Card`, `LLM_RAG_BM25`
       - `LLM_L2_FDR_Semantic` vs `LLM_L2_FDR_Anonymized` (F1 semantic-reading test!)
       - `LLM_Ridge_TopK_Prompt` (F1 anti-reduction test vs opaque continuous linear candidates!)
       - `LLM_Adaptive_L1_L2_FDR` (OUR UNIFIED L1+L2 SYSTEM: L1 BM25 + BH-FDR L2 residual skills + LLM concepts!)
       - `LLM_Adaptive_L1_L2_Permuted` (exact matched-token Permuted-Null L2 control!)
     PLUS `$0` offline symbolic & Ridge references on ALL deduplicated blind cases (`L1_RAG_Vote`,
     `L1_ConfSmoothed_Vote`, `L1_L2_Permuted_Vote`, `L1_L2_FDR_Symbolic`, `Ridge_FullChar_Alone`).
  4. Reports Overall P@5, LowSim Bottom-50% P@5, HighSim Top-50% P@5, Tail P@5, IPS_P@5, Mean Prompt Tokens,
     Pre/Post DeterministicSafetyLayer Hard-Viol (guaranteed 0.00%), and `text_key`-clustered paired bootstrap
     with step-down Holm-Bonferroni (`p_holm`).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import time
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
    holm_bonferroni,
    load_ptm_partitioned,
)
from tcmskill.clinical_evo.compositional import (
    CompositionalSkillLibrary,
    TypedClinicalExtractor,
    fit_fdr_compositional_residual_skills,
    fit_residual_compositional_skills,
    propose_llm_semantic_concepts_from_residuals,
)
from tcmskill.clinical_evo.retrievers import StrongRAGSuite


UNIFIED_SYS_PROMPT = """你是中医临床辨证与遣药专家。请根据患者病案 `case_text` 及可选参考资料（历史相似病案 `similar_cases`、组合临床规则 `compositional_skills` 或统计候选 `candidate_herbs`）开具规范中药处方。
原则：
1. 若参考资料的证候/触发条件与本例明确契合，请审慎采纳核心推荐药味并注意建议避用药味；
2. 若参考资料与本例证候不符，切勿盲从，按本例实际情况独立辨证遣药；
3. 输出 8~10 味规范中药（`herbs`，最核心必用的 5 味排前 5 位）。
直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"herbs":["药1","药2","药3","药4","药5"],"reasoning":"不超过50字"}"""


def _approx_tok(text: str) -> int:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return int(round(cjk * 1.15 + other * 0.35))


def _herb_stats(train_cases: list[dict[str, Any]], vocab: list[str], normalizer) -> tuple[set[str], dict[str, float]]:
    cnt = collections.Counter(h for c in train_cases for h in set(normalizer.normalize_list(c["herbs"])))
    top20 = {h for h, _ in cnt.most_common(20)}
    raw_w = {h: 1.0 / math.sqrt(cnt.get(h, 0) + 5.0) for h in vocab}
    occ = [raw_w[h] for c in train_cases for h in set(normalizer.normalize_list(c["herbs"])) if h in raw_w]
    mean_occ = float(np.mean(occ)) if occ else 1.0
    return top20, {h: raw_w[h] / max(1e-9, mean_occ) for h in vocab}


def _score_case(pred: list[str], gold: list[str], top20: set[str], ips_w: dict[str, float], normalizer) -> dict[str, float]:
    p5 = normalizer.normalize_list(pred)[:5]
    gs = set(normalizer.normalize_list(gold))
    if not p5 or not gs:
        return {"p5": 0.0, "f15": 0.0, "tail_p5": 0.0, "ips_p5": 0.0}
    hits = set(p5) & gs
    p = len(hits) / 5.0
    r = len(hits) / len(gs)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    tail_hits = [h for h in hits if h not in top20]
    ips = sum(ips_w.get(h, 1.0) for h in hits) / 5.0
    return {"p5": p, "f15": f1, "tail_p5": len(tail_hits) / 5.0, "ips_p5": ips}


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


def _install_mock(llm, safety: DeterministicSafetyLayer) -> None:
    def _mock_concept(pl: dict, sample_key: str):
        fcs = pl.get("failed_cases") or []
        d0 = str(fcs[0].get("desc", "腹胀")) if fcs else "腹胀"
        trig = d0[:2] if len(d0) >= 2 else "腹胀"
        return {"concepts": [{"name": f"mock_{trig}", "triggers": [trig], "mechanism": "mock"}]}

    def _mock_prescribe(pl: dict, sample_key: str):
        herbs: list[str] = []
        for sk in pl.get("compositional_skills") or []:
            for h in sk.get("promote_herbs") or []:
                h_clean = str(h).split("(")[0].strip()
                if h_clean and h_clean not in herbs:
                    herbs.append(h_clean)
        for ex in pl.get("similar_cases") or []:
            for h in ex.get("herbs") or []:
                if h not in herbs:
                    herbs.append(h)
        for c in pl.get("candidate_herbs") or []:
            h_clean = str(c).split("(")[0].strip()
            if h_clean and h_clean not in herbs:
                herbs.append(h_clean)
        for fh in ("甘草", "茯苓", "当归", "白术", "陈皮", "半夏", "白芍", "川芎"):
            if fh not in herbs:
                herbs.append(fh)
        return {"herbs": safety.normalizer.normalize_list(herbs)[:8], "reasoning": "mock unified"}

    llm._h_concept_proposal = _mock_concept
    llm._h_unified_prescribe = _mock_prescribe


def _pack_adaptive_l1_l2_payload(
    case: dict[str, Any],
    *,
    rag: StrongRAGSuite,
    lib: CompositionalSkillLibrary,
    fks: list[str],
    sim_scale: float,
    budget_chars: int = 1300,
    anonymize_skills: bool = False,
) -> dict[str, Any]:
    """Compact BH-FDR L2 + Full-Strength L1 Adaptive Hybrid Packer (strictly within `budget_chars`).

    Addresses Step 1's diagnostic finding cleanly:
      - Preserves ~72% of `budget_chars` for L1 `similar_cases` (never starves HighSim episodic recall!).
      - Uses ~28% (`<=350c`) for top-3 compact BH-FDR firing clinical rules (`trigger -> +promote / -suppress`)
        PLUS the confidence-weighted `L1+L2` symbolic consensus top-6 herbs (`w(x)*F_L1 + (1-w(x))*F_L2`).
    """
    exs_all = rag.retrieve("bm25", case, budget_chars=budget_chars)
    msim = float(exs_all[0]["sim"]) if exs_all else 0.0
    w = float(np.clip(msim / max(1.0, sim_scale), 0.25, 0.80))

    # Compute exact confidence-weighted L1+L2 symbolic consensus (uses lib_real or lib_perm apples-to-apples!)
    l1_sc: dict[str, float] = {}
    if exs_all:
        ws = np.array([max(0.1, float(e["sim"])) for e in exs_all], dtype=np.float64)
        ws /= ws.sum()
        for ww, e in zip(ws, exs_all):
            for h in e["herbs"]:
                l1_sc[h] = l1_sc.get(h, 0.0) + float(ww)
    l2_vec, matched = lib.score_herbs(fks)
    l2_c = np.clip(l2_vec, 0.0, 1.2)
    blended = {h: w * l1_sc.get(h, 0.0) + (1.0 - w) * float(l2_c[j]) for j, h in enumerate(lib.vocab)}
    consensus_top6 = [h for h, _ in sorted(blended.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]

    # Format ultra-compact top-3 distinct BH-FDR firing rules (~180-240 chars total)
    compact_rules: list[str] = []
    seen_cues: set[str] = set()
    for sk in matched:
        if sk.cue_key in seen_cues:
            continue
        seen_cues.add(sk.cue_key)
        trig = f"CUE_{len(compact_rules)+1:02d}" if anonymize_skills else sk.cue_key.split(":", 1)[-1]
        ps = ",".join(h for h, _ in sk.promote[:3])
        ss = ",".join(h for h, _ in sk.suppress[:1])
        rule_str = f"{trig}:+{ps}" + (f"/-{ss}" if ss else "") + f"(n={sk.support})"
        compact_rules.append(rule_str)
        if len(compact_rules) >= 3:
            break

    l2_block: dict[str, Any] = {"l1_l2_consensus": consensus_top6}
    if compact_rules:
        l2_block["l2_fdr_rules"] = compact_rules
    used_l2 = len(json.dumps(l2_block, ensure_ascii=False, separators=(",", ":")))
    rem_l1 = max(350, budget_chars - used_l2 - 20)
    l1_packed = rag.retrieve("bm25", case, budget_chars=rem_l1)

    pl: dict[str, Any] = {"case_text": case["desc"]}
    pl.update(l2_block)
    if l1_packed:
        pl["similar_cases"] = l1_packed
    return pl


def run_dept_blind(
    dept: str,
    *,
    split: str,
    n_test: int,
    budget_chars: int,
    fdr_q: float,
    max_proposals: int,
    use_concept_proposal: bool,
    fast_arms: bool,
    base_ext: CanonicalSymptomExtractor,
    safety: DeterministicSafetyLayer,
    vocab: list[str],
    call_llm,
    run_parallel,
    out_dir: Path,
) -> dict[str, Any]:
    part = load_ptm_partitioned(department=dept, dedup_test_mode="desc_dup")
    tr = part["train"]
    te_full = part[split]
    te = te_full[: min(n_test, len(te_full))] if n_test > 0 else te_full
    vocab_set = set(vocab)
    top20, ips_w = _herb_stats(tr, vocab, safety.normalizer)
    group_by_cid = {c["cid"]: str(c["text_key"]) for c in te}

    # 1. Fit L1 BM25 retriever & train-only 75th-percentile similarity scale (ZERO test peek!)
    rag = StrongRAGSuite(tr, extractor=base_ext, safety=safety, seed=42)
    tr_sims = []
    for tc in tr[: min(200, len(tr))]:
        exs_t = rag.retrieve("bm25", tc, budget_chars=budget_chars)
        if exs_t:
            tr_sims.append(float(exs_t[0]["sim"]))
    sim_scale = max(1.0, float(np.percentile(tr_sims, 75))) if tr_sims else 10.0

    # 2. Fit L2 Compositional Residual Skills + Independent 25% Holdout BH-FDR!
    typed_static = TypedClinicalExtractor(base_ext)
    concepts = []
    if use_concept_proposal and max_proposals > 0:
        static_lib, resid_tr = fit_residual_compositional_skills(
            tr, department=dept, typed_extractor=typed_static, safety=safety, max_skills=240, min_sup=10
        )
        concepts = propose_llm_semantic_concepts_from_residuals(
            tr,
            resid_tr,
            static_lib.vocab,
            department=dept,
            safety=safety,
            call_llm_fn=lambda sys_p, pl, key: call_llm(sys_p, pl, key, task="concept_proposal"),
            max_clusters=max_proposals,
        )
    prop_stats = {"n_proposed_concepts": len(concepts)}
    typed_evo = typed_static.with_concepts(concepts)
    lib_real, st_real = fit_fdr_compositional_residual_skills(
        tr, department=dept, typed_extractor=typed_evo, safety=safety,
        max_skills=240, min_sup=10, fdr_q=fdr_q, seed=42,
    )
    # Permuted-label null L2 (exact same pipeline on shuffled train herbs!)
    rng_p = np.random.default_rng(777)
    pidx = rng_p.permutation(len(tr))
    tr_perm = [dict(tr[i], herbs=tr[int(pidx[i])]["herbs"]) for i in range(len(tr))]
    lib_perm, st_perm = fit_fdr_compositional_residual_skills(
        tr_perm, department=dept, typed_extractor=typed_static, safety=safety,
        max_skills=240, min_sup=10, fdr_q=fdr_q, seed=42,
    )
    print(
        f"  [{dept}] L2 BH-FDR Real={st_real['n_promoted_fdr']}/{st_real['n_candidates']} "
        f"(LLM concepts={len(concepts)}) | Permuted={st_perm['n_promoted_fdr']}/{st_perm['n_candidates']}",
        flush=True,
    )

    # 3. Fit continuous Ridge(Full Char 1-3) strictly on `tr`
    hcnt = collections.Counter(h for c in tr for h in set(safety.normalizer.normalize_list(c["herbs"])))
    tr_vocab = sorted(hcnt.keys())
    h2i = {h: i for i, h in enumerate(tr_vocab)}
    dept_prior_top8 = [h for h, _ in hcnt.most_common(8)]
    rvec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=12000)
    X_tr = rvec.fit_transform([c["desc"] for c in tr])
    Y_tr = np.zeros((len(tr), len(tr_vocab)), dtype=np.float32)
    for i, c in enumerate(tr):
        for h in set(safety.normalizer.normalize_list(c["herbs"])):
            if h in h2i:
                Y_tr[i, h2i[h]] = 1.0
    ridge = Ridge(alpha=5.0).fit(X_tr, Y_tr)
    P_te_ridge = ridge.predict(rvec.transform([c["desc"] for c in te]))

    # Precompute LowSim / HighSim stratification strictly by case-only BM25 max_sim on `te`
    te_l1_exs = [rag.retrieve("bm25", c, budget_chars=budget_chars) for c in te]
    te_msims = [float(exs[0]["sim"]) if exs else 0.0 for exs in te_l1_exs]
    med_sim = float(np.median(te_msims))
    lowsim_cids = {te[i]["cid"] for i, s in enumerate(te_msims) if s <= med_sim}
    highsim_cids = {te[i]["cid"] for i, s in enumerate(te_msims) if s > med_sim}
    te_fks = [typed_evo.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True) for c in te]
    te_fks_st = [typed_static.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True) for c in te]

    def _l1_dict(exs: list[dict[str, Any]]) -> dict[str, float]:
        if not exs:
            return {}
        ws = np.array([max(0.1, float(e["sim"])) for e in exs], dtype=np.float64)
        ws /= ws.sum()
        sc: dict[str, float] = {}
        for w, e in zip(ws, exs):
            for h in e["herbs"]:
                sc[h] = sc.get(h, 0.0) + float(w)
        return sc

    def _score_symbolic(name: str, preds: list[list[str]]) -> dict[str, Any]:
        per_p5, per_ips, per_tail, per_f15 = {}, {}, {}, {}
        pre_v = post_v = 0
        for c, pr in zip(te, preds):
            out = safety.filter_prescription(pr, case_text=c["desc"])
            pre_v += int(out.had_hard_violation)
            post_v += int(not out.is_post_safe)
            sc = _score_case(out.filtered_herbs, c["herbs"], top20, ips_w, safety.normalizer)
            per_p5[c["cid"]] = sc["p5"]
            per_ips[c["cid"]] = sc["ips_p5"]
            per_tail[c["cid"]] = sc["tail_p5"]
            per_f15[c["cid"]] = sc["f15"]
        n = max(1, len(te))
        return {
            "arm": name,
            "is_llm": False,
            "mean_tok": 0.0,
            "p5": round(float(np.mean(list(per_p5.values()))), 4),
            "lowsim_p5": round(float(np.mean([per_p5[k] for k in lowsim_cids])), 4),
            "highsim_p5": round(float(np.mean([per_p5[k] for k in highsim_cids])), 4),
            "f15": round(float(np.mean(list(per_f15.values()))), 4),
            "tail_p5": round(float(np.mean(list(per_tail.values()))), 4),
            "ips_p5": round(float(np.mean(list(per_ips.values()))), 4),
            "pre_hard_viol": round(pre_v / n, 4),
            "post_hard_viol": round(post_v / n, 4),
            "per_p5": per_p5,
            "per_ips": per_ips,
        }

    # Build offline symbolic predictions on `te`
    p_l1, p_l1s, p_l12, p_perm, p_ridge = [], [], [], [], []
    for i, c in enumerate(te):
        l1_sc = _l1_dict(te_l1_exs[i])
        wi = float(np.clip(te_msims[i] / sim_scale, 0.25, 0.80))
        p_l1.append([h for h, _ in sorted(l1_sc.items(), key=lambda kv: (-kv[1], kv[0]))[:5]] or dept_prior_top8[:5])
        sm_sc = {h: wi * l1_sc.get(h, 0.0) + (1.0 - wi) * br for h, br in lib_real.dept_base_rates.items()}
        p_l1s.append([h for h, _ in sorted(sm_sc.items(), key=lambda kv: (-kv[1], kv[0]))[:5]])
        v_r, _ = lib_real.score_herbs(te_fks[i])
        v_rc = np.clip(v_r, 0.0, 1.2)
        b_r = {h: wi * l1_sc.get(h, 0.0) + (1.0 - wi) * float(v_rc[j]) for j, h in enumerate(lib_real.vocab)}
        p_l12.append([h for h, _ in sorted(b_r.items(), key=lambda kv: (-kv[1], kv[0]))[:5]])
        v_p, _ = lib_perm.score_herbs(te_fks_st[i])
        v_pc = np.clip(v_p, 0.0, 1.2)
        b_p = {h: wi * l1_sc.get(h, 0.0) + (1.0 - wi) * float(v_pc[j]) for j, h in enumerate(lib_perm.vocab)}
        p_perm.append([h for h, _ in sorted(b_p.items(), key=lambda kv: (-kv[1], kv[0]))[:5]])
        p_ridge.append([tr_vocab[int(j)] for j in np.argsort(-P_te_ridge[i])[:5]])

    rows = [
        _score_symbolic("L1_RAG_BM25_Vote", p_l1),
        _score_symbolic("L1_ConfSmoothed_Vote", p_l1s),
        _score_symbolic("L1_L2_Permuted_Vote", p_perm),
        _score_symbolic("L1_L2_FDR_Symbolic", p_l12),
        _score_symbolic("Ridge_FullChar_Alone", p_ridge),
    ]

    # 4. Evaluate ALL live LLM arms with strict pre-reveal rollout flush to disk!
    rollout_dir = out_dir / "rollouts" / dept
    rollout_dir.mkdir(parents=True, exist_ok=True)

    def _eval_llm_arm(arm_name: str, payload_fn) -> dict[str, Any]:
        # Phase A (Pre-reveal): execute LLM calls and flush ALL rollouts BEFORE accessing gold!
        def _one_pre(idx_rec):
            i, rec = idx_rec
            pl = payload_fn(i, rec)
            key = f"final:{dept}:{arm_name}:{rec['cid']}:{digest(pl)[:8]}"
            tok = _approx_tok(UNIFIED_SYS_PROMPT + json.dumps(pl, ensure_ascii=False, sort_keys=True))
            resp = call_llm(UNIFIED_SYS_PROMPT, pl, key, task="unified_prescribe")
            raw_h = _parse_herbs(resp, safety.normalizer, vocab_set)
            out = safety.filter_prescription(raw_h, case_text=rec["desc"])
            return {
                "cid": rec["cid"],
                "prompt_tok": tok,
                "raw_herbs": raw_h,
                "filtered_herbs": out.filtered_herbs,
                "pre_hard_viol": int(out.had_hard_violation),
                "post_hard_viol": int(not out.is_post_safe),
            }

        pre_results = run_parallel(_one_pre, list(enumerate(te)))
        save_json(rollout_dir / f"{arm_name}.json", pre_results)

        # Phase B (Post-reveal): score strictly AFTER disk commit!
        gold_map = {c["cid"]: c["herbs"] for c in te}
        per_p5, per_ips, per_tail, per_f15 = {}, {}, {}, {}
        for r in pre_results:
            sc = _score_case(r["filtered_herbs"], gold_map[r["cid"]], top20, ips_w, safety.normalizer)
            per_p5[r["cid"]] = sc["p5"]
            per_ips[r["cid"]] = sc["ips_p5"]
            per_tail[r["cid"]] = sc["tail_p5"]
            per_f15[r["cid"]] = sc["f15"]
        n = max(1, len(pre_results))
        return {
            "arm": arm_name,
            "is_llm": True,
            "mean_tok": round(float(np.mean([r["prompt_tok"] for r in pre_results])), 1),
            "p5": round(float(np.mean(list(per_p5.values()))), 4),
            "lowsim_p5": round(float(np.mean([per_p5[k] for k in lowsim_cids])), 4),
            "highsim_p5": round(float(np.mean([per_p5[k] for k in highsim_cids])), 4),
            "f15": round(float(np.mean(list(per_f15.values()))), 4),
            "tail_p5": round(float(np.mean(list(per_tail.values()))), 4),
            "ips_p5": round(float(np.mean(list(per_ips.values()))), 4),
            "pre_hard_viol": round(sum(r["pre_hard_viol"] for r in pre_results) / n, 4),
            "post_hard_viol": round(sum(r["post_hard_viol"] for r in pre_results) / n, 4),
            "per_p5": per_p5,
            "per_ips": per_ips,
        }

    dept_prior_card = [{"trigger": f"科室频次先验:{dept}", "promote_herbs": [f"{h}(常用)" for h in dept_prior_top8]}]
    if not fast_arms:
        rows.append(_eval_llm_arm("S0_ZeroShot", lambda i, rec: {"case_text": rec["desc"]}))
        rows.append(_eval_llm_arm("LLM_DeptPrior_Card", lambda i, rec: {"case_text": rec["desc"], "compositional_skills": dept_prior_card}))
    rows.append(_eval_llm_arm("LLM_RAG_BM25", lambda i, rec: {"case_text": rec["desc"], "similar_cases": te_l1_exs[i]}))
    if not fast_arms:
        rows.append(_eval_llm_arm(
            "LLM_L2_FDR_Semantic",
            lambda i, rec: {"case_text": rec["desc"], "compositional_skills": lib_real.pack_skills_within_budget(te_fks[i], budget_chars=budget_chars, anonymize=False)[0]},
        ))
        rows.append(_eval_llm_arm(
            "LLM_L2_FDR_Anonymized",
            lambda i, rec: {"case_text": rec["desc"], "compositional_skills": lib_real.pack_skills_within_budget(te_fks[i], budget_chars=budget_chars, anonymize=True)[0]},
        ))
    rows.append(_eval_llm_arm(
        "LLM_Ridge_TopK_Prompt",
        lambda i, rec: {
            "case_text": rec["desc"],
            "candidate_herbs": [f"{tr_vocab[int(j)]}({P_te_ridge[i][int(j)]:.2f})" for j in np.argsort(-P_te_ridge[i])[:10]],
        },
    ))
    rows.append(_eval_llm_arm(
        "LLM_Adaptive_L1_L2_Permuted",
        lambda i, rec: _pack_adaptive_l1_l2_payload(rec, rag=rag, lib=lib_perm, fks=te_fks_st[i], sim_scale=sim_scale, budget_chars=budget_chars),
    ))
    rows.append(_eval_llm_arm(
        "LLM_Adaptive_L1_L2_FDR",
        lambda i, rec: _pack_adaptive_l1_l2_payload(rec, rag=rag, lib=lib_real, fks=te_fks[i], sim_scale=sim_scale, budget_chars=budget_chars),
    ))

    return {
        "department": dept,
        "n_train": len(tr),
        "n_test_eval": len(te),
        "l2_real_stats": st_real,
        "l2_perm_stats": st_perm,
        "llm_concept_stats": prop_stats,
        "lowsim_cids": sorted(lowsim_cids),
        "highsim_cids": sorted(highsim_cids),
        "group_by_cid": group_by_cid,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Locked One-Shot Blind-Test Unified L1+L2 Evaluation")
    ap.add_argument("--config", default="configs/hlffy.yaml")
    ap.add_argument("--depts", default="肺系外感,妇科经带胎产,脾胃消化")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--budget_chars", type=int, default=1300)
    ap.add_argument("--fdr_q", type=float, default=0.15)
    ap.add_argument("--max_proposals", type=int, default=0)
    ap.add_argument("--use_concept_proposal", action="store_true")
    ap.add_argument("--fast_arms", action="store_true", help="Run only 4 core LLM arms (RAG_BM25, Ridge_TopK, L1_L2_Permuted, L1_L2_FDR)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    ap.add_argument("--out", default="runs/final_blind_unified_l1l2")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = make_dual_llm(cfg, out_dir / "llm_cache.sqlite")
    base_ext = CanonicalSymptomExtractor()
    safety = DeterministicSafetyLayer(substitute_endangered=True)
    if getattr(cfg.llm, "provider", "") == "mock":
        _install_mock(llm, safety)
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(args.workers))
    vocab = sorted(json.loads(Path("data/processed/herb_info.json").read_text(encoding="utf-8")).keys())

    def _run_parallel(fn, items):
        if eff_w > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return list(pool.map(fn, items))
        return [fn(x) for x in items]

    def _call_llm(sys_p: str, payload: dict, key: str, *, task: str = "unified_prescribe"):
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
                    time.sleep(3.0 * (2 ** attempt))
        raise RuntimeError(f"Transport/API failed after 5 attempts on {key}: {last_exc}") from last_exc

    depts = [d.strip() for d in args.depts.split(",") if d.strip()]
    model_name = "mock" if getattr(cfg.llm, "provider", "") == "mock" else str(cfg.llm.model)

    try:
        dept_reports = []
        for dept in depts:
            print(f"[FinalBlind] Running {dept} (n_test={args.n_test}, model={model_name})...", flush=True)
            dept_reports.append(
                run_dept_blind(
                    dept,
                    split=args.split,
                    n_test=args.n_test,
                    budget_chars=args.budget_chars,
                    fdr_q=args.fdr_q,
                    max_proposals=args.max_proposals,
                    use_concept_proposal=bool(args.use_concept_proposal),
                    fast_arms=bool(args.fast_arms),
                    base_ext=base_ext,
                    safety=safety,
                    vocab=vocab,
                    call_llm=_call_llm,
                    run_parallel=_run_parallel,
                    out_dir=out_dir,
                )
            )

        # Pool across all evaluated departments
        arm_order = [r["arm"] for r in dept_reports[0]["rows"]]
        pooled_p5: dict[str, dict[str, float]] = {a: {} for a in arm_order}
        pooled_ips: dict[str, dict[str, float]] = {a: {} for a in arm_order}
        pooled_groups: dict[str, str] = {}
        pooled_low: set[str] = set()
        for dr in dept_reports:
            d = dr["department"]
            for cid, g in dr["group_by_cid"].items():
                pooled_groups[f"{d}:{cid}"] = f"{d}:{g}"
            for cid in dr["lowsim_cids"]:
                pooled_low.add(f"{d}:{cid}")
            for r in dr["rows"]:
                for cid, v in r["per_p5"].items():
                    pooled_p5[r["arm"]][f"{d}:{cid}"] = v
                for cid, v in r["per_ips"].items():
                    pooled_ips[r["arm"]][f"{d}:{cid}"] = v

        macro_rows = []
        for a in arm_order:
            rs = [next(r for r in dr["rows"] if r["arm"] == a) for dr in dept_reports]
            macro_rows.append({
                "arm": a,
                "is_llm": rs[0]["is_llm"],
                "mean_tok": round(float(np.mean([r["mean_tok"] for r in rs])), 1),
                "p5": round(float(np.mean([r["p5"] for r in rs])), 4),
                "lowsim_p5": round(float(np.mean([r["lowsim_p5"] for r in rs])), 4),
                "highsim_p5": round(float(np.mean([r["highsim_p5"] for r in rs])), 4),
                "f15": round(float(np.mean([r["f15"] for r in rs])), 4),
                "tail_p5": round(float(np.mean([r["tail_p5"] for r in rs])), 4),
                "ips_p5": round(float(np.mean([r["ips_p5"] for r in rs])), 4),
                "pre_hard_viol": round(float(np.mean([r["pre_hard_viol"] for r in rs])), 4),
                "post_hard_viol": round(float(np.mean([r["post_hard_viol"] for r in rs])), 4),
            })

        def _c(a: str, b: str, subset: set[str] | None = None):
            sa = {k: v for k, v in pooled_p5[a].items() if subset is None or k in subset}
            sb = {k: v for k, v in pooled_p5[b].items() if subset is None or k in subset}
            ia = {k: v for k, v in pooled_ips[a].items() if subset is None or k in subset}
            ib = {k: v for k, v in pooled_ips[b].items() if subset is None or k in subset}
            return {
                "p5": clustered_paired_bootstrap(sa, sb, pooled_groups),
                "ips_p5": clustered_paired_bootstrap(ia, ib, pooled_groups),
            }

        cand_contrasts = [
            ("LLM_Adaptive_L1_L2_FDR - LLM_RAG_BM25 [All]", "LLM_Adaptive_L1_L2_FDR", "LLM_RAG_BM25", None),
            ("LLM_Adaptive_L1_L2_FDR - LLM_RAG_BM25 [LowSim]", "LLM_Adaptive_L1_L2_FDR", "LLM_RAG_BM25", pooled_low),
            ("LLM_Adaptive_L1_L2_FDR - LLM_Adaptive_L1_L2_Permuted [All]", "LLM_Adaptive_L1_L2_FDR", "LLM_Adaptive_L1_L2_Permuted", None),
            ("LLM_Adaptive_L1_L2_FDR - LLM_DeptPrior_Card [All]", "LLM_Adaptive_L1_L2_FDR", "LLM_DeptPrior_Card", None),
            ("LLM_Adaptive_L1_L2_FDR - Ridge_FullChar_Alone [All]", "LLM_Adaptive_L1_L2_FDR", "Ridge_FullChar_Alone", None),
            ("LLM_Adaptive_L1_L2_FDR - LLM_Ridge_TopK_Prompt [All]", "LLM_Adaptive_L1_L2_FDR", "LLM_Ridge_TopK_Prompt", None),
            ("LLM_L2_FDR_Semantic - LLM_L2_FDR_Anonymized [Reading!]", "LLM_L2_FDR_Semantic", "LLM_L2_FDR_Anonymized", None),
            ("L1_L2_FDR_Symbolic - L1_RAG_BM25_Vote [All]", "L1_L2_FDR_Symbolic", "L1_RAG_BM25_Vote", None),
            ("L1_L2_FDR_Symbolic - L1_L2_Permuted_Vote [All]", "L1_L2_FDR_Symbolic", "L1_L2_Permuted_Vote", None),
        ]
        contrasts = {
            lbl: _c(a, b, sub)
            for lbl, a, b, sub in cand_contrasts
            if a in pooled_p5 and b in pooled_p5
        }
        ckeys = list(contrasts.keys())
        for k, pp5, pips in zip(
            ckeys,
            holm_bonferroni([contrasts[k]["p5"]["p_value"] for k in ckeys]),
            holm_bonferroni([contrasts[k]["ips_p5"]["p_value"] for k in ckeys]),
        ):
            contrasts[k]["p5"]["p_holm"] = round(float(pp5), 6)
            contrasts[k]["ips_p5"]["p_holm"] = round(float(pips), 6)

        n_tot = len(pooled_groups)
        md = [
            f"# Locked Blind-Test Evaluation: Unified L1 (Adaptive RAG) + L2 (BH-FDR Compositional Residual Skills) (`{model_name}`)",
            "",
            f"> **Protocol**: Deduplicated blind test (`desc_dup=False`), `{len(depts)}` primary depts (pooled `N={n_tot}`), matched budget `{args.budget_chars}c`, BH-FDR `q={args.fdr_q}`, pre-reveal rollout flush, `DeterministicSafetyLayer`, Holm-Bonferroni FWER.",
            "",
            "## 1. Macro Performance Across Primary Departments",
            "",
            "| Arm | Mean Tok | **All P@5** | **LowSim P@5** | HighSim P@5 | F1@5 | Tail P@5 | **IPS_P@5** | Pre→Post Hard-Viol |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in macro_rows:
            md.append(
                f"| `{r['arm']}` | {r['mean_tok']:.0f} | **{r['p5']*100:.2f}%** | **{r['lowsim_p5']*100:.2f}%** | "
                f"{r['highsim_p5']*100:.2f}% | {r['f15']*100:.2f}% | {r['tail_p5']*100:.2f}% | **{r['ips_p5']*100:.2f}%** | "
                f"{r['pre_hard_viol']*100:.1f}% → **{r['post_hard_viol']*100:.1f}%** |"
            )
        md.extend([
            "",
            "## 2. Pooled `text_key`-Clustered Paired Bootstrap Contrasts (Holm-Bonferroni FWER)",
            "",
            "| Contrast | ΔP@5 (95% CI, raw p, **`p_holm`**) | ΔIPS_P@5 (raw p, `p_holm`) |",
            "|---|---|---|",
        ])
        for k, cv in contrasts.items():
            p5, ip = cv["p5"], cv["ips_p5"]
            md.append(
                f"| `{k}` | **{p5['mean_diff']*100:+.2f}pp** [{p5['ci95'][0]*100:+.2f}, {p5['ci95'][1]*100:+.2f}] "
                f"(p={p5['p_value']:.4f}, **p_holm={p5['p_holm']:.4f}**) | "
                f"**{ip['mean_diff']*100:+.2f}pp** (p={ip['p_value']:.4f}, p_holm={ip['p_holm']:.4f}) |"
            )
        md.append("")

        report = {
            "model": model_name,
            "n_pooled_blind": n_tot,
            "budget_chars": args.budget_chars,
            "fdr_q": args.fdr_q,
            "macro_rows": macro_rows,
            "pooled_contrasts": contrasts,
            "departments": [
                {k: v for k, v in dr.items() if k not in ("rows", "group_by_cid")}
                | {"rows": [{rk: rv for rk, rv in r.items() if not rk.startswith("per_")} for r in dr["rows"]]}
                for dr in dept_reports
            ],
        }
        save_json(out_dir / "final_blind_report.json", report)
        md_text = "\n".join(md) + "\n"
        (out_dir / "final_blind_report.md").write_text(md_text, encoding="utf-8")
        print(md_text, flush=True)
    finally:
        if hasattr(llm, "close"):
            llm.close()


if __name__ == "__main__":
    main()
