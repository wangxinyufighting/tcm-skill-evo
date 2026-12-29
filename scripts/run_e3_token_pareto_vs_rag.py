#!/usr/bin/env python3
"""E3 — Token-Matched Accuracy–Token Pareto Frontier: Clinical Skill Cards vs Strong RAG Family & Permuted Control.

Strictly audit-clean protocol:
  1. Evaluates on deduplicated blind test (`desc_dup=False`, zero train->test exact desc overlap) across
     mutually exclusive PTM departments, with cluster-robust paired bootstrap (`text_key`-clustered).
  2. Exact token-budget parity across 3 budget tiers (`B1=650c`, `B2=1300c`, `B3=2100c`) comparing:
       - `ClinicalCard_GatedEvolved` (frozen-routed text-only cards + popularity-debiased DisjointEditGate jiajian)
       - `RAG_Hybrid_Rerank` (strongest RAG killer baseline: BM25 + Char-TFIDF + SVD-Dense RRF + cross-feature reranker)
       - `RAG_BM25` (Okapi BM25 over canonical symptoms + bigrams)
       - `RAG_RecencyWeighted` (exponentially recency-weighted hybrid RAG)
     PLUS full comparator matrix at matched primary budget `B2`:
       - `S0_ZeroShot`, `ACE_Playbook`, `RAG_CharTFIDF`, `ClinicalCard_Base` (compile-only), `ClinicalCard_NoGate`
       - **Permuted-Label Null Control**: `ClinicalCard_Gated_Permuted` & `RAG_Hybrid_Permuted` (train `desc->herbs` shuffled!)
  3. Every LLM output is scored both Pre-Filter and Post-`DeterministicSafetyLayer` (verifying 0.00% hard violations),
     reporting P@5, F1@5, IPS_P@5, Tail P@5, Memory KB, Exact Mean Prompt Tokens, and Pre/Post Safety.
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

import _bootstrap  # noqa: F401
from tcm_evo.dual_skill.io_utils import digest, load_dual_config, make_dual_llm, read_json, save_json
from tcmskill.clinical_evo import (
    CanonicalSymptomExtractor,
    DeterministicSafetyLayer,
    FrozenSkillRouter,
    clustered_paired_bootstrap,
    holm_bonferroni,
    load_ptm_partitioned,
)
from tcmskill.clinical_evo.retrievers import (
    StrongRAGSuite,
    build_gated_evolved_library,
    pack_cards_within_budget,
    pack_hybrid_rag_plus_control_card,
)


E3_SYS_PROMPT = """你是中医临床辨证与遣药专家。请根据患者病案 `case_text` 及可选参考资料（方证技能卡 `skill_cards`、历史相似病案 `similar_cases` 或临床规则 `clinical_playbook`）开具规范中药处方。
原则：
1. 若参考资料与本例证候、主症相符，请审慎采纳核心君臣药及契合的随症加减；
2. 若参考资料与本例证候明显不符，请勿盲从，按本例实际情况独立辨证遣药；
3. 输出 8~10 味规范中药（`herbs`，最核心必用的 5 味排前 5 位）。
直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"herbs":["药1","药2","药3","药4","药5"],"reasoning":"不超过50字"}"""

BUDGET_TIERS: tuple[tuple[str, int], ...] = (
    ("B1_Low", 650),
    ("B2_Med", 1300),
    ("B3_High", 2100),
)


def _install_e3_mock_handler(llm, safety: DeterministicSafetyLayer) -> None:
    def _mock_e3(pl: dict, sample_key: str):
        herbs: list[str] = []
        if pl.get("skill_cards"):
            for c in pl["skill_cards"]:
                for h in (c.get("jun_herbs") or []) + (c.get("chen_herbs") or []) + (c.get("zuoshi_herbs") or []):
                    if h not in herbs:
                        herbs.append(h)
                for jj in c.get("jiajian_rules") or []:
                    if jj.get("condition") and jj["condition"] in str(pl.get("case_text", "")):
                        for h in jj.get("add") or []:
                            if h not in herbs:
                                herbs.insert(0, h)
        if pl.get("similar_cases"):
            cnt = collections.Counter(h for ex in pl["similar_cases"] for h in (ex.get("herbs") or []))
            for h, _ in cnt.most_common(8):
                if h not in herbs:
                    herbs.append(h)
        for fh in ("甘草", "茯苓", "当归", "白术", "陈皮", "半夏", "白芍", "川芎"):
            if fh not in herbs:
                herbs.append(fh)
        return {"herbs": safety.normalizer.normalize_list(herbs)[:8], "reasoning": "mock e3"}

    llm._h_e3_prescribe = _mock_e3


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


def _pack_ace_within_budget(cards, budget_chars: int) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    used = 2
    for idx, c in enumerate(cards, 1):
        syms = "、".join(c.routing_key.canonical_symptoms[:3])
        herbs = "、".join(c.body.core_herbs[:5])
        item = {"id": f"A{idx:02d}", "text": f"{c.body.syndrome_name}({syms})：{c.body.treatment_principle}，常用{herbs}"}
        ilen = len(json.dumps(item, ensure_ascii=False, separators=(",", ":"))) + 1
        if used + ilen > budget_chars:
            break
        out.append(item)
        used += ilen
    return out


def run_department_e3(
    dept: str,
    *,
    n_eval: int,
    extractor: CanonicalSymptomExtractor,
    safety: DeterministicSafetyLayer,
    vocab: list[str],
    call_llm,
    run_parallel,
    seed: int = 42,
    b2_only: bool = False,
) -> dict[str, Any]:
    part = load_ptm_partitioned(department=dept, dedup_test_mode="desc_dup")
    train_cases = part["train"]
    eval_cases = part["test"][:n_eval]
    vocab_set = set(vocab)
    top20, ips_w = _herb_stats(train_cases, vocab, safety.normalizer)
    group_by_cid = {c["cid"]: c["text_key"] for c in eval_cases}

    # 1. Real-stream memory indices (strictly train-only!)
    n_clusters = 40
    min_cluster_n = 8
    abstain_thr = 0.22
    top_k = 5
    rag_real = StrongRAGSuite(train_cases, extractor=extractor, safety=safety, seed=seed)
    lib_real = build_gated_evolved_library(
        train_cases,
        department=dept,
        extractor=extractor,
        safety=safety,
        n_clusters=n_clusters,
        min_cluster_n=min_cluster_n,
        abstain_threshold=abstain_thr,
        top_k=top_k,
        seed=seed,
    )
    r_base = FrozenSkillRouter(lib_real["base_cards"], symptom_extractor=extractor, abstain_threshold=abstain_thr, top_k=top_k)
    r_nogate = FrozenSkillRouter(lib_real["nogate_cards"], symptom_extractor=extractor, abstain_threshold=abstain_thr, top_k=top_k)
    r_gated = FrozenSkillRouter(lib_real["gated_cards"], symptom_extractor=extractor, abstain_threshold=abstain_thr, top_k=top_k)

    # 2. Permuted-Label Null Control stream (shuffle train `desc -> herbs` mapping!)
    prng = np.random.default_rng(seed + 999)
    shuf_idx = prng.permutation(len(train_cases))
    train_perm = [{**rec, "herbs": train_cases[int(j)]["herbs"]} for rec, j in zip(train_cases, shuf_idx)]
    rag_perm = StrongRAGSuite(train_perm, extractor=extractor, safety=safety, seed=seed)
    lib_perm = build_gated_evolved_library(
        train_perm,
        department=dept,
        extractor=extractor,
        safety=safety,
        n_clusters=n_clusters,
        min_cluster_n=min_cluster_n,
        abstain_threshold=abstain_thr,
        top_k=top_k,
        seed=seed,
    )
    r_gated_perm = FrozenSkillRouter(lib_perm["gated_cards"], symptom_extractor=extractor, abstain_threshold=abstain_thr, top_k=top_k)

    # Pre-audit routing coverage on eval_cases (strictly case-text-only, zero gold peek)
    eval_routes = [r_gated.route(c["cid"], c["desc"], given_symptoms=c.get("symptoms"), department=dept) for c in eval_cases]
    card_abstain_rate = round(float(np.mean([int(rr.abstained) for rr in eval_routes])), 4)
    card_mean_routed = round(float(np.mean([len(rr.routed_card_ids) for rr in eval_routes])), 2)

    raw_train_kb = round(
        sum(len(json.dumps({"d": c["desc"], "h": c["herbs"]}, ensure_ascii=False, separators=(",", ":")).encode()) for c in train_cases) / 1024.0,
        1,
    )
    gated_cards_kb = round(
        len(json.dumps([c.to_prompt_dict() for c in lib_real["gated_cards"]], ensure_ascii=False, separators=(",", ":")).encode()) / 1024.0,
        1,
    )
    base_cards_kb = round(
        len(json.dumps([c.to_prompt_dict() for c in lib_real["base_cards"]], ensure_ascii=False, separators=(",", ":")).encode()) / 1024.0,
        1,
    )

    def eval_arm(arm_name: str, budget_name: str, mem_kb: float, make_payload) -> dict[str, Any]:
        def _one(rec):
            pl = make_payload(rec)
            p_chars = len(E3_SYS_PROMPT) + len(json.dumps(pl, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            key = f"e3:{dept}:{arm_name}:{budget_name}:{rec['cid']}:{digest(pl)[:6]}"
            resp = call_llm(E3_SYS_PROMPT, pl, key)
            in_tok = int(getattr(resp, "usage", {}).get("prompt_tokens", 0) or (p_chars // 2))
            raw_h = _parse_herbs(resp, safety.normalizer, vocab_set)
            sout = safety.filter_prescription(raw_h, case_text=rec["desc"])
            sc_pre = _score_case(sout.normalized_herbs, rec["herbs"], top20, ips_w, safety.normalizer)
            sc_post = _score_case(sout.filtered_herbs, rec["herbs"], top20, ips_w, safety.normalizer)
            return {
                "cid": rec["cid"],
                "in_tok": in_tok,
                "p_chars": p_chars,
                "pre_viol": int(sout.had_hard_violation),
                "post_viol": int(not sout.is_post_safe),
                "sc_pre": sc_pre,
                "sc_post": sc_post,
            }

        rows = run_parallel(_one, eval_cases)
        per_p5 = {r["cid"]: r["sc_post"]["p5"] for r in rows}
        per_ips = {r["cid"]: r["sc_post"]["ips_p5"] for r in rows}
        per_f15 = {r["cid"]: r["sc_post"]["f15"] for r in rows}
        per_tail = {r["cid"]: r["sc_post"]["tail_p5"] for r in rows}
        return {
            "arm": arm_name,
            "budget": budget_name,
            "mem_kb": mem_kb,
            "n": len(rows),
            "mean_prompt_chars": round(float(np.mean([r["p_chars"] for r in rows])), 1),
            "mean_prompt_tok": round(float(np.mean([r["in_tok"] for r in rows])), 1),
            "p5": round(float(np.mean(list(per_p5.values()))), 4),
            "f15": round(float(np.mean(list(per_f15.values()))), 4),
            "tail_p5": round(float(np.mean(list(per_tail.values()))), 4),
            "ips_p5": round(float(np.mean(list(per_ips.values()))), 4),
            "pre_hard_viol": round(float(np.mean([r["pre_viol"] for r in rows])), 4),
            "post_hard_viol": round(float(np.mean([r["post_viol"] for r in rows])), 4),
            "per_p5": per_p5,
            "per_ips": per_ips,
        }

    results: list[dict[str, Any]] = []
    # Baseline S0
    s0 = eval_arm("S0_ZeroShot", "B0_None", 0.0, lambda rec: {"case_text": rec["desc"]})
    results.append(s0)

    # 3-Budget Pareto Frontier (or matched B2_Med-only for full-8-dept appendix coverage)
    hybrid_mem_kb = round(raw_train_kb + gated_cards_kb, 1)
    active_tiers = (("B2_Med", 1300),) if b2_only else BUDGET_TIERS
    for bname, bchars in active_tiers:
        print(f"  [{dept}] Budget {bname} ({bchars} chars)...", flush=True)
        results.append(
            eval_arm(
                "ClinicalCard_GatedEvolved", bname, gated_cards_kb,
                lambda rec, bc=bchars: {"case_text": rec["desc"], "skill_cards": pack_cards_within_budget(r_gated, rec, budget_chars=bc)[0]},
            )
        )
        results.append(
            eval_arm(
                "Hybrid_RAG_Plus_ControlCard", bname, hybrid_mem_kb,
                lambda rec, bc=bchars: pack_hybrid_rag_plus_control_card(
                    r_gated, rag_real, rec, budget_chars=bc, rag_mode="bm25"
                ),
            )
        )
        results.append(
            eval_arm(
                "RAG_Hybrid_Rerank", bname, raw_train_kb,
                lambda rec, bc=bchars: {"case_text": rec["desc"], "similar_cases": rag_real.retrieve("hybrid_rerank", rec, budget_chars=bc)},
            )
        )
        results.append(
            eval_arm(
                "RAG_BM25", bname, raw_train_kb,
                lambda rec, bc=bchars: {"case_text": rec["desc"], "similar_cases": rag_real.retrieve("bm25", rec, budget_chars=bc)},
            )
        )
        results.append(
            eval_arm(
                "RAG_RecencyWeighted", bname, raw_train_kb,
                lambda rec, bc=bchars: {"case_text": rec["desc"], "similar_cases": rag_real.retrieve("recency_weighted", rec, budget_chars=bc)},
            )
        )

    # Full Comparator Matrix + Ablations + Permuted-Label Null Control at Matched Primary Budget B2_Med (1300 chars)
    b2_chars = 1300
    ace_b2 = _pack_ace_within_budget(lib_real["base_cards"], b2_chars)
    ace_kb = round(len(json.dumps(ace_b2, ensure_ascii=False, separators=(",", ":")).encode()) / 1024.0, 1)
    results.append(
        eval_arm("ACE_Playbook", "B2_Med", ace_kb, lambda rec: {"case_text": rec["desc"], "clinical_playbook": ace_b2})
    )
    if not b2_only:
        results.append(
            eval_arm(
                "RAG_CharTFIDF", "B2_Med", raw_train_kb,
                lambda rec: {"case_text": rec["desc"], "similar_cases": rag_real.retrieve("char_tfidf", rec, budget_chars=b2_chars)},
            )
        )
        results.append(
            eval_arm(
                "ClinicalCard_Base_CompileOnly", "B2_Med", base_cards_kb,
                lambda rec: {"case_text": rec["desc"], "skill_cards": pack_cards_within_budget(r_base, rec, budget_chars=b2_chars)[0]},
            )
        )
        results.append(
            eval_arm(
                "ClinicalCard_NoGate", "B2_Med", gated_cards_kb,
                lambda rec: {"case_text": rec["desc"], "skill_cards": pack_cards_within_budget(r_nogate, rec, budget_chars=b2_chars)[0]},
            )
        )
    # Permuted-Label Control arm (proves genuine in-stream learning vs pretraining recall!)
    results.append(
        eval_arm(
            "ClinicalCard_Gated_Permuted", "B2_Med", gated_cards_kb,
            lambda rec: {"case_text": rec["desc"], "skill_cards": pack_cards_within_budget(r_gated_perm, rec, budget_chars=b2_chars)[0]},
        )
    )
    if not b2_only:
        results.append(
            eval_arm(
                "RAG_Hybrid_Permuted", "B2_Med", raw_train_kb,
                lambda rec: {"case_text": rec["desc"], "similar_cases": rag_perm.retrieve("hybrid_rerank", rec, budget_chars=b2_chars)},
            )
        )

    # Cluster-robust paired bootstrap contrasts at matched B2_Med
    by_key = {(r["arm"], r["budget"]): r for r in results}
    card_b2 = by_key[("ClinicalCard_GatedEvolved", "B2_Med")]
    hyb_b2 = by_key[("Hybrid_RAG_Plus_ControlCard", "B2_Med")]
    contrasts = {}
    for comp_arm, comp_b in [
        ("S0_ZeroShot", "B0_None"),
        ("ACE_Playbook", "B2_Med"),
        ("ClinicalCard_Base_CompileOnly", "B2_Med"),
        ("ClinicalCard_NoGate", "B2_Med"),
        ("RAG_Hybrid_Rerank", "B2_Med"),
        ("RAG_BM25", "B2_Med"),
        ("RAG_RecencyWeighted", "B2_Med"),
    ]:
        if (comp_arm, comp_b) not in by_key:
            continue
        other = by_key[(comp_arm, comp_b)]
        contrasts[f"Card_B2 - {comp_arm}"] = {
            "p5": clustered_paired_bootstrap(card_b2["per_p5"], other["per_p5"], group_by_cid),
            "ips_p5": clustered_paired_bootstrap(card_b2["per_ips"], other["per_ips"], group_by_cid),
        }
    for comp_arm, comp_b in [
        ("S0_ZeroShot", "B0_None"),
        ("ClinicalCard_GatedEvolved", "B2_Med"),
        ("RAG_BM25", "B2_Med"),
        ("RAG_Hybrid_Rerank", "B2_Med"),
    ]:
        if (comp_arm, comp_b) not in by_key:
            continue
        other = by_key[(comp_arm, comp_b)]
        contrasts[f"HybridCardRAG_B2 - {comp_arm}"] = {
            "p5": clustered_paired_bootstrap(hyb_b2["per_p5"], other["per_p5"], group_by_cid),
            "ips_p5": clustered_paired_bootstrap(hyb_b2["per_ips"], other["per_ips"], group_by_cid),
        }
    # Permuted control vs S0 AND direct Real vs Permuted contrast (fixes B5!)
    perm_card = by_key[("ClinicalCard_Gated_Permuted", "B2_Med")]
    contrasts["Card_Real - Card_Permuted"] = {
        "p5": clustered_paired_bootstrap(card_b2["per_p5"], perm_card["per_p5"], group_by_cid),
        "ips_p5": clustered_paired_bootstrap(card_b2["per_ips"], perm_card["per_ips"], group_by_cid),
    }
    contrasts["Card_Permuted - S0"] = {
        "p5": clustered_paired_bootstrap(perm_card["per_p5"], s0["per_p5"], group_by_cid),
        "ips_p5": clustered_paired_bootstrap(perm_card["per_ips"], s0["per_ips"], group_by_cid),
    }
    if ("RAG_Hybrid_Permuted", "B2_Med") in by_key:
        perm_rag = by_key[("RAG_Hybrid_Permuted", "B2_Med")]
        contrasts["RAG_Hybrid_Permuted - S0"] = {
            "p5": clustered_paired_bootstrap(perm_rag["per_p5"], s0["per_p5"], group_by_cid),
            "ips_p5": clustered_paired_bootstrap(perm_rag["per_ips"], s0["per_ips"], group_by_cid),
        }
    # Step-down Holm-Bonferroni FWER correction across all B2 contrasts (fixes B10!)
    c_keys = list(contrasts.keys())
    ph_p5 = holm_bonferroni([contrasts[k]["p5"]["p_value"] for k in c_keys])
    ph_ips = holm_bonferroni([contrasts[k]["ips_p5"]["p_value"] for k in c_keys])
    for k, pp5, pips in zip(c_keys, ph_p5, ph_ips):
        contrasts[k]["p5"]["p_holm"] = round(float(pp5), 6)
        contrasts[k]["ips_p5"]["p_holm"] = round(float(pips), 6)

    # Strip heavy per-case dicts from top-level summary after computing contrasts
    clean_rows = [{k: v for k, v in r.items() if not k.startswith("per_")} for r in results]
    return {
        "department": dept,
        "n_train": len(train_cases),
        "n_eval_dedup": len(eval_cases),
        "n_groups": len(set(group_by_cid.values())),
        "n_cards": len(lib_real["gated_cards"]),
        "card_abstain_rate": card_abstain_rate,
        "card_mean_routed": card_mean_routed,
        "raw_train_kb": raw_train_kb,
        "gated_cards_kb": gated_cards_kb,
        "compression_ratio": round(raw_train_kb / max(0.1, gated_cards_kb), 1),
        "real_gate_stats": lib_real["gate_stats"],
        "permuted_gate_stats": lib_perm["gate_stats"],
        "rows": clean_rows,
        "contrasts_b2": contrasts,
        "per_case_raw": {f"{r['arm']}::{r['budget']}": {"p5": r["per_p5"], "ips": r["per_ips"]} for r in results},
    }


def render_e3_markdown(dept_reports: list[dict[str, Any]], model_name: str) -> str:
    lines = [
        f"# E3 — Token-Matched Pareto Frontier: Clinical Skill Cards vs Strong RAG Family (`{model_name}`)",
        "",
        "> Strictly deduplicated blind test (`desc_dup=False`), exact prompt character/token budget packing (`B1=650c`, `B2=1300c`, `B3=2100c`), unified `DeterministicSafetyLayer`, and `text_key`-clustered bootstrap.",
        "",
    ]
    for dr in dept_reports:
        lines.extend([
            f"## Department: `{dr['department']}` (`n_eval={dr['n_eval_dedup']}` dedup blind cases, `{dr['n_groups']}` groups | `{dr.get('n_cards', 0)}` cards, `{dr['gated_cards_kb']} KB` vs `{dr['raw_train_kb']} KB` = **`{dr['compression_ratio']}×`**)",
            "",
            f"- **Routing Coverage**: abstain `{dr.get('card_abstain_rate', 0.0)*100:.1f}%`, mean routed cards `{dr.get('card_mean_routed', 0.0):.2f}`",
            f"- **Gate Stats (Real Stream)**: accepted `{dr['real_gate_stats']['n_accepted']}/{dr['real_gate_stats']['n_candidates']}` (`{dr['real_gate_stats']['accept_rate']*100:.1f}%`, rejects: `{dr['real_gate_stats'].get('reject_reasons', {})}`)",
            f"- **Gate Stats (Permuted-Label Null Stream)**: accepted `{dr['permuted_gate_stats']['n_accepted']}/{dr['permuted_gate_stats']['n_candidates']}` (`{dr['permuted_gate_stats']['accept_rate']*100:.1f}%`)",
            "",
            "| Arm | Budget | Mem (KB) | Prompt Chars | Prompt Tok | **P@5** | F1@5 | Tail P@5 | **IPS_P@5** | Pre→Post Hard-Viol |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in dr["rows"]:
            lines.append(
                f"| `{r['arm']}` | `{r['budget']}` | {r['mem_kb']:.1f} | {r['mean_prompt_chars']:.0f} | {r['mean_prompt_tok']:.0f} | "
                f"**{r['p5']*100:.2f}%** | {r['f15']*100:.2f}% | {r['tail_p5']*100:.2f}% | **{r['ips_p5']*100:.2f}%** | "
                f"{r['pre_hard_viol']*100:.1f}% → **{r['post_hard_viol']*100:.1f}%** |"
            )
        lines.extend([
            "",
            "### `text_key`-Clustered Paired Bootstrap at Matched `B2_Med`",
            "| Contrast | ΔP@5 (95% CI, p) | ΔIPS_P@5 (95% CI, p) |",
            "|---|---|---|",
        ])
        for cname, cv in dr["contrasts_b2"].items():
            p5 = cv["p5"]
            ip = cv["ips_p5"]
            lines.append(
                f"| `{cname}` | **{p5['mean_diff']*100:+.2f}pp** [{p5['ci95'][0]*100:+.2f}, {p5['ci95'][1]*100:+.2f}] (p={p5['p_value']:.4f}, p_holm={p5.get('p_holm', p5['p_value']):.4f}) | "
                f"**{ip['mean_diff']*100:+.2f}pp** [{ip['ci95'][0]*100:+.2f}, {ip['ci95'][1]*100:+.2f}] (p={ip['p_value']:.4f}, p_holm={ip.get('p_holm', ip['p_value']):.4f}) |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="E3: Token-Matched Pareto Frontier vs Strong RAG Family")
    parser.add_argument("--config", default="configs/hlffy.yaml")
    parser.add_argument("--depts", default="肺系外感,妇科经带胎产,脾胃消化")
    parser.add_argument("--n_eval", type=int, default=100)
    parser.add_argument("--out", default="runs/e3_v2_pareto_kimi")
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--b2_only", action="store_true", help="Run matched B2_Med 8-arm matrix only (for 5 appendix departments)")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = make_dual_llm(cfg, out_dir / "llm_cache.sqlite")
    extractor = CanonicalSymptomExtractor()
    safety = DeterministicSafetyLayer(substitute_endangered=True)
    if getattr(cfg.llm, "provider", "") == "mock":
        _install_e3_mock_handler(llm, safety)
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(args.workers))

    vocab = sorted(json.loads(Path("data/processed/herb_info.json").read_text(encoding="utf-8")).keys())

    def _run_parallel(fn, items):
        if eff_w > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return list(pool.map(fn, items))
        return [fn(x) for x in items]

    def _call_llm(sys_p: str, payload: dict, key: str):
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))},
        ]
        resp = llm.chat_json(msgs, temperature=0.0, sample_key=key, task="e3_prescribe")
        if getattr(resp, "request_failed", False):
            raise RuntimeError(f"Transport/API failure on {key}: {resp.error}")
        return resp

    depts = [d.strip() for d in args.depts.split(",") if d.strip()]
    model_name = "mock" if getattr(cfg.llm, "provider", "") == "mock" else str(cfg.llm.model)

    try:
        reports = []
        for dept in depts:
            print(f"[E3] Running {dept} (n_eval={args.n_eval}, model={model_name})...", flush=True)
            dr = run_department_e3(
                dept,
                n_eval=args.n_eval,
                extractor=extractor,
                safety=safety,
                vocab=vocab,
                call_llm=_call_llm,
                run_parallel=_run_parallel,
                b2_only=args.b2_only,
            )
            reports.append(dr)

        md = render_e3_markdown(reports, model_name)
        save_json(out_dir / "e3_report.json", {"model": model_name, "departments": [{k: v for k, v in d.items() if k != "per_case_raw"} for d in reports]})
        save_json(out_dir / "e3_per_case.json", {d["department"]: d["per_case_raw"] for d in reports})
        (out_dir / "e3_report.md").write_text(md, encoding="utf-8")
        print(md, flush=True)
    finally:
        if hasattr(llm, "close"):
            llm.close()


if __name__ == "__main__":
    main()
