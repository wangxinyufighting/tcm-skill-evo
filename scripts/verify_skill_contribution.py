#!/usr/bin/env python3
"""Controlled Independent Contribution Verification of Online-Evolved Skills (Strict Neutral-Slot Protocol).

Answers the core scientific question without prompt/slot confounds:
  Can a frozen LLM autonomously distill, revise, and accumulate interpretable skills from
  case feedback and use them to continuously improve performance on unseen cases?

Strict experimental controls:
  1. IDENTICAL system prompt (`PRESCRIBE_PURE`), IDENTICAL neutral `slot` metadata (`id="S"`,
     `kind="prescribe"`, NO arm-specific instruction strings) across all 7 arms.
  2. The ONLY differences across arms are the data fields (`knowledge`, `doctrine`, `herb_rules`,
     `slot.skills`).
  3. Exact byte-for-byte identical prompts at temperature=0.0 share a single cache key per case
     (`{cid}:strict_t0`), guaranteeing zero spurious server-stochasticity differences on untreated
     cases (e.g., M5 vs M6 on H0) while logging exact `n_treated` vs `n_total` per contrast.
  4. Independent text-group clustered paired bootstrap (10,000 resamples by `text_key`) alongside
     case-level bootstrap, avoiding double-counting duplicate clinical descriptions.
  5. Optional `--include_links false` and `--link_min_score` to isolate differential/parallel edge
     retrieval noise without modifying training checkpoints.
  6. All predictions are persisted to disk BEFORE accessing gold `case.herbs`.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from tcm_evo.cli import make_llm, resources_from_config
from tcm_evo.config import assert_pure_skill_runtime, load_config, protocol_signature
from tcm_evo.engine import prompts
from tcm_evo.engine.explorer import Explorer
from tcm_evo.eval.metrics import (
    category_f1,
    f1,
    f1_at_k,
    ndcg,
    paired_bootstrap,
    precision_at_k,
    recall_at_k,
)
from tcm_evo.io import read_json, save_json
from tcm_evo.skill.evidence_gate import apply_evidence_gate
from tcm_evo.skill.graph import SkillGraph
from tcm_evo.types import Prescription

KECHUAN_BLOCK_TERMS = ["咳嗽", "咳逆", "咳血", "喘", "哮", "肺痿", "肺痈"]

ARM_ORDER = [
    "M0_S0",
    "M1_KG_only",
    "M2_Skill_only",
    "M3_KG_Doctrine",
    "M4_KG_Doc_HerbRules",
    "M5_KG_FullSkill",
    "M6_KG_ShuffledSkill",
]

ARM_DESCRIPTIONS = {
    "M0_S0": "纯冻结大模型（无KG、无Skill）",
    "M1_KG_only": "冻结大模型 + 新版只读KG元信息（零演化技能）",
    "M2_Skill_only": "【主方法】纯在线演化SkillGraph（推理零KG提示）",
    "M3_KG_Doctrine": "只读KG元信息 + 仅总纲(doctrine)",
    "M4_KG_Doc_HerbRules": "只读KG元信息 + 总纲 + 药症卡(herb_rules)",
    "M5_KG_FullSkill": "【知识增强版】只读KG元信息 + 完整SkillGraph",
    "M6_KG_ShuffledSkill": "安慰剂对照：只读KG元信息 + 总纲 + 错配(打乱)方证/药症卡",
}

CONTRASTS = [
    ("M2_Skill_only", "M0_S0", "【核心】纯 Skill 独立增益（推理零 KG）"),
    ("M5_KG_FullSkill", "M1_KG_only", "在只读 KG 元信息之上的 SkillGraph 净增益"),
    ("M1_KG_only", "M0_S0", "静态只读 KG 元信息自身增益（非学习）"),
    ("M3_KG_Doctrine", "M1_KG_only", "全局总纲(doctrine)相对 KG 的增量"),
    ("M4_KG_Doc_HerbRules", "M3_KG_Doctrine", "药症卡(herb_rules)相对 KG+总纲 的增量"),
    ("M5_KG_FullSkill", "M4_KG_Doc_HerbRules", "方证卡(syndrome)相对 KG+总纲+药症卡 的增量"),
    ("M5_KG_FullSkill", "M6_KG_ShuffledSkill", "对症技能卡 vs 错配安慰剂卡（排除长度/格式效应）"),
    ("M5_KG_FullSkill", "M0_S0", "完整知识增强纯 Skill 系统相对纯大模型 S0 总增益"),
]


def _mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _pp(v: float) -> str:
    return f"{v * 100:+.2f}pp"


def _ci(b: dict | None) -> str:
    if not b or not b.get("n"):
        return "N/A"
    lo, hi = b["ci95"]
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.4f})"


def clustered_paired_bootstrap(
    left: dict[str, float],
    right: dict[str, float],
    group_by_cid: dict[str, str],
    *,
    samples: int = 10000,
    seed: int = 42,
) -> dict:
    """Clustered paired bootstrap over independent text_key groups (avoids duplicate-text inflation)."""
    if not left or set(left) != set(right):
        raise ValueError("clustered bootstrap requires identical nonempty cid sets")
    by_group: dict[str, list[float]] = defaultdict(list)
    for cid in sorted(left):
        by_group[group_by_cid.get(cid, cid)].append(float(left[cid] - right[cid]))
    group_keys = sorted(by_group)
    # Also compute exact case-weighted difference via cluster resampling (resampling clusters with replacement
    # and keeping cluster weights preserves exact sample mean while respecting intra-cluster correlation).
    cluster_sums = np.array([sum(by_group[g]) for g in group_keys], dtype=float)
    cluster_sizes = np.array([len(by_group[g]) for g in group_keys], dtype=float)
    observed = float(cluster_sums.sum() / cluster_sizes.sum())
    rng = np.random.default_rng(seed)
    n_g = len(group_keys)
    idx = rng.integers(0, n_g, size=(samples, n_g))
    boot_means = cluster_sums[idx].sum(axis=1) / cluster_sizes[idx].sum(axis=1)
    null_extreme = int(np.sum(np.abs(boot_means - observed) >= abs(observed) - 1e-15))
    return {
        "n_cases": len(left),
        "n": n_g,
        "mean_difference": observed,
        "ci95": np.quantile(boot_means, [0.025, 0.975]).tolist(),
        "p_value": (null_extreme + 1) / (samples + 1),
        "samples": samples,
        "seed": seed,
    }


def _parse_prescription(slot_id: str, response, kb, max_herbs: int, strict_vocab: bool) -> Prescription:
    cand = Prescription(slot_id)
    raw = response.data.get("herbs") if response.ok and isinstance(response.data, dict) else None
    if not response.ok:
        cand.ok, cand.error = False, response.error or "invalid_json"
        return cand
    if not isinstance(raw, list) or any(not isinstance(h, str) for h in raw):
        cand.ok, cand.error = False, "invalid_herb_schema"
        return cand
    cand.herbs, unknown = kb.lexicon.normalize_list(raw)
    cand.oov = unknown
    too_many_oov = bool(unknown) and (strict_vocab or len(unknown) >= len(cand.herbs))
    if too_many_oov or not cand.herbs or len(cand.herbs) > max_herbs:
        cand.ok = False
        cand.error = "unknown_herbs" if too_many_oov else "empty_prescription" if not cand.herbs else "too_many_herbs"
    for field in ("principle", "reasoning"):
        val = response.data.get(field, "")
        if not isinstance(val, str):
            cand.ok, cand.error = False, "invalid_text_schema"
        else:
            setattr(cand, field, val[:800])
    for field in ("syndrome", "formula"):
        val = response.data.get(field, "")
        if isinstance(val, str):
            setattr(cand, field, val[:120])
    return cand


def _build_arm_payload(
    arm: str,
    public_case: dict,
    *,
    knowledge: dict,
    doc_views: list[dict],
    rule_views: list[dict],
    skill_views: list[dict],
    shuffled_rule_views: list[dict],
    shuffled_skill_views: list[dict],
    max_herbs: int,
    vocab_list: list[str] | None,
) -> dict:
    # STRICT NEUTRAL SLOT: identical id/kind/temperature and ZERO arm-specific principle wording!
    # Only the actual data fields (knowledge, doctrine, herb_rules, slot.skills) differ across arms.
    slot_meta: dict = {"id": "S", "kind": "prescribe", "temperature": 0.0}
    if arm in {"M2_Skill_only", "M5_KG_FullSkill"} and skill_views:
        slot_meta["skills"] = skill_views
    elif arm == "M6_KG_ShuffledSkill" and shuffled_skill_views:
        slot_meta["skills"] = shuffled_skill_views

    payload: dict = {"case": public_case, "slot": slot_meta, "max_herbs": max_herbs}
    if vocab_list is not None:
        payload["vocabulary"] = vocab_list
    if arm in {"M1_KG_only", "M3_KG_Doctrine", "M4_KG_Doc_HerbRules", "M5_KG_FullSkill", "M6_KG_ShuffledSkill"} and knowledge:
        payload["knowledge"] = knowledge
    if arm in {"M2_Skill_only", "M3_KG_Doctrine", "M4_KG_Doc_HerbRules", "M5_KG_FullSkill", "M6_KG_ShuffledSkill"} and doc_views:
        payload["doctrine"] = doc_views
    if arm in {"M2_Skill_only", "M4_KG_Doc_HerbRules", "M5_KG_FullSkill"} and rule_views:
        payload["herb_rules"] = rule_views
    elif arm == "M6_KG_ShuffledSkill" and shuffled_rule_views:
        payload["herb_rules"] = shuffled_rule_views
    return payload


def _score_arm_case(herbs: list[str], ok: bool, gold: list[str], kb) -> dict:
    if not ok or not herbs:
        return {
            "p@5": 0.0,
            "r@5": 0.0,
            "f1@5": 0.0,
            "f1@1": 0.0,
            "ndcg@5": 0.0,
            "cat_f1": 0.0,
            "safety": 1.0,
            "invalid": 1.0,
            "len_pred": 0.0,
        }
    return {
        "p@5": precision_at_k(herbs, gold, 5),
        "r@5": recall_at_k(herbs, gold, 5),
        "f1@5": f1_at_k(herbs, gold, 5),
        "f1@1": f1(herbs, gold),
        "ndcg@5": ndcg(herbs, gold, 5),
        "cat_f1": category_f1(herbs, gold, kb.categories),
        "safety": 0.0 if kb.safety.violations(herbs) else 1.0,
        "invalid": 0.0,
        "len_pred": float(len(herbs)),
    }


def _retrieve_syndrome_cards(
    graph: SkillGraph,
    text: str,
    kb,
    *,
    cid: str,
    limit: int,
    min_score: float,
    min_ev: int,
    include_links: bool,
    link_min_score: float | None,
) -> list[tuple[float, object]]:
    scored = graph.retrieve_with_scores(
        text,
        kb,
        limit=limit,
        include_links=include_links and limit > 1,
        exclude_cid=cid,
        min_score=min_score,
        min_evidence=min_ev,
        encoder=None,
        link_min_score=link_min_score,
    )
    if include_links and link_min_score is not None:
        scored = [(sc, card) for sc, card in scored if sc >= link_min_score]
    return scored[:limit]


def _build_kg_context(kb, text: str) -> dict:
    """Explicit clean read-only KG context for M1/M3/M4/M5/M6 arms (independent of explorer.inject_kg_context)."""
    out: dict = {}
    if hasattr(kb, "clinical_style"):
        out["style"] = kb.clinical_style(text)
    cues = kb.match_cues(text) if hasattr(kb, "match_cues") else kb.match_symptoms(text)
    if cues:
        out["matched_cues"] = cues[:10]
    if hasattr(kb, "kg_context"):
        kg_ctx = kb.kg_context(text)
        if kg_ctx.get("cautions"):
            out["cautions"] = kg_ctx["cautions"]
    return out


def run_verification(
    cfg,
    kb,
    llm,
    graph: SkillGraph,
    eval_cases: list,
    out_dir: Path,
    *,
    arms: list[str] = ARM_ORDER,
    lib_path: str = "",
    workers: int = 4,
    include_links: bool = True,
    link_min_score: float | None = None,
    bootstrap_samples: int = 10000,
    seed: int = 42,
    train_cases: list | None = None,
    avoid_min_support: int = 0,
    clear_syndrome_avoid: bool = False,
) -> dict:
    assert_pure_skill_runtime(cfg, kb)
    out_dir.mkdir(parents=True, exist_ok=True)
    ro_dir = out_dir / "rollouts"
    ro_dir.mkdir(parents=True, exist_ok=True)

    # Leakage check: eval CIDs must not appear in library evidence.
    eval_cids = {c.cid for c in eval_cases}
    ev_cids = {cid for card in graph.cards.values() for cid in card.evidence}
    if eval_cids & ev_cids:
        raise ValueError(f"eval CIDs overlap library evidence: {sorted(eval_cids & ev_cids)[:5]}")

    gate_stats: dict | None = None
    if avoid_min_support > 0 or clear_syndrome_avoid:
        if train_cases is None:
            raise ValueError("train_cases is required when evidence gate is enabled")
        graph, gate_stats = apply_evidence_gate(
            graph,
            train_cases,
            avoid_min_support=avoid_min_support,
            clear_syndrome_avoid=clear_syndrome_avoid,
        )

    proto_resources = {
        "kb": kb.signature(),
        "library_path": lib_path,
        "arms": arms,
        "include_links": include_links,
        "link_min_score": link_min_score,
        "strict_neutral_slot": True,
    }
    if gate_stats is not None:
        proto_resources["avoid_min_support"] = int(avoid_min_support)
        proto_resources["clear_syndrome_avoid"] = bool(clear_syndrome_avoid)
    proto = protocol_signature(cfg, proto_resources)
    save_json(out_dir / "protocol.json", proto)

    explorer = Explorer(cfg, kb, llm)
    use_static_vocab = cfg.llm.provider != "mock"
    vocab_text = explorer._vocab_text if use_static_vocab else None
    vocab_list = None if use_static_vocab else kb.lexicon.labels
    min_score = float(getattr(cfg.explorer, "min_skill_score", 0.20))
    min_ev = int(getattr(cfg.explorer, "min_skill_evidence", 2))
    max_sk = int(getattr(cfg.explorer, "max_skills", 3))
    hr_limit = 2 if bool(getattr(cfg.explorer, "pure_skill", False)) else 5

    # Stage 1 (Pre-reveal): build retrieval contexts WITHOUT accessing case.herbs.
    pre_contexts = []
    all_ev_syndrome = [
        c.prompt_view()
        for c in sorted(graph.cards.values(), key=lambda x: x.sid)
        if c.status == "active" and c.kind == "syndrome" and len(c.evidence) >= min_ev
    ]
    all_herb_rules = [
        c.prompt_view()
        for c in sorted(graph.cards.values(), key=lambda x: x.sid)
        if c.status == "active" and c.kind == "herb_rule"
    ]
    for case in eval_cases:
        knowledge = _build_kg_context(kb, case.text)
        doc_cards = graph.retrieve_doctrine(exclude_cid=case.cid)
        syn_scored = _retrieve_syndrome_cards(
            graph,
            case.text,
            kb,
            cid=case.cid,
            limit=max_sk,
            min_score=min_score,
            min_ev=min_ev,
            include_links=include_links,
            link_min_score=link_min_score,
        )
        hr_cards = graph.retrieve_herb_rules(case.text, kb, limit=hr_limit, exclude_cid=case.cid)
        pre_contexts.append({
            "case": case,
            "public": case.public(),
            "text_key": getattr(case, "text_key", "") or case.cid,
            "knowledge": knowledge,
            "doc_views": [c.prompt_view() for c in doc_cards],
            "rule_views": [c.prompt_view() for c in hr_cards],
            "skill_views": [c.prompt_view() for _, c in syn_scored],
            "syndrome_scores": [round(float(sc), 4) for sc, _ in syn_scored],
            "herb_rule_ids": [c.sid for c in hr_cards],
            "syndrome_ids": [c.sid for _, c in syn_scored],
        })

    # Construct deterministic mismatched (shuffled) skills for M6 placebo control:
    # same cardinality as M5 on this case, drawn strictly from non-matching cards.
    n_cases = len(pre_contexts)
    for i, ctx in enumerate(pre_contexts):
        k_syn = len(ctx["skill_views"])
        k_hr = len(ctx["rule_views"])
        own_syn = set(ctx["syndrome_ids"])
        own_hr = set(ctx["herb_rule_ids"])
        if k_syn > 0 and all_ev_syndrome:
            pool_syn = [v for v in all_ev_syndrome if v["sid"] not in own_syn] or all_ev_syndrome
            start = (i * 5 + 3) % len(pool_syn)
            ctx["shuffled_skill_views"] = [pool_syn[(start + j) % len(pool_syn)] for j in range(min(k_syn, len(pool_syn)))]
        else:
            ctx["shuffled_skill_views"] = []
        if k_hr > 0 and all_herb_rules:
            pool_hr = [v for v in all_herb_rules if v["sid"] not in own_hr] or all_herb_rules
            start = (i * 7 + 5) % len(pool_hr)
            ctx["shuffled_rule_views"] = [pool_hr[(start + j) % len(pool_hr)] for j in range(min(k_hr, len(pool_hr)))]
        else:
            ctx["shuffled_rule_views"] = []

    # Build deduplicated (cid, exact_request_json) jobs so byte-for-byte identical prompts across arms
    # execute ONCE at temperature=0.0 (eliminating spurious stochasticity on untreated cases!).
    cached_rollouts: dict[str, dict] = {}
    unique_jobs: list[tuple[str, str, list[dict]]] = []
    job_key_to_arms: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    prompt_sig_by_case_arm: dict[tuple[str, str], str] = {}

    for idx, ctx in enumerate(pre_contexts):
        cid = ctx["public"]["cid"]
        rpath = ro_dir / f"{cid}.json"
        saved_ok = False
        if rpath.exists():
            saved = read_json(rpath)
            if (
                saved.get("case") == ctx["public"]
                and saved.get("strict_neutral_slot") is True
                and all(a in saved.get("arms", {}) for a in arms)
            ):
                cached_rollouts[cid] = saved
                saved_ok = True
        for arm in arms:
            payload = _build_arm_payload(
                arm,
                ctx["public"],
                knowledge=ctx["knowledge"],
                doc_views=ctx["doc_views"],
                rule_views=ctx["rule_views"],
                skill_views=ctx["skill_views"],
                shuffled_rule_views=ctx["shuffled_rule_views"],
                shuffled_skill_views=ctx["shuffled_skill_views"],
                max_herbs=cfg.explorer.max_herbs,
                vocab_list=vocab_list,
            )
            req = prompts.prescribe_messages(payload, vocab_text, prompt_template=prompts.PRESCRIBE_PURE)
            sig = json.dumps(req, ensure_ascii=False, sort_keys=True)
            prompt_sig_by_case_arm[(cid, arm)] = sig
            if not saved_ok:
                jkey = (cid, sig)
                if jkey not in job_key_to_arms:
                    unique_jobs.append((cid, sig, req))
                job_key_to_arms[jkey].append((idx, arm))

    t0 = time.monotonic()
    total_arm_slots = sum(len(v) for v in job_key_to_arms.values())
    print(
        f"[verify] {len(unique_jobs)} unique prompts covering {total_arm_slots} arm slots "
        f"across {n_cases} cases (workers={workers}, cached_cases={len(cached_rollouts)}, "
        f"include_links={include_links}, link_min_score={link_min_score})...",
        flush=True,
    )

    def run_unique(item: tuple[str, str, list[dict]]) -> tuple[str, str, dict, list[dict]]:
        cid, sig, req = item
        # Shared sample_key at T=0.0 ensures byte-for-byte identical prompts across arms/runs hit cache.
        resp = llm.chat_json(req, temperature=0.0, sample_key=f"{cid}:strict_t0", task="prescribe")
        cand = _parse_prescription("S", resp, kb, cfg.explorer.max_herbs, bool(getattr(cfg.explorer, "strict_vocab", False)))
        return cid, sig, cand.to_dict(), req

    arm_results: dict[int, dict[str, dict]] = {}
    arm_prompts: dict[int, dict[str, list[dict]]] = {}
    if unique_jobs:
        eff_workers = 1 if cfg.llm.provider == "mock" else max(1, workers)
        if eff_workers > 1:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                done = 0
                for cid, sig, cand_d, req in pool.map(run_unique, unique_jobs):
                    for idx, arm in job_key_to_arms[(cid, sig)]:
                        d_copy = dict(cand_d)
                        d_copy["slot_id"] = arm
                        arm_results.setdefault(idx, {})[arm] = d_copy
                        arm_prompts.setdefault(idx, {})[arm] = req
                    done += 1
                    if done % 25 == 0 or done == len(unique_jobs):
                        print(
                            f"[verify] progress {done}/{len(unique_jobs)} ({100 * done / len(unique_jobs):.0f}%) "
                            f"in {time.monotonic() - t0:.1f}s",
                            flush=True,
                        )
        else:
            for cid, sig, cand_d, req in map(run_unique, unique_jobs):
                for idx, arm in job_key_to_arms[(cid, sig)]:
                    d_copy = dict(cand_d)
                    d_copy["slot_id"] = arm
                    arm_results.setdefault(idx, {})[arm] = d_copy
                    arm_prompts.setdefault(idx, {})[arm] = req

    # Persist ALL pre-reveal rollouts to disk BEFORE accessing any case.herbs!
    all_rollouts: list[dict] = []
    for idx, ctx in enumerate(pre_contexts):
        cid = ctx["public"]["cid"]
        if cid in cached_rollouts:
            ro = cached_rollouts[cid]
        else:
            stratum = "H2" if ctx["syndrome_ids"] else ("H1" if ctx["herb_rule_ids"] else "H0")
            ro = {
                "strict_neutral_slot": True,
                "case": ctx["public"],
                "text_key": ctx["text_key"],
                "stratum": stratum,
                "syndrome_ids": ctx["syndrome_ids"],
                "syndrome_scores": ctx["syndrome_scores"],
                "herb_rule_ids": ctx["herb_rule_ids"],
                "doctrine_ids": [d["sid"] for d in ctx["doc_views"]],
                "shuffled_syndrome_ids": [v["sid"] for v in ctx["shuffled_skill_views"]],
                "shuffled_herb_rule_ids": [v["sid"] for v in ctx["shuffled_rule_views"]],
                "arms": arm_results[idx],
                "prompts": arm_prompts[idx],
            }
            save_json(ro_dir / f"{cid}.json", ro)
        all_rollouts.append(ro)

    # Stage 2 (Post-reveal): read case.herbs ONLY AFTER all rollouts are persisted to disk.
    per_arm_case_scores: dict[str, dict[str, dict]] = {a: {} for a in arms}
    stratum_by_cid: dict[str, str] = {}
    group_by_cid: dict[str, str] = {}
    for ctx, ro in zip(pre_contexts, all_rollouts):
        case = ctx["case"]
        cid = case.cid
        gold = list(case.herbs)
        stratum_by_cid[cid] = ro["stratum"]
        group_by_cid[cid] = ctx["text_key"]
        for arm in arms:
            cd = ro["arms"][arm]
            per_arm_case_scores[arm][cid] = _score_arm_case(cd.get("herbs", []), bool(cd.get("ok", False)), gold, kb)

    arm_summary = {}
    for arm in arms:
        rows = list(per_arm_case_scores[arm].values())
        arm_summary[arm] = {
            "description": ARM_DESCRIPTIONS.get(arm, arm),
            "n": len(rows),
            "n_text_groups": len(set(group_by_cid.values())),
            "p@5": round(_mean([r["p@5"] for r in rows]), 4),
            "r@5": round(_mean([r["r@5"] for r in rows]), 4),
            "f1@5": round(_mean([r["f1@5"] for r in rows]), 4),
            "f1@1": round(_mean([r["f1@1"] for r in rows]), 4),
            "ndcg@5": round(_mean([r["ndcg@5"] for r in rows]), 4),
            "cat_f1": round(_mean([r["cat_f1"] for r in rows]), 4),
            "safety": round(_mean([r["safety"] for r in rows]), 4),
            "invalid_rate": round(_mean([r["invalid"] for r in rows]), 4),
            "len_pred": round(_mean([r["len_pred"] for r in rows]), 2),
        }

    def _contrast(left_arm: str, right_arm: str, cids: list[str]) -> dict | None:
        if left_arm not in per_arm_case_scores or right_arm not in per_arm_case_scores or not cids:
            return None
        n_treated = sum(
            1 for c in cids if prompt_sig_by_case_arm.get((c, left_arm)) != prompt_sig_by_case_arm.get((c, right_arm))
        )
        return {
            "n": len(cids),
            "n_text_groups": len({group_by_cid[c] for c in cids}),
            "n_treated": n_treated,
            "left": left_arm,
            "right": right_arm,
            "p@5": clustered_paired_bootstrap(
                {c: per_arm_case_scores[left_arm][c]["p@5"] for c in cids},
                {c: per_arm_case_scores[right_arm][c]["p@5"] for c in cids},
                group_by_cid,
                samples=bootstrap_samples,
                seed=seed,
            ),
            "r@5": clustered_paired_bootstrap(
                {c: per_arm_case_scores[left_arm][c]["r@5"] for c in cids},
                {c: per_arm_case_scores[right_arm][c]["r@5"] for c in cids},
                group_by_cid,
                samples=bootstrap_samples,
                seed=seed,
            ),
            "f1@1": clustered_paired_bootstrap(
                {c: per_arm_case_scores[left_arm][c]["f1@1"] for c in cids},
                {c: per_arm_case_scores[right_arm][c]["f1@1"] for c in cids},
                group_by_cid,
                samples=bootstrap_samples,
                seed=seed,
            ),
            "p@5_case_level": paired_bootstrap(
                {c: per_arm_case_scores[left_arm][c]["p@5"] for c in cids},
                {c: per_arm_case_scores[right_arm][c]["p@5"] for c in cids},
                samples=min(2000, bootstrap_samples),
                seed=seed,
            ),
        }

    all_cids = sorted(stratum_by_cid)
    contrast_results = []
    for left_arm, right_arm, desc in CONTRASTS:
        if left_arm in arms and right_arm in arms:
            res = _contrast(left_arm, right_arm, all_cids)
            if res:
                res["label"] = desc
                contrast_results.append(res)

    stratified = {}
    for st in ("H2", "H1", "H0"):
        cids_st = [c for c in all_cids if stratum_by_cid[c] == st]
        stratified[st] = {
            "n": len(cids_st),
            "arm_p5": {a: round(_mean([per_arm_case_scores[a][c]["p@5"] for c in cids_st]), 4) for a in arms} if cids_st else {},
            "arm_r5": {a: round(_mean([per_arm_case_scores[a][c]["r@5"] for c in cids_st]), 4) for a in arms} if cids_st else {},
            "skill_only_vs_s0": _contrast("M2_Skill_only", "M0_S0", cids_st),
            "full_vs_kg_only": _contrast("M5_KG_FullSkill", "M1_KG_only", cids_st),
            "full_vs_doc_hr": _contrast("M5_KG_FullSkill", "M4_KG_Doc_HerbRules", cids_st),
            "full_vs_shuffled": _contrast("M5_KG_FullSkill", "M6_KG_ShuffledSkill", cids_st),
        }

    summary = {
        "strict_neutral_slot": True,
        "library_path": lib_path,
        "n_cases": n_cases,
        "n_text_groups": len(set(group_by_cid.values())),
        "retrieval_config": {
            "min_skill_score": min_score,
            "min_skill_evidence": min_ev,
            "max_skills": max_sk,
            "include_links": include_links,
            "link_min_score": link_min_score,
        },
        "arm_summary": arm_summary,
        "contrasts": contrast_results,
        "stratified": stratified,
        "usage": llm.usage_snapshot(),
    }
    if gate_stats is not None:
        summary["evidence_gate"] = gate_stats
    save_json(out_dir / "results.json", summary)
    save_json(out_dir / "usage.json", llm.usage_snapshot())
    return summary


def render_markdown(summary: dict, title: str) -> str:
    lines = [
        f"# {title}",
        "",
        "> **严格去混淆实验协议**：",
        "> - 所有对照臂共享完全相同的系统提示词（`PRESCRIBE_PURE`）、完全相同的中性槽位（`slot={id:\"S\", kind:\"prescribe\", temperature:0.0}`，零臂特异性指令），唯一变量是注入的数据字段；",
        "> - `temperature=0.0` 下输入字节完全一致的对照臂复用同一推理结果（消除未干预病例上的随机噪声），并明确汇报实际受干预病例数 `n_treated`；",
        f"> - 所有置信区间均为按独立 `text_key` 组（共 **{summary['n_text_groups']}** 个独立文本组 / **{summary['n_cases']}** 例）执行的 **10,000 次聚类配对 Bootstrap**；",
        f"> - 配置：`library={summary['library_path']}`，检索参数 `{summary['retrieval_config']}`，`pure_skill=true`（主方法观察对象为 **`M2_Skill_only`**，`M5_KG_FullSkill` 为知识增强版）。",
        "",
        "## 1. 对照臂总体表现",
        "",
        "| 对照臂 | 说明 | P@5 | R@5 | F1@5 | F1@1 | NDCG@5 | Cat-F1 | Safety | Avg Len |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, s in summary["arm_summary"].items():
        lines.append(
            f"| `{arm}` | {s['description']} | **{_pct(s['p@5'])}** | **{_pct(s['r@5'])}** | "
            f"{_pct(s['f1@5'])} | {_pct(s['f1@1'])} | {_pct(s['ndcg@5'])} | {_pct(s['cat_f1'])} | "
            f"{_pct(s['safety'])} | {s['len_pred']:.2f} |"
        )
    lines.append("")
    lines.append("## 2. 关键配对净贡献检验（10,000 次独立文本组聚类 Bootstrap 95% CI）")
    lines.append("")
    lines.append("| 对比项 | 检验问题 | 受干预例数 | `ΔP@5` (95% CI) | `ΔR@5` (95% CI) | `ΔF1@1` (95% CI) |")
    lines.append("|---|---|---:|---|---|---|")
    for c in summary["contrasts"]:
        lines.append(
            f"| `{c['left']} − {c['right']}` | {c['label']} | {c['n_treated']}/{c['n']} | "
            f"{_pp(c['p@5']['mean_difference'])} {_ci(c['p@5'])} | "
            f"{_pp(c['r@5']['mean_difference'])} {_ci(c['r@5'])} | "
            f"{_pp(c['f1@1']['mean_difference'])} {_ci(c['f1@1'])} |"
        )
    lines.append("")
    lines.append("## 3. 按命中层级拆解（`H2` 方证卡 / `H1` 仅药症卡 / `H0` 仅总纲）")
    lines.append("")
    lines.append("| 层级 | n | `M0_S0` P@5 | `M1_KG` P@5 | `M2_Skill` P@5 | `M4_DocHR` P@5 | `M5_Full` P@5 | `M6_Shuf` P@5 | `M2−M0` ΔP@5 | `M5−M1` ΔP@5 | `M5−M6` ΔP@5 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for st in ("H2", "H1", "H0"):
        row = summary["stratified"].get(st, {})
        n = row.get("n", 0)
        if not n:
            lines.append(f"| **{st}** | 0 | — | — | — | — | — | — | — | — | — |")
            continue
        ap = row["arm_p5"]
        d20 = row["skill_only_vs_s0"]
        d51 = row["full_vs_kg_only"]
        d56 = row["full_vs_shuffled"]
        def _fmt(arm_k: str) -> str:
            return _pct(ap[arm_k]) if arm_k in ap else "—"
        lines.append(
            f"| **{st}** | {n} | {_fmt('M0_S0')} | {_fmt('M1_KG_only')} | {_fmt('M2_Skill_only')} | "
            f"{_fmt('M4_KG_Doc_HerbRules')} | {_fmt('M5_KG_FullSkill')} | {_fmt('M6_KG_ShuffledSkill')} | "
            f"{_pp(d20['p@5']['mean_difference']) if d20 else '—'} | "
            f"{_pp(d51['p@5']['mean_difference']) if d51 else '—'} | "
            f"{_pp(d56['p@5']['mean_difference']) if d56 else '—'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Strict neutral-slot independent contribution verification")
    parser.add_argument("--library", required=True, help="Path to frozen library.json")
    parser.add_argument("--config", default="configs/pure_skill.yaml")
    parser.add_argument("--out", required=True, help="Output run directory")
    parser.add_argument("--cache_path", default="", help="Optional shared SQLite cache path")
    parser.add_argument("--report_md", default="reports/step15_skill_contribution.md")
    parser.add_argument("--report_json", default="reports/step15_skill_contribution.json")
    parser.add_argument("--title", default="在线演化 Skill 独立贡献验证报告（严格去混淆协议）")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default="openai_compatible")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--arms", default="", help="Comma-separated subset of arms (default: all 7)")
    parser.add_argument("--include_links", choices=["true", "false"], default="true")
    parser.add_argument("--link_min_score", type=float, default=None)
    parser.add_argument("--avoid_min_support", type=int, default=0)
    parser.add_argument("--clear_syndrome_avoid", action="store_true", default=False)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(ARM_ORDER)
    invalid_arms = [a for a in arms if a not in ARM_ORDER]
    if invalid_arms:
        raise ValueError(f"unknown arms: {invalid_arms}")

    overrides = list(args.set) + [f"llm.provider={args.llm}"]
    cfg = load_config(args.config, overrides)
    kb, splits, _ = resources_from_config(cfg)
    assert_pure_skill_runtime(cfg, kb)
    eval_cases = splits[args.split][: args.n] if args.n > 0 else splits[args.split]
    graph = SkillGraph.load(args.library)

    out_dir = Path(args.out)
    cache_path = Path(args.cache_path) if args.cache_path else (out_dir / "llm_cache.sqlite")
    llm = make_llm(cfg, cache_path)
    try:
        summary = run_verification(
            cfg,
            kb,
            llm,
            graph,
            eval_cases,
            out_dir,
            arms=arms,
            lib_path=args.library,
            workers=args.workers,
            include_links=(args.include_links == "true"),
            link_min_score=args.link_min_score,
            bootstrap_samples=args.bootstrap,
            train_cases=splits["train"] if (args.avoid_min_support > 0 or args.clear_syndrome_avoid) else None,
            avoid_min_support=args.avoid_min_support,
            clear_syndrome_avoid=args.clear_syndrome_avoid,
        )
    finally:
        llm.close()

    md = render_markdown(summary, args.title)
    Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_md).write_text(md, encoding="utf-8")
    Path(args.report_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[verify] wrote {args.report_md} and {args.report_json}")
    for arm, s in summary["arm_summary"].items():
        print(f"  {arm:22s}: P@5={s['p@5']:.4f} R@5={s['r@5']:.4f} F1@1={s['f1@1']:.4f}")


if __name__ == "__main__":
    main()
