#!/usr/bin/env python3
"""Step 1.5: Controlled Independent Contribution Verification of Online-Evolved Skills.

Answers the core scientific question cleanly without confounds:
  Can a frozen LLM autonomously distill, revise, and accumulate interpretable skills from
  case feedback and use them to improve performance on unseen cases?

Runs 7 strictly controlled arms on the SAME unseen val cases with identical prompt template
(PRESCRIBE_PURE), identical temperature (0.0), and strict pure_skill=true runtime assertions:
  M0_S0               : Frozen LLM alone (no KG, no skills)
  M1_KG_only          : Frozen LLM + read-only TCM-KG only (0 learned skills)
  M2_Skill_only       : Frozen LLM + online-evolved SkillGraph ONLY (NO KG!)
  M3_KG_Doctrine      : Frozen LLM + read-only KG + evolved doctrine only
  M4_KG_Doc_HerbRules : Frozen LLM + read-only KG + doctrine + herb_rules (no syndrome cards)
  M5_KG_FullSkill     : Frozen LLM + read-only KG + full SkillGraph (doctrine + herb_rules + syndrome)
  M6_KG_ShuffledSkill : Frozen LLM + read-only KG + doctrine + case-mismatched (shuffled) skills placebo

All predictions are persisted to disk BEFORE accessing gold case.herbs.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
    "M1_KG_only": "冻结大模型 + 只读TCM-KG（零演化技能）",
    "M2_Skill_only": "冻结大模型 + 纯在线演化SkillGraph（无KG）",
    "M3_KG_Doctrine": "冻结大模型 + 只读KG + 仅总纲(doctrine)",
    "M4_KG_Doc_HerbRules": "冻结大模型 + 只读KG + 总纲 + 药症卡(herb_rules)",
    "M5_KG_FullSkill": "冻结大模型 + 只读KG + 完整SkillGraph(含方证卡)",
    "M6_KG_ShuffledSkill": "对照组：只读KG + 总纲 + 错配(打乱)方证/药症卡",
}

CONTRASTS = [
    ("M2_Skill_only", "M0_S0", "纯 Skill 独立增益（零 KG）"),
    ("M5_KG_FullSkill", "M1_KG_only", "在只读 KG 之上的 SkillGraph 净增益"),
    ("M1_KG_only", "M0_S0", "静态只读 TCM-KG 自身增益（非学习）"),
    ("M3_KG_Doctrine", "M1_KG_only", "全局总纲(doctrine)相对 KG 的增量"),
    ("M4_KG_Doc_HerbRules", "M3_KG_Doctrine", "药症卡(herb_rules)相对 KG+总纲 的增量"),
    ("M5_KG_FullSkill", "M4_KG_Doc_HerbRules", "方证卡(syndrome)相对 KG+总纲+药症卡 的增量"),
    ("M5_KG_FullSkill", "M6_KG_ShuffledSkill", "对症技能卡 vs 错配安慰剂卡（排除提示词长度效应）"),
    ("M5_KG_FullSkill", "M0_S0", "完整纯 Skill 系统相对纯大模型 S0 总增益"),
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
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.3f})"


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
    slot_meta: dict = {"id": arm, "kind": "baseline" if arm == "M0_S0" else "skill_ablation", "temperature": 0.0}
    if arm in {"M2_Skill_only", "M5_KG_FullSkill"}:
        slot_meta["skills"] = skill_views
        slot_meta["principle"] = "严格按【理—法—方—药】结合已在线演化沉淀的全局古方总纲、方证技能卡与药症微技能独立辨证开方，将最核心必用5药居前5位"
    elif arm == "M6_KG_ShuffledSkill":
        slot_meta["skills"] = shuffled_skill_views
        slot_meta["principle"] = "严格按【理—法—方—药】结合已在线演化沉淀的全局古方总纲、方证技能卡与药症微技能独立辨证开方，将最核心必用5药居前5位"
    elif arm == "M1_KG_only":
        slot_meta["principle"] = "严格按【理—法—方—药】结合只读中医知识图谱独立辨证开方，将最核心必用5药居前5位"
    elif arm == "M3_KG_Doctrine":
        slot_meta["principle"] = "严格按【理—法—方—药】结合只读中医知识图谱与全局古方总纲独立辨证开方，将最核心必用5药居前5位"
    elif arm == "M4_KG_Doc_HerbRules":
        slot_meta["principle"] = "严格按【理—法—方—药】结合只读中医知识图谱、全局古方总纲与药症微技能独立辨证开方，将最核心必用5药居前5位"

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
    workers: int = 3,
    bootstrap_samples: int = 2000,
    seed: int = 42,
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

    proto = protocol_signature(cfg, {"kb": kb.signature(), "library_path": lib_path, "arms": arms})
    save_json(out_dir / "protocol.json", proto)

    explorer = Explorer(cfg, kb, llm)
    use_static_vocab = cfg.llm.provider != "mock"
    vocab_text = explorer._vocab_text if use_static_vocab else None
    vocab_list = None if use_static_vocab else kb.lexicon.labels
    min_score = float(getattr(cfg.explorer, "min_skill_score", 0.20))
    min_ev = int(getattr(cfg.explorer, "min_skill_evidence", 2))
    max_sk = int(getattr(cfg.explorer, "max_skills", 3))

    # Stage 1 (Pre-reveal): compute deterministic retrieval contexts for all cases WITHOUT reading case.herbs.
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
        knowledge = explorer._knowledge(case.text)
        doc_cards = graph.retrieve_doctrine(exclude_cid=case.cid)
        syn_scored = graph.retrieve_with_scores(
            case.text,
            kb,
            limit=max_sk,
            include_links=cfg.evolver.differential_links and max_sk > 1,
            exclude_cid=case.cid,
            min_score=min_score,
            min_evidence=min_ev,
            encoder=None,
        )
        hr_cards = graph.retrieve_herb_rules(case.text, kb, limit=5, exclude_cid=case.cid)
        pre_contexts.append({
            "case": case,
            "public": case.public(),
            "knowledge": knowledge,
            "doc_views": [c.prompt_view() for c in doc_cards],
            "rule_views": [c.prompt_view() for c in hr_cards],
            "skill_views": [c.prompt_view() for _, c in syn_scored[:max_sk]],
            "herb_rule_ids": [c.sid for c in hr_cards],
            "syndrome_ids": [c.sid for _, c in syn_scored[:max_sk]],
        })

    # Construct deterministic mismatched (shuffled) skills for M6 placebo control:
    # same count of syndrome cards & herb_rules as M5 on this case, drawn from non-matching cards!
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

    # Build flat list of (case_idx, arm) jobs so a SINGLE ThreadPoolExecutor caps concurrency strictly at `workers`.
    jobs = []
    cached_rollouts: dict[str, dict] = {}
    for idx, ctx in enumerate(pre_contexts):
        cid = ctx["public"]["cid"]
        rpath = ro_dir / f"{cid}.json"
        if rpath.exists():
            saved = read_json(rpath)
            if saved.get("case") == ctx["public"] and all(a in saved.get("arms", {}) for a in arms):
                cached_rollouts[cid] = saved
                continue
        for arm in arms:
            jobs.append((idx, arm))

    t0 = time.monotonic()
    print(f"[step1.5] running {len(jobs)} arm calls across {n_cases} cases (workers={workers}, cached_cases={len(cached_rollouts)})...", flush=True)

    def run_one(job: tuple[int, str]) -> tuple[int, str, dict, list[dict]]:
        idx, arm = job
        ctx = pre_contexts[idx]
        cid = ctx["public"]["cid"]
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
        resp = llm.chat_json(req, temperature=0.0, sample_key=f"{cid}:step15:{arm}", task="prescribe")
        cand = _parse_prescription(arm, resp, kb, cfg.explorer.max_herbs, bool(getattr(cfg.explorer, "strict_vocab", False)))
        return idx, arm, cand.to_dict(), req

    arm_results: dict[int, dict[str, dict]] = {}
    arm_prompts: dict[int, dict[str, list[dict]]] = {}
    if jobs:
        eff_workers = 1 if cfg.llm.provider == "mock" else max(1, workers)
        if eff_workers > 1:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                done = 0
                for idx, arm, cand_d, req in pool.map(run_one, jobs):
                    arm_results.setdefault(idx, {})[arm] = cand_d
                    arm_prompts.setdefault(idx, {})[arm] = req
                    done += 1
                    if done % 25 == 0 or done == len(jobs):
                        print(f"[step1.5] progress {done}/{len(jobs)} ({100 * done / len(jobs):.0f}%) in {time.monotonic() - t0:.1f}s", flush=True)
        else:
            for idx, arm, cand_d, req in map(run_one, jobs):
                arm_results.setdefault(idx, {})[arm] = cand_d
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
                "case": ctx["public"],
                "stratum": stratum,
                "syndrome_ids": ctx["syndrome_ids"],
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
    for ctx, ro in zip(pre_contexts, all_rollouts):
        case = ctx["case"]
        cid = case.cid
        gold = list(case.herbs)
        stratum_by_cid[cid] = ro["stratum"]
        for arm in arms:
            cd = ro["arms"][arm]
            per_arm_case_scores[arm][cid] = _score_arm_case(cd.get("herbs", []), bool(cd.get("ok", False)), gold, kb)

    arm_summary = {}
    for arm in arms:
        rows = list(per_arm_case_scores[arm].values())
        arm_summary[arm] = {
            "description": ARM_DESCRIPTIONS.get(arm, arm),
            "n": len(rows),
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
        return {
            "n": len(cids),
            "left": left_arm,
            "right": right_arm,
            "p@5": paired_bootstrap(
                {c: per_arm_case_scores[left_arm][c]["p@5"] for c in cids},
                {c: per_arm_case_scores[right_arm][c]["p@5"] for c in cids},
                samples=bootstrap_samples,
                seed=seed,
            ),
            "r@5": paired_bootstrap(
                {c: per_arm_case_scores[left_arm][c]["r@5"] for c in cids},
                {c: per_arm_case_scores[right_arm][c]["r@5"] for c in cids},
                samples=bootstrap_samples,
                seed=seed,
            ),
            "f1@1": paired_bootstrap(
                {c: per_arm_case_scores[left_arm][c]["f1@1"] for c in cids},
                {c: per_arm_case_scores[right_arm][c]["f1@1"] for c in cids},
                samples=bootstrap_samples,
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

    # Stratified contrasts across H2 / H1 / H0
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
        "library_path": lib_path,
        "n_cases": n_cases,
        "retrieval_config": {
            "min_skill_score": min_score,
            "min_skill_evidence": min_ev,
            "max_skills": max_sk,
        },
        "arm_summary": arm_summary,
        "contrasts": contrast_results,
        "stratified": stratified,
        "usage": llm.usage_snapshot(),
    }
    save_json(out_dir / "results.json", summary)
    save_json(out_dir / "usage.json", llm.usage_snapshot())
    return summary


def render_markdown(summary: dict, title: str) -> str:
    lines = [
        f"# {title}",
        "",
        "> **研究核心命题**：冻结大模型能否通过不断接收病例反馈，自主提炼、修正、积累可解释的技能，并利用这些技能持续提升未见病例上的表现？",
        ">",
        f"> **评测配置**：`library={summary['library_path']}`，未见 `val` 集 `n={summary['n_cases']}`，检索参数 `{summary['retrieval_config']}`，`pure_skill=true`（零 RuleBook / 零 Prior / 零外部编码器 / 零外部方库），所有 7 个对照臂采用完全相同的 `PRESCRIBE_PURE` 模板与 `temperature=0.0`。",
        "",
        "## 1. 七对照臂总体表现（严格同集同模板）",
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
    lines.append("## 2. 关键配对净贡献检验（2000 次 Paired Bootstrap 95% CI）")
    lines.append("")
    lines.append("| 对比项 | 检验问题 | `ΔP@5` (95% CI) | `ΔR@5` (95% CI) | `ΔF1@1` (95% CI) |")
    lines.append("|---|---|---|---|---|")
    for c in summary["contrasts"]:
        lines.append(
            f"| `{c['left']} − {c['right']}` | {c['label']} | "
            f"{_pp(c['p@5']['mean_difference'])} {_ci(c['p@5'])} | "
            f"{_pp(c['r@5']['mean_difference'])} {_ci(c['r@5'])} | "
            f"{_pp(c['f1@1']['mean_difference'])} {_ci(c['f1@1'])} |"
        )
    lines.append("")
    lines.append("## 3. 按命中层级拆解（`H2` 方证卡 / `H1` 仅药症卡 / `H0` 仅总纲）")
    lines.append("")
    lines.append("| 层级 | n | `M0_S0` P@5 | `M1_KG` P@5 | `M2_Skill` P@5 | `M5_Full` P@5 | `M6_Shuf` P@5 | `M2−M0` ΔP@5 | `M5−M1` ΔP@5 | `M5−M6` ΔP@5 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for st in ("H2", "H1", "H0"):
        row = summary["stratified"].get(st, {})
        n = row.get("n", 0)
        if not n:
            lines.append(f"| **{st}** | 0 | — | — | — | — | — | — | — | — |")
            continue
        ap = row["arm_p5"]
        d20 = row["skill_only_vs_s0"]
        d51 = row["full_vs_kg_only"]
        d56 = row["full_vs_shuffled"]
        lines.append(
            f"| **{st}** | {n} | {_pct(ap.get('M0_S0', 0.0))} | {_pct(ap.get('M1_KG_only', 0.0))} | "
            f"{_pct(ap.get('M2_Skill_only', 0.0))} | {_pct(ap.get('M5_KG_FullSkill', 0.0))} | "
            f"{_pct(ap.get('M6_KG_ShuffledSkill', 0.0))} | "
            f"{_pp(d20['p@5']['mean_difference']) if d20 else '—'} | "
            f"{_pp(d51['p@5']['mean_difference']) if d51 else '—'} | "
            f"{_pp(d56['p@5']['mean_difference']) if d56 else '—'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Step 1.5: Verify independent contribution of evolved SkillGraph")
    parser.add_argument("--library", required=True, help="Path to frozen library.json")
    parser.add_argument("--config", default="configs/pure_skill.yaml")
    parser.add_argument("--out", required=True, help="Output run directory")
    parser.add_argument("--report_md", default="reports/step15_skill_contribution.md")
    parser.add_argument("--report_json", default="reports/step15_skill_contribution.json")
    parser.add_argument("--title", default="第 1.5 步：在线演化 Skill 独立贡献验证报告")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default="openai_compatible")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--arms", default="", help="Comma-separated subset of arms (default: all 7)")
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
    llm = make_llm(cfg, out_dir / "llm_cache.sqlite")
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
        )
    finally:
        llm.close()

    md = render_markdown(summary, args.title)
    Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_md).write_text(md, encoding="utf-8")
    Path(args.report_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[step1.5] wrote {args.report_md} and {args.report_json}")
    for arm, s in summary["arm_summary"].items():
        print(f"  {arm:22s}: P@5={s['p@5']:.4f} R@5={s['r@5']:.4f} F1@1={s['f1@1']:.4f}")


if __name__ == "__main__":
    main()
