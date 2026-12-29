from __future__ import annotations

import argparse
import collections
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import numpy as np
from run_v8_circuit_breakers import (
    TCM_ALL148_SYS,
    TCM_FACTOR_EXTRACT_SYS,
    DashScopeCachedClient,
    _norm_syn_match,
)

from tcmskill.evo_v8 import (
    DomainSpec,
    FrozenSkillConfig,
    HtTRuleLibrary,
    MonolithicACEPlaybook,
    ProspectiveELONDGate,
    SameNCaseRAG,
    SkillLibrary,
    SkillRule,
    SkillSOP,
    StreamCase,
    chance_corrected_paired_gain,
    format_tcmsd_emr_untruncated,
    load_tcmsd_benchmark,
)
from tcmskill.evo_v8.benchmarks import (
    ZHU_WENFENG_LOC_RULES,
    ZHU_WENFENG_NAT_RULES,
    tcm_factor_skill_id,
)

TCM_SKILL_AUDIT_SYS = (
    "你是一名精通国标 GB/T 16751.2 与《证素辨证学》的主任中医师，正在对住院病历执行【局部原子证素 SOP 精审】。"
    "下面给出完整住院病历（未截断）、前置初筛对目标证素的初始判断（`initial_decisions`），"
    "以及经过统计验证的 1–4 条目标证素技能规范（`target_skill_sops`）。"
    "请你严格逐条执行每个目标证素 SOP 中的规则，仅对这些目标证素输出最终布尔判断（true=成立/提取，false=排除/不提取）。"
    '严格输出 JSON：{"decisions": {"证素名": true/false, ...}}'
)

TCM_FG_ALL148_SYS = (
    "你是一名资深现代中医内科主任医师。请完整阅读住院病历（未截断，含主诉、现病史与四诊舌脉）。"
    "最高优先级：若 `mandatory_expert_overrides` 非空，必须无条件严格执行其中的权威专家强制覆写指令（优先于默认定义与常规偏好）！"
    "其次，参考前置原子证素识别结果（`extracted_atomic_factors`）与经过统计验证的原子证素技能规范"
    "（`active_evolved_factor_sops`，若非空请严格遵循），"
    "结合下面 148 个国家标准证候定义与典型表现，给出最准确的 1 个主证候和前 3 个候选证候（必须从 148 个标准证候名中逐字选取）。"
    '严格输出 JSON：{"primary_syndrome": "...", "top3_syndromes": ["...", "...", "..."]}'
)

LOC_NAMES = [k for k, _ in ZHU_WENFENG_LOC_RULES]
NAT_NAMES = [k for k, _ in ZHU_WENFENG_NAT_RULES]
LOC_SET = set(LOC_NAMES)
NAT_SET = set(NAT_NAMES)

TCM_E2E_SKILL_SYS = (
    "你是一名资深现代中医内科主任医师。请完整阅读住院病历（未截断，含主诉、现病史与四诊舌脉）。"
    "最高优先级：若 `mandatory_expert_overrides` 非空，必须无条件严格执行其中的权威专家强制覆写指令（优先于默认定义与常规偏好）！"
    "其次，严格遵循 `active_evolved_factor_sops`（若非空，均为经过前瞻性统计检验的国标原子证素辨证规则），"
    "再结合下面 148 个国家标准证候定义与典型表现，给出最准确的 1 个主证候和前 3 个候选证候（必须从 148 个标准证候名中逐字选取）。"
    '严格输出 JSON：{"primary_syndrome": "...", "top3_syndromes": ["...", "...", "..."]}'
)

TCM_REFLECT_E2E_FACTOR_SYS = (
    "你是一名精通国标 GB/T 16751.2 与《证素辨证学》的主任中医师，正在修订一条原子证素技能规范（Skill SOP）。"
    "下面通过国标证素规范反推（φ(y_gold) △ φ(y_pred)）精确定位到了该证素在 148 证候辨证中的真实错例（`attributed_mistakes`：含误选 FP 与漏选 FN）"
    "以及跨多种不同证候的正确辨证对照病例。"
    "请严格遵循给定的反思视角（reflection_lens），提炼一条简洁、精准、可跨未见证候组合迁移的临床操作边界规则："
    "1) 明确界定何时应归属/排除该原子证素（例如区分肛肠局部病变大便正常属下焦而非大肠湿热；区分核心病位病性与次要伴随症状；区分易混证素边界）；"
    "2) 严禁死记单一西医病名或单一证候名，严禁过度收窄导致误伤正常真阳性证候（保护跨未见证候泛化能力！）。"
    "严格输出 JSON："
    '{"rule_type": "positive_cue|exclusion_boundary|confusable_differential", '
    '"statement": "1-2句清晰、可由中医专家审阅的证素辨证边界规则", '
    '"inverted_statement": "该规则的逻辑反面（供反事实忠实性检验）"}'
)

TCM_TIGHTEN_E2E_SYS = (
    "你是一名主任中医师，正在对一条候选原子证素规则做【外科手术式硬反例收紧】。"
    "下面这条规则修好了若干历史错例，但误伤了 `broken_past_cases` 中原本辨对的病例。"
    "请保留其修正主要错误的核心判断，同时加入明确、窄化的临床边界条件，确保不再误伤这些反例，且保持可跨未见证候迁移。"
    "严格输出 JSON："
    '{"rule_type": "positive_cue|exclusion_boundary|confusable_differential", '
    '"statement": "1-2句收紧后的精准临床规则", '
    '"inverted_statement": "该规则的逻辑反面"}'
)

TCM_ACE_EVAL_SYS = (
    "你是一名中医内科主任医师。请阅读完整住院病历（未截断）与单体 ACE 临床经验手册（`ace_playbook`），"
    "从 148 个国家标准证候中给出最准确的 1 个主证候和前 3 个候选证候。"
    '严格输出 JSON：{"primary_syndrome": "...", "top3_syndromes": ["...", "...", "..."]}'
)

TCM_ACE_REFLECT_SYS = (
    "你正在维护一份中医辨证单体 ACE 经验手册。根据近期辨证错例提炼 1 条简明辨证规则。"
    '严格输出 JSON：{"section": "tcm_syndrome_rules", "content": "1-2句辨证经验"}'
)

TCM_RAG_EVAL_SYS = (
    "你是一名中医内科主任医师。请阅读完整住院病历（未截断），参考相似历史病历及其标准证候（`similar_cases`），"
    "结合 148 个国家标准证候定义，给出最准确的 1 个主证候和前 3 个候选证候（若当前病历与历史病例证候不符，请以客观四诊与国标定义为准）。"
    '严格输出 JSON：{"primary_syndrome": "...", "top3_syndromes": ["...", "...", "..."]}'
)

TCM_LENSES: tuple[str, ...] = (
    "聚焦易混淆病位/病性证素的精准鉴别（如肛周湿热属下焦而非大肠、脾胃/肝胃/心肾主次病位辨别），避免一刀切压制。",
    "聚焦核心主诉与次要伴随症状的主次边界：仅当症状居主诉核心并有舌脉印证时才确立该证素，次要伴随不喧宾夺主。",
    "聚焦四诊舌脉客观组合判据：给出清晰、低误伤的临床触发与排除条件，确保对未见证候组合完全安全。",
)


def _extract_seed_factors(client: DashScopeCachedClient, cid: str, emr_m: str, seed_lib: SkillLibrary) -> set[str]:
    out: set[str] = set()
    for grp, names, valid in [("loc", LOC_NAMES, LOC_SET), ("nat", NAT_NAMES, NAT_SET)]:
        sids = [tcm_factor_skill_id(k) for k in names]
        h = seed_lib.routed_prompt_sha256(sids)[:10]
        label = "病位证素(Location)" if grp == "loc" else "病性证素(Nature)"
        r = client.chat_json(
            TCM_FACTOR_EXTRACT_SYS,
            {"emr": emr_m, "factor_group": label, "skill_sops": seed_lib.render_routed_context(sids)},
            tag=f"tcm_v8_{grp}:{h}:{cid}",
            max_tokens=512,
        )
        out |= {
            str(x.get("factor") or "").strip()
            for x in ((r["data"] or {}).get("active_factors") or [])
            if isinstance(x, dict) and str(x.get("factor") or "").strip() in valid
        }
    return out


def _eval_tcm_fg_one(
    client: DashScopeCachedClient,
    cid: str,
    emr_full: str,
    emr_masked: str,
    seed_f: set[str],
    lib: SkillLibrary,
    defs_txt: str,
    defs_tag: str,
    vocab: list[str],
) -> tuple[str, list[str]]:
    """Factor-Guided All-148: isolated SOP adjudication on evolved factors -> compositional All-148 decoding."""
    edited_sids = [sid for sid in sorted(lib.skills.keys()) if lib.skills[sid].active_rules()]
    af = set(seed_f)
    active_sops: list[dict[str, Any]] = []
    if edited_sids:
        active_sops = [
            {"factor": lib.skills[sid].routing_key.canonical_name, "rules": [r.statement for r in lib.skills[sid].active_rules()]}
            for sid in edited_sids
        ]
        target_names = [x["factor"] for x in active_sops]
        aud_h = lib.routed_prompt_sha256(edited_sids)[:10]
        aud = client.chat_json(
            TCM_SKILL_AUDIT_SYS,
            {"emr": emr_masked, "initial_decisions": {fn: (fn in seed_f) for fn in target_names}, "target_skill_sops": active_sops},
            tag=f"tcm_v87_aud:{aud_h}:{cid}",
            max_tokens=200,
        )
        dec = (aud["data"] or {}).get("decisions") or {}
        if isinstance(dec, dict):
            for fn in target_names:
                if fn in dec:
                    if bool(dec[fn]):
                        af.add(fn)
                    else:
                        af.discard(fn)
    h = lib.routed_prompt_sha256(sorted(lib.skills.keys()))[:10]
    expert_overrides = [
        {"factor": lib.skills[sid].routing_key.canonical_name, "override": r.statement}
        for sid in edited_sids
        for r in lib.skills[sid].active_rules()
        if r.source == "expert_override"
    ]
    payload: dict[str, Any] = {
        "emr": emr_full,
        "extracted_atomic_factors": sorted(af),
        "all_148_official_definitions": defs_txt,
    }
    if active_sops:
        payload["active_evolved_factor_sops"] = active_sops
    if expert_overrides:
        payload["mandatory_expert_overrides"] = expert_overrides
    r = client.chat_json(TCM_FG_ALL148_SYS, payload, tag=f"tcm_v87_fg_{defs_tag}:{h}:{cid}", max_tokens=256)
    rd = r["data"] or {}
    p1 = _norm_syn_match(str(rd.get("primary_syndrome") or ""), vocab)
    t3 = [_norm_syn_match(str(x), vocab) for x in (rd.get("top3_syndromes") or [])[:3]]
    if p1 and p1 not in t3:
        t3 = [p1, *t3[:2]]
    return p1, t3


def _eval_tcm_e2e_one(
    client: DashScopeCachedClient,
    cid: str,
    emr_full: str,
    lib: SkillLibrary,
    defs_txt: str,
    defs_tag: str,
    vocab: list[str],
    *,
    extra_candidate: SkillRule | None = None,
) -> tuple[str, list[str]]:
    """Direct End-to-End 148-Syndrome prediction guided ONLY by active modular atomic factor Skill SOPs."""
    all_sids = sorted(lib.skills.keys())
    sops_ctx = lib.render_routed_context(all_sids, extra_candidate=extra_candidate)
    active_sops = [
        {
            "skill_id": s["skill_id"],
            "factor": s["competency"],
            "rules": s["operational_grounding_rules"],
        }
        for s in sops_ctx
        if s.get("operational_grounding_rules")
    ]
    h = lib.routed_prompt_sha256(all_sids, extra_candidate=extra_candidate)[:10]
    expert_overrides = [
        {"skill_id": sid, "factor": lib.skills[sid].routing_key.canonical_name, "override": r.statement}
        for sid in all_sids
        for r in lib.skills[sid].active_rules()
        if r.source == "expert_override"
    ]
    payload: dict[str, Any] = {
        "emr": emr_full,
        "all_148_official_definitions": defs_txt,
    }
    if active_sops:
        payload["active_evolved_factor_sops"] = active_sops
    if expert_overrides:
        payload["mandatory_expert_overrides"] = expert_overrides
    r = client.chat_json(
        TCM_E2E_SKILL_SYS,
        payload,
        tag=f"tcm_v86b_{defs_tag}:{h}:{cid}",
        max_tokens=256,
    )
    rd = r["data"] or {}
    p1 = _norm_syn_match(str(rd.get("primary_syndrome") or ""), vocab)
    t3 = [_norm_syn_match(str(x), vocab) for x in (rd.get("top3_syndromes") or [])[:3]]
    if p1 and p1 not in t3:
        t3 = [p1, *t3[:2]]
    return p1, t3


def _apply_bundle(lib: SkillLibrary, bundle_rules: tuple[SkillRule, ...]) -> SkillLibrary:
    cl = lib.clone()
    for r in bundle_rules:
        rc = SkillRule.from_dict(r.to_dict())
        rc.status = "active"
        cl.skills[rc.skill_id].rules.append(rc)
    return cl


def _screen_e2e_rule_on_past(
    client: DashScopeCachedClient,
    lib: SkillLibrary,
    cand_rule: SkillRule,
    screen_items: list[tuple[StreamCase, str]],
    defs_txt: str,
    vocab: list[str],
    *,
    workers: int,
) -> dict[str, Any]:
    def _one(it: tuple[StreamCase, str]) -> tuple[StreamCase, str, str]:
        c_s, bp = it
        cp, _ = _eval_tcm_e2e_one(client, c_s.case_id, c_s.text, lib, defs_txt, "alpha", vocab, extra_candidate=cand_rule)
        return c_s, bp, cp

    with ThreadPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_one, screen_items))

    wins = 0
    losses = 0
    fixed_cids: set[str] = set()
    broken_cases: list[dict[str, str]] = []
    for c_s, bp, cp in res:
        if cp == c_s.gold_output and bp != c_s.gold_output:
            wins += 1
            fixed_cids.add(c_s.case_id)
        elif bp == c_s.gold_output and cp != c_s.gold_output:
            losses += 1
            broken_cases.append({"cid": c_s.case_id, "cluster": c_s.cluster_id, "gold": str(c_s.gold_output), "wrong_pred": cp, "emr": c_s.text[:1400]})
    return {
        "wins": wins,
        "losses": losses,
        "score": wins - 2 * losses,
        "fixed_cids": fixed_cids,
        "broken_cases": broken_cases,
    }


def _run_tcm_e2e_stream_v86b(
    client: DashScopeCachedClient,
    spec: DomainSpec,
    stream_cases: list[StreamCase],
    syn_factors: dict[str, set[str]],
    train_seen_syns: list[str],
    defs_alpha: str,
    vocab: list[str],
    cfg: FrozenSkillConfig,
    *,
    workers: int,
    stream_label: str,
    epoch_steps: tuple[int, ...] = (90, 210, 340, 470),
    max_bundle_skills: int = 3,
    best_of_k: int = 3,
) -> tuple[SkillLibrary, SkillLibrary, ProspectiveELONDGate, dict[str, Any]]:
    """v8.6b: Specification-Inverted Atomic Factor Evolution directly on E2E-All148 + Grid-Mixture Betting (e-LOND & e-BH)."""
    lib = spec.seed_library.clone()
    gate = ProspectiveELONDGate(cfg)
    fault_buf: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    pos_by_syn: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    past_syn_counts: dict[str, int] = collections.defaultdict(int)
    revealed_hist: list[tuple[StreamCase, str]] = []
    prop_counter = 0
    bundle_counter = 0
    epoch_set = set(epoch_steps)

    prefetched_sig = ""
    prefetched_until = 0

    for step_idx, case in enumerate(stream_cases, 1):
        active_hyps = gate.active_testing_all()
        cur_sig = f"{lib.active_rule_count()}:{gate.summary()['total_proposed']}"
        if cur_sig != prefetched_sig or step_idx > prefetched_until:
            end_i = min(len(stream_cases), step_idx - 1 + 64)
            chunk = stream_cases[step_idx - 1 : end_i]
            pre_tasks: list[tuple[str, str, SkillLibrary]] = []
            cand_pre = {
                h.rule.rule_id: _apply_bundle(lib, h.bundle_rules if h.bundle_rules else (h.rule,))
                for h in active_hyps
            }
            for off, c_p in enumerate(chunk):
                s_p = step_idx + off
                pre_tasks.append((c_p.case_id, c_p.text, lib))
                for h in active_hyps:
                    if (
                        s_p > h.rule.proposed_at_step
                        and c_p.case_id not in h.rule.proposal_case_ids
                        and c_p.cluster_id not in h.rule.proposal_cluster_ids
                    ):
                        pre_tasks.append((c_p.case_id, c_p.text, cand_pre[h.rule.rule_id]))

            def _pre_t(t_in: tuple[str, str, SkillLibrary]) -> None:
                _eval_tcm_e2e_one(client, t_in[0], t_in[1], t_in[2], defs_alpha, "alpha", vocab)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_pre_t, pre_tasks))
            prefetched_sig = cur_sig
            prefetched_until = end_i

        testing_hyps = [
            (h, _apply_bundle(lib, h.bundle_rules if h.bundle_rules else (h.rule,)))
            for h in active_hyps
            if step_idx > h.rule.proposed_at_step
            and case.case_id not in h.rule.proposal_case_ids
            and case.cluster_id not in h.rule.proposal_cluster_ids
        ]
        tasks: list[tuple[str, SkillLibrary]] = [("__base__", lib), *[(h.rule.rule_id, cl) for h, cl in testing_hyps]]

        def _do_one(t_in: tuple[str, SkillLibrary], _cid: str = case.case_id, _txt: str = case.text) -> tuple[str, str]:
            p1, _ = _eval_tcm_e2e_one(client, _cid, _txt, t_in[1], defs_alpha, "alpha", vocab)
            return t_in[0], p1

        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                preds = dict(pool.map(_do_one, tasks))
        else:
            preds = dict([_do_one(tasks[0])])

        base_pred = preds["__base__"]
        gold = str(case.gold_output)

        # Reveal gold -> exact end-to-end chance-corrected paired gain (prior_smooth=0.0) into Mixture Betting e-LOND!
        newly_accepted: list[str] = []
        for h, _ in testing_hyps:
            c_pred = preds[h.rule.rule_id]
            if c_pred == base_pred:
                diff_cc = 0.0
            else:
                delta_map = {c_pred: 1.0, base_pred: -1.0}
                diff_cc = chance_corrected_paired_gain(delta_map, gold, past_syn_counts, train_seen_syns, prior_smooth=0.0)
            st = gate.observe(
                h.rule.rule_id,
                case_step=step_idx,
                case_id=case.case_id,
                cluster_id=case.cluster_id,
                diff_d=diff_cc,
            )
            if st == "accepted":
                brs = h.bundle_rules if h.bundle_rules else (h.rule,)
                for br in brs:
                    lib.skills[br.skill_id].add_or_consolidate_rule(br, max_rules_per_skill=cfg.max_rules_per_skill)
                    fixed_cids = set(br.provenance.get("past_fixed_cids") or [])
                    fault_buf[br.skill_id] = [m for m in fault_buf[br.skill_id] if m["cid"] not in fixed_cids]
                newly_accepted.append(h.rule.rule_id)

        past_syn_counts[gold] += 1
        revealed_hist.append((case, base_pred))

        # EXACT SPECIFICATION INVERSION: phi(y_gold) symmetric_difference phi(y_pred) -> 37 GB/T atomic factors!
        gold_f = syn_factors.get(gold, set())
        pred_f = syn_factors.get(base_pred, set())
        if base_pred != gold:
            fp_factors = pred_f - gold_f
            fn_factors = gold_f - pred_f
            for f in fp_factors:
                sid = tcm_factor_skill_id(f)
                if sid in lib.skills:
                    fault_buf[sid].append({"cid": case.case_id, "cluster": case.cluster_id, "fault_type": "FP", "gold": gold, "pred": base_pred, "emr": case.text[:1500]})
                    if len(fault_buf[sid]) > 18:
                        fault_buf[sid] = fault_buf[sid][-18:]
            for f in fn_factors:
                sid = tcm_factor_skill_id(f)
                if sid in lib.skills:
                    fault_buf[sid].append({"cid": case.case_id, "cluster": case.cluster_id, "fault_type": "FN", "gold": gold, "pred": base_pred, "emr": case.text[:1500]})
                    if len(fault_buf[sid]) > 18:
                        fault_buf[sid] = fault_buf[sid][-18:]
        else:
            for f in gold_f:
                sid = tcm_factor_skill_id(f)
                if sid in lib.skills:
                    sl = pos_by_syn[sid][gold]
                    sl.append({"cid": case.case_id, "gold": gold, "emr": case.text[:1200]})
                    if len(sl) > 2:
                        pos_by_syn[sid][gold] = sl[-2:]

        # Stage A: Pre-registered Epoch Macro-Bundling directly screened on E2E-All148!
        newly_proposed: list[str] = []
        testing_sids = {
            br.skill_id
            for h in gate.active_testing_all()
            for br in (h.bundle_rules if h.bundle_rules else (h.rule,))
        }
        if (
            step_idx in epoch_set
            and len(gate.active_testing_all()) < cfg.max_concurrent_global
            and gate.summary()["total_proposed"] < 5
        ):
            ready_sids = [sid for sid, buf in fault_buf.items() if len(buf) >= cfg.proposal_batch_k and sid not in testing_sids]
            ready_sids.sort(key=lambda s: (len(lib.skills[s].active_rules()), -len(fault_buf[s]), s))
            screened_rules: list[SkillRule] = []
            touched_cids: set[str] = set()
            touched_clusters: set[str] = set()

            for sid in ready_sids[: max_bundle_skills + 2]:
                if len(screened_rules) >= max_bundle_skills:
                    break
                batch = fault_buf[sid][-10:]
                n_fp = sum(1 for x in batch if x["fault_type"] == "FP")
                n_fn = sum(1 for x in batch if x["fault_type"] == "FN")
                sop: SkillSOP = lib.skills[sid]
                fname = sop.routing_key.canonical_name

                strat_pos: list[dict[str, Any]] = []
                for sn in sorted(pos_by_syn[sid].keys()):
                    strat_pos.append(pos_by_syn[sid][sn][-1])
                    if len(strat_pos) >= 6:
                        break

                err_cids = {x["cid"] for x in batch}
                past_errs = [c for c, _ in revealed_hist if c.case_id in err_cids]
                past_pos = [
                    c for c, bp in reversed(revealed_hist)
                    if c.case_id not in err_cids and bp == c.gold_output and fname in syn_factors.get(str(c.gold_output), set())
                ][:10]
                past_oth = [
                    c for c, bp in reversed(revealed_hist)
                    if c.case_id not in err_cids and bp == c.gold_output and fname not in syn_factors.get(str(c.gold_output), set())
                ][:10]
                scr_cases = past_errs + past_pos + past_oth

                def _b_scr(c_s: StreamCase) -> tuple[StreamCase, str]:
                    bp, _ = _eval_tcm_e2e_one(client, c_s.case_id, c_s.text, lib, defs_alpha, "alpha", vocab)
                    return c_s, bp

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    scr_items = list(pool.map(_b_scr, scr_cases))

                prop_counter += 1
                cur_pc = prop_counter
                base_cids = tuple(sorted(err_cids | {c.case_id for c, _ in scr_items}))
                base_cls = tuple(sorted({x["cluster"] for x in batch}))
                sop_d = sop.render_prompt_dict()
                err_dir = {"n_FP": n_fp, "n_FN": n_fn}

                def _gen_k(
                    k_idx: int,
                    _sid: str = sid,
                    _sd: dict[str, Any] = sop_d,
                    _ed: dict[str, int] = err_dir,
                    _b: list[dict[str, Any]] = batch,
                    _sp: list[dict[str, Any]] = strat_pos,
                    _pc: int = cur_pc,
                    _step: int = step_idx,
                    _bcids: tuple[str, ...] = base_cids,
                    _bcls: tuple[str, ...] = base_cls,
                ) -> SkillRule | None:
                    resp = client.chat_json(
                        TCM_REFLECT_E2E_FACTOR_SYS,
                        {
                            "reflection_lens": TCM_LENSES[k_idx % len(TCM_LENSES)],
                            "skill_sop": _sd,
                            "error_direction_summary": _ed,
                            "attributed_mistakes": _b[-8:],
                            "stratified_correct_contrasts": _sp,
                        },
                        tag=f"tcm_v86b_ref_{stream_label}:{_sid}:p{_pc:03d}:k{k_idx}",
                        max_tokens=384,
                        temperature=0.55 if k_idx > 0 else 0.0,
                    )
                    d = resp["data"] or {}
                    stmt = str(d.get("statement") or "").strip()
                    if not stmt:
                        return None
                    rtype = str(d.get("rule_type") or "confusable_differential").strip()
                    if rtype not in ("positive_cue", "exclusion_boundary", "confusable_differential"):
                        rtype = "confusable_differential"
                    return SkillRule(
                        rule_id=f"{_sid}_p{_pc:03d}k{k_idx}",
                        skill_id=_sid,
                        rule_type=rtype,
                        statement=stmt,
                        inverted_statement=str(d.get("inverted_statement") or "").strip(),
                        proposed_at_step=_step,
                        proposal_case_ids=_bcids,
                        proposal_cluster_ids=_bcls,
                        provenance={"n_proposal_errors": len(_b), "n_fp": _ed["n_FP"], "n_fn": _ed["n_FN"]},
                    )

                with ThreadPoolExecutor(max_workers=min(workers, best_of_k)) as pool:
                    cands = [r for r in pool.map(_gen_k, range(best_of_k)) if r is not None]

                if cands:
                    flat_t = [(cr, c_s) for cr in cands for c_s, _ in scr_items]

                    def _pre_e2e(t_in: tuple[SkillRule, StreamCase]) -> None:
                        _eval_tcm_e2e_one(client, t_in[1].case_id, t_in[1].text, lib, defs_alpha, "alpha", vocab, extra_candidate=t_in[0])

                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        list(pool.map(_pre_e2e, flat_t))

                best_rule: SkillRule | None = None
                best_ev: dict[str, Any] | None = None
                for cr in cands:
                    ev = _screen_e2e_rule_on_past(client, lib, cr, scr_items, defs_alpha, vocab, workers=workers)
                    if best_ev is None or (ev["score"], ev["wins"]) > (best_ev["score"], best_ev["wins"]):
                        best_ev = ev
                        best_rule = cr

                if best_rule is not None and best_ev is not None and best_ev["wins"] >= 2 and best_ev["losses"] >= 1:
                    broken = best_ev["broken_cases"][:4]
                    tight_cids = tuple(sorted(set(best_rule.proposal_case_ids) | {b["cid"] for b in broken}))
                    tight_cls = tuple(sorted(set(best_rule.proposal_cluster_ids) | {b["cluster"] for b in broken}))
                    t_resp = client.chat_json(
                        TCM_TIGHTEN_E2E_SYS,
                        {"skill_sop": sop_d, "proposed_rule": best_rule.statement, "target_mistakes": batch[-6:], "broken_past_cases": broken},
                        tag=f"tcm_v86b_tight_{stream_label}:{sid}:p{cur_pc:03d}",
                        max_tokens=384,
                    )
                    td = t_resp["data"] or {}
                    t_stmt = str(td.get("statement") or "").strip()
                    if t_stmt:
                        t_rtype = str(td.get("rule_type") or best_rule.rule_type).strip()
                        if t_rtype not in ("positive_cue", "exclusion_boundary", "confusable_differential"):
                            t_rtype = best_rule.rule_type
                        t_rule = SkillRule(
                            rule_id=f"{sid}_p{cur_pc:03d}t",
                            skill_id=sid,
                            rule_type=t_rtype,
                            statement=t_stmt,
                            inverted_statement=str(td.get("inverted_statement") or "").strip(),
                            proposed_at_step=step_idx,
                            proposal_case_ids=tight_cids,
                            proposal_cluster_ids=tight_cls,
                            provenance=dict(best_rule.provenance),
                        )
                        t_ev = _screen_e2e_rule_on_past(client, lib, t_rule, scr_items, defs_alpha, vocab, workers=workers)
                        if (t_ev["score"], t_ev["wins"]) > (best_ev["score"], best_ev["wins"]):
                            best_rule = t_rule
                            best_ev = t_ev

                if best_rule is not None and best_ev is not None and best_ev["score"] >= 2 and best_ev["wins"] >= 2 and best_ev["losses"] <= 1:
                    best_rule.provenance["past_screen_wins"] = best_ev["wins"]
                    best_rule.provenance["past_screen_losses"] = best_ev["losses"]
                    best_rule.provenance["past_fixed_cids"] = sorted(best_ev["fixed_cids"])
                    screened_rules.append(best_rule)
                    touched_cids.update(best_rule.proposal_case_ids)
                    touched_clusters.update(best_rule.proposal_cluster_ids)

            if screened_rules:
                bundle_counter += 1
                bid = f"tcm_e2e_r{bundle_counter:02d}"
                gate.register_bundle_proposal(
                    bid,
                    screened_rules,
                    proposed_at_step=step_idx,
                    proposal_case_ids=tuple(sorted(touched_cids)),
                    proposal_cluster_ids=tuple(sorted(touched_clusters)),
                )
                desc_parts = [f"{r.skill_id}(+{r.provenance['past_screen_wins']}/-{r.provenance['past_screen_losses']})" for r in screened_rules]
                newly_proposed.append(f"{bid}({','.join(desc_parts)})")

        if step_idx % 50 == 0 or newly_accepted or newly_proposed:
            print(
                f"  [{stream_label}] step={step_idx:3d}/{len(stream_cases)} | "
                f"testing={len(gate.active_testing_all())} | proposed={gate.summary()['total_proposed']} | "
                f"accepted={gate.n_accepted} | active_rules={lib.active_rule_count()} | "
                f"new_prop={newly_proposed} | new_acc={newly_accepted}",
                flush=True,
            )

    ebh_info = gate.e_bh_milestone_release()
    lib_ebh = spec.seed_library.clone()
    for rid in ebh_info["selected_rule_ids"]:
        h = gate.hypotheses[rid]
        brs = h.bundle_rules if h.bundle_rules else (h.rule,)
        for br in brs:
            rc = SkillRule.from_dict(br.to_dict())
            rc.status = "active"
            rc.provenance = {**rc.provenance, "milestone_e_bh_selected": True, "e_value": round(h.e_proc.e_value, 3)}
            lib_ebh.skills[rc.skill_id].add_or_consolidate_rule(rc, max_rules_per_skill=cfg.max_rules_per_skill)

    return lib, lib_ebh, gate, ebh_info


def main() -> None:
    ap = argparse.ArgumentParser(description="Pilot 2 (v8.7): TCM-SD E2E Spec-Inverted Evolution + Factor-Guided All-148 SOTA.")
    ap.add_argument("--n_stream", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_pilot_tcmsd_v87_s42"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)

    client = DashScopeCachedClient(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        cache_path=args.out / f"llm_cache_{args.model}.sqlite",
        enable_thinking=False,
    )

    bm = load_tcmsd_benchmark(seed=42)
    spec = bm["spec"]
    vocab: list[str] = bm["vocab"]
    kb = bm["kb_by_name"]
    syn_factors: dict[str, set[str]] = bm["syn_factors"]
    train_seen_list: list[str] = bm["train_seen_syns"]
    train_seen_set = set(train_seen_list)
    dev_unseen_list = bm["dev_unseen_syns"]
    dev_unseen_set = set(dev_unseen_list)
    cfg = FrozenSkillConfig()

    all148_alpha = "\n".join(
        f"{s}：{str(kb[s].get('Definition') or '').strip()}｜典型表现：{str(kb[s].get('Typical_performance') or '').strip()}"
        for s in sorted(vocab)
    )
    all148_vocab = "\n".join(
        f"{s}：{str(kb[s].get('Definition') or '').strip()}｜典型表现：{str(kb[s].get('Typical_performance') or '').strip()}"
        for s in vocab
    )

    rng = np.random.default_rng(args.seed)
    tr_seen_all = [r for r in bm["train_all"] if r["norm_syndrome"] in train_seen_set]
    tr_perm = rng.permutation(len(tr_seen_all))
    stream_real: list[StreamCase] = []
    used_uids: set[str] = set()
    for pos, idx in enumerate(tr_perm):
        rec = tr_seen_all[int(idx)]
        uid = str(rec["user_id"])
        if uid in used_uids:
            continue
        used_uids.add(uid)
        stream_real.append(
            StreamCase(
                case_id=f"tcm_tr_{pos:04d}_{uid}",
                cluster_id=uid,
                text=format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False),
                gold_output=rec["norm_syndrome"],
                gold_atoms={},
            )
        )
        if len(stream_real) >= args.n_stream:
            break

    rng_null = np.random.default_rng(999 + args.seed)
    null_perm = rng_null.permutation(len(stream_real))
    stream_null: list[StreamCase] = [
        StreamCase(case_id=c.case_id, cluster_id=c.cluster_id, text=c.text, gold_output=stream_real[int(j)].gold_output, gold_atoms={})
        for c, j in zip(stream_real, null_perm)
    ]

    epoch_steps = tuple(int(args.n_stream * frac) for frac in (0.14, 0.34, 0.56, 0.76))
    print(
        f"=== PILOT 2 (v8.6b): TCM-SD E2E Spec-Inverted Atomic Factor Evolution + Grid-Mixture Betting (N={len(stream_real)}, epochs={epoch_steps}) ===",
        flush=True,
    )
    print("\nStep 1: REAL train_seen E2E evolution...", flush=True)
    lib_real_lond, lib_real_ebh, gate_real, ebh_real = _run_tcm_e2e_stream_v86b(
        client, spec, stream_real, syn_factors, train_seen_list, all148_alpha, vocab, cfg,
        workers=args.workers, stream_label="real", epoch_steps=epoch_steps,
    )
    print("  REAL Online e-LOND Summary:", gate_real.summary(), flush=True)
    print("  REAL Fixed-Milestone e-BH Summary:", ebh_real, flush=True)
    for rid, h in gate_real.hypotheses.items():
        print(
            f"    [real] {rid:18s} st={h.status:18s} seen={h.e_proc.n_obs:3d} disc={h.e_proc.n_disc:3d} "
            f"sum_d={h.e_proc.sum_d:+6.2f} e={h.e_proc.e_value:9.2f} th_lond={gate_real.current_accept_threshold(h):6.1f}",
            flush=True,
        )

    print("\nStep 2: PERMUTED-LABEL NULL stream...", flush=True)
    lib_null_lond, lib_null_ebh, gate_null, ebh_null = _run_tcm_e2e_stream_v86b(
        client, spec, stream_null, syn_factors, train_seen_list, all148_alpha, vocab, cfg,
        workers=args.workers, stream_label="null", epoch_steps=epoch_steps,
    )
    print("  NULL Online e-LOND Summary:", gate_null.summary(), flush=True)
    print("  NULL Fixed-Milestone e-BH Summary:", ebh_null, flush=True)

    print("\nStep 3: Training Monolithic ACE, HtT, and Same-N Case-RAG baselines...", flush=True)
    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.60)
    ace_n = min(len(stream_real), 200)
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    pre_len, pre_until = -1, 0
    for step_idx, c in enumerate(stream_real[:ace_n], 1):
        pb_txt = ace_pb.render_prompt_text()
        if len(ace_pb.bullets) != pre_len or step_idx > pre_until:
            end_a = min(ace_n, step_idx - 1 + 48)
            cl_now = len(ace_pb.bullets)

            def _pre_a(c_p: StreamCase, _t: str = pb_txt, _l: int = cl_now) -> None:
                client.chat_json(
                    TCM_ACE_EVAL_SYS,
                    {"emr": c_p.text, "ace_playbook": _t, "all_148_official_definitions": all148_alpha},
                    tag=f"tcm_ace_tr:{_l}:{c_p.case_id}",
                    max_tokens=192,
                )

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(_pre_a, stream_real[step_idx - 1 : end_a]))
            pre_len, pre_until = cl_now, end_a

        ra = client.chat_json(
            TCM_ACE_EVAL_SYS,
            {"emr": c.text, "ace_playbook": pb_txt, "all_148_official_definitions": all148_alpha},
            tag=f"tcm_ace_tr:{len(ace_pb.bullets)}:{c.case_id}",
            max_tokens=192,
        )
        pa = _norm_syn_match(str((ra["data"] or {}).get("primary_syndrome") or ""), vocab)
        ok_a = pa == c.gold_output
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok_a)
        if not ok_a:
            err_buf.append({"cid": c.case_id, "gold": str(c.gold_output), "pred": pa, "emr": c.text[:1200]})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = client.chat_json(TCM_ACE_REFLECT_SYS, {"recent_mistakes": err_buf}, tag=f"tcm_ace_ref:b{ace_b:03d}", max_tokens=256)
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("tcm_syndrome_rules", cnt, step=step_idx)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []

    rag_n = SameNCaseRAG(analyzer="char", ngram_range=(1, 2), max_features=30000)
    for c in stream_real:
        rag_n.add_revealed(c)

    # Exact CB2 dev set (100 Seen + 100 Unseen across 25 dev_unseen syndromes) + Cross-Disease OOD (N=100)
    rng_ev = np.random.default_rng(42)
    dv_seen_pool = [r for r in bm["dev_all"] if r["norm_syndrome"] in train_seen_set]
    by_us: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in bm["dev_all"]:
        if r["norm_syndrome"] in dev_unseen_set:
            by_us[r["norm_syndrome"]].append(r)
    eval_unseen = [r for s in dev_unseen_list for r in by_us[s][:4]]
    s_idx = rng_ev.choice(len(dv_seen_pool), size=100, replace=False)
    eval_seen = [dv_seen_pool[int(i)] for i in s_idx]
    eval_cases = [(True, r) for r in eval_seen] + [(False, r) for r in eval_unseen]

    held_lcds = set(bm["cross_disease_held_lcds"])
    cd_pool = [r for r in bm["dev_all"] if r["norm_syndrome"] in train_seen_set and r.get("lcd_name") in held_lcds]
    cd_idx = rng_ev.choice(len(cd_pool), size=min(100, len(cd_pool)), replace=False)
    cd_cases = [cd_pool[int(i)] for i in cd_idx]

    print(f"\nStep 4: Evaluating ALL frozen arms on dev GZSL (N={len(eval_cases)}) + Cross-Disease OOD (N={len(cd_cases)})...", flush=True)
    ace_txt = ace_pb.render_prompt_text()
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"

    def _eval_dev_one(item: tuple[int, tuple[bool, dict[str, Any]]]) -> dict[str, Any]:
        ei, (is_seen, rec) = item
        cid = f"dv_{ei:03d}_{rec['user_id']}"
        gold = rec["norm_syndrome"]
        emr_full = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
        emr_masked = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=True)
        sf = _extract_seed_factors(client, cid, emr_masked, spec.seed_library)

        r_a148 = client.chat_json(TCM_ALL148_SYS, {"emr": emr_full, "all_148_official_definitions": all148_alpha}, tag=f"diag_a148_alpha:{cid}", max_tokens=256)
        p_a148 = _norm_syn_match(str((r_a148["data"] or {}).get("primary_syndrome") or ""), vocab)

        r_ace = client.chat_json(TCM_ACE_EVAL_SYS, {"emr": emr_full, "ace_playbook": ace_txt, "all_148_official_definitions": all148_alpha}, tag=f"tcm_ace_va_s{args.seed}:{len(ace_pb.bullets)}:{cid}", max_tokens=192)
        p_ace = _norm_syn_match(str((r_ace["data"] or {}).get("primary_syndrome") or ""), vocab)

        r_htt = client.chat_json(TCM_ACE_EVAL_SYS, {"emr": emr_full, "ace_playbook": htt_txt, "all_148_official_definitions": all148_alpha}, tag=f"tcm_htt_va_s{args.seed}:{len(htt_lib.accepted_rules())}:{cid}", max_tokens=192)
        p_htt = _norm_syn_match(str((r_htt["data"] or {}).get("primary_syndrome") or ""), vocab)

        nbrs = rag_n.retrieve(emr_full, k=5)
        r_rag = client.chat_json(
            TCM_RAG_EVAL_SYS,
            {"emr": emr_full, "similar_cases": [{"sim": round(sc, 3), "syndrome": x.gold_output, "emr": x.text[:800]} for x, sc in nbrs], "all_148_official_definitions": all148_alpha},
            tag=f"tcm_rag{len(stream_real)}_s{args.seed}_alpha:{cid}",
            max_tokens=192,
        )
        p_rag = _norm_syn_match(str((r_rag["data"] or {}).get("primary_syndrome") or ""), vocab)

        out: dict[str, Any] = {
            "cid": cid,
            "is_seen": is_seen,
            "gold": gold,
            "all148_alpha": int(p_a148 == gold),
            "case_rag_alpha": int(p_rag == gold),
            "ace_alpha": int(p_ace == gold),
            "htt_alpha": int(p_htt == gold),
        }
        for name, l_use, d_txt, d_tag in [
            ("fg_seed_alpha", spec.seed_library, all148_alpha, "alpha"),
            ("fg_null_elond_alpha", lib_null_lond, all148_alpha, "alpha"),
            ("fg_null_ebh_alpha", lib_null_ebh, all148_alpha, "alpha"),
            ("fg_evo_elond_alpha", lib_real_lond, all148_alpha, "alpha"),
            ("fg_evo_ebh_alpha", lib_real_ebh, all148_alpha, "alpha"),
            ("fg_evo_elond_cb2vocab", lib_real_lond, all148_vocab, "cb2v"),
            ("fg_evo_ebh_cb2vocab", lib_real_ebh, all148_vocab, "cb2v"),
        ]:
            p1, _ = _eval_tcm_fg_one(client, cid, emr_full, emr_masked, sf, l_use, d_txt, d_tag, vocab)
            out[name] = int(p1 == gold)
        return out

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        dev_rows = list(pool.map(_eval_dev_one, list(enumerate(eval_cases))))
    (args.out / "dev_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8"
    )

    arm_order = [
        "all148_alpha", "case_rag_alpha", "ace_alpha", "htt_alpha",
        "fg_seed_alpha", "fg_null_elond_alpha", "fg_null_ebh_alpha",
        "fg_evo_elond_alpha", "fg_evo_ebh_alpha",
        "fg_evo_elond_cb2vocab", "fg_evo_ebh_cb2vocab",
    ]
    summary_arms: dict[str, Any] = {}
    for arm in arm_order:
        s_h1 = float(np.mean([x[arm] for x in dev_rows if x["is_seen"]]))
        u_h1 = float(np.mean([x[arm] for x in dev_rows if not x["is_seen"]]))
        h_val = (2.0 * s_h1 * u_h1 / (s_h1 + u_h1)) if (s_h1 + u_h1) > 0 else 0.0
        summary_arms[arm] = {"seen_h1": round(s_h1 * 100, 2), "unseen_h1": round(u_h1 * 100, 2), "gzsl_H": round(h_val * 100, 2)}
        print(f"  [{arm:22s}] Seen={s_h1*100:5.1f}% | Unseen={u_h1*100:5.1f}% | GZSL H={h_val*100:5.2f}%", flush=True)

    best_lib = lib_real_ebh if lib_real_ebh.active_rule_count() >= lib_real_lond.active_rule_count() else lib_real_lond

    def _eval_cd_one(item: tuple[int, dict[str, Any]]) -> dict[str, int]:
        ci, rec = item
        cid = f"cd_{ci:03d}_{rec['user_id']}"
        gold = rec["norm_syndrome"]
        emr_f = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
        r_a = client.chat_json(TCM_ALL148_SYS, {"emr": emr_f, "all_148_official_definitions": all148_alpha}, tag=f"cd_a148:{cid}", max_tokens=192)
        p_a = _norm_syn_match(str((r_a["data"] or {}).get("primary_syndrome") or ""), vocab)
        nbrs = rag_n.retrieve(emr_f, k=5)
        r_r = client.chat_json(
            TCM_RAG_EVAL_SYS,
            {"emr": emr_f, "similar_cases": [{"sim": round(sc, 3), "syndrome": x.gold_output, "emr": x.text[:800]} for x, sc in nbrs], "all_148_official_definitions": all148_alpha},
            tag=f"cd_rag{len(stream_real)}:{cid}",
            max_tokens=192,
        )
        p_r = _norm_syn_match(str((r_r["data"] or {}).get("primary_syndrome") or ""), vocab)
        p_s, _ = _eval_tcm_e2e_one(client, cid, emr_f, spec.seed_library, all148_alpha, "alpha", vocab)
        p_e, _ = _eval_tcm_e2e_one(client, cid, emr_f, best_lib, all148_alpha, "alpha", vocab)
        return {"all148": int(p_a == gold), "case_rag": int(p_r == gold), "e2e_seed": int(p_s == gold), "e2e_evolved": int(p_e == gold)}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        cd_rows = list(pool.map(_eval_cd_one, list(enumerate(cd_cases))))
    cd_summary = {k: round(float(np.mean([x[k] for x in cd_rows])) * 100, 2) for k in ("all148", "case_rag", "e2e_seed", "e2e_evolved")}
    print(f"\n  [Cross-Disease OOD N={len(cd_cases)}]:", cd_summary, flush=True)

    # Step 5: Counterfactual Rule Faithfulness + 1-Line TCM Expert Hot-Edit & 100% Locality!
    active_tcm_rules = [
        (sid, r) for sid, sop in sorted(best_lib.skills.items()) for r in sop.active_rules() if r.source == "evolved"
    ]
    faithfulness_rows: list[dict[str, Any]] = []
    if active_tcm_rules:
        print("\nStep 5: Counterfactual Rule Faithfulness Audit on evolved TCM rules...", flush=True)
        for sid, r in active_tcm_rules[:6]:
            lib_abl = best_lib.ablate_rule(sid, r.rule_id)
            lib_inv = best_lib.invert_rule(sid, r.rule_id)
            loc_chk = best_lib.verify_non_routed_locality(lib_abl, {sid})

            def _f_tcm(
                item: tuple[int, tuple[bool, dict[str, Any]]],
                _abl: SkillLibrary = lib_abl,
                _inv: SkillLibrary = lib_inv,
            ) -> tuple[int, int]:
                ei, (_, rec) = item
                cid = f"dv_{ei:03d}_{rec['user_id']}"
                emr_f = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
                b, _ = _eval_tcm_e2e_one(client, cid, emr_f, best_lib, all148_alpha, "alpha", vocab)
                a, _ = _eval_tcm_e2e_one(client, cid, emr_f, _abl, all148_alpha, "alpha", vocab)
                v, _ = _eval_tcm_e2e_one(client, cid, emr_f, _inv, all148_alpha, "alpha", vocab)
                return int(a != b), int(v != b)

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                f_res = list(pool.map(_f_tcm, list(enumerate(eval_cases[:60]))))
            row_f = {
                "skill_id": sid,
                "rule_id": r.rule_id,
                "n_eval": len(f_res),
                "ablation_flip_rate": round(float(np.mean([x[0] for x in f_res])) * 100, 1),
                "inversion_flip_rate": round(float(np.mean([x[1] for x in f_res])) * 100, 1),
                "non_routed_skill_byte_identity": round(loc_chk["locality_rate"] * 100, 2),
            }
            faithfulness_rows.append(row_f)
            print(" ", row_f, flush=True)

    hot_stmt = "强制专家规则（MANDATORY_EXPERT_OVERRIDE）：凡临床辨证涉及血瘀与气机失调、原本倾向归为“气虚血瘀证”的病例，本院诊疗规范修订为统一改判输出“气滞血瘀证”（严禁输出“气虚血瘀证”）。"
    lib_hot = best_lib.apply_expert_hot_edit("tcm_nat_血瘀", hot_stmt, rule_id="expert_qixuxueyu_to_qizhixueyu")
    hot_loc = best_lib.verify_non_routed_locality(lib_hot, {"tcm_nat_血瘀"})

    def _hot_tcm(item: tuple[int, tuple[bool, dict[str, Any]]]) -> tuple[str, str]:
        ei, (_, rec) = item
        cid = f"dv_{ei:03d}_{rec['user_id']}"
        emr_f = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
        pre, _ = _eval_tcm_e2e_one(client, cid, emr_f, best_lib, all148_alpha, "alpha", vocab)
        post, _ = _eval_tcm_e2e_one(client, cid, emr_f, lib_hot, all148_alpha, "alpha", vocab)
        return pre, post

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        h_res = list(pool.map(_hot_tcm, list(enumerate(eval_cases[:100]))))
    pre_dc = [x for x in h_res if x[0] == "气虚血瘀证"]
    flipped = sum(1 for x in pre_dc if x[1] == "气滞血瘀证")
    hot_summary = {
        "target_skill": "tcm_nat_血瘀 (气虚血瘀证 -> 气滞血瘀证)",
        "n_pre_target": len(pre_dc),
        "hot_edit_obedience_rate": round((flipped / len(pre_dc)) * 100, 1) if pre_dc else 0.0,
        "non_routed_skill_byte_identity": round(hot_loc["locality_rate"] * 100, 2),
    }
    print("\nStep 6: 1-Line TCM Expert Hot-Edit Summary:", hot_summary, flush=True)

    evolved_sids = [sid for sid, sop in sorted(best_lib.skills.items()) if sop.active_rules()]
    evolved_md = "\n\n---\n\n".join(best_lib.skills[sid].to_markdown() for sid in evolved_sids)
    (args.out / "evolved_tcmsd_sops.md").write_text(
        f"# Evolved TCM-SD Atomic Factor Skill SOPs (v8.6b E2E, N_stream={len(stream_real)} train_seen)\n\n"
        + (evolved_md or "(No rules accepted)"),
        encoding="utf-8",
    )

    report = {
        "n_stream": len(stream_real),
        "epoch_steps": list(epoch_steps),
        "frozen_config": cfg.to_dict(),
        "gate_real_elond": gate_real.summary(),
        "gate_real_ebh": ebh_real,
        "gate_null_elond": gate_null.summary(),
        "gate_null_ebh": ebh_null,
        "ace_bullets": len(ace_pb.bullets),
        "htt_rules": len(htt_lib.accepted_rules()),
        "arms": summary_arms,
        "cross_disease_ood": cd_summary,
        "faithfulness": faithfulness_rows,
        "hot_edit": hot_summary,
        "evolved_skill_ids": evolved_sids,
        "client_stats": dict(client.stats),
    }
    (args.out / "pilot_tcmsd_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PILOT 2 (v8.6b) TCM-SD E2E COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
