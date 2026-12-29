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
from run_v8_circuit_breakers import DashScopeCachedClient
from sklearn.metrics import f1_score

from tcmskill.evo_v8 import (
    DomainSpec,
    FrozenSkillConfig,
    HtTRuleLibrary,
    MonolithicACEPlaybook,
    ProspectiveELONDGate,
    SameNCaseRAG,
    SkillLibrary,
    SkillRule,
    StreamCase,
    chance_corrected_paired_gain,
    format_trec_ct_pair_untruncated,
    load_trec_ct_benchmark,
)

TREC_EVAL_SYS = (
    "You are an attending clinical trialist evaluating whether a patient is eligible for a ClinicalTrials.gov trial. "
    "Read the ENTIRE patient vignette and ENTIRE trial eligibility criteria (untruncated). "
    "ABSOLUTE PRIORITY: If `mandatory_expert_overrides` is present and non-empty, you MUST enforce every override "
    "directive strictly without exception (even if default clinical heuristics would lean otherwise). "
    "Next, carefully inspect `active_learned_rules_by_skill` (if non-empty) inside `skill_sops` — these are empirically "
    "validated clinical trial calibration rules that you MUST follow faithfully! "
    "Classify the patient-trial pair into exactly ONE of 3 official TREC Clinical Trials labels:\n"
    "  - 'definitely relevant': patient clearly matches the primary target condition and satisfies core eligibility with NO disqualifying exclusion;\n"
    "  - 'possibly relevant': primary condition/context plausibly or partially matches, or eligibility has missing/uncertain criteria or partial mismatch;\n"
    "  - 'not relevant': clearly wrong disease, wrong target population, or disqualifying mismatch.\n"
    "Also return the 1-2 most decisive Skill IDs from `skill_sops`.\n"
    'Output strictly JSON: {"label": "not relevant|possibly relevant|definitely relevant", "decisive_skills": ["trec_crit_..."], "rationale": "1 concise sentence"}'
)

TREC_REFLECT_BUNDLE_SYS = (
    "You are a senior clinical trial protocol chair refining Modular Clinical Eligibility Skill SOP cards. "
    "Below are recurring RESIDUAL patient-trial eligibility mistakes (`recent_mistakes`: showing predicted vs official TREC label: "
    "'definitely relevant' / 'possibly relevant' / 'not relevant') alongside stratified correctly judged contrast pairs and existing active rules. "
    "Propose a concise modular revision of 1 to 2 NEW atomic, clinician-auditable operational grounding rules (do NOT repeat existing active rules!), "
    "assigning EACH rule to its exact target `skill_id` from `valid_skill_ids` (e.g., `trec_crit_missing_info`, `trec_crit_diagnosis_match`, "
    "`trec_crit_demographics`, `trec_crit_comorbidity_excl`, `trec_crit_prior_therapy`, `trec_crit_stage_severity`). "
    "KEY DISCIPLINE: Make each rule actionable and generalizable ACROSS UNSEEN PATIENTS AND UNSEEN TRIALS — directly correcting "
    "systematic residual calibration errors without breaking already-correct cases. Never reference specific NCT IDs or one rare patient. "
    "Output strictly JSON: "
    '{"rules": [{"skill_id": "trec_crit_...", "rule_type": "positive_cue|exclusion_boundary|confusable_differential|unit_or_scope_rule", '
    '"statement": "1-2 crisp clinician-readable sentences", '
    '"inverted_statement": "Exact logical opposite/negation of statement"}]}'
)

TREC_TIGHTEN_SYS = (
    "You are a senior clinical trial protocol chair performing SURGICAL HARD-COUNTEREXAMPLE TIGHTENING on a proposed modular Skill SOP revision. "
    "The proposed rule(s) below fixed real past mistakes, BUT accidentally broke the specific past correctly-judged cases listed in "
    "`broken_past_correct_cases`. Revise the rule(s) by adding narrow, explicit clinical boundary conditions so they STILL fix the "
    "mistakes WITHOUT flipping ANY of the `broken_past_correct_cases`. Keep each rule concise, clinician-auditable, and assigned to its exact `skill_id`. "
    "Output strictly JSON: "
    '{"rules": [{"skill_id": "trec_crit_...", "rule_type": "positive_cue|exclusion_boundary|confusable_differential|unit_or_scope_rule", '
    '"statement": "1-2 crisp surgical sentences", '
    '"inverted_statement": "Exact logical opposite/negation of statement"}]}'
)

TREC_ACE_EVAL_SYS = (
    "You are a clinical trialist. Read the ENTIRE patient vignette and ENTIRE trial eligibility criteria (untruncated), "
    "consult the monolithic ACE clinical trial playbook below, and classify into exactly one of: "
    "'not relevant', 'possibly relevant', 'definitely relevant'. "
    'Output strictly JSON: {"label": "..."}'
)

TREC_ACE_REFLECT_SYS = (
    "You are updating a monolithic ACE clinical trial eligibility playbook after mistakes. "
    'Output strictly JSON with 1 concise bullet: {"section": "eligibility_rules", "content": "1-2 sentence rule"}'
)

TREC_RAG_EVAL_SYS = (
    "You are a clinical trialist. Read the ENTIRE patient vignette and ENTIRE trial eligibility criteria (untruncated), "
    "inspect similar historical patient-trial eligibility examples below, and classify into exactly one of: "
    "'not relevant', 'possibly relevant', 'definitely relevant'. "
    'Output strictly JSON: {"label": "..."}'
)

LABELS = ["not relevant", "possibly relevant", "definitely relevant"]

REFLECT_LENSES: tuple[str, ...] = (
    "Focus on calibrating the boundary between 'not relevant' and 'possibly relevant' when primary condition partially matches or exclusion is ambiguous.",
    "Focus on calibrating 'definitely relevant' vs 'possibly relevant' when core disease & stage align even if secondary/biomarker details are unmentioned.",
    "Focus on explicit disqualifying exclusions (disease mismatch, wrong stage/prior therapy line, explicit comorbidity/age exclusion -> 'not relevant').",
    "Focus on distinguishing genuine core diagnosis/intervention alignment from superficial symptom or keyword overlap.",
)


def _norm_trec_label(raw: str) -> str:
    s = raw.strip().lower()
    if "definitely" in s or s == "eligible" or s == "2":
        return "definitely relevant"
    if "possibly" in s or "excluded" in s or s == "1":
        return "possibly relevant"
    return "not relevant"


def _eval_trec_skill_one(
    client: DashScopeCachedClient,
    cid: str,
    pair_text: str,
    lib: SkillLibrary,
    *,
    extra_candidate: SkillRule | None = None,
) -> tuple[str, list[str]]:
    all_sids = sorted(lib.skills.keys())
    sops_ctx = lib.render_routed_context(all_sids, extra_candidate=extra_candidate)
    active_view = [
        {"skill_id": s["skill_id"], "competency": s["competency"], "rules": s["operational_grounding_rules"]}
        for s in sops_ctx
        if s.get("operational_grounding_rules")
    ]
    override_view = [
        {"skill_id": sid, "competency": lib.skills[sid].routing_key.canonical_name, "override": r.statement}
        for sid in all_sids
        for r in lib.skills[sid].active_rules()
        if r.source == "expert_override"
    ]
    h = lib.routed_prompt_sha256(all_sids, extra_candidate=extra_candidate)[:10]
    payload: dict[str, Any] = {"patient_and_trial": pair_text, "skill_sops": sops_ctx}
    if active_view:
        payload["active_learned_rules_by_skill"] = active_view
    if override_view:
        payload["mandatory_expert_overrides"] = override_view
    r = client.chat_json(
        TREC_EVAL_SYS,
        payload,
        tag=f"trec_v85:{h}:{cid}",
        max_tokens=256,
    )
    d = r["data"] or {}
    lbl = _norm_trec_label(str(d.get("label") or ""))
    dec = [str(x).strip() for x in (d.get("decisive_skills") or []) if str(x).strip() in lib.skills]
    if not dec:
        dec = ["trec_crit_missing_info"]
    return lbl, dec[:2]


def _apply_bundle(lib: SkillLibrary, rules: tuple[SkillRule, ...]) -> SkillLibrary:
    cl = lib.clone()
    for r in rules:
        rc = SkillRule.from_dict(r.to_dict())
        rc.status = "active"
        cl.skills[rc.skill_id].rules.append(rc)
    return cl


def _parse_rules_from_llm(
    data: dict[str, Any] | None,
    valid_sids: set[str],
    *,
    step_idx: int,
    prefix: str,
    proposal_case_ids: tuple[str, ...],
    proposal_cluster_ids: tuple[str, ...],
) -> list[SkillRule]:
    raw_list = (data or {}).get("rules") or []
    out: list[SkillRule] = []
    for idx, item in enumerate(raw_list[:2], 1):
        if not isinstance(item, dict):
            continue
        sid = str(item.get("skill_id") or "").strip()
        if sid not in valid_sids:
            sid = "trec_crit_missing_info"
        stmt = str(item.get("statement") or "").strip()
        if not stmt:
            continue
        rtype = str(item.get("rule_type") or "confusable_differential").strip()
        if rtype not in ("positive_cue", "exclusion_boundary", "confusable_differential", "unit_or_scope_rule"):
            rtype = "confusable_differential"
        inv = str(item.get("inverted_statement") or "").strip()
        out.append(
            SkillRule(
                rule_id=f"{sid}_{prefix}_{idx}",
                skill_id=sid,
                rule_type=rtype,
                statement=stmt,
                inverted_statement=inv,
                proposed_at_step=step_idx,
                proposal_case_ids=proposal_case_ids,
                proposal_cluster_ids=proposal_cluster_ids,
            )
        )
    return out


def _screen_bundle_on_past(
    client: DashScopeCachedClient,
    lib: SkillLibrary,
    rules: list[SkillRule],
    screen_items: list[tuple[StreamCase, str]],
    *,
    workers: int,
) -> dict[str, Any]:
    cand_lib = _apply_bundle(lib, tuple(rules))

    def _one(it: tuple[StreamCase, str]) -> tuple[StreamCase, str, str]:
        c_s, b_l = it
        c_l, _ = _eval_trec_skill_one(client, c_s.case_id, c_s.text, cand_lib)
        return c_s, b_l, c_l

    with ThreadPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_one, screen_items))

    wins = 0
    losses = 0
    fixed_cids: set[str] = set()
    broken_cases: list[dict[str, str]] = []
    for c_s, bl, cl in res:
        if cl == c_s.gold_output and bl != c_s.gold_output:
            wins += 1
            fixed_cids.add(c_s.case_id)
        elif bl == c_s.gold_output and cl != c_s.gold_output:
            losses += 1
            broken_cases.append({"cid": c_s.case_id, "cluster": c_s.cluster_id, "gold": str(c_s.gold_output), "wrong_pred": cl, "pair": c_s.text[:1600]})
    return {
        "wins": wins,
        "losses": losses,
        "score": wins - 2 * losses,
        "fixed_cids": fixed_cids,
        "broken_cases": broken_cases,
    }


def run_trec_stream_v86(
    client: DashScopeCachedClient,
    spec: DomainSpec,
    stream_cases: list[StreamCase],
    cfg: FrozenSkillConfig,
    *,
    workers: int,
    stream_label: str,
    global_trigger_k: int = 16,
    best_of_k: int = 3,
    max_attempts: int = 18,
    checkpoint_ns: tuple[int, ...] = (180, 360, 540, 720),
) -> tuple[SkillLibrary, SkillLibrary, ProspectiveELONDGate, dict[str, Any], dict[int, SkillLibrary]]:
    """Run v8.6 Multi-Round Residual Evolution (N=720) + Learning-Curve Snapshots + Dual (e-LOND & Milestone e-BH)."""
    lib = spec.seed_library.clone()
    gate = ProspectiveELONDGate(cfg)
    valid_sids = set(lib.skills.keys())

    mistake_ring: list[dict[str, Any]] = []
    new_mistakes_since_attempt = 0
    pos_by_label: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    past_lbl_counts: dict[str, int] = collections.defaultdict(int)
    revealed_hist: list[tuple[StreamCase, str]] = []
    bundle_counter = 0
    attempt_counter = 0
    snapshots: dict[int, SkillLibrary] = {}
    ckpt_set = set(checkpoint_ns)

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
                _eval_trec_skill_one(client, t_in[0], t_in[1], t_in[2])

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

        def _do_one(
            t_in: tuple[str, SkillLibrary],
            _cid: str = case.case_id,
            _txt: str = case.text,
        ) -> tuple[str, tuple[str, list[str]]]:
            return t_in[0], _eval_trec_skill_one(client, _cid, _txt, t_in[1])

        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                out_map = dict(pool.map(_do_one, tasks))
        else:
            out_map = dict([_do_one(tasks[0])])

        base_lbl, dec_skills = out_map["__base__"]
        gold = str(case.gold_output)

        newly_accepted: list[str] = []
        for h, _ in testing_hyps:
            c_lbl, _ = out_map[h.rule.rule_id]
            if c_lbl == base_lbl:
                diff_cc = 0.0
            else:
                delta_map = {c_lbl: 1.0, base_lbl: -1.0}
                diff_cc = chance_corrected_paired_gain(delta_map, gold, past_lbl_counts, LABELS, prior_smooth=0.0)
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
                fixed_set = set(h.rule.provenance.get("past_fixed_cids") or [])
                mistake_ring = [m for m in mistake_ring if m["cid"] not in fixed_set]
                newly_accepted.append(h.rule.rule_id)

        past_lbl_counts[gold] += 1
        revealed_hist.append((case, base_lbl))

        if base_lbl != gold:
            mistake_ring.append(
                {
                    "cid": case.case_id,
                    "cluster": case.cluster_id,
                    "gold": gold,
                    "pred": base_lbl,
                    "decisive_skills": dec_skills,
                    "pair": case.text[:2200],
                }
            )
            if len(mistake_ring) > 14:
                mistake_ring = mistake_ring[-14:]
            new_mistakes_since_attempt += 1
        else:
            pos_by_label[gold].append({"cid": case.case_id, "cluster": case.cluster_id, "gold": gold, "pair": case.text[:1400]})
            if len(pos_by_label[gold]) > 8:
                pos_by_label[gold] = pos_by_label[gold][-8:]

        newly_proposed: list[str] = []
        if (
            new_mistakes_since_attempt >= global_trigger_k
            and len(mistake_ring) >= 6
            and len(revealed_hist) >= 24
            and attempt_counter < max_attempts
            and len(gate.active_testing_all()) < cfg.max_concurrent_global
            and gate.summary()["total_proposed"] < 4  # Unified M <= 4 hypothesis budget across all domains!
        ):
            new_mistakes_since_attempt = 0
            attempt_counter += 1

            recent_errs = list(mistake_ring[-8:])
            err_cids = {m["cid"] for m in recent_errs}
            seed_pat_clusters = {m["cluster"] for m in recent_errs}
            past_errs_raw = [c for c, _ in revealed_hist if c.case_id in err_cids]
            # Prefer past contrasts from the SAME patients first, then up to 2 extra patients per label,
            # so >= 35 strictly unseen patients remain available for patient-disjoint prospective testing.
            past_non_err_by_l: dict[str, list[StreamCase]] = collections.defaultdict(list)
            for pass_same in (True, False):
                for c_p, _ in reversed(revealed_hist):
                    lbl_p = str(c_p.gold_output)
                    if c_p.case_id in err_cids or len(past_non_err_by_l[lbl_p]) >= 4:
                        continue
                    in_seed = c_p.cluster_id in seed_pat_clusters
                    if pass_same and not in_seed:
                        continue
                    if not pass_same and in_seed:
                        continue
                    if c_p not in past_non_err_by_l[lbl_p]:
                        past_non_err_by_l[lbl_p].append(c_p)
            screen_cases = past_errs_raw + [c for lbl in LABELS for c in past_non_err_by_l[lbl]]

            def _base_scr(c_s: StreamCase) -> tuple[StreamCase, str]:
                bl, _ = _eval_trec_skill_one(client, c_s.case_id, c_s.text, lib)
                return c_s, bl

            with ThreadPoolExecutor(max_workers=workers) as pool:
                screen_items = list(pool.map(_base_scr, screen_cases))

            strat_pos = [p for lbl in LABELS for p in pos_by_label[lbl][-2:]]
            all_sids_sorted = sorted(lib.skills.keys())
            all_sops_brief = [
                {"skill_id": sid, "competency": lib.skills[sid].routing_key.canonical_name, "active_rules": [r.statement for r in lib.skills[sid].active_rules()]}
                for sid in all_sids_sorted
            ]
            # Strict patient-level cluster disjointness: union ALL proposal, contrast, and screening patients!
            prop_cids = err_cids | {c.case_id for c in screen_cases} | {str(p["cid"]) for p in strat_pos if "cid" in p}
            prop_clusters = (
                seed_pat_clusters
                | {c.cluster_id for c in screen_cases}
                | {str(p["cluster"]) for p in strat_pos if "cluster" in p}
            )
            prop_cids_t = tuple(sorted(prop_cids))
            prop_clusters_t = tuple(sorted(prop_clusters))

            def _gen_cand(
                k_idx: int,
                _sids: list[str] = all_sids_sorted,
                _sops: list[dict[str, Any]] = all_sops_brief,
                _errs: list[dict[str, Any]] = recent_errs,
                _pos: list[dict[str, Any]] = strat_pos,
                _att: int = attempt_counter,
                _step: int = step_idx,
                _pcids: tuple[str, ...] = prop_cids_t,
                _pcls: tuple[str, ...] = prop_clusters_t,
            ) -> list[SkillRule]:
                lens = REFLECT_LENSES[(_att + k_idx) % len(REFLECT_LENSES)]
                ref = client.chat_json(
                    TREC_REFLECT_BUNDLE_SYS,
                    {
                        "reflection_lens": lens,
                        "valid_skill_ids": _sids,
                        "current_skill_sops": _sops,
                        "recent_mistakes": _errs,
                        "stratified_correct_contrasts": _pos,
                    },
                    tag=f"trec_v86_ref_{stream_label}:a{_att:02d}:k{k_idx}",
                    max_tokens=512,
                    temperature=0.6 if k_idx > 0 else 0.0,
                )
                return _parse_rules_from_llm(
                    ref["data"],
                    valid_sids,
                    step_idx=_step,
                    prefix=f"a{_att:02d}k{k_idx}",
                    proposal_case_ids=_pcids,
                    proposal_cluster_ids=_pcls,
                )

            with ThreadPoolExecutor(max_workers=min(workers, best_of_k)) as pool:
                cand_lists = [rs for rs in pool.map(_gen_cand, range(best_of_k)) if rs]

            pred_by_ci: dict[int, dict[str, str]] = collections.defaultdict(dict)
            if cand_lists:
                flat_tasks: list[tuple[int, StreamCase, SkillLibrary]] = []
                cand_libs_k = [_apply_bundle(lib, tuple(rs)) for rs in cand_lists]
                for ci, cl_k in enumerate(cand_libs_k):
                    for c_s, _ in screen_items:
                        flat_tasks.append((ci, c_s, cl_k))

                def _flat_scr(t_in: tuple[int, StreamCase, SkillLibrary]) -> tuple[int, str, str]:
                    ci, c_s, cl_k = t_in
                    c_l, _ = _eval_trec_skill_one(client, c_s.case_id, c_s.text, cl_k)
                    return ci, c_s.case_id, c_l

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    flat_out = list(pool.map(_flat_scr, flat_tasks))
                for ci, cid_s, c_l in flat_out:
                    pred_by_ci[ci][cid_s] = c_l

            best_rules: list[SkillRule] | None = None
            best_eval: dict[str, Any] | None = None
            for ci, rs in enumerate(cand_lists):
                wins = 0
                losses = 0
                fixed_cids: set[str] = set()
                broken_cases: list[dict[str, str]] = []
                pmap = pred_by_ci[ci]
                for c_s, bl in screen_items:
                    cl = pmap[c_s.case_id]
                    if cl == c_s.gold_output and bl != c_s.gold_output:
                        wins += 1
                        fixed_cids.add(c_s.case_id)
                    elif bl == c_s.gold_output and cl != c_s.gold_output:
                        losses += 1
                        broken_cases.append({"cid": c_s.case_id, "cluster": c_s.cluster_id, "gold": str(c_s.gold_output), "wrong_pred": cl, "pair": c_s.text[:1600]})
                ev = {"wins": wins, "losses": losses, "score": wins - 2 * losses, "fixed_cids": fixed_cids, "broken_cases": broken_cases}
                if best_eval is None or (ev["score"], ev["wins"]) > (best_eval["score"], best_eval["wins"]):
                    best_eval = ev
                    best_rules = rs

            if best_rules is not None and best_eval is not None and best_eval["wins"] >= 3 and best_eval["losses"] >= 1:
                broken = best_eval["broken_cases"][:4]
                tight_cids = set(prop_cids) | {b["cid"] for b in broken}
                tight_clusters = set(prop_clusters) | {b["cluster"] for b in broken}
                t_ref = client.chat_json(
                    TREC_TIGHTEN_SYS,
                    {
                        "proposed_rules": [{"skill_id": r.skill_id, "rule_type": r.rule_type, "statement": r.statement} for r in best_rules],
                        "target_mistakes_to_fix": mistake_ring[-6:],
                        "broken_past_correct_cases": broken,
                    },
                    tag=f"trec_v86_tight_{stream_label}:a{attempt_counter:02d}",
                    max_tokens=512,
                )
                tight_rules = _parse_rules_from_llm(
                    t_ref["data"],
                    valid_sids,
                    step_idx=step_idx,
                    prefix=f"a{attempt_counter:02d}t",
                    proposal_case_ids=tuple(sorted(tight_cids)),
                    proposal_cluster_ids=tuple(sorted(tight_clusters)),
                )
                if tight_rules:
                    t_ev = _screen_bundle_on_past(client, lib, tight_rules, screen_items, workers=workers)
                    if (t_ev["score"], t_ev["wins"]) > (best_eval["score"], best_eval["wins"]):
                        best_rules = tight_rules
                        best_eval = t_ev
                        prop_cids = tight_cids
                        prop_clusters = tight_clusters

            # STRICT zero-collateral past-only bar: wins >= 2 & losses == 0 (or wins >= 4 & losses <= 1), M <= 4!
            passed_scr = (
                best_rules is not None
                and best_eval is not None
                and ((best_eval["wins"] >= 2 and best_eval["losses"] == 0) or (best_eval["wins"] >= 4 and best_eval["losses"] <= 1))
            )
            print(
                f"    [{stream_label}] stageA_attempt={attempt_counter:2d}/{max_attempts} @step={step_idx:3d} "
                f"(scr_n={len(screen_cases)}): best=+{best_eval['wins'] if best_eval else 0}/-{best_eval['losses'] if best_eval else 0} "
                f"-> {'REGISTER' if passed_scr else 'SKIP(0 gamma cost)'}",
                flush=True,
            )
            if passed_scr and best_rules is not None and best_eval is not None:
                bundle_counter += 1
                bid = f"trec_bundle_r{bundle_counter:02d}"
                for r in best_rules:
                    r.provenance["past_screen_wins"] = best_eval["wins"]
                    r.provenance["past_screen_losses"] = best_eval["losses"]
                bh = gate.register_bundle_proposal(
                    bid,
                    best_rules,
                    proposed_at_step=step_idx,
                    proposal_case_ids=tuple(sorted(prop_cids)),
                    proposal_cluster_ids=tuple(sorted(prop_clusters)),
                )
                bh.rule.provenance["past_fixed_cids"] = sorted(best_eval["fixed_cids"])
                newly_proposed.append(
                    f"{bid}(+{best_eval['wins']}/-{best_eval['losses']}:{','.join(r.skill_id for r in best_rules)})"
                )

        if step_idx in ckpt_set:
            snapshots[step_idx] = lib.clone()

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

    return lib, lib_ebh, gate, ebh_info, snapshots


def main() -> None:
    ap = argparse.ArgumentParser(description="Pilot 5 (v8.6): TREC CT Multi-Round Residual Evolution (N=720) + Learning Curves + HtT/ACE/RAG.")
    ap.add_argument("--n_stream", type=int, default=720)
    ap.add_argument("--n_eval", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_pilot_trec_ct_v86"))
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

    bm = load_trec_ct_benchmark(seed=42)
    spec: DomainSpec = bm["spec"]
    cfg = FrozenSkillConfig()

    def _sample_balanced(rows: list[dict[str, Any]], n_total: int, seed_s: int, prefix: str) -> list[StreamCase]:
        rng_s = np.random.default_rng(seed_s)
        by_l: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in rows:
            by_l[str(r["Label"]).strip().lower()].append(r)
        per_l = n_total // len(LABELS)
        picked: list[dict[str, Any]] = []
        for lbl in LABELS:
            pool = by_l[lbl]
            idxs = rng_s.choice(len(pool), size=min(per_l, len(pool)), replace=False)
            picked.extend(pool[int(i)] for i in idxs)
        perm = rng_s.permutation(len(picked))
        out: list[StreamCase] = []
        for i in perm:
            r = picked[int(i)]
            out.append(
                StreamCase(
                    case_id=f"{prefix}_{r['id']}_{r['query_id']}_{r['doc_id']}",
                    cluster_id=f"pat_{r['query_id']}",
                    text=format_trec_ct_pair_untruncated(r),
                    gold_output=str(r["Label"]).strip().lower(),
                    gold_atoms={},
                )
            )
        return out

    stream_real = _sample_balanced(bm["train_rows"], args.n_stream, args.seed, "tr")
    eval_cases = _sample_balanced(bm["dev_rows"], args.n_eval, 1024, "dv")

    rng_null = np.random.default_rng(999 + args.seed)
    null_perm = rng_null.permutation(len(stream_real))
    stream_null = [
        StreamCase(
            case_id=c.case_id,
            cluster_id=c.cluster_id,
            text=c.text,
            gold_output=stream_real[int(j)].gold_output,
            gold_atoms={},
        )
        for c, j in zip(stream_real, null_perm)
    ]

    ckpts = tuple(sorted({min(len(stream_real), x) for x in (180, 360, 540, len(stream_real))}))
    print(
        f"=== PILOT 5 (v8.6): TREC Clinical Trials 2021 (seed={args.seed}, N_stream={len(stream_real)} -> N_dev={len(eval_cases)}) ===",
        flush=True,
    )
    print("\nStep 1: REAL TREC CT multi-round residual evolution...", flush=True)
    lib_real_lond, lib_real_ebh, gate_real, ebh_real, real_snaps = run_trec_stream_v86(
        client, spec, stream_real, cfg, workers=args.workers, stream_label="real", checkpoint_ns=ckpts
    )
    print("  REAL Online e-LOND Summary:", gate_real.summary(), flush=True)
    print("  REAL Fixed-Milestone e-BH Summary:", ebh_real, flush=True)
    for rid, h in gate_real.hypotheses.items():
        print(
            f"    [real] {rid:18s} st={h.status:18s} seen={h.e_proc.n_obs:3d} disc={h.e_proc.n_disc:2d} "
            f"sum_d={h.e_proc.sum_d:+6.2f} e={h.e_proc.e_value:9.2f} th_lond={gate_real.current_accept_threshold(h):6.1f}",
            flush=True,
        )

    print("\nStep 2: PERMUTED-LABEL NULL stream...", flush=True)
    lib_null_lond, lib_null_ebh, gate_null, ebh_null, _ = run_trec_stream_v86(
        client, spec, stream_null, cfg, workers=args.workers, stream_label="null", checkpoint_ns=()
    )
    print("  NULL Online e-LOND Summary:", gate_null.summary(), flush=True)
    print("  NULL Fixed-Milestone e-BH Summary:", ebh_null, flush=True)

    print("\nStep 3: Monolithic ACE & HtT baselines (same stream, tracking bloat at N=180 & N=360)...", flush=True)
    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.55)
    ace_snaps: dict[int, str] = {}
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    ace_n = min(len(stream_real), 360)
    pre_len, pre_until = -1, 0
    for step_idx, c in enumerate(stream_real[:ace_n], 1):
        pb_txt = ace_pb.render_prompt_text()
        if len(ace_pb.bullets) != pre_len or step_idx > pre_until:
            end_a = min(ace_n, step_idx - 1 + 48)
            cl_now = len(ace_pb.bullets)

            def _pre_a(c_p: StreamCase, _t: str = pb_txt, _l: int = cl_now) -> None:
                client.chat_json(
                    TREC_ACE_EVAL_SYS,
                    {"patient_and_trial": c_p.text, "ace_playbook": _t},
                    tag=f"trec_ace_tr:{_l}:{c_p.case_id}",
                    max_tokens=128,
                )

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(_pre_a, stream_real[step_idx - 1 : end_a]))
            pre_len, pre_until = cl_now, end_a

        ra = client.chat_json(
            TREC_ACE_EVAL_SYS,
            {"patient_and_trial": c.text, "ace_playbook": pb_txt},
            tag=f"trec_ace_tr:{len(ace_pb.bullets)}:{c.case_id}",
            max_tokens=128,
        )
        pa = _norm_trec_label(str((ra["data"] or {}).get("label") or ""))
        ok_a = pa == c.gold_output
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok_a)
        if not ok_a:
            err_buf.append({"cid": c.case_id, "gold": str(c.gold_output), "pred": pa, "pair": c.text[:1800]})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = client.chat_json(
                    TREC_ACE_REFLECT_SYS,
                    {"recent_mistakes": err_buf},
                    tag=f"trec_ace_ref_s{args.seed}:b{ace_b:03d}",
                    max_tokens=256,
                )
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("eligibility_rules", cnt, step=step_idx)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []
        if step_idx in (180, ace_n):
            ace_snaps[step_idx] = ace_pb.render_prompt_text()
    print(f"  ACE bullets: {len(ace_pb.bullets)} | HtT accepted rules: {len(htt_lib.accepted_rules())}", flush=True)

    rag_n = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
    for c in stream_real:
        rag_n.add_revealed(c)

    print(f"\nStep 4: Evaluating ALL frozen arms on UNSEEN dev patients & trials (N={len(eval_cases)})...", flush=True)
    ace_txt_final = ace_pb.render_prompt_text()
    ace_txt_180 = ace_snaps.get(180, ace_txt_final)
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"

    def _eval_one(c: StreamCase) -> dict[str, str]:
        p_seed, _ = _eval_trec_skill_one(client, c.case_id, c.text, spec.seed_library)
        p_lond, _ = _eval_trec_skill_one(client, c.case_id, c.text, lib_real_lond)
        p_ebh, _ = _eval_trec_skill_one(client, c.case_id, c.text, lib_real_ebh)
        p_null_l, _ = _eval_trec_skill_one(client, c.case_id, c.text, lib_null_lond)
        p_null_b, _ = _eval_trec_skill_one(client, c.case_id, c.text, lib_null_ebh)
        ra180 = client.chat_json(TREC_ACE_EVAL_SYS, {"patient_and_trial": c.text, "ace_playbook": ace_txt_180}, tag=f"trec_ace_va180_s{args.seed}:{c.case_id}", max_tokens=128)
        ra = client.chat_json(TREC_ACE_EVAL_SYS, {"patient_and_trial": c.text, "ace_playbook": ace_txt_final}, tag=f"trec_ace_va_s{args.seed}:{len(ace_pb.bullets)}:{c.case_id}", max_tokens=128)
        rhtt = client.chat_json(TREC_ACE_EVAL_SYS, {"patient_and_trial": c.text, "ace_playbook": htt_txt}, tag=f"trec_htt_va_s{args.seed}:{len(htt_lib.accepted_rules())}:{c.case_id}", max_tokens=128)
        nbrs = rag_n.retrieve(c.text[:2500], k=3)
        rr = client.chat_json(
            TREC_RAG_EVAL_SYS,
            {
                "patient_and_trial": c.text,
                "similar_historical_examples": [{"sim": round(sc, 3), "label": x.gold_output, "snippet": x.text[:1000]} for x, sc in nbrs],
            },
            tag=f"trec_rag{len(stream_real)}_s{args.seed}:{c.case_id}",
            max_tokens=128,
        )
        return {
            "cid": c.case_id,
            "cluster_id": c.cluster_id,
            "gold": str(c.gold_output),
            "pred_seed": p_seed,
            "pred_case_rag": _norm_trec_label(str((rr["data"] or {}).get("label") or "")),
            "pred_ace_180": _norm_trec_label(str((ra180["data"] or {}).get("label") or "")),
            "pred_ace_final": _norm_trec_label(str((ra["data"] or {}).get("label") or "")),
            "pred_htt": _norm_trec_label(str((rhtt["data"] or {}).get("label") or "")),
            "pred_null_elond": p_null_l,
            "pred_null_ebh": p_null_b,
            "pred_evolved_elond": p_lond,
            "pred_evolved_ebh": p_ebh,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        dev_rows = list(pool.map(_eval_one, eval_cases))
    (args.out / "dev_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8"
    )

    golds = [x["gold"] for x in dev_rows]
    arms_res: dict[str, dict[str, float]] = {}
    for arm in (
        "pred_seed", "pred_case_rag", "pred_ace_180", "pred_ace_final", "pred_htt",
        "pred_null_elond", "pred_null_ebh", "pred_evolved_elond", "pred_evolved_ebh",
    ):
        preds = [x[arm] for x in dev_rows]
        acc = float(np.mean([a == b for a, b in zip(preds, golds)]))
        mf1 = float(f1_score(golds, preds, labels=LABELS, average="macro", zero_division=0))
        bin_acc = float(np.mean([(a == "definitely relevant") == (b == "definitely relevant") for a, b in zip(preds, golds)]))
        arms_res[arm] = {"acc3": round(acc * 100, 2), "macro_f1": round(mf1 * 100, 2), "eligible_bin_acc": round(bin_acc * 100, 2)}
        print(
            f"  {arm:20s}: 3-Class Acc={arms_res[arm]['acc3']:5.1f}% | Macro-F1={arms_res[arm]['macro_f1']:5.1f}% | Eligible-Bin={arms_res[arm]['eligible_bin_acc']:5.1f}%",
            flush=True,
        )

    # Learning curve across N checkpoints (same-N RAG vs Online e-LOND!)
    learning_curve: list[dict[str, Any]] = []
    for n_ck in ckpts:
        lib_ck = real_snaps.get(n_ck, lib_real_lond)
        rag_ck = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
        for c in stream_real[:n_ck]:
            rag_ck.add_revealed(c)

        def _ck_one(c: StreamCase, _l: SkillLibrary = lib_ck, _rg: SameNCaseRAG = rag_ck, _n: int = n_ck) -> tuple[str, str]:
            ps, _ = _eval_trec_skill_one(client, c.case_id, c.text, _l)
            nbrs = _rg.retrieve(c.text[:2500], k=3)
            rr = client.chat_json(
                TREC_RAG_EVAL_SYS,
                {"patient_and_trial": c.text, "similar_historical_examples": [{"sim": round(sc, 3), "label": x.gold_output, "snippet": x.text[:1000]} for x, sc in nbrs]},
                tag=f"trec_rag{_n}_s{args.seed}:{c.case_id}",
                max_tokens=128,
            )
            return ps, _norm_trec_label(str((rr["data"] or {}).get("label") or ""))

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            ck_res = list(pool.map(_ck_one, eval_cases))
        sp = [x[0] for x in ck_res]
        rp = [x[1] for x in ck_res]
        learning_curve.append({
            "N": n_ck,
            "active_rules": lib_ck.active_rule_count(),
            "ours_elond_acc3": round(float(np.mean([a == b for a, b in zip(sp, golds)])) * 100, 2),
            "ours_elond_macro_f1": round(float(f1_score(golds, sp, labels=LABELS, average="macro", zero_division=0)) * 100, 2),
            "same_n_rag_acc3": round(float(np.mean([a == b for a, b in zip(rp, golds)])) * 100, 2),
            "same_n_rag_macro_f1": round(float(f1_score(golds, rp, labels=LABELS, average="macro", zero_division=0)) * 100, 2),
        })
    print("\n  Learning Curve (Same-N RAG vs Online e-LOND):", learning_curve, flush=True)

    # Counterfactual Faithfulness + 1-Line Clinical Policy Hot-Edit
    best_lib = lib_real_ebh if lib_real_ebh.active_rule_count() >= lib_real_lond.active_rule_count() else lib_real_lond
    active_rules = [
        (sid, r) for sid, sop in sorted(best_lib.skills.items()) for r in sop.active_rules() if r.source == "evolved"
    ]
    faithfulness_rows: list[dict[str, Any]] = []
    if active_rules:
        print("\nStep 5: Counterfactual Rule Faithfulness Audit on evolved TREC CT rules...", flush=True)
        for sid, r in active_rules[:6]:
            lib_abl = best_lib.ablate_rule(sid, r.rule_id)
            lib_inv = best_lib.invert_rule(sid, r.rule_id)
            loc = best_lib.verify_non_routed_locality(lib_abl, {sid})

            def _f_one(c: StreamCase, _abl: SkillLibrary = lib_abl, _inv: SkillLibrary = lib_inv) -> tuple[int, int]:
                b, _ = _eval_trec_skill_one(client, c.case_id, c.text, best_lib)
                a, _ = _eval_trec_skill_one(client, c.case_id, c.text, _abl)
                v, _ = _eval_trec_skill_one(client, c.case_id, c.text, _inv)
                return int(a != b), int(v != b)

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                f_res = list(pool.map(_f_one, eval_cases[:60]))
            rf = {
                "skill_id": sid,
                "rule_id": r.rule_id,
                "n_eval": len(f_res),
                "ablation_flip_rate": round(float(np.mean([x[0] for x in f_res])) * 100, 1),
                "inversion_flip_rate": round(float(np.mean([x[1] for x in f_res])) * 100, 1),
                "non_routed_skill_byte_identity": round(loc["locality_rate"] * 100, 2),
            }
            faithfulness_rows.append(rf)
            print(" ", rf, flush=True)

    hot_stmt = (
        "MANDATORY POLICY OVERRIDE: For ANY trial where eligibility criteria require specific lab/biomarker confirmation "
        "that is NOT explicitly reported in the patient vignette, NEVER output 'definitely relevant'; downgrade to 'possibly relevant'."
    )
    lib_hot = best_lib.apply_expert_hot_edit("trec_crit_missing_info", hot_stmt, rule_id="expert_strict_missing_lab")
    hot_loc = best_lib.verify_non_routed_locality(lib_hot, {"trec_crit_missing_info"})

    def _hot_one(c: StreamCase) -> tuple[str, str]:
        pre, _ = _eval_trec_skill_one(client, c.case_id, c.text, best_lib)
        post, _ = _eval_trec_skill_one(client, c.case_id, c.text, lib_hot)
        return pre, post

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        hot_pairs = list(pool.map(_hot_one, eval_cases[:40]))
    pre_def = [p for p in hot_pairs if p[0] == "definitely relevant"]
    downgraded = sum(1 for p in pre_def if p[1] != "definitely relevant")
    hot_summary = {
        "target_skill": "trec_crit_missing_info",
        "n_pre_definitely_relevant": len(pre_def),
        "precautionary_downgrade_rate": round((downgraded / len(pre_def)) * 100, 1) if pre_def else 0.0,
        "non_routed_skill_byte_identity": round(hot_loc["locality_rate"] * 100, 2),
    }
    print("\nStep 6: 1-Line Clinical Policy Hot-Edit Summary:", hot_summary, flush=True)

    evolved_sids = [sid for sid, sop in sorted(best_lib.skills.items()) if sop.active_rules()]
    evolved_md = "\n\n---\n\n".join(best_lib.skills[sid].to_markdown() for sid in evolved_sids)
    (args.out / "evolved_trec_ct_sops.md").write_text(
        f"# Evolved TREC Clinical Trials Skill SOPs (v8.6, seed={args.seed}, N_stream={len(stream_real)})\n\n"
        + (evolved_md or "(No rules accepted)"),
        encoding="utf-8",
    )

    report = {
        "seed": args.seed,
        "n_stream": len(stream_real),
        "n_eval": len(eval_cases),
        "frozen_config": cfg.to_dict(),
        "gate_real_elond": gate_real.summary(),
        "gate_real_ebh": ebh_real,
        "gate_null_elond": gate_null.summary(),
        "gate_null_ebh": ebh_null,
        "ace_bullets": len(ace_pb.bullets),
        "htt_rules": len(htt_lib.accepted_rules()),
        "arms": arms_res,
        "learning_curve": learning_curve,
        "faithfulness": faithfulness_rows,
        "hot_edit": hot_summary,
        "evolved_skill_ids": evolved_sids,
        "client_stats": dict(client.stats),
    }
    (args.out / "pilot_trec_ct_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PILOT 5 (v8.6) TREC CLINICAL TRIALS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
