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
    LEDGAR_RAG_SYS,
    LEDGAR_ROUTER_SYS,
    LEDGAR_SKILL_EVAL_SYS,
    DashScopeCachedClient,
    _match_ledgar_label,
)
from sklearn.metrics import f1_score

from tcmskill.evo_v8 import (
    DomainSpec,
    FrozenSkillConfig,
    MonolithicACEPlaybook,
    ProspectiveELONDGate,
    SameNCaseRAG,
    SkillLibrary,
    SkillRule,
    StreamCase,
    chance_corrected_paired_gain,
    load_ledgar_benchmark,
)

LEDGAR_REFLECT_PAIR_SYS = (
    "You are a senior corporate M&A / SEC contract partner authoring paired symmetric disambiguation rules "
    "for two frequently confused SEC contract clause categories (`cat_a` vs `cat_b`, e.g., Applicable Laws vs Governing Laws, "
    "Integration vs Entire Agreements, Disclosures vs Representations). "
    "Follow the given `reflection_lens` and output ONE crisp, falsifiable, lawyer-auditable differential rule for `cat_a` "
    "and its symmetric counterpart for `cat_b` (each 1-2 sentences, focusing on operative legal duties/headings/carve-outs, "
    "NEVER party names). "
    "Output strictly JSON: "
    '{"rule_a": {"rule_type": "confusable_differential|exclusion_boundary|positive_cue", '
    '"statement": "...", "inverted_statement": "..."}, '
    '"rule_b": {"rule_type": "confusable_differential|exclusion_boundary|positive_cue", '
    '"statement": "...", "inverted_statement": "..."}}'
)

LEDGAR_TIGHTEN_PAIR_SYS = (
    "You are a senior corporate contract partner doing SURGICAL HARD-COUNTEREXAMPLE TIGHTENING on a pair of "
    "disambiguation rules for `cat_a` vs `cat_b`. The candidate rules fixed real past confusions, BUT broke the specific "
    "past correctly-classified clauses in `broken_past_cases`. Tighten both rules so they STILL fix the mistakes WITHOUT "
    "breaking ANY of `broken_past_cases`. "
    "Output strictly JSON: "
    '{"rule_a": {"rule_type": "confusable_differential|exclusion_boundary|positive_cue", '
    '"statement": "...", "inverted_statement": "..."}, '
    '"rule_b": {"rule_type": "confusable_differential|exclusion_boundary|positive_cue", '
    '"statement": "...", "inverted_statement": "..."}}'
)

LEDGAR_ACE_REFLECT_SYS = (
    "You are updating a monolithic ACE legal classification playbook after a mistake on a contract clause. "
    "Output strictly JSON with 1 concise bullet: "
    '{"section": "legal_heuristics", "content": "1-2 sentence rule to avoid this error"}'
)

LEDGAR_ACE_EVAL_SYS = (
    "You are a corporate contract law specialist. Read the ENTIRE contract clause (untruncated), "
    "consult the monolithic ACE playbook below, and pick the single exact SEC provision category from valid_100_categories. "
    'Output strictly JSON: {"predicted_category": "..."}'
)

LEDGAR_LENSES: tuple[str, ...] = (
    "Focus on the operative legal covenant / obligation boundary distinguishing cat_a from cat_b.",
    "Focus on boilerplate structural cues and legal remedies/effects that unambiguously separate cat_a from cat_b.",
    "Focus on explicit exclusion criteria preventing cat_a from stealing clauses that belong to cat_b (and vice versa).",
)


def _route_cases_parallel(
    client: DashScopeCachedClient,
    items: list[tuple[str, str]],
    names: list[str],
    name_to_sid: dict[str, str],
    all_sids_sorted: list[str],
    *,
    workers: int,
    tag_prefix: str,
) -> dict[str, list[str]]:
    """Immutable Step-1 Frozen-Key Router (depends ONLY on the 100 immutable category names)."""

    def _one(it: tuple[str, str]) -> tuple[str, list[str]]:
        cid, clause = it
        rr = client.chat_json(
            LEDGAR_ROUTER_SYS,
            {"clause": clause, "all_100_categories": names},
            tag=f"{tag_prefix}:{cid}",
            max_tokens=256,
        )
        raw_cands = ((rr["data"] or {}).get("top10_categories") or [])[:10]
        routed_names = [_match_ledgar_label(str(x), names) for x in raw_cands]
        sids = [name_to_sid[n] for n in routed_names if n in name_to_sid]
        if not sids:
            sids = all_sids_sorted[:10]
        return cid, sorted(set(sids))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_one, items))


def _eval_ledgar_skill_one(
    client: DashScopeCachedClient,
    cid: str,
    clause: str,
    routed_sids: list[str],
    lib: SkillLibrary,
    names: list[str],
    *,
    extra_candidate: SkillRule | None = None,
    include_evolved: bool = True,
    include_overrides: bool = True,
) -> str:
    sops_ctx = lib.render_routed_context(
        routed_sids,
        include_evolved=include_evolved,
        include_overrides=include_overrides,
        extra_candidate=extra_candidate,
    )
    active_view = [
        {"skill_id": s["skill_id"], "category": s["competency"], "rules": s["operational_grounding_rules"]}
        for s in sops_ctx
        if s.get("operational_grounding_rules")
    ]
    h = lib.routed_prompt_sha256(
        routed_sids,
        include_evolved=include_evolved,
        include_overrides=include_overrides,
        extra_candidate=extra_candidate,
    )[:10]
    payload: dict[str, Any] = {"clause": clause, "routed_skill_sops": sops_ctx}
    if active_view:
        payload["active_learned_rules_by_skill"] = active_view
    rs = client.chat_json(
        LEDGAR_SKILL_EVAL_SYS,
        payload,
        tag=f"lg_v8:{h}:{cid}",
        max_tokens=256,
    )
    return _match_ledgar_label(str((rs["data"] or {}).get("predicted_category") or ""), names)


def _apply_bundle(lib: SkillLibrary, rules: tuple[SkillRule, ...]) -> SkillLibrary:
    c_lib = lib.clone()
    for r in rules:
        rc = SkillRule.from_dict(r.to_dict())
        rc.status = "active"
        c_lib.skills[rc.skill_id].rules.append(rc)
    return c_lib


def _parse_pair_rules(
    data: dict[str, Any] | None,
    sid_a: str,
    sid_b: str,
    *,
    step_idx: int,
    prefix: str,
    proposal_case_ids: tuple[str, ...],
    proposal_cluster_ids: tuple[str, ...],
) -> list[SkillRule]:
    d = data or {}
    out: list[SkillRule] = []
    for key, sid in [("rule_a", sid_a), ("rule_b", sid_b)]:
        obj = d.get(key)
        if not isinstance(obj, dict):
            continue
        stmt = str(obj.get("statement") or "").strip()
        if not stmt:
            continue
        rtype = str(obj.get("rule_type") or "confusable_differential").strip()
        if rtype not in ("positive_cue", "exclusion_boundary", "confusable_differential", "unit_or_scope_rule"):
            rtype = "confusable_differential"
        inv = str(obj.get("inverted_statement") or "").strip()
        out.append(
            SkillRule(
                rule_id=f"{sid}_{prefix}_{key[-1]}",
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


def _screen_pair_on_past(
    client: DashScopeCachedClient,
    lib: SkillLibrary,
    rules: list[SkillRule],
    screen_items: list[tuple[StreamCase, list[str], str]],
    names: list[str],
    *,
    workers: int,
) -> dict[str, Any]:
    cand_lib = _apply_bundle(lib, tuple(rules))

    def _one(it: tuple[StreamCase, list[str], str]) -> tuple[StreamCase, str, str]:
        c_s, rt_s, b_p = it
        c_p = _eval_ledgar_skill_one(client, c_s.case_id, c_s.text, rt_s, cand_lib, names)
        return c_s, b_p, c_p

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
            broken_cases.append({"cid": c_s.case_id, "cluster": c_s.cluster_id, "gold": str(c_s.gold_output), "wrong_pred": cp, "clause": c_s.text[:1400]})
    return {
        "wins": wins,
        "losses": losses,
        "score": wins - 2 * losses,
        "fixed_cids": fixed_cids,
        "broken_cases": broken_cases,
    }


def run_ledgar_stream_v85(
    client: DashScopeCachedClient,
    spec: DomainSpec,
    names: list[str],
    name_to_sid: dict[str, str],
    stream_cases: list[StreamCase],
    routes: dict[str, list[str]],
    cfg: FrozenSkillConfig,
    *,
    workers: int,
    stream_label: str,
    pair_trigger_k: int = 4,
    epoch_steps: tuple[int, ...] = (300, 720, 1140),
    max_pairs_per_bundle: int = 5,
    best_of_k: int = 3,
) -> tuple[SkillLibrary, SkillLibrary, ProspectiveELONDGate, dict[str, Any]]:
    """Run v8.6 Epoch Macro-Bundling over Confusable Pairs (M <= 4 rich bundles) + Dual (Online e-LOND & Milestone e-BH)."""
    lib = spec.seed_library.clone()
    gate = ProspectiveELONDGate(cfg)
    pair_fault_buf: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    pos_buf: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    past_cat_counts: dict[str, int] = collections.defaultdict(int)
    revealed_hist: list[tuple[StreamCase, list[str], str]] = []
    attempt_counter = 0
    bundle_counter = 0
    last_pair_attempt: dict[tuple[str, str], int] = {}
    epoch_set = set(epoch_steps)

    prefetched_sig = ""
    prefetched_until = 0

    for step_idx, case in enumerate(stream_cases, 1):
        routed = routes[case.case_id]
        active_hyps = gate.active_testing_all()
        cur_sig = f"{lib.active_rule_count()}:{gate.summary()['total_proposed']}"
        if cur_sig != prefetched_sig or step_idx > prefetched_until:
            end_i = min(len(stream_cases), step_idx - 1 + 64)
            chunk = stream_cases[step_idx - 1 : end_i]
            pre_tasks: list[tuple[str, str, list[str], SkillLibrary]] = []
            cand_pre: dict[str, tuple[SkillLibrary, set[str]]] = {}
            for h in active_hyps:
                brs = h.bundle_rules if h.bundle_rules else (h.rule,)
                cand_pre[h.rule.rule_id] = (_apply_bundle(lib, brs), {r.skill_id for r in brs})
            for off, c_p in enumerate(chunk):
                s_p = step_idx + off
                rt_p = routes[c_p.case_id]
                pre_tasks.append((c_p.case_id, c_p.text, rt_p, lib))
                rt_set_p = set(rt_p)
                for h in active_hyps:
                    if (
                        s_p > h.rule.proposed_at_step
                        and c_p.case_id not in h.rule.proposal_case_ids
                        and c_p.cluster_id not in h.rule.proposal_cluster_ids
                    ):
                        c_lib, c_sids = cand_pre[h.rule.rule_id]
                        if rt_set_p & c_sids:
                            pre_tasks.append((c_p.case_id, c_p.text, rt_p, c_lib))

            def _pre_lg(t_in: tuple[str, str, list[str], SkillLibrary]) -> None:
                _eval_ledgar_skill_one(client, t_in[0], t_in[1], t_in[2], t_in[3], names)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_pre_lg, pre_tasks))
            prefetched_sig = cur_sig
            prefetched_until = end_i

        rt_set = set(routed)
        testing_hyps: list[tuple[Any, SkillLibrary]] = []
        for h in active_hyps:
            if (
                step_idx > h.rule.proposed_at_step
                and case.case_id not in h.rule.proposal_case_ids
                and case.cluster_id not in h.rule.proposal_cluster_ids
            ):
                brs = h.bundle_rules if h.bundle_rules else (h.rule,)
                if rt_set & {r.skill_id for r in brs}:
                    testing_hyps.append((h, _apply_bundle(lib, brs)))

        tasks: list[tuple[str, SkillLibrary]] = [("__base__", lib), *[(h.rule.rule_id, cl) for h, cl in testing_hyps]]

        def _do_one(
            t_in: tuple[str, SkillLibrary],
            _cid: str = case.case_id,
            _txt: str = case.text,
            _rt: list[str] = routed,
        ) -> tuple[str, str]:
            return t_in[0], _eval_ledgar_skill_one(client, _cid, _txt, _rt, t_in[1], names)

        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                preds = dict(pool.map(_do_one, tasks))
        else:
            preds = dict([_do_one(tasks[0])])

        base_pred = preds["__base__"]
        gold = str(case.gold_output)

        newly_accepted: list[str] = []
        for h, _ in testing_hyps:
            c_pred = preds[h.rule.rule_id]
            if c_pred == base_pred:
                diff_cc = 0.0
            else:
                delta_map = {c_pred: 1.0, base_pred: -1.0}
                diff_cc = chance_corrected_paired_gain(delta_map, gold, past_cat_counts, names, prior_smooth=0.0)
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
                fixed_cids = set(h.rule.provenance.get("past_fixed_cids") or [])
                for pk in list(pair_fault_buf.keys()):
                    pair_fault_buf[pk] = [m for m in pair_fault_buf[pk] if m["cid"] not in fixed_cids]
                newly_accepted.append(h.rule.rule_id)

        past_cat_counts[gold] += 1
        revealed_hist.append((case, routed, base_pred))

        g_sid = name_to_sid.get(gold, "")
        p_sid = name_to_sid.get(base_pred, "")
        if base_pred != gold and g_sid in rt_set and p_sid in rt_set and g_sid != p_sid:
            pair_key = (min(g_sid, p_sid), max(g_sid, p_sid))
            pair_fault_buf[pair_key].append(
                {"cid": case.case_id, "cluster": case.cluster_id, "gold": gold, "pred": base_pred, "clause": case.text[:1400]}
            )
            if len(pair_fault_buf[pair_key]) > 14:
                pair_fault_buf[pair_key] = pair_fault_buf[pair_key][-14:]
        elif base_pred == gold and g_sid in rt_set:
            pos_buf[g_sid].append({"cid": case.case_id, "gold": gold, "clause": case.text[:1200]})
            if len(pos_buf[g_sid]) > 12:
                pos_buf[g_sid] = pos_buf[g_sid][-12:]

        newly_proposed: list[str] = []
        testing_sids = {
            br.skill_id
            for h in gate.active_testing_all()
            for br in (h.bundle_rules if h.bundle_rules else (h.rule,))
        }
        if (
            step_idx in epoch_set
            and len(gate.active_testing_all()) < cfg.max_concurrent_global
            and gate.summary()["total_proposed"] < 4
        ):
            ready_pairs = [
                pk
                for pk, buf in pair_fault_buf.items()
                if len(buf) >= pair_trigger_k
                and pk[0] not in testing_sids
                and pk[1] not in testing_sids
                and (step_idx - last_pair_attempt.get(pk, -999)) >= 200
            ]
            ready_pairs.sort(key=lambda pk: (-len(pair_fault_buf[pk]), pk))
            bundle_rules: list[SkillRule] = []
            touched_cids: set[str] = set()
            touched_clusters: set[str] = set()
            all_fixed_cids: set[str] = set()

            for pk in ready_pairs[: max_pairs_per_bundle + 3]:
                if len(bundle_rules) >= max_pairs_per_bundle * 2:
                    break
                last_pair_attempt[pk] = step_idx
                sid_a, sid_b = pk
                cat_a = lib.skills[sid_a].routing_key.canonical_name
                cat_b = lib.skills[sid_b].routing_key.canonical_name
                batch = pair_fault_buf[pk][-8:]
                err_cids = {x["cid"] for x in batch}

                past_rel = [it for it in revealed_hist if sid_a in it[1] or sid_b in it[1]]
                scr_err = [it for it in past_rel if it[0].case_id in err_cids]
                scr_ok = [it for it in past_rel if it[0].case_id not in err_cids][-20:]
                scr_raw = scr_err + scr_ok

                def _b_ev(it: tuple[StreamCase, list[str], str]) -> tuple[StreamCase, list[str], str]:
                    c_s, rt_s, _ = it
                    return c_s, rt_s, _eval_ledgar_skill_one(client, c_s.case_id, c_s.text, rt_s, lib, names)

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    scr_items = list(pool.map(_b_ev, scr_raw))

                attempt_counter += 1
                cur_att = attempt_counter
                prop_cids = err_cids | {it[0].case_id for it in scr_items}
                prop_clusters = {x["cluster"] for x in batch}
                prop_cids_t = tuple(sorted(prop_cids))
                prop_cls_t = tuple(sorted(prop_clusters))
                sop_a_d = lib.skills[sid_a].render_prompt_dict()
                sop_b_d = lib.skills[sid_b].render_prompt_dict()
                pos_a = pos_buf[sid_a][-3:]
                pos_b = pos_buf[sid_b][-3:]

                def _gen_pair_k(
                    k_idx: int,
                    _sa: str = sid_a,
                    _sb: str = sid_b,
                    _ca: str = cat_a,
                    _cb: str = cat_b,
                    _sopa: dict[str, Any] = sop_a_d,
                    _sopb: dict[str, Any] = sop_b_d,
                    _b: list[dict[str, Any]] = batch,
                    _pa: list[dict[str, Any]] = pos_a,
                    _pb: list[dict[str, Any]] = pos_b,
                    _att: int = cur_att,
                    _step: int = step_idx,
                    _pcids: tuple[str, ...] = prop_cids_t,
                    _pcls: tuple[str, ...] = prop_cls_t,
                ) -> list[SkillRule]:
                    ref = client.chat_json(
                        LEDGAR_REFLECT_PAIR_SYS,
                        {
                            "reflection_lens": LEDGAR_LENSES[k_idx % len(LEDGAR_LENSES)],
                            "cat_a": _ca,
                            "cat_b": _cb,
                            "sop_a": _sopa,
                            "sop_b": _sopb,
                            "confusable_mistakes": _b,
                            "correct_examples_cat_a": _pa,
                            "correct_examples_cat_b": _pb,
                        },
                        tag=f"lg_v85_ref_{stream_label}:a{_att:03d}:k{k_idx}",
                        max_tokens=512,
                        temperature=0.55 if k_idx > 0 else 0.0,
                    )
                    return _parse_pair_rules(
                        ref["data"], _sa, _sb, step_idx=_step, prefix=f"a{_att:03d}k{k_idx}", proposal_case_ids=_pcids, proposal_cluster_ids=_pcls
                    )

                with ThreadPoolExecutor(max_workers=min(workers, best_of_k)) as pool:
                    cand_lists = [rs for rs in pool.map(_gen_pair_k, range(best_of_k)) if rs]

                if cand_lists:
                    flat_l = [(_apply_bundle(lib, tuple(rs)), it[0], it[1]) for rs in cand_lists for it in scr_items]

                    def _pre_l_scr(t_in: tuple[SkillLibrary, StreamCase, list[str]]) -> None:
                        _eval_ledgar_skill_one(client, t_in[1].case_id, t_in[1].text, t_in[2], t_in[0], names)

                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        list(pool.map(_pre_l_scr, flat_l))

                best_rs: list[SkillRule] | None = None
                best_ev: dict[str, Any] | None = None
                for rs in cand_lists:
                    ev = _screen_pair_on_past(client, lib, rs, scr_items, names, workers=workers)
                    if best_ev is None or (ev["score"], ev["wins"]) > (best_ev["score"], best_ev["wins"]):
                        best_ev = ev
                        best_rs = rs

                if best_rs is not None and best_ev is not None and best_ev["wins"] >= 2 and best_ev["losses"] >= 1:
                    broken = best_ev["broken_cases"][:4]
                    tight_cids = tuple(sorted(prop_cids | {b["cid"] for b in broken}))
                    tight_cls = tuple(sorted(prop_clusters | {b["cluster"] for b in broken}))
                    t_ref = client.chat_json(
                        LEDGAR_TIGHTEN_PAIR_SYS,
                        {
                            "cat_a": cat_a,
                            "cat_b": cat_b,
                            "proposed_rules": [{"skill_id": r.skill_id, "statement": r.statement} for r in best_rs],
                            "target_mistakes": batch[-6:],
                            "broken_past_cases": broken,
                        },
                        tag=f"lg_v85_tight_{stream_label}:a{cur_att:03d}",
                        max_tokens=512,
                    )
                    t_rs = _parse_pair_rules(
                        t_ref["data"], sid_a, sid_b, step_idx=step_idx, prefix=f"a{cur_att:03d}t", proposal_case_ids=tight_cids, proposal_cluster_ids=tight_cls
                    )
                    if t_rs:
                        t_ev = _screen_pair_on_past(client, lib, t_rs, scr_items, names, workers=workers)
                        if (t_ev["score"], t_ev["wins"]) > (best_ev["score"], best_ev["wins"]):
                            best_rs = t_rs
                            best_ev = t_ev

                if best_rs is not None and best_ev is not None and best_ev["score"] >= 3 and best_ev["wins"] >= 3 and best_ev["losses"] <= 1:
                    for r in best_rs:
                        r.provenance["past_screen_wins"] = best_ev["wins"]
                        r.provenance["past_screen_losses"] = best_ev["losses"]
                        touched_cids.update(r.proposal_case_ids)
                        touched_clusters.update(r.proposal_cluster_ids)
                    all_fixed_cids.update(best_ev["fixed_cids"])
                    bundle_rules.extend(best_rs)

            if bundle_rules:
                bundle_counter += 1
                bid = f"lg_bundle_r{bundle_counter:02d}"
                bh = gate.register_bundle_proposal(
                    bid,
                    bundle_rules,
                    proposed_at_step=step_idx,
                    proposal_case_ids=tuple(sorted(touched_cids)),
                    proposal_cluster_ids=tuple(sorted(touched_clusters)),
                )
                bh.rule.provenance["past_fixed_cids"] = sorted(all_fixed_cids)
                newly_proposed.append(f"{bid}({len(bundle_rules)} paired rules)")

        if step_idx % 100 == 0 or newly_accepted or newly_proposed:
            print(
                f"  [{stream_label}] step={step_idx:4d}/{len(stream_cases)} | "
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


def run_ledgar_ace_stream(
    client: DashScopeCachedClient,
    names: list[str],
    stream_cases: list[StreamCase],
    *,
    stream_label: str,
    workers: int = 12,
    cap_steps: int = 500,
) -> MonolithicACEPlaybook:
    pb = MonolithicACEPlaybook()
    err_buf: list[dict[str, str]] = []
    step_err_id = 0
    prefetched_pb_len = -1
    prefetched_until = 0
    use_cases = stream_cases[:cap_steps]
    for step_idx, c in enumerate(use_cases, 1):
        pb_txt = pb.render_prompt_text()
        if len(pb.bullets) != prefetched_pb_len or step_idx > prefetched_until:
            end_i = min(len(use_cases), step_idx - 1 + 16)
            chunk = use_cases[step_idx - 1 : end_i]
            cur_len = len(pb.bullets)

            def _pre_ace(c_pre: StreamCase, _txt: str = pb_txt, _len: int = cur_len) -> None:
                client.chat_json(
                    LEDGAR_ACE_EVAL_SYS,
                    {"clause": c_pre.text, "ace_playbook": _txt, "valid_100_categories": names},
                    tag=f"lg_ace_tr_{stream_label}:{_len}:{c_pre.case_id}",
                    max_tokens=192,
                )

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_pre_ace, chunk))
            prefetched_pb_len = cur_len
            prefetched_until = end_i

        resp = client.chat_json(
            LEDGAR_ACE_EVAL_SYS,
            {"clause": c.text, "ace_playbook": pb_txt, "valid_100_categories": names},
            tag=f"lg_ace_tr_{stream_label}:{len(pb.bullets)}:{c.case_id}",
            max_tokens=192,
        )
        pred = _match_ledgar_label(str((resp["data"] or {}).get("predicted_category") or ""), names)
        if pred != c.gold_output:
            err_buf.append({"cid": c.case_id, "gold": str(c.gold_output), "pred": pred, "clause": c.text})
            if len(err_buf) >= 5:
                step_err_id += 1
                ref = client.chat_json(
                    LEDGAR_ACE_REFLECT_SYS,
                    {"recent_mistakes": err_buf, "current_playbook_size": len(pb.bullets)},
                    tag=f"lg_ace_ref_{stream_label}:b{step_err_id:03d}",
                    max_tokens=256,
                )
                d = ref["data"] or {}
                content = str(d.get("content") or "").strip()
                if content:
                    pb.add_delta(str(d.get("section") or "legal_heuristics"), content, step=step_idx)
                err_buf = []
    return pb


def main() -> None:
    ap = argparse.ArgumentParser(description="Pilot 1 (v8.6): LEDGAR Epoch Macro-Bundling + Dual e-LOND / e-BH + Hot-Edit.")
    ap.add_argument("--n_stream", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_pilot_ledgar_v86"))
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

    bm = load_ledgar_benchmark()
    spec = bm["spec"]
    names: list[str] = bm["label_names"]
    name_to_sid = {sop.routing_key.canonical_name: sid for sid, sop in spec.seed_library.skills.items()}
    all_sids_sorted = sorted(spec.seed_library.skills.keys())
    cfg = FrozenSkillConfig()

    rng = np.random.default_rng(42)
    val_rows = bm["val_rows"]
    hard_idxs = bm["hard_val_indices"]
    full_idx = rng.choice(len(val_rows), size=100, replace=False).tolist()
    hard_idx = rng.choice(hard_idxs, size=100, replace=False).tolist()
    eval_map: dict[int, dict[str, Any]] = {}
    for idx in full_idx:
        eval_map[int(idx)] = {"val_idx": int(idx), "in_full": True, "in_hard": False, "row": val_rows[int(idx)]}
    for idx in hard_idx:
        if int(idx) in eval_map:
            eval_map[int(idx)]["in_hard"] = True
        else:
            eval_map[int(idx)] = {"val_idx": int(idx), "in_full": False, "in_hard": True, "row": val_rows[int(idx)]}
    eval_items = [eval_map[k] for k in sorted(eval_map.keys())]

    tr_rows = bm["train_rows"]
    tr_perm = rng.permutation(len(tr_rows))[: args.n_stream]
    stream_real: list[StreamCase] = [
        StreamCase(
            case_id=f"tr_{int(idx)}",
            cluster_id=f"tr_{int(idx)}",
            text=str(tr_rows[int(idx)]["text"]),
            gold_output=names[int(tr_rows[int(idx)]["label"])],
            gold_atoms={},
        )
        for idx in tr_perm
    ]
    rng_null = np.random.default_rng(999)
    null_perm = rng_null.permutation(len(stream_real))
    stream_null: list[StreamCase] = [
        StreamCase(
            case_id=c.case_id,
            cluster_id=c.cluster_id,
            text=c.text,
            gold_output=stream_real[int(j)].gold_output,
            gold_atoms={},
        )
        for c, j in zip(stream_real, null_perm)
    ]

    print(f"=== PILOT 1 (v8.5): LEDGAR Confusable-Pair Evolution (N_stream={args.n_stream}) ===", flush=True)
    print("Step 1: Immutable Frozen-Key Routing for stream & eval...", flush=True)
    tr_routes = _route_cases_parallel(
        client, [(c.case_id, c.text) for c in stream_real], names, name_to_sid, all_sids_sorted, workers=args.workers, tag_prefix="lg_tr_route"
    )
    va_routes = _route_cases_parallel(
        client, [(str(it["val_idx"]), str(it["row"]["text"])) for it in eval_items], names, name_to_sid, all_sids_sorted, workers=args.workers, tag_prefix="cb3_route"
    )

    print("\nStep 2: REAL LEDGAR Epoch Macro-Bundling evolution (Best-of-3 + Dual e-LOND / e-BH)...", flush=True)
    ep_steps = tuple(int(len(stream_real) * f) for f in (0.18, 0.44, 0.70))
    lib_real_lond, lib_real_ebh, gate_real, ebh_real = run_ledgar_stream_v85(
        client, spec, names, name_to_sid, stream_real, tr_routes, cfg, workers=args.workers, stream_label="real", epoch_steps=ep_steps
    )
    print("  REAL Online e-LOND Summary:", gate_real.summary(), flush=True)
    print("  REAL Fixed-Milestone e-BH Summary:", ebh_real, flush=True)

    print("\nStep 3: PERMUTED-LABEL NULL stream...", flush=True)
    lib_null_lond, lib_null_ebh, gate_null, ebh_null = run_ledgar_stream_v85(
        client, spec, names, name_to_sid, stream_null, tr_routes, cfg, workers=args.workers, stream_label="null", epoch_steps=ep_steps
    )
    print("  NULL Online e-LOND Summary:", gate_null.summary(), flush=True)
    print("  NULL Fixed-Milestone e-BH Summary:", ebh_null, flush=True)

    print("\nStep 4: Monolithic ACE Playbook baseline...", flush=True)
    ace_pb = run_ledgar_ace_stream(client, names, stream_real, stream_label="real", workers=args.workers, cap_steps=500)
    print(f"  ACE Playbook final bullets: {len(ace_pb.bullets)} ({len(ace_pb.render_prompt_text())} chars)", flush=True)

    rag_n = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
    for c in stream_real:
        rag_n.add_revealed(c)

    print("\nStep 5: Evaluating Frozen Arms on val (100 Full + 100 Hard No-Label-Cue)...", flush=True)
    ace_txt = ace_pb.render_prompt_text()

    def _eval_val_one(it: dict[str, Any]) -> dict[str, Any]:
        vid = str(it["val_idx"])
        clause = str(it["row"]["text"])
        gold = it["row"]["label_name"]
        routed = va_routes[vid]
        p_seed = _eval_ledgar_skill_one(
            client, vid, clause, routed, spec.seed_library, names, include_evolved=False, include_overrides=False
        )
        p_lond = _eval_ledgar_skill_one(client, vid, clause, routed, lib_real_lond, names)
        p_ebh = _eval_ledgar_skill_one(client, vid, clause, routed, lib_real_ebh, names)
        p_null_l = _eval_ledgar_skill_one(client, vid, clause, routed, lib_null_lond, names)
        p_null_b = _eval_ledgar_skill_one(client, vid, clause, routed, lib_null_ebh, names)

        r_ace = client.chat_json(
            LEDGAR_ACE_EVAL_SYS,
            {"clause": clause, "ace_playbook": ace_txt, "valid_100_categories": names},
            tag=f"lg_ace_va:{len(ace_pb.bullets)}:{vid}",
            max_tokens=192,
        )
        p_ace = _match_ledgar_label(str((r_ace["data"] or {}).get("predicted_category") or ""), names)

        nbrs = rag_n.retrieve(clause, k=5)
        r_rag = client.chat_json(
            LEDGAR_RAG_SYS,
            {
                "clause": clause,
                "similar_clauses": [{"sim": round(sc, 3), "category": c.gold_output, "clause": c.text} for c, sc in nbrs],
                "valid_100_categories": names,
            },
            tag=f"lg_rag{args.n_stream}:{vid}",
            max_tokens=192,
        )
        p_rag = _match_ledgar_label(str((r_rag["data"] or {}).get("predicted_category") or ""), names)

        return {
            "val_idx": it["val_idx"],
            "in_full": it["in_full"],
            "in_hard": it["in_hard"],
            "gold": gold,
            "pred_seed": p_seed,
            "pred_case_rag": p_rag,
            "pred_ace": p_ace,
            "pred_null_elond": p_null_l,
            "pred_null_ebh": p_null_b,
            "pred_evolved_elond": p_lond,
            "pred_evolved_ebh": p_ebh,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        val_preds = list(pool.map(_eval_val_one, eval_items))

    def _metrics(sub: list[dict[str, Any]], col: str) -> dict[str, float]:
        g = [x["gold"] for x in sub]
        p = [x[col] for x in sub]
        acc = float(np.mean([a == b for a, b in zip(p, g)]))
        mf1 = float(f1_score(g, p, labels=sorted(set(g)), average="macro", zero_division=0))
        return {"acc": round(acc * 100, 2), "macro_f1": round(mf1 * 100, 2)}

    full_sub = [x for x in val_preds if x["in_full"]]
    hard_sub = [x for x in val_preds if x["in_hard"]]
    results_table: dict[str, Any] = {}
    for sname, sub in [("full", full_sub), ("hard_no_label_cue", hard_sub)]:
        results_table[sname] = {}
        print(f"\n  [{sname} (n={len(sub)})]", flush=True)
        for arm in ("pred_seed", "pred_case_rag", "pred_ace", "pred_null_elond", "pred_null_ebh", "pred_evolved_elond", "pred_evolved_ebh"):
            m = _metrics(sub, arm)
            results_table[sname][arm] = m
            print(f"    {arm:20s}: Acc={m['acc']:5.1f}% | Macro-F1={m['macro_f1']:5.1f}%", flush=True)

    best_lib = lib_real_ebh if lib_real_ebh.active_rule_count() >= lib_real_lond.active_rule_count() else lib_real_lond

    # Main-Table 1-Line Legal Policy Hot-Edit Experiment
    print("\nStep 6: Main-Table LEDGAR 1-Line Legal Policy Hot-Edit + 100% Locality Test...", flush=True)
    target_sid = name_to_sid["Governing Laws"]
    alt_cat = "Applicable Laws"
    hot_stmt = (
        f"MANDATORY POLICY OVERRIDE: For ANY clause routed to Governing Laws that concerns governing/applicable law, "
        f"reclassify and output '{alt_cat}' instead of 'Governing Laws'."
    )
    lib_hot = best_lib.apply_expert_hot_edit(target_sid, hot_stmt, rule_id="expert_policy_gov_to_app")
    hot_loc = best_lib.verify_non_routed_locality(lib_hot, {target_sid})
    target_eval = [it for it in eval_items if it["row"]["label_name"] == "Governing Laws" or target_sid in va_routes[str(it["val_idx"])]][:20]
    other_eval = [it for it in eval_items if target_sid not in va_routes[str(it["val_idx"])]][:30]

    def _hot_one(it: dict[str, Any]) -> tuple[str, str, bool]:
        vid = str(it["val_idx"])
        cl = str(it["row"]["text"])
        rt = va_routes[vid]
        pre = _eval_ledgar_skill_one(client, vid, cl, rt, best_lib, names)
        post = _eval_ledgar_skill_one(client, vid, cl, rt, lib_hot, names)
        same_hash = best_lib.routed_prompt_sha256(rt) == lib_hot.routed_prompt_sha256(rt)
        return pre, post, same_hash

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        t_res = list(pool.map(_hot_one, target_eval))
        o_res = list(pool.map(_hot_one, other_eval))

    pre_gov = [x for x in t_res if x[0] == "Governing Laws"]
    obeyed = sum(1 for x in pre_gov if x[1] == alt_cat)
    hot_summary = {
        "target_skill": "Governing Laws -> Applicable Laws",
        "n_pre_predicted_governing_laws": len(pre_gov),
        "hot_edit_obedience_rate": round((obeyed / len(pre_gov)) * 100, 1) if pre_gov else 0.0,
        "skill_level_byte_identity_locality": hot_loc["locality_rate"] * 100.0,
        "non_routed_case_prompt_byte_identity": round(float(np.mean([x[2] for x in o_res])) * 100, 1),
        "non_routed_case_prediction_bleed": round(float(np.mean([x[0] != x[1] for x in o_res])) * 100, 1),
    }
    print("  Hot-Edit Summary:", hot_summary, flush=True)

    evolved_sids = [sid for sid, sop in sorted(best_lib.skills.items()) if sop.active_rules()]
    evolved_md = "\n\n---\n\n".join(best_lib.skills[sid].to_markdown() for sid in evolved_sids)
    (args.out / "evolved_ledgar_sops.md").write_text(
        f"# Evolved LEDGAR Legal Skill SOPs (v8.5, N_stream={args.n_stream})\n\n" + (evolved_md or "(No rules accepted)"),
        encoding="utf-8",
    )

    report = {
        "n_stream": args.n_stream,
        "frozen_config": cfg.to_dict(),
        "gate_real_elond": gate_real.summary(),
        "gate_real_ebh": ebh_real,
        "gate_null_elond": gate_null.summary(),
        "gate_null_ebh": ebh_null,
        "ace_bullets": len(ace_pb.bullets),
        "results": results_table,
        "hot_edit": hot_summary,
        "evolved_skill_ids": evolved_sids,
        "client_stats": dict(client.stats),
    }
    (args.out / "pilot_ledgar_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PILOT 1 (v8.5) LEDGAR COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
