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
    load_finer139_benchmark,
)

FINER_ROUTER_SYS = (
    "You are a senior CPA / SEC XBRL specialist. Read the ENTIRE financial sentence (untruncated) where the target "
    "numeric value is marked with [[ ... ]]. From the list of 139 official US-GAAP XBRL tags (`all_139_tags`), "
    "return the top 10 most plausible candidate tags ordered from most to least likely. "
    'Output strictly JSON: {"top10_tags": ["tag1", ...]}'
)

FINER_SKILL_EVAL_SYS = (
    "You are a senior CPA / US-GAAP XBRL accounting specialist. Read the ENTIRE financial sentence (untruncated) "
    "and examine the bracketed [[ numeric span ]]. FIRST carefully consult `active_learned_rules_by_skill` (if non-empty) "
    "and every `MANDATORY_EXPERT_OVERRIDE` in `routed_skill_sops` — these are empirically verified US-GAAP disambiguation rules! "
    "Select the single exact US-GAAP XBRL tag for the bracketed [[ numeric span ]] from the routed skills. "
    'Output strictly JSON: {"predicted_tag": "..."}'
)

FINER_REFLECT_PAIR_SYS = (
    "You are a Big-4 Technical Accounting Partner authoring paired symmetric US-GAAP XBRL disambiguation rules "
    "for a frequently confused pair of XBRL tags (`tag_a` vs `tag_b`). "
    "Below are real SEC tagging confusions between `tag_a` and `tag_b`, plus correctly tagged contrast examples of BOTH tags. "
    "Follow the given `reflection_lens` and output ONE crisp, falsifiable, CPA-auditable differential rule for `tag_a` "
    "and its symmetric counterpart for `tag_b` (each 1-2 sentences, focusing on exact GAAP accounting semantics, "
    "contractual phrasing, balance-sheet vs income-statement vs footnote context, cap/limit vs remaining vs drawn balance, "
    "stated vs effective vs spread rate). Never mention company names or specific dollar numbers. "
    "Output strictly JSON: "
    '{"rule_a": {"rule_type": "confusable_differential|exclusion_boundary|positive_cue", '
    '"statement": "...", "inverted_statement": "..."}, '
    '"rule_b": {"rule_type": "confusable_differential|exclusion_boundary|positive_cue", '
    '"statement": "...", "inverted_statement": "..."}}'
)

FINER_TIGHTEN_PAIR_SYS = (
    "You are a Big-4 Technical Accounting Partner doing SURGICAL HARD-COUNTEREXAMPLE TIGHTENING on a pair of "
    "US-GAAP disambiguation rules for `tag_a` vs `tag_b`. The candidate rules fixed real past confusions, BUT accidentally "
    "broke the specific past correctly-tagged cases in `broken_past_cases`. Tighten both rules with explicit GAAP boundary "
    "conditions so they STILL fix the mistakes WITHOUT breaking ANY of `broken_past_cases`. "
    "Output strictly JSON: "
    '{"rule_a": {"rule_type": "confusable_differential|exclusion_boundary|positive_cue", '
    '"statement": "...", "inverted_statement": "..."}, '
    '"rule_b": {"rule_type": "confusable_differential|exclusion_boundary|positive_cue", '
    '"statement": "...", "inverted_statement": "..."}}'
)

FINER_ACE_EVAL_SYS = (
    "You are a CPA / US-GAAP XBRL specialist. Read the ENTIRE financial sentence (untruncated), consult the monolithic "
    "ACE financial playbook below, and assign the single exact US-GAAP XBRL tag from `valid_139_tags` to the bracketed "
    '[[ numeric span ]]. Output strictly JSON: {"predicted_tag": "..."}'
)

FINER_ACE_REFLECT_SYS = (
    "You are updating a monolithic ACE financial XBRL playbook after tagging errors on SEC filings. "
    'Output strictly JSON with 1 concise bullet: {"section": "us_gaap_heuristics", "content": "1-2 sentence rule"}'
)

FINER_RAG_EVAL_SYS = (
    "You are a CPA / US-GAAP XBRL specialist. Read the ENTIRE financial sentence (untruncated), inspect the similar "
    "historical tagged SEC numeric spans below, and assign the single exact US-GAAP XBRL tag from `valid_139_tags` "
    'to the bracketed [[ numeric span ]]. Output strictly JSON: {"predicted_tag": "..."}'
)

FINER_LENSES: tuple[str, ...] = (
    "Focus on the exact accounting definition boundary between tag_a and tag_b (e.g., total capacity vs remaining vs outstanding; recognized vs remaining obligation; stated vs effective rate).",
    "Focus on surrounding SEC footnote phrasing & verb cues immediately governing the [[ numeric span ]] (e.g., 'up to', 'available', 'outstanding as of', 'weighted-average', 'amortized over').",
    "Focus on explicit negative exclusion criteria: state clearly when a span MUST NOT take tag_a and MUST take tag_b (and vice versa) to avoid collateral flips on unrelated contexts.",
)


def _match_tag(raw: str, tags: list[str]) -> str:
    s = raw.strip()
    if s in tags:
        return s
    sl = s.lower()
    for t in tags:
        if t.lower() == sl:
            return t
    for t in tags:
        if t.lower() in sl or sl in t.lower():
            return t
    return tags[0]


def _route_finer_parallel(
    client: DashScopeCachedClient,
    items: list[tuple[str, str]],
    tags: list[str],
    tag_to_sid: dict[str, str],
    all_sids: list[str],
    *,
    workers: int,
    tag_prefix: str,
) -> dict[str, list[str]]:
    def _one(it: tuple[str, str]) -> tuple[str, list[str]]:
        cid, sent = it
        rr = client.chat_json(
            FINER_ROUTER_SYS,
            {"marked_sentence": sent, "all_139_tags": tags},
            tag=f"{tag_prefix}:{cid}",
            max_tokens=256,
        )
        raw_cands = ((rr["data"] or {}).get("top10_tags") or [])[:10]
        matched = [_match_tag(str(x), tags) for x in raw_cands]
        sids = [tag_to_sid[t] for t in matched if t in tag_to_sid]
        if not sids:
            sids = all_sids[:10]
        return cid, sorted(set(sids))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_one, items))


def _eval_finer_skill_one(
    client: DashScopeCachedClient,
    cid: str,
    sent: str,
    routed_sids: list[str],
    lib: SkillLibrary,
    tags: list[str],
    *,
    extra_candidate: SkillRule | None = None,
) -> str:
    sops_ctx = lib.render_routed_context(routed_sids, extra_candidate=extra_candidate)
    active_view = [
        {"skill_id": s["skill_id"], "tag": s["competency"], "rules": s["operational_grounding_rules"]}
        for s in sops_ctx
        if s.get("operational_grounding_rules")
    ]
    h = lib.routed_prompt_sha256(routed_sids, extra_candidate=extra_candidate)[:10]
    payload: dict[str, Any] = {"marked_sentence": sent, "routed_skill_sops": sops_ctx}
    if active_view:
        payload["active_learned_rules_by_skill"] = active_view
    rs = client.chat_json(
        FINER_SKILL_EVAL_SYS,
        payload,
        tag=f"finer_v85:{h}:{cid}",
        max_tokens=192,
    )
    return _match_tag(str((rs["data"] or {}).get("predicted_tag") or ""), tags)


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


def _screen_pair_rules_on_past(
    client: DashScopeCachedClient,
    lib: SkillLibrary,
    rules: list[SkillRule],
    screen_items: list[tuple[StreamCase, list[str], str]],
    tags: list[str],
    *,
    workers: int,
) -> dict[str, Any]:
    cand_lib = _apply_bundle(lib, tuple(rules))

    def _one(it: tuple[StreamCase, list[str], str]) -> tuple[StreamCase, str, str]:
        c_s, rt_s, b_p = it
        c_p = _eval_finer_skill_one(client, c_s.case_id, c_s.text, rt_s, cand_lib, tags)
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
            broken_cases.append({"cid": c_s.case_id, "cluster": c_s.cluster_id, "gold": str(c_s.gold_output), "wrong_pred": cp, "sent": c_s.text})
    return {
        "wins": wins,
        "losses": losses,
        "score": wins - 2 * losses,
        "fixed_cids": fixed_cids,
        "broken_cases": broken_cases,
    }


def run_finer_stream_v85(
    client: DashScopeCachedClient,
    spec: DomainSpec,
    tags: list[str],
    tag_to_sid: dict[str, str],
    stream_cases: list[StreamCase],
    routes: dict[str, list[str]],
    cfg: FrozenSkillConfig,
    *,
    workers: int,
    stream_label: str,
    pair_trigger_k: int = 4,
    epoch_steps: tuple[int, ...] = (320, 760, 1220),
    max_pairs_per_bundle: int = 5,
    best_of_k: int = 3,
) -> tuple[SkillLibrary, SkillLibrary, ProspectiveELONDGate, dict[str, Any]]:
    """Run v8.6 Epoch Macro-Bundling over Confusable Pairs (M <= 4 rich bundles, 8-10 paired rules each) + Dual (e-LOND & e-BH)."""
    lib = spec.seed_library.clone()
    gate = ProspectiveELONDGate(cfg)
    pair_fault_buf: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    pos_buf: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    past_tag_counts: dict[str, int] = collections.defaultdict(int)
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

            def _pre_f(t_in: tuple[str, str, list[str], SkillLibrary]) -> None:
                _eval_finer_skill_one(client, t_in[0], t_in[1], t_in[2], t_in[3], tags)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_pre_f, pre_tasks))
            prefetched_sig = cur_sig
            prefetched_until = end_i

        # 1. Pre-reveal base + active bundles (only evaluate bundle when >= 1 edited skill is in Frozen-Key Top-10!)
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
            return t_in[0], _eval_finer_skill_one(client, _cid, _txt, _rt, t_in[1], tags)

        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                preds = dict(pool.map(_do_one, tasks))
        else:
            preds = dict([_do_one(tasks[0])])

        base_pred = preds["__base__"]
        gold = str(case.gold_output)

        # 2. Reveal gold -> update prospective exact empirical CC-Gain (prior_smooth=0.0) + e-LOND!
        newly_accepted: list[str] = []
        for h, _ in testing_hyps:
            c_pred = preds[h.rule.rule_id]
            if c_pred == base_pred:
                diff_cc = 0.0
            else:
                delta_map = {c_pred: 1.0, base_pred: -1.0}
                diff_cc = chance_corrected_paired_gain(delta_map, gold, past_tag_counts, tags, prior_smooth=0.0)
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

        past_tag_counts[gold] += 1
        revealed_hist.append((case, routed, base_pred))

        # 3. Record confusable-pair faults (gold_sid, pred_sid) when BOTH are in Frozen-Key Top-10!
        g_sid = tag_to_sid.get(gold, "")
        p_sid = tag_to_sid.get(base_pred, "")
        if base_pred != gold and g_sid in rt_set and p_sid in rt_set and g_sid != p_sid:
            pair_key = (min(g_sid, p_sid), max(g_sid, p_sid))
            pair_fault_buf[pair_key].append(
                {"cid": case.case_id, "cluster": case.cluster_id, "gold": gold, "pred": base_pred, "sent": case.text}
            )
            if len(pair_fault_buf[pair_key]) > 14:
                pair_fault_buf[pair_key] = pair_fault_buf[pair_key][-14:]
        elif base_pred == gold and g_sid in rt_set:
            pos_buf[g_sid].append({"cid": case.case_id, "gold": gold, "sent": case.text})
            if len(pos_buf[g_sid]) > 12:
                pos_buf[g_sid] = pos_buf[g_sid][-12:]

        # 4. Stage A Consolidation Checkpoint: Confusable-Pair Best-of-3 + Hard-Counterexample Tightening!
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
                tag_a = lib.skills[sid_a].routing_key.canonical_name
                tag_b = lib.skills[sid_b].routing_key.canonical_name
                batch = pair_fault_buf[pk][-8:]
                err_cids = {x["cid"] for x in batch}

                # Past screening items strictly <= step_idx routed to sid_a OR sid_b!
                past_rel = [it for it in revealed_hist if sid_a in it[1] or sid_b in it[1]]
                scr_err = [it for it in past_rel if it[0].case_id in err_cids]
                scr_ok = [it for it in past_rel if it[0].case_id not in err_cids][-20:]
                # Re-evaluate base under current lib on scr_items
                scr_raw = scr_err + scr_ok

                def _b_ev(it: tuple[StreamCase, list[str], str]) -> tuple[StreamCase, list[str], str]:
                    c_s, rt_s, _ = it
                    return c_s, rt_s, _eval_finer_skill_one(client, c_s.case_id, c_s.text, rt_s, lib, tags)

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
                    _ta: str = tag_a,
                    _tb: str = tag_b,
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
                        FINER_REFLECT_PAIR_SYS,
                        {
                            "reflection_lens": FINER_LENSES[k_idx % len(FINER_LENSES)],
                            "tag_a": _ta,
                            "tag_b": _tb,
                            "sop_a": _sopa,
                            "sop_b": _sopb,
                            "confusable_mistakes": _b,
                            "correct_examples_tag_a": _pa,
                            "correct_examples_tag_b": _pb,
                        },
                        tag=f"finer_v85_ref_{stream_label}:a{_att:03d}:k{k_idx}",
                        max_tokens=512,
                        temperature=0.55 if k_idx > 0 else 0.0,
                    )
                    return _parse_pair_rules(
                        ref["data"], _sa, _sb, step_idx=_step, prefix=f"a{_att:03d}k{k_idx}", proposal_case_ids=_pcids, proposal_cluster_ids=_pcls
                    )

                with ThreadPoolExecutor(max_workers=min(workers, best_of_k)) as pool:
                    cand_lists = [rs for rs in pool.map(_gen_pair_k, range(best_of_k)) if rs]

                if cand_lists:
                    flat_f = [(_apply_bundle(lib, tuple(rs)), it[0], it[1]) for rs in cand_lists for it in scr_items]

                    def _pre_f_scr(t_in: tuple[SkillLibrary, StreamCase, list[str]]) -> None:
                        _eval_finer_skill_one(client, t_in[1].case_id, t_in[1].text, t_in[2], t_in[0], tags)

                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        list(pool.map(_pre_f_scr, flat_f))

                best_rs: list[SkillRule] | None = None
                best_ev: dict[str, Any] | None = None
                for rs in cand_lists:
                    ev = _screen_pair_rules_on_past(client, lib, rs, scr_items, tags, workers=workers)
                    if best_ev is None or (ev["score"], ev["wins"]) > (best_ev["score"], best_ev["wins"]):
                        best_ev = ev
                        best_rs = rs

                # 1-Round Surgical Hard-Counterexample Tightening if wins >= 2 and losses >= 1!
                if best_rs is not None and best_ev is not None and best_ev["wins"] >= 2 and best_ev["losses"] >= 1:
                    broken = best_ev["broken_cases"][:4]
                    tight_cids = tuple(sorted(prop_cids | {b["cid"] for b in broken}))
                    tight_cls = tuple(sorted(prop_clusters | {b["cluster"] for b in broken}))
                    t_ref = client.chat_json(
                        FINER_TIGHTEN_PAIR_SYS,
                        {
                            "tag_a": tag_a,
                            "tag_b": tag_b,
                            "proposed_rules": [{"skill_id": r.skill_id, "statement": r.statement} for r in best_rs],
                            "target_mistakes": batch[-6:],
                            "broken_past_cases": broken,
                        },
                        tag=f"finer_v85_tight_{stream_label}:a{cur_att:03d}",
                        max_tokens=512,
                    )
                    t_rs = _parse_pair_rules(
                        t_ref["data"], sid_a, sid_b, step_idx=step_idx, prefix=f"a{cur_att:03d}t", proposal_case_ids=tight_cids, proposal_cluster_ids=tight_cls
                    )
                    if t_rs:
                        t_ev = _screen_pair_rules_on_past(client, lib, t_rs, scr_items, tags, workers=workers)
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
                bid = f"finer_bundle_r{bundle_counter:02d}"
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

    # Pure Fixed-Milestone e-BH release strictly ONCE at t = T!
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
    ap = argparse.ArgumentParser(description="Pilot 4 (v8.6): FiNER-139 Epoch Macro-Bundling + Dual e-LOND / e-BH + HtT/ACE/RAG.")
    ap.add_argument("--n_stream", type=int, default=1800)
    ap.add_argument("--n_eval", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_pilot_finer_v86"))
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

    bm = load_finer139_benchmark(max_train_spans=12000, max_val_spans=2500)
    spec: DomainSpec = bm["spec"]
    tags: list[str] = bm["tags"]
    tag_to_sid = {sop.routing_key.canonical_name: sid for sid, sop in spec.seed_library.skills.items()}
    all_sids = sorted(spec.seed_library.skills.keys())
    cfg = FrozenSkillConfig()

    rng_tr = np.random.default_rng(args.seed)
    tr_spans = bm["train_spans"]
    tr_perm = rng_tr.permutation(len(tr_spans))
    stream_real: list[StreamCase] = []
    used_sent: set[str] = set()
    for idx in tr_perm:
        sp = tr_spans[int(idx)]
        if sp["sent_id"] in used_sent:
            continue
        used_sent.add(sp["sent_id"])
        stream_real.append(
            StreamCase(
                case_id=f"ftr_{sp['span_id']}",
                cluster_id=sp["sent_id"],
                text=sp["marked_sentence"],
                gold_output=sp["tag"],
                gold_atoms={},
            )
        )
        if len(stream_real) >= args.n_stream:
            break

    # Keep validation set identical across stream-order seeds for paired 3-seed comparison
    rng_va = np.random.default_rng(42)
    va_spans = bm["val_spans"]
    _ = rng_va.permutation(len(tr_spans))
    va_perm = rng_va.permutation(len(va_spans))
    eval_cases: list[StreamCase] = []
    used_va_sent: set[str] = set()
    for idx in va_perm:
        sp = va_spans[int(idx)]
        if sp["sent_id"] in used_va_sent:
            continue
        used_va_sent.add(sp["sent_id"])
        eval_cases.append(
            StreamCase(
                case_id=f"fva_{sp['span_id']}",
                cluster_id=sp["sent_id"],
                text=sp["marked_sentence"],
                gold_output=sp["tag"],
                gold_atoms={},
            )
        )
        if len(eval_cases) >= args.n_eval:
            break

    rng_null = np.random.default_rng(999 if args.seed == 42 else 999 + args.seed)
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

    print(
        f"=== PILOT 4 (v8.5): FiNER-139 Confusable-Pair Evolution (N_stream={len(stream_real)}, N_val={len(eval_cases)}, 139 US-GAAP tags) ===",
        flush=True,
    )
    print("Step 1: Immutable Frozen-Key Top-10 US-GAAP Routing...", flush=True)
    tr_routes = _route_finer_parallel(
        client, [(c.case_id, c.text) for c in stream_real], tags, tag_to_sid, all_sids, workers=args.workers, tag_prefix="fn_tr_rt"
    )
    va_routes = _route_finer_parallel(
        client, [(c.case_id, c.text) for c in eval_cases], tags, tag_to_sid, all_sids, workers=args.workers, tag_prefix="fn_va_rt"
    )
    val_rec10 = float(np.mean([tag_to_sid[str(c.gold_output)] in va_routes[c.case_id] for c in eval_cases]))
    print(f"  Frozen-Key Router Val Recall@10 = {val_rec10*100:.1f}%", flush=True)

    print("\nStep 2: REAL FiNER-139 Epoch Macro-Bundling evolution (Best-of-3 + Dual e-LOND / e-BH)...", flush=True)
    ep_steps = tuple(int(len(stream_real) * f) for f in (0.18, 0.44, 0.70))
    lib_real_lond, lib_real_ebh, gate_real, ebh_real = run_finer_stream_v85(
        client, spec, tags, tag_to_sid, stream_real, tr_routes, cfg, workers=args.workers, stream_label="real", epoch_steps=ep_steps
    )
    print("  REAL Online e-LOND Summary:", gate_real.summary(), flush=True)
    print("  REAL Fixed-Milestone e-BH Summary:", ebh_real, flush=True)
    for rid, h in gate_real.hypotheses.items():
        print(
            f"    [real] {rid:18s} st={h.status:18s} seen={h.e_proc.n_obs:3d} disc={h.e_proc.n_disc:2d} "
            f"sum_d={h.e_proc.sum_d:+6.2f} e={h.e_proc.e_value:8.2f} th_lond={gate_real.current_accept_threshold(h):6.1f}",
            flush=True,
        )

    print("\nStep 3: PERMUTED-LABEL NULL stream...", flush=True)
    lib_null_lond, lib_null_ebh, gate_null, ebh_null = run_finer_stream_v85(
        client, spec, tags, tag_to_sid, stream_null, tr_routes, cfg, workers=args.workers, stream_label="null", epoch_steps=ep_steps
    )
    print("  NULL Online e-LOND Summary:", gate_null.summary(), flush=True)
    print("  NULL Fixed-Milestone e-BH Summary:", ebh_null, flush=True)

    print("\nStep 4: Monolithic ACE & HtT Playbook baselines on exact same stream (cap 400 steps)...", flush=True)
    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.65)
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    ace_n = min(len(stream_real), 400)
    pre_len, pre_until = -1, 0
    for step_idx, c in enumerate(stream_real[:ace_n], 1):
        pb_txt = ace_pb.render_prompt_text()
        if len(ace_pb.bullets) != pre_len or step_idx > pre_until:
            end_a = min(ace_n, step_idx - 1 + 64)
            cl_now = len(ace_pb.bullets)

            def _pre_a(c_p: StreamCase, _t: str = pb_txt, _l: int = cl_now) -> None:
                client.chat_json(
                    FINER_ACE_EVAL_SYS,
                    {"marked_sentence": c_p.text, "ace_playbook": _t, "valid_139_tags": tags},
                    tag=f"fn_ace_tr:{_l}:{c_p.case_id}",
                    max_tokens=128,
                )

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(_pre_a, stream_real[step_idx - 1 : end_a]))
            pre_len, pre_until = cl_now, end_a

        r_a = client.chat_json(
            FINER_ACE_EVAL_SYS,
            {"marked_sentence": c.text, "ace_playbook": pb_txt, "valid_139_tags": tags},
            tag=f"fn_ace_tr:{len(ace_pb.bullets)}:{c.case_id}",
            max_tokens=128,
        )
        p_a = _match_tag(str((r_a["data"] or {}).get("predicted_tag") or ""), tags)
        ok_a = p_a == c.gold_output
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok_a)
        if not ok_a:
            err_buf.append({"cid": c.case_id, "gold": str(c.gold_output), "pred": p_a, "sent": c.text})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = client.chat_json(
                    FINER_ACE_REFLECT_SYS,
                    {"recent_mistakes": err_buf},
                    tag=f"fn_ace_ref:b{ace_b:03d}",
                    max_tokens=256,
                )
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("us_gaap_heuristics", cnt, step=step_idx)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []
    print(f"  ACE bullets: {len(ace_pb.bullets)} | HtT accepted rules: {len(htt_lib.accepted_rules())}", flush=True)

    rag_n = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
    for c in stream_real:
        rag_n.add_revealed(c)

    print(f"\nStep 5: Evaluating ALL frozen arms on FiNER-139 val (N={len(eval_cases)})...", flush=True)
    ace_txt = ace_pb.render_prompt_text()
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"

    def _eval_one(c: StreamCase) -> dict[str, Any]:
        rt = va_routes[c.case_id]
        p_seed = _eval_finer_skill_one(client, c.case_id, c.text, rt, spec.seed_library, tags)
        p_lond = _eval_finer_skill_one(client, c.case_id, c.text, rt, lib_real_lond, tags)
        p_ebh = _eval_finer_skill_one(client, c.case_id, c.text, rt, lib_real_ebh, tags)
        p_null_l = _eval_finer_skill_one(client, c.case_id, c.text, rt, lib_null_lond, tags)
        p_null_b = _eval_finer_skill_one(client, c.case_id, c.text, rt, lib_null_ebh, tags)
        r_a = client.chat_json(
            FINER_ACE_EVAL_SYS,
            {"marked_sentence": c.text, "ace_playbook": ace_txt, "valid_139_tags": tags},
            tag=f"fn_ace_va:{len(ace_pb.bullets)}:{c.case_id}",
            max_tokens=128,
        )
        p_ace = _match_tag(str((r_a["data"] or {}).get("predicted_tag") or ""), tags)
        r_h = client.chat_json(
            FINER_ACE_EVAL_SYS,
            {"marked_sentence": c.text, "ace_playbook": htt_txt, "valid_139_tags": tags},
            tag=f"fn_htt_va:{len(htt_lib.accepted_rules())}:{c.case_id}",
            max_tokens=128,
        )
        p_htt = _match_tag(str((r_h["data"] or {}).get("predicted_tag") or ""), tags)
        nbrs = rag_n.retrieve(c.text, k=5)
        r_r = client.chat_json(
            FINER_RAG_EVAL_SYS,
            {
                "marked_sentence": c.text,
                "similar_tagged_examples": [{"sim": round(sc, 3), "tag": x.gold_output, "sent": x.text} for x, sc in nbrs],
                "valid_139_tags": tags,
            },
            tag=f"fn_rag{len(stream_real)}:{c.case_id}",
            max_tokens=128,
        )
        p_rag = _match_tag(str((r_r["data"] or {}).get("predicted_tag") or ""), tags)
        return {
            "cid": c.case_id,
            "routed": rt,
            "gold": str(c.gold_output),
            "pred_seed": p_seed,
            "pred_case_rag": p_rag,
            "pred_ace": p_ace,
            "pred_htt": p_htt,
            "pred_null_elond": p_null_l,
            "pred_null_ebh": p_null_b,
            "pred_evolved_elond": p_lond,
            "pred_evolved_ebh": p_ebh,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        val_rows = list(pool.map(_eval_one, eval_cases))

    arms_res: dict[str, dict[str, float]] = {}
    golds = [x["gold"] for x in val_rows]
    uniq_g = sorted(set(golds))
    best_lib = lib_real_ebh if lib_real_ebh.active_rule_count() >= lib_real_lond.active_rule_count() else lib_real_lond
    evolved_sids = [sid for sid, sop in sorted(best_lib.skills.items()) if sop.active_rules()]
    evo_sid_set = set(evolved_sids)
    routed_sub = [x for x in val_rows if set(x["routed"]) & evo_sid_set]

    for arm in ("pred_seed", "pred_case_rag", "pred_ace", "pred_htt", "pred_null_elond", "pred_null_ebh", "pred_evolved_elond", "pred_evolved_ebh"):
        preds = [x[arm] for x in val_rows]
        acc = float(np.mean([a == b for a, b in zip(preds, golds)]))
        mf1 = float(f1_score(golds, preds, labels=uniq_g, average="macro", zero_division=0))
        sub_acc = float(np.mean([x[arm] == x["gold"] for x in routed_sub])) if routed_sub else 0.0
        arms_res[arm] = {
            "acc": round(acc * 100, 2),
            "macro_f1": round(mf1 * 100, 2),
            "evolved_routed_subset_acc": round(sub_acc * 100, 2),
        }
        print(
            f"  {arm:20s}: Acc={arms_res[arm]['acc']:5.1f}% | Macro-F1={arms_res[arm]['macro_f1']:5.1f}% "
            + (f"| Evolved-Routed(n={len(routed_sub)})={arms_res[arm]['evolved_routed_subset_acc']:5.1f}%" if routed_sub else ""),
            flush=True,
        )

    # Step 6: 1-Line US-GAAP Policy Hot-Edit + 100% Non-Routed Locality!
    hot_src = "AllocatedShareBasedCompensationExpense"
    hot_dst = "ShareBasedCompensation"
    hot_sid = tag_to_sid[hot_src]
    hot_stmt = f"MANDATORY POLICY OVERRIDE: For ANY span routed to {hot_src}, reclassify and output '{hot_dst}' instead of '{hot_src}'."
    lib_hot = best_lib.apply_expert_hot_edit(hot_sid, hot_stmt, rule_id="expert_gaap_sbc_override")
    hot_loc = best_lib.verify_non_routed_locality(lib_hot, {hot_sid})
    t_eval = [c for c in eval_cases if hot_sid in va_routes[c.case_id]][:25]
    o_eval = [c for c in eval_cases if hot_sid not in va_routes[c.case_id]][:30]

    def _h_one(c: StreamCase) -> tuple[str, str, bool]:
        rt = va_routes[c.case_id]
        pre = _eval_finer_skill_one(client, c.case_id, c.text, rt, best_lib, tags)
        post = _eval_finer_skill_one(client, c.case_id, c.text, rt, lib_hot, tags)
        return pre, post, best_lib.routed_prompt_sha256(rt) == lib_hot.routed_prompt_sha256(rt)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        t_res = list(pool.map(_h_one, t_eval))
        o_res = list(pool.map(_h_one, o_eval))
    pre_src = [x for x in t_res if x[0] == hot_src]
    obeyed = sum(1 for x in pre_src if x[1] == hot_dst)
    hot_summary = {
        "target_skill": f"{hot_src} -> {hot_dst}",
        "n_pre_predicted": len(pre_src),
        "hot_edit_obedience_rate": round((obeyed / len(pre_src)) * 100, 1) if pre_src else 0.0,
        "skill_level_byte_identity_locality": round(hot_loc["locality_rate"] * 100, 2),
        "non_routed_case_prompt_byte_identity": round(float(np.mean([x[2] for x in o_res])) * 100, 2) if o_res else 100.0,
        "non_routed_case_prediction_bleed": round(float(np.mean([x[0] != x[1] for x in o_res])) * 100, 2) if o_res else 0.0,
    }
    print("\nStep 6: 1-Line US-GAAP Policy Hot-Edit Summary:", hot_summary, flush=True)

    evolved_md = "\n\n---\n\n".join(best_lib.skills[sid].to_markdown() for sid in evolved_sids)
    (args.out / "evolved_finer_sops.md").write_text(
        f"# Evolved FiNER-139 US-GAAP Skill SOPs (v8.6, N_stream={len(stream_real)})\n\n"
        + (evolved_md or "(No rules accepted)"),
        encoding="utf-8",
    )

    report = {
        "seed": args.seed,
        "n_stream": len(stream_real),
        "n_eval": len(eval_cases),
        "val_router_recall10": round(val_rec10 * 100, 2),
        "frozen_config": cfg.to_dict(),
        "gate_real_elond": gate_real.summary(),
        "gate_real_ebh": ebh_real,
        "gate_null_elond": gate_null.summary(),
        "gate_null_ebh": ebh_null,
        "ace_bullets": len(ace_pb.bullets),
        "htt_rules": len(htt_lib.accepted_rules()),
        "arms": arms_res,
        "n_evolved_routed_val": len(routed_sub),
        "hot_edit": hot_summary,
        "evolved_skill_ids": evolved_sids,
        "client_stats": dict(client.stats),
    }
    (args.out / "pilot_finer_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PILOT 4 (v8.6) FiNER-139 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
