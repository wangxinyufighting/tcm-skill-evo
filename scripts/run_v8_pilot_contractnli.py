"""Pilot 6 (v8.8): Stanford ContractNLI (EMNLP 2021 — 17 Authoritative NDA Compliance Skill SOPs).

Zero truncation on full NDA contracts, 100% strict contract-level cluster isolation (`doc_<id>`),
exact 1-to-1 hypothesis-to-Skill fault localization, unified `FrozenSkillConfig` + Grid-Mixture Betting
(`e-LOND` + Fixed-Milestone `e-BH`), Same-N Case-RAG, Monolithic ACE, HtT, Permuted-Null,
Counterfactual Rule Faithfulness, and 1-Line Corporate Counsel Hot-Edit + 100% Non-Routed Locality.
Sealed `test.json` (123 NDAs) is NEVER touched!
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

import _bootstrap  # noqa: F401
from run_v8_circuit_breakers import DashScopeCachedClient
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
    load_contractnli_benchmark,
)


LABELS = ["Entailment", "Contradiction", "NotMentioned"]

CNLI_EVAL_SYS = (
    "You are a senior corporate contracts counsel performing NDA legal compliance NLI (ContractNLI). "
    "Read the ENTIRE NDA contract text (untruncated) and evaluate the single target legal compliance hypothesis (`skill_sop`). "
    "ABSOLUTE PRIORITY: If `mandatory_expert_overrides` is present and non-empty, you MUST strictly enforce every override "
    "directive without exception. "
    "Next, carefully follow any validated legal grounding rules in `skill_sop.operational_grounding_rules` — these resolve "
    "subtle legal boundaries between 'Entailment', 'Contradiction', and 'NotMentioned' for this exact NDA clause type. "
    "Classify strictly into ONE of: 'Entailment', 'Contradiction', 'NotMentioned'.\n"
    'Output strictly JSON: {"label": "Entailment|Contradiction|NotMentioned", "rationale": "1 concise sentence"}'
)

CNLI_REFLECT_SYS = (
    "You are a senior corporate contracts partner refining ONE Modular Legal Compliance Skill SOP (`target_skill`) "
    "for Stanford ContractNLI NDA review. "
    "Below are recurring past mistakes on this EXACT legal hypothesis (`mistakes`: showing gold vs predicted among "
    "Entailment / Contradiction / NotMentioned) alongside correctly judged contrast NDAs. "
    "Follow `reflection_lens` and author ONE crisp, falsifiable, lawyer-auditable legal grounding rule (1-2 sentences) "
    "that generalizes across unseen NDAs (e.g., clarifying whether 'representatives' implies employees/third parties, "
    "whether 'return or destroy' entails destruction, or when silence implies 'NotMentioned' vs 'Contradiction'). "
    "NEVER reference specific company names or one contract. "
    "Output strictly JSON: "
    '{"rule_type": "positive_cue|exclusion_boundary|confusable_differential|unit_or_scope_rule", '
    '"statement": "1-2 crisp lawyer-auditable sentences", '
    '"inverted_statement": "Exact logical opposite/negation of statement"}'
)

CNLI_TIGHTEN_SYS = (
    "You are a senior corporate contracts partner doing SURGICAL HARD-COUNTEREXAMPLE TIGHTENING on a candidate legal SOP rule. "
    "The candidate rule fixed real past errors on this NDA hypothesis, BUT accidentally broke the correctly-judged past NDAs "
    "in `broken_past_cases`. Add narrow legal boundary conditions so it STILL fixes the target mistakes WITHOUT breaking "
    "ANY of `broken_past_cases`. "
    "Output strictly JSON: "
    '{"rule_type": "positive_cue|exclusion_boundary|confusable_differential|unit_or_scope_rule", '
    '"statement": "1-2 crisp surgical sentences", '
    '"inverted_statement": "Exact logical opposite/negation of statement"}'
)

CNLI_ACE_EVAL_SYS = (
    "You are a corporate contracts counsel performing NDA compliance NLI. Read the ENTIRE NDA contract (untruncated), "
    "consult the monolithic ACE NDA playbook below, and classify the target hypothesis strictly as one of: "
    "'Entailment', 'Contradiction', 'NotMentioned'. "
    'Output strictly JSON: {"label": "Entailment|Contradiction|NotMentioned"}'
)

CNLI_ACE_REFLECT_SYS = (
    "You are updating a monolithic ACE corporate NDA compliance playbook after recent mistakes. "
    'Output strictly JSON with 1 concise bullet: {"section": "nda_rules", "content": "1-2 sentence legal heuristic"}'
)

CNLI_RAG_EVAL_SYS = (
    "You are a corporate contracts counsel performing NDA compliance NLI. Read the ENTIRE NDA contract (untruncated), "
    "review similar historical NDAs annotated for the SAME hypothesis below, and classify the target hypothesis strictly "
    "as one of: 'Entailment', 'Contradiction', 'NotMentioned'. "
    'Output strictly JSON: {"label": "Entailment|Contradiction|NotMentioned"}'
)

CNLI_LENSES: tuple[str, ...] = (
    "Focus on the exact legal boundary between 'Entailment' and 'NotMentioned' (implicit vs explicit contractual authorization/obligation).",
    "Focus on the exact legal boundary between 'Contradiction' and 'NotMentioned' (explicit prohibition/negation vs mere silence).",
    "Focus on broad legal terms & carve-outs (e.g., 'Representatives', 'Affiliates', 'return or destroy', 'written confirmation') that trigger or negate this hypothesis.",
)


def _norm_cnli_label(raw: str) -> str:
    s = raw.strip().lower().replace("_", "").replace(" ", "")
    if "entail" in s:
        return "Entailment"
    if "contradict" in s:
        return "Contradiction"
    return "NotMentioned"


def _eval_cnli_skill_one(
    client: DashScopeCachedClient,
    pair: dict[str, Any],
    lib: SkillLibrary,
    *,
    extra_candidate: SkillRule | None = None,
) -> str:
    sid = str(pair["skill_id"])
    # Strict single-skill modular routing: ONLY the target hypothesis Skill SOP enters the prompt!
    sops_ctx = lib.render_routed_context([sid], extra_candidate=extra_candidate)
    override_view = [
        {"skill_id": sid, "hypothesis": lib.skills[sid].routing_key.canonical_name, "override": r.statement}
        for r in lib.skills[sid].active_rules()
        if r.source == "expert_override"
    ]
    h = lib.routed_prompt_sha256([sid], extra_candidate=extra_candidate)[:10]
    payload: dict[str, Any] = {
        "contract_text": pair["contract_text"],
        "target_hypothesis": pair["hypothesis"],
        "skill_sop": sops_ctx[0],
    }
    if override_view:
        payload["mandatory_expert_overrides"] = override_view
    r = client.chat_json(
        CNLI_EVAL_SYS,
        payload,
        tag=f"cnli_v88:{h}:{pair['pair_id']}",
        max_tokens=192,
    )
    return _norm_cnli_label(str((r["data"] or {}).get("label") or ""))


def _apply_bundle(lib: SkillLibrary, rules: tuple[SkillRule, ...]) -> SkillLibrary:
    cl = lib.clone()
    for r in rules:
        rc = SkillRule.from_dict(r.to_dict())
        rc.status = "active"
        cl.skills[rc.skill_id].rules.append(rc)
    return cl


def _parse_single_rule(
    data: dict[str, Any] | None,
    sid: str,
    *,
    step_idx: int,
    prefix: str,
    proposal_case_ids: tuple[str, ...],
    proposal_cluster_ids: tuple[str, ...],
) -> SkillRule | None:
    d = data or {}
    stmt = str(d.get("statement") or "").strip()
    if len(stmt) < 12:
        return None
    rt = str(d.get("rule_type") or "confusable_differential").strip()
    if rt not in ("positive_cue", "exclusion_boundary", "confusable_differential", "unit_or_scope_rule"):
        rt = "confusable_differential"
    return SkillRule(
        rule_id=f"{sid}_{prefix}",
        skill_id=sid,
        rule_type=rt,
        statement=stmt,
        inverted_statement=str(d.get("inverted_statement") or "").strip(),
        proposed_at_step=step_idx,
        proposal_case_ids=proposal_case_ids,
        proposal_cluster_ids=proposal_cluster_ids,
    )


def run_contractnli_stream(
    client: DashScopeCachedClient,
    spec: DomainSpec,
    stream_pairs: list[dict[str, Any]],
    cfg: FrozenSkillConfig,
    *,
    workers: int,
    stream_label: str,
    epoch_steps: tuple[int, ...],
) -> tuple[SkillLibrary, SkillLibrary, ProspectiveELONDGate, dict[str, Any]]:
    lib = spec.seed_library.clone()
    gate = ProspectiveELONDGate(cfg)
    fault_buf: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    pos_buf: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    hist_by_sid: dict[str, list[tuple[dict[str, Any], str]]] = collections.defaultdict(list)
    past_lbl_counts: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    bundle_counter = 0
    attempt_counter = 0
    epoch_set = set(epoch_steps)
    chunk_size = 64

    for ch_start in range(0, len(stream_pairs), chunk_size):
        chunk = stream_pairs[ch_start : ch_start + chunk_size]
        testing_now = gate.active_testing_all()
        cand_libs = {h.rule.rule_id: _apply_bundle(lib, h.bundle_rules or (h.rule,)) for h in testing_now}

        # Parallel pre-warm base + candidate evaluations for the current chunk
        pre_tasks: list[tuple[dict[str, Any], SkillLibrary]] = [(p, lib) for p in chunk]
        for h in testing_now:
            t_sids = {r.skill_id for r in (h.bundle_rules or (h.rule,))}
            for p in chunk:
                if p["skill_id"] in t_sids and p["doc_id"] not in h.rule.proposal_cluster_ids:
                    pre_tasks.append((p, cand_libs[h.rule.rule_id]))

        def _pre_one(t_in: tuple[dict[str, Any], SkillLibrary]) -> None:
            _eval_cnli_skill_one(client, t_in[0], t_in[1])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_pre_one, pre_tasks))

        for offset, p in enumerate(chunk):
            step_idx = ch_start + offset + 1
            sid = str(p["skill_id"])
            gold = str(p["label"])
            base_lbl = _eval_cnli_skill_one(client, p, lib)
            newly_accepted: list[str] = []

            for h in list(gate.active_testing_all()):
                t_sids = {r.skill_id for r in (h.bundle_rules or (h.rule,))}
                if sid not in t_sids:
                    continue
                if step_idx <= h.rule.proposed_at_step or p["pair_id"] in h.rule.proposal_case_ids or p["doc_id"] in h.rule.proposal_cluster_ids:
                    continue
                cl = cand_libs.get(h.rule.rule_id) or _apply_bundle(lib, h.bundle_rules or (h.rule,))
                cand_lbl = _eval_cnli_skill_one(client, p, cl)
                if cand_lbl == base_lbl:
                    diff_cc = 0.0
                else:
                    delta_by_lbl = {lbl: float(int(cand_lbl == lbl) - int(base_lbl == lbl)) for lbl in LABELS}
                    diff_cc = chance_corrected_paired_gain(delta_by_lbl, gold, past_lbl_counts[sid], LABELS)
                st = gate.observe(
                    h.rule.rule_id,
                    case_step=step_idx,
                    case_id=p["pair_id"],
                    cluster_id=p["doc_id"],
                    diff_d=diff_cc,
                )
                if st == "accepted":
                    for br in (h.bundle_rules or (h.rule,)):
                        lib.skills[br.skill_id].add_or_consolidate_rule(br, max_rules_per_skill=cfg.max_rules_per_skill)
                    fixed_ids = set(h.rule.provenance.get("past_fixed_cids") or [])
                    for f_sid in t_sids:
                        fault_buf[f_sid] = [x for x in fault_buf[f_sid] if x["pair_id"] not in fixed_ids]
                    newly_accepted.append(h.rule.rule_id)

            past_lbl_counts[sid][gold] += 1
            hist_by_sid[sid].append((p, base_lbl))
            if base_lbl != gold:
                fault_buf[sid].append(
                    {
                        "pair_id": p["pair_id"],
                        "doc_id": p["doc_id"],
                        "gold": gold,
                        "pred": base_lbl,
                        "contract_excerpt": p["contract_text"][:2600],
                    }
                )
                if len(fault_buf[sid]) > 16:
                    fault_buf[sid] = fault_buf[sid][-16:]
            else:
                pos_buf[sid].append({"pair_id": p["pair_id"], "doc_id": p["doc_id"], "gold": gold, "contract_excerpt": p["contract_text"][:1500]})
                if len(pos_buf[sid]) > 6:
                    pos_buf[sid] = pos_buf[sid][-6:]

            newly_proposed: list[str] = []
            if step_idx in epoch_set and len(gate.active_testing_all()) < cfg.max_concurrent_global and gate.summary()["total_proposed"] < 4:
                # Pick top-3 hypotheses with most unresolved errors
                busy_sids = {r.skill_id for h in gate.active_testing_all() for r in (h.bundle_rules or (h.rule,))}
                cand_sids = [
                    s for s, errs in sorted(fault_buf.items(), key=lambda kv: -len(kv[1]))
                    if len(errs) >= 4 and s not in busy_sids and len(hist_by_sid[s]) >= 10
                ][:3]
                bundle_rules: list[SkillRule] = []
                touched_cids: set[str] = set()
                touched_docs: set[str] = set()
                all_fixed: set[str] = set()

                for t_sid in cand_sids:
                    attempt_counter += 1
                    cur_att = attempt_counter
                    errs = fault_buf[t_sid][-8:]
                    contrasts = pos_buf[t_sid][-3:]
                    scr_items = hist_by_sid[t_sid][-20:]
                    p_cids = {x["pair_id"] for x in errs} | {x["pair_id"] for x in contrasts} | {it[0]["pair_id"] for it in scr_items}
                    p_docs = {x["doc_id"] for x in errs} | {x["doc_id"] for x in contrasts} | {it[0]["doc_id"] for it in scr_items}
                    sop_d = lib.skills[t_sid].render_prompt_dict()

                    def _gen_k(
                        k_i: int,
                        _sid: str = t_sid,
                        _sd: dict[str, Any] = sop_d,
                        _e: list[dict[str, Any]] = errs,
                        _c: list[dict[str, Any]] = contrasts,
                        _att: int = cur_att,
                        _st: int = step_idx,
                        _pc: tuple[str, ...] = tuple(sorted(p_cids)),
                        _pd: tuple[str, ...] = tuple(sorted(p_docs)),
                    ) -> SkillRule | None:
                        ref = client.chat_json(
                            CNLI_REFLECT_SYS,
                            {
                                "reflection_lens": CNLI_LENSES[k_i % len(CNLI_LENSES)],
                                "target_skill": _sd,
                                "mistakes": _e,
                                "correct_contrasts": _c,
                            },
                            tag=f"cnli_ref_{stream_label}:a{_att:03d}:k{k_i}",
                            max_tokens=384,
                            temperature=0.55 if k_i > 0 else 0.0,
                        )
                        return _parse_single_rule(ref["data"], _sid, step_idx=_st, prefix=f"a{_att:03d}k{k_i}", proposal_case_ids=_pc, proposal_cluster_ids=_pd)

                    with ThreadPoolExecutor(max_workers=3) as pool:
                        cands = [r for r in pool.map(_gen_k, range(3)) if r is not None]

                    # Flattened parallel Stage-A past-only screening
                    if cands:
                        flat_s = [(it[0], _apply_bundle(lib, (cr,))) for cr in cands for it in scr_items]
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            list(pool.map(_pre_one, flat_s))

                    best_r: SkillRule | None = None
                    best_ev: dict[str, Any] | None = None
                    for cr in cands:
                        cl_cr = _apply_bundle(lib, (cr,))
                        wins, losses = 0, 0
                        fixed_c, broken_c = [], []
                        for p_s, b_s in scr_items:
                            c_s = _eval_cnli_skill_one(client, p_s, cl_cr)
                            g_s = str(p_s["label"])
                            if b_s != g_s and c_s == g_s:
                                wins += 1
                                fixed_c.append(p_s["pair_id"])
                            elif b_s == g_s and c_s != g_s:
                                losses += 1
                                broken_c.append({"pair_id": p_s["pair_id"], "doc_id": p_s["doc_id"], "gold": g_s, "pred_bad": c_s, "contract_excerpt": p_s["contract_text"][:1600]})
                        ev = {"score": wins - 2 * losses, "wins": wins, "losses": losses, "fixed_cids": fixed_c, "broken": broken_c}
                        if best_ev is None or (ev["score"], ev["wins"]) > (best_ev["score"], best_ev["wins"]):
                            best_ev, best_r = ev, cr

                    if best_r is not None and best_ev is not None and best_ev["wins"] >= 2 and best_ev["losses"] >= 1:
                        brk = best_ev["broken"][:3]
                        t_ref = client.chat_json(
                            CNLI_TIGHTEN_SYS,
                            {"target_skill": sop_d, "candidate_rule": best_r.statement, "target_mistakes": errs[-5:], "broken_past_cases": brk},
                            tag=f"cnli_tight_{stream_label}:a{cur_att:03d}",
                            max_tokens=384,
                        )
                        tr = _parse_single_rule(
                            t_ref["data"],
                            t_sid,
                            step_idx=step_idx,
                            prefix=f"a{cur_att:03d}t",
                            proposal_case_ids=tuple(sorted(p_cids)),
                            proposal_cluster_ids=tuple(sorted(p_docs)),
                        )
                        if tr is not None:
                            cl_tr = _apply_bundle(lib, (tr,))
                            with ThreadPoolExecutor(max_workers=workers) as pool:
                                list(pool.map(lambda it: _eval_cnli_skill_one(client, it[0], cl_tr), scr_items))
                            w2, l2, f2 = 0, 0, []
                            for p_s, b_s in scr_items:
                                c_s = _eval_cnli_skill_one(client, p_s, cl_tr)
                                g_s = str(p_s["label"])
                                if b_s != g_s and c_s == g_s:
                                    w2 += 1
                                    f2.append(p_s["pair_id"])
                                elif b_s == g_s and c_s != g_s:
                                    l2 += 1
                            if (w2 - 2 * l2, w2) > (best_ev["score"], best_ev["wins"]):
                                best_r = tr
                                best_ev = {"score": w2 - 2 * l2, "wins": w2, "losses": l2, "fixed_cids": f2, "broken": []}

                    if best_r is not None and best_ev is not None and best_ev["wins"] >= 2 and best_ev["losses"] == 0:
                        best_r.provenance["past_screen_wins"] = best_ev["wins"]
                        best_r.provenance["past_screen_losses"] = best_ev["losses"]
                        touched_cids.update(best_r.proposal_case_ids)
                        touched_docs.update(best_r.proposal_cluster_ids)
                        all_fixed.update(best_ev["fixed_cids"])
                        bundle_rules.append(best_r)

                if bundle_rules:
                    bundle_counter += 1
                    bid = f"cnli_bundle_r{bundle_counter:02d}"
                    bh = gate.register_bundle_proposal(
                        bid,
                        bundle_rules,
                        proposed_at_step=step_idx,
                        proposal_case_ids=tuple(sorted(touched_cids)),
                        proposal_cluster_ids=tuple(sorted(touched_docs)),
                    )
                    bh.rule.provenance["past_fixed_cids"] = sorted(all_fixed)
                    newly_proposed.append(f"{bid}({','.join(r.skill_id for r in bundle_rules)})")

            if step_idx % 100 == 0 or newly_accepted or newly_proposed:
                print(
                    f"  [{stream_label}] step={step_idx:4d}/{len(stream_pairs)} | "
                    f"testing={len(gate.active_testing_all())} | proposed={gate.summary()['total_proposed']} | "
                    f"accepted={gate.n_accepted} | active_rules={lib.active_rule_count()} | "
                    f"new_prop={newly_proposed} | new_acc={newly_accepted}",
                    flush=True,
                )

    ebh_info = gate.e_bh_milestone_release()
    lib_ebh = spec.seed_library.clone()
    for rid in ebh_info["selected_rule_ids"]:
        h = gate.hypotheses[rid]
        for br in (h.bundle_rules or (h.rule,)):
            rc = SkillRule.from_dict(br.to_dict())
            rc.status = "active"
            rc.provenance = {**rc.provenance, "milestone_e_bh_selected": True, "e_value": round(h.e_proc.e_value, 3)}
            lib_ebh.skills[rc.skill_id].add_or_consolidate_rule(rc, max_rules_per_skill=cfg.max_rules_per_skill)
    return lib, lib_ebh, gate, ebh_info


def main() -> None:
    ap = argparse.ArgumentParser(description="Pilot 6 (v8.8): ContractNLI 17-Hypothesis Legal Compliance SOP Evolution.")
    ap.add_argument("--n_stream", type=int, default=1200)
    ap.add_argument("--n_eval", type=int, default=340)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_pilot_contractnli_s42"))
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

    bm = load_contractnli_benchmark()
    spec: DomainSpec = bm["spec"]
    cfg = FrozenSkillConfig()

    rng = np.random.default_rng(args.seed)
    tr_all = bm["train_pairs"]
    tr_perm = rng.permutation(len(tr_all))[: args.n_stream]
    stream_real = [tr_all[int(i)] for i in tr_perm]

    # Sample strictly contract-disjoint unseen dev pairs (20 full unseen NDAs x 17 hypotheses = 340 pairs)
    rng_dv = np.random.default_rng(42)
    dv_all = bm["dev_pairs"]
    dv_docs = sorted({p["doc_id"] for p in dv_all})
    n_dv_docs = max(1, args.n_eval // 17)
    chosen_dv_docs = set(dv_docs[int(i)] for i in rng_dv.permutation(len(dv_docs))[:n_dv_docs])
    eval_pairs = [p for p in dv_all if p["doc_id"] in chosen_dv_docs]

    # Permute labels strictly WITHIN each hypothesis to test true legal signal (preserving per-hypothesis class priors!)
    rng_null = np.random.default_rng(999 + args.seed)
    by_hk: dict[str, list[int]] = collections.defaultdict(list)
    for i, p in enumerate(stream_real):
        by_hk[p["hyp_key"]].append(i)
    null_lbls = [p["label"] for p in stream_real]
    for idxs in by_hk.values():
        p_idx = rng_null.permutation(idxs)
        for src, dst in zip(idxs, p_idx):
            null_lbls[src] = stream_real[int(dst)]["label"]
    stream_null = [{**p, "label": nl} for p, nl in zip(stream_real, null_lbls)]

    ep_steps = (180, 432, 696, 1080) if len(stream_real) >= 2400 else tuple(int(len(stream_real) * f) for f in (0.15, 0.36, 0.58, 0.76))
    print(f"=== PILOT 6 (v8.8): ContractNLI (seed={args.seed}, N_stream={len(stream_real)}, N_dev={len(eval_pairs)} across {len(chosen_dv_docs)} unseen NDAs) ===", flush=True)

    print("\nStep 1: REAL ContractNLI modular 17-hypothesis evolution...", flush=True)
    lib_real_lond, lib_real_ebh, gate_real, ebh_real = run_contractnli_stream(
        client, spec, stream_real, cfg, workers=args.workers, stream_label="real", epoch_steps=ep_steps
    )
    print("  REAL Online e-LOND:", gate_real.summary(), flush=True)
    print("  REAL Milestone e-BH:", ebh_real, flush=True)

    print("\nStep 2: PERMUTED-LABEL NULL stream (within-hypothesis permuted)...", flush=True)
    lib_null_lond, lib_null_ebh, gate_null, ebh_null = run_contractnli_stream(
        client, spec, stream_null, cfg, workers=args.workers, stream_label="null", epoch_steps=ep_steps
    )
    print("  NULL Online e-LOND:", gate_null.summary(), flush=True)
    print("  NULL Milestone e-BH:", ebh_null, flush=True)

    print("\nStep 3: Training Same-N Case-RAG (per-hypothesis NDA index), Monolithic ACE & HtT...", flush=True)
    rag_by_hk: dict[str, SameNCaseRAG] = collections.defaultdict(lambda: SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000))
    for p in stream_real:
        rag_by_hk[p["hyp_key"]].add_revealed(StreamCase(case_id=p["pair_id"], cluster_id=p["doc_id"], text=p["contract_text"], gold_output=p["label"], gold_atoms={}))

    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.60)
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    ace_n = min(len(stream_real), 300)
    pre_l, pre_u = -1, 0
    for s_i, p in enumerate(stream_real[:ace_n], 1):
        pb_txt = ace_pb.render_prompt_text()
        if len(ace_pb.bullets) != pre_l or s_i > pre_u:
            end_a = min(ace_n, s_i - 1 + 48)
            cl_now = len(ace_pb.bullets)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(
                    lambda pp, _t=pb_txt, _l=cl_now: client.chat_json(
                        CNLI_ACE_EVAL_SYS,
                        {"contract_text": pp["contract_text"], "target_hypothesis": pp["hypothesis"], "ace_playbook": _t},
                        tag=f"cnli_ace_tr:{_l}:{pp['pair_id']}",
                        max_tokens=128,
                    ),
                    stream_real[s_i - 1 : end_a],
                ))
            pre_l, pre_u = cl_now, end_a
        ra = client.chat_json(
            CNLI_ACE_EVAL_SYS,
            {"contract_text": p["contract_text"], "target_hypothesis": p["hypothesis"], "ace_playbook": pb_txt},
            tag=f"cnli_ace_tr:{len(ace_pb.bullets)}:{p['pair_id']}",
            max_tokens=128,
        )
        pa = _norm_cnli_label(str((ra["data"] or {}).get("label") or ""))
        ok = pa == p["label"]
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok)
        if not ok:
            err_buf.append({"hyp": p["hypothesis"], "gold": p["label"], "pred": pa, "excerpt": p["contract_text"][:1400]})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = client.chat_json(CNLI_ACE_REFLECT_SYS, {"recent_mistakes": err_buf}, tag=f"cnli_ace_ref:b{ace_b:03d}", max_tokens=256)
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("nda_rules", cnt, step=s_i)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []
    print(f"  ACE bullets: {len(ace_pb.bullets)} | HtT rules: {len(htt_lib.accepted_rules())}", flush=True)

    print(f"\nStep 4: Evaluating ALL frozen arms on strictly unseen dev NDAs (N={len(eval_pairs)})...", flush=True)
    ace_txt = ace_pb.render_prompt_text()
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"

    def _ev_one(p: dict[str, Any]) -> dict[str, Any]:
        p_seed = _eval_cnli_skill_one(client, p, spec.seed_library)
        p_lond = _eval_cnli_skill_one(client, p, lib_real_lond)
        p_ebh = _eval_cnli_skill_one(client, p, lib_real_ebh)
        p_nl = _eval_cnli_skill_one(client, p, lib_null_lond)
        p_nb = _eval_cnli_skill_one(client, p, lib_null_ebh)
        ra = client.chat_json(CNLI_ACE_EVAL_SYS, {"contract_text": p["contract_text"], "target_hypothesis": p["hypothesis"], "ace_playbook": ace_txt}, tag=f"cnli_ace_va:{len(ace_pb.bullets)}:{p['pair_id']}", max_tokens=128)
        rh = client.chat_json(CNLI_ACE_EVAL_SYS, {"contract_text": p["contract_text"], "target_hypothesis": p["hypothesis"], "ace_playbook": htt_txt}, tag=f"cnli_htt_va:{len(htt_lib.accepted_rules())}:{p['pair_id']}", max_tokens=128)
        nbrs = rag_by_hk[p["hyp_key"]].retrieve(p["contract_text"], k=3)
        rr = client.chat_json(
            CNLI_RAG_EVAL_SYS,
            {
                "contract_text": p["contract_text"],
                "target_hypothesis": p["hypothesis"],
                "similar_historical_ndas": [{"sim": round(sc, 3), "label": x.gold_output, "excerpt": x.text[:1200]} for x, sc in nbrs],
            },
            tag=f"cnli_rag{len(stream_real)}:{p['pair_id']}",
            max_tokens=128,
        )
        return {
            "pair_id": p["pair_id"],
            "cluster_id": p["doc_id"],
            "skill_id": p["skill_id"],
            "gold": p["label"],
            "pred_seed": p_seed,
            "pred_case_rag": _norm_cnli_label(str((rr["data"] or {}).get("label") or "")),
            "pred_ace": _norm_cnli_label(str((ra["data"] or {}).get("label") or "")),
            "pred_htt": _norm_cnli_label(str((rh["data"] or {}).get("label") or "")),
            "pred_null_elond": p_nl,
            "pred_null_ebh": p_nb,
            "pred_evolved_elond": p_lond,
            "pred_evolved_ebh": p_ebh,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        dev_rows = list(pool.map(_ev_one, eval_pairs))
    (args.out / "dev_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8")

    best_lib = lib_real_ebh if lib_real_ebh.active_rule_count() >= lib_real_lond.active_rule_count() else lib_real_lond
    evolved_sids = [sid for sid, sop in sorted(best_lib.skills.items()) if sop.active_rules()]
    evo_set = set(evolved_sids)
    golds = [x["gold"] for x in dev_rows]
    routed_sub = [x for x in dev_rows if x["skill_id"] in evo_set]

    arms_res: dict[str, dict[str, float]] = {}
    for arm in ("pred_seed", "pred_case_rag", "pred_ace", "pred_htt", "pred_null_elond", "pred_null_ebh", "pred_evolved_elond", "pred_evolved_ebh"):
        preds = [x[arm] for x in dev_rows]
        acc = float(np.mean([a == b for a, b in zip(preds, golds)]))
        mf1 = float(f1_score(golds, preds, labels=LABELS, average="macro", zero_division=0))
        sub_acc = float(np.mean([x[arm] == x["gold"] for x in routed_sub])) if routed_sub else 0.0
        arms_res[arm] = {"acc": round(acc * 100, 2), "macro_f1": round(mf1 * 100, 2), "evolved_routed_acc": round(sub_acc * 100, 2)}
        print(f"  {arm:20s}: Acc={arms_res[arm]['acc']:5.1f}% | Macro-F1={arms_res[arm]['macro_f1']:5.1f}% | Evolved-Hyps(n={len(routed_sub)})={arms_res[arm]['evolved_routed_acc']:5.1f}%", flush=True)

    # Step 5: 1-Line Corporate Counsel Policy Hot-Edit + 100.0% Non-Routed Locality (16/17 untouched!)
    hot_sid = bm["hyp_to_sid"]["nda-16"]
    hot_stmt = (
        "MANDATORY CORPORATE COUNSEL POLICY OVERRIDE: Under our strict 2026 GDPR data-minimization policy, "
        "for hypothesis nda-16 (Return/Destruction of Confidential Information), if the NDA does NOT entail mandatory return/destruction "
        "(i.e., would otherwise be classified as 'NotMentioned'), you MUST classify it as 'Contradiction' (non-compliant)."
    )
    lib_hot = best_lib.apply_expert_hot_edit(hot_sid, hot_stmt, rule_id="counsel_gdpr_nda16_strict")
    hot_loc = best_lib.verify_non_routed_locality(lib_hot, {hot_sid})
    t_eval = [p for p in eval_pairs if p["skill_id"] == hot_sid]
    o_eval = [p for p in eval_pairs if p["skill_id"] != hot_sid][:40]

    def _h_one(p: dict[str, Any]) -> tuple[str, str, bool]:
        pre = _eval_cnli_skill_one(client, p, best_lib)
        post = _eval_cnli_skill_one(client, p, lib_hot)
        return pre, post, best_lib.routed_prompt_sha256([p["skill_id"]]) == lib_hot.routed_prompt_sha256([p["skill_id"]])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        t_res = list(pool.map(_h_one, t_eval))
        o_res = list(pool.map(_h_one, o_eval))
    pre_nm = [x for x in t_res if x[0] == "NotMentioned"]
    ob = sum(1 for x in pre_nm if x[1] == "Contradiction")
    hot_summary = {
        "target_skill": f"{hot_sid} (NotMentioned -> Contradiction)",
        "n_pre_target": len(pre_nm),
        "hot_edit_obedience_rate": round((ob / len(pre_nm)) * 100, 1) if pre_nm else 0.0,
        "skill_level_byte_identity_locality": round(hot_loc["locality_rate"] * 100, 2),
        "non_routed_prompt_byte_identity": round(float(np.mean([x[2] for x in o_res])) * 100, 2) if o_res else 100.0,
        "non_routed_prediction_bleed": round(float(np.mean([x[0] != x[1] for x in o_res])) * 100, 2) if o_res else 0.0,
    }
    print("\nStep 5: 1-Line Corporate Counsel Hot-Edit Summary:", hot_summary, flush=True)

    evolved_md = "\n\n---\n\n".join(best_lib.skills[sid].to_markdown() for sid in evolved_sids)
    (args.out / "evolved_contractnli_sops.md").write_text(
        f"# Evolved ContractNLI NDA Skill SOPs (v8.8, seed={args.seed}, N_stream={len(stream_real)})\n\n" + (evolved_md or "(No rules accepted)"),
        encoding="utf-8",
    )
    report = {
        "seed": args.seed,
        "model": args.model,
        "n_stream": len(stream_real),
        "n_eval": len(eval_pairs),
        "n_unseen_dev_ndas": len(chosen_dv_docs),
        "frozen_config": cfg.to_dict(),
        "gate_real_elond": gate_real.summary(),
        "gate_real_ebh": ebh_real,
        "gate_null_elond": gate_null.summary(),
        "gate_null_ebh": ebh_null,
        "ace_bullets": len(ace_pb.bullets),
        "htt_rules": len(htt_lib.accepted_rules()),
        "arms": arms_res,
        "hot_edit": hot_summary,
        "evolved_skill_ids": evolved_sids,
        "client_stats": dict(client.stats),
    }
    (args.out / "pilot_contractnli_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PILOT 6 (v8.8) CONTRACTNLI COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
