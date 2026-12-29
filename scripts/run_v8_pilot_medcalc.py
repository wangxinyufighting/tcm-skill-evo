from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import numpy as np
from run_v8_circuit_breakers import DashScopeCachedClient

from tcmskill.evo_v7.medcalc import (
    build_medcalc_splits,
    grade_medcalc_prediction,
    parse_numeric,
    safe_exec_python,
)
from tcmskill.evo_v8 import (
    ExecutableGuard,
    FrozenRoutingKey,
    FrozenSkillConfig,
    MonolithicACEPlaybook,
    ProspectiveELONDGate,
    SameNCaseRAG,
    SkillLibrary,
    SkillRule,
    SkillSOP,
    StreamCase,
    balanced_binary_gain,
    load_medcalc_benchmark,
)
from tcmskill.evo_v8.benchmarks import _slug

MEDCALC_VAR_EXTRACT_SYS = (
    "You are a meticulous clinical information extraction specialist. "
    "Read the ENTIRE patient note (untruncated), the clinical calculation question, the official formula specification, "
    "and the routed Modular Variable Skill SOPs below (STRICTLY follow every operational grounding rule and expert override!). "
    "Extract EVERY required input variable listed in `required_variables` with its exact value and canonical unit "
    "(e.g., creatinine in mg/dL, weight in kg, height in cm, glucose in mg/dL, sodium/chloride/bicarbonate in mEq/L, "
    "temperature in degrees celsius or fahrenheit matching spec, booleans as true/false defaulting unmentioned history to false). "
    "Output strictly JSON: "
    '{"extracted_variables": {"<exact_var_name>": {"value": <number_or_bool_or_string>, "unit": "<unit_or_empty>"}}, '
    '"notes": "brief extraction/conversion check"}'
)

MEDCALC_POT_EXEC_SYS = (
    "You are a clinical calculation programmer. "
    "Given the extracted clinical variables (`extracted_variables`), the clinical question, the official specification, "
    "and any mandatory calculator/guideline overrides (`mandatory_overrides`), write a self-contained Python snippet "
    "assigning the final answer to variable `answer` (float/int, or date string if date calculator). "
    "STRICTLY obey every mandatory override formula if present! Use ONLY `math` and `datetime`. "
    'Output strictly JSON: {"code": "import math\\n...\\nanswer = ..."}'
)

MEDCALC_REFLECT_VAR_SYS = (
    "You are a senior clinical informatics specialist refining ONE Modular Clinical Variable Skill SOP. "
    "You are given exact specification-inverted variable extraction failures from a training stream of clinical calculators "
    "(comparing predicted variable value vs gold Relevant Entities value from the patient note) plus correctly extracted contrasts. "
    "Propose ONE concise, structured, falsifiable, human-clinician-auditable operational grounding rule that generalizes "
    "ACROSS DIFFERENT CLINICAL CALCULATORS sharing this variable (e.g., unit normalization, serum vs urine disambiguation, "
    "admission vs follow-up lab selection, negation/history-absent defaults, clinical synonyms). "
    "CRITICAL PRECISION DISCIPLINE: Keep trigger conditions NARROW and surgical so the rule fixes the recurring extraction error "
    "WITHOUT breaking already-correct extractions (near-zero collateral flips). Never mention patient IDs or a single calculator name. "
    "Output strictly JSON: "
    '{"rule_type": "positive_cue|exclusion_boundary|confusable_differential|unit_or_scope_rule", '
    '"statement": "1-2 crisp clinician-readable sentences of variable extraction/normalization rule", '
    '"inverted_statement": "Exact logical opposite/negation of statement for counterfactual faithfulness testing"}'
)

MEDCALC_ACE_EVAL_SYS = (
    "You are a clinical calculation specialist. Read the ENTIRE patient note (untruncated), the official formula specification, "
    "and the monolithic ACE clinical playbook below, then extract the required variables and write Python code assigning `answer`. "
    'Output strictly JSON: {"code": "import math\\n...\\nanswer = ..."}'
)

MEDCALC_ACE_REFLECT_SYS = (
    "You are updating a monolithic ACE clinical calculation playbook after mistakes on training calculators. "
    'Output strictly JSON with 1 concise bullet: {"section": "clinical_extraction", "content": "1-2 sentence rule"}'
)

MEDCALC_RAG_EVAL_SYS = (
    "You are a clinical calculation specialist. Read the ENTIRE patient note (untruncated), the official formula specification, "
    "and similar historical clinical calculation examples from other calculators, then write Python code assigning `answer`. "
    'Output strictly JSON: {"code": "import math\\n...\\nanswer = ..."}'
)

UNIVERSAL_SID = "mc_var_universal_grounding"


def _normalize_numeric_to_gold_unit(pred_val: float, pred_unit: str, gold_unit: str) -> float:
    """Apply exact standard SI/conventional unit conversion when comparing extracted value against gold unit."""
    pu = pred_unit.strip().lower()
    gu = gold_unit.strip().lower()
    if not pu or not gu or pu == gu:
        return pred_val
    # Weight: lbs <-> kg
    if ("lb" in pu or "pound" in pu) and "kg" in gu:
        return pred_val * 0.45359237
    if "kg" in pu and ("lb" in gu or "pound" in gu):
        return pred_val / 0.45359237
    # Height: cm <-> m <-> in
    if pu in ("m", "meter", "meters") and "cm" in gu:
        return pred_val * 100.0
    if "cm" in pu and pu != "m" and gu in ("m", "meter", "meters"):
        return pred_val / 100.0
    if ("in" in pu or "inch" in pu) and "cm" in gu:
        return pred_val * 2.54
    # Temperature: C <-> F
    if ("c" in pu and "f" not in pu) and "f" in gu:
        return pred_val * 9.0 / 5.0 + 32.0
    if "f" in pu and ("c" in gu and "f" not in gu):
        return (pred_val - 32.0) * 5.0 / 9.0
    # Creatinine: umol/L <-> mg/dL
    if ("umol" in pu or "µmol" in pu or "μmol" in pu) and "mg/dl" in gu:
        return pred_val / 88.4
    if "mg/dl" in pu and ("umol" in gu or "µmol" in gu or "μmol" in gu):
        return pred_val * 88.4
    # Glucose: mmol/L <-> mg/dL
    if "mmol" in pu and "mg/dl" in gu:
        return pred_val * 18.0182
    if "mg/dl" in pu and "mmol" in gu:
        return pred_val / 18.0182
    # Platelets: x10^9/L or x10^3/uL <-> /uL
    if ("10^9" in pu or "10^3" in pu or "k/" in pu) and ("µl" in gu or "ul" in gu) and pred_val < 2000:
        return pred_val * 1000.0
    return pred_val


def grade_extracted_variable(pred_entry: Any, gold_val: Any) -> bool:
    """Exact specification-inverted variable-level grader against MedCalc Relevant Entities."""
    if pred_entry is None:
        return False
    if isinstance(pred_entry, dict):
        p_raw = pred_entry.get("value")
        p_unit = str(pred_entry.get("unit") or "")
    else:
        p_raw = pred_entry
        p_unit = ""

    if isinstance(gold_val, bool):
        if isinstance(p_raw, bool):
            return p_raw == gold_val
        s = str(p_raw).strip().lower()
        if s in ("true", "yes", "1", "present"):
            return gold_val is True
        if s in ("false", "no", "0", "absent", "none", "not_mentioned"):
            return gold_val is False
        return False

    if isinstance(gold_val, list) and len(gold_val) >= 1:
        g_num = parse_numeric(gold_val[0])
        g_unit = str(gold_val[1]) if len(gold_val) > 1 else ""
        p_num = parse_numeric(p_raw)
        if g_num is None or p_num is None:
            return False
        p_norm = _normalize_numeric_to_gold_unit(p_num, p_unit, g_unit)
        tol = max(0.02 * abs(g_num), 0.05)
        return abs(p_norm - g_num) <= tol

    if isinstance(gold_val, (int, float)):
        p_num = parse_numeric(p_raw)
        if p_num is None:
            return False
        tol = max(0.02 * abs(float(gold_val)), 0.05)
        return abs(p_num - float(gold_val)) <= tol

    # String/categorical match (e.g., sex: Male/Female, ECG: Normal)
    ps = re.sub(r"\s+", " ", str(p_raw or "").strip().lower())
    gs = re.sub(r"\s+", " ", str(gold_val).strip().lower())
    return bool(ps) and (ps == gs or gs in ps or ps in gs)


def build_medcalc_v8_library(base_lib: SkillLibrary) -> SkillLibrary:
    """Augment MedCalc shared-variable library with Universal Grounding SOP + deterministic unit-bounds guards."""
    lib = base_lib.clone()
    lib.add_skill(
        SkillSOP(
            routing_key=FrozenRoutingKey(
                skill_id=UNIVERSAL_SID,
                domain="medcalc",
                canonical_name="universal_clinical_grounding",
                group="universal",
            ),
            seed_definition=(
                "Cross-calculator clinical extraction discipline: verify exact units, exclude negated/ruled-out conditions, "
                "default unmentioned boolean risk factors to False, and select the clinically relevant timestamped lab."
            ),
            seed_source="MDCalc Official Clinical Extraction Standard",
        )
    )
    # Deterministic external physiological/unit-sanity guards (0% out-of-bounds pass-through!)
    bounds = {
        "mc_var_creatinine": (0.05, 35.0, "Serum creatinine in mg/dL must lie in [0.05, 35.0] (flags raw umol/L leaks)."),
        "mc_var_sodium": (100.0, 190.0, "Serum sodium in mEq/L must lie in [100, 190]."),
        "mc_var_age": (0.0, 120.0, "Patient age in years must lie in [0, 120]."),
        "mc_var_weight": (1.0, 350.0, "Patient weight in kg must lie in [1, 350]."),
    }
    for sid, (lo, hi, desc) in bounds.items():
        if sid in lib.skills:
            lib.skills[sid].guards.append(
                ExecutableGuard(
                    guard_id=f"guard_bounds_{sid}",
                    skill_id=sid,
                    guard_type="numeric_bounds",
                    description=desc,
                    params={"min": lo, "max": hi},
                )
            )
    return lib


def route_medcalc_skills(required_vars: list[str], lib: SkillLibrary) -> list[str]:
    """Deterministic Frozen-Key Router: maps calculator's required variables -> immutable skill_ids."""
    routed = [UNIVERSAL_SID]
    for v in required_vars:
        sid = f"mc_var_{_slug(v)}"
        if sid in lib.skills:
            routed.append(sid)
    return sorted(set(routed))


def _extract_and_compute(
    client: DashScopeCachedClient,
    row: dict[str, Any],
    doc: str,
    required_vars: list[str],
    routed_sids: list[str],
    lib: SkillLibrary,
    *,
    extra_candidate: SkillRule | None = None,
    mandatory_overrides: list[str] | None = None,
    run_pot: bool = True,
) -> dict[str, Any]:
    sops_ctx = lib.render_routed_context(routed_sids, extra_candidate=extra_candidate)
    h = lib.routed_prompt_sha256(routed_sids, extra_candidate=extra_candidate)[:10]
    rid = f"{row['Row Number']}_{row['Note ID']}"
    r1 = client.chat_json(
        MEDCALC_VAR_EXTRACT_SYS,
        {
            "patient_note": row["Patient Note"],
            "question": row["Question"],
            "official_specification": doc,
            "required_variables": required_vars,
            "routed_skill_sops": sops_ctx,
        },
        tag=f"mc_v8_s1:{h}:{rid}",
        max_tokens=768,
    )
    ext_vars = (r1["data"] or {}).get("extracted_variables") or {}
    if not isinstance(ext_vars, dict):
        ext_vars = {}

    # Apply deterministic external guards on numeric extracted variables
    guard_notes: list[str] = []
    for v_name, entry in list(ext_vars.items()):
        sid = f"mc_var_{_slug(v_name)}"
        if sid in lib.skills and isinstance(entry, dict):
            num = parse_numeric(entry.get("value"))
            if num is not None:
                safe_num, notes = lib.skills[sid].apply_guards(row["Patient Note"], num)
                if notes:
                    guard_notes.extend(notes)
                    entry["value"] = safe_num

    pred_val = None
    pot_status = "skipped"
    if run_pot:
        ov_hash = _slug("_".join(mandatory_overrides or []))[:12] or "none"
        r2 = client.chat_json(
            MEDCALC_POT_EXEC_SYS,
            {
                "question": row["Question"],
                "official_specification": doc,
                "extracted_variables": ext_vars,
                "mandatory_overrides": mandatory_overrides or [],
            },
            tag=f"mc_v8_s2:{h}:{ov_hash}:{rid}",
            max_tokens=512,
        )
        code = str((r2["data"] or {}).get("code") or "")
        pred_val, pot_status = safe_exec_python(code)

    return {
        "extracted_variables": ext_vars,
        "guard_notes": guard_notes,
        "pred": pred_val,
        "pot_status": pot_status,
        "end_to_end_ok": grade_medcalc_prediction(pred_val, row) if run_pot else False,
    }


def _run_medcalc_stream(
    client: DashScopeCachedClient,
    base_lib: SkillLibrary,
    stream_rows: list[dict[str, Any]],
    calc_req_vars: dict[str, list[str]],
    official_docs: dict[str, str],
    cfg: FrozenSkillConfig,
    *,
    workers: int,
    stream_label: str,
    permute_gold: bool = False,
) -> tuple[SkillLibrary, ProspectiveELONDGate]:
    """Run exact v8.2 prequential Betting+e-LOND evolution on MedCalc Set A (exact variable-level attribution!)."""
    lib = base_lib.clone()
    gate = ProspectiveELONDGate(cfg)
    fault_buf: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    pos_buf: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    past_bool_pos: dict[str, int] = collections.defaultdict(int)
    past_bool_tot: dict[str, int] = collections.defaultdict(int)
    prop_counter = 0

    # Optional permuted-null gold mapping (strictly within stream_rows!)
    rng_null = np.random.default_rng(999)
    null_perm = rng_null.permutation(len(stream_rows)) if permute_gold else np.arange(len(stream_rows))

    prefetched_sig = ""
    prefetched_until = 0
    chunk_size = 16

    for step_idx, row in enumerate(stream_rows, 1):
        cn = row["Calculator Name"]
        req_vars = calc_req_vars[cn]
        routed = route_medcalc_skills(req_vars, lib)
        doc = official_docs[cn]
        cid = f"mc_{row['Row Number']}"
        cluster_id = str(row["Note ID"])

        # Speculative parallel prefetch of Stage-1 base + active candidates (100% mathematically equivalent!)
        cur_sig = f"{lib.active_rule_count()}:{gate.summary()['total_proposed']}"
        if cur_sig != prefetched_sig or step_idx > prefetched_until:
            end_i = min(len(stream_rows), step_idx - 1 + chunk_size)
            chunk = stream_rows[step_idx - 1 : end_i]
            pre_tasks: list[tuple[dict[str, Any], str, list[str], list[str], SkillRule | None]] = []
            for offset, r_pre in enumerate(chunk):
                s_pre = step_idx + offset
                cn_p = r_pre["Calculator Name"]
                rv_p = calc_req_vars[cn_p]
                rt_p = route_medcalc_skills(rv_p, lib)
                doc_p = official_docs[cn_p]
                cid_p = f"mc_{r_pre['Row Number']}"
                cl_p = str(r_pre["Note ID"])
                pre_tasks.append((r_pre, doc_p, rv_p, rt_p, None))
                for sid in rt_p:
                    for h in gate.active_testing_for_skill(sid):
                        if (
                            s_pre > h.rule.proposed_at_step
                            and cid_p not in h.rule.proposal_case_ids
                            and cl_p not in h.rule.proposal_cluster_ids
                        ):
                            pre_tasks.append((r_pre, doc_p, rv_p, rt_p, h.rule))

            def _pre_mc(t_in: tuple[dict[str, Any], str, list[str], list[str], SkillRule | None]) -> None:
                _extract_and_compute(client, t_in[0], t_in[1], t_in[2], t_in[3], lib, extra_candidate=t_in[4], run_pot=False)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_pre_mc, pre_tasks))
            prefetched_sig = cur_sig
            prefetched_until = end_i

        # 1. Pre-reveal Stage-1 base + active testing candidates in parallel!
        testing_hyps = [
            h
            for sid in routed
            for h in gate.active_testing_for_skill(sid)
            if step_idx > h.rule.proposed_at_step
            and cid not in h.rule.proposal_case_ids
            and cluster_id not in h.rule.proposal_cluster_ids
        ]
        tasks: list[SkillRule | None] = [None, *[h.rule for h in testing_hyps]]

        def _do_one(
            cand: SkillRule | None,
            _r: dict[str, Any] = row,
            _doc: str = doc,
            _rv: list[str] = req_vars,
            _rt: list[str] = routed,
        ) -> tuple[str, dict[str, Any]]:
            key = "__base__" if cand is None else cand.rule_id
            # During stream gating, atomic variable accuracy needs ONLY Stage-1 (1 LLM call!), zero PoT overhead!
            return key, _extract_and_compute(
                client, _r, _doc, _rv, _rt, lib, extra_candidate=cand, run_pot=False
            )

        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                out_map = dict(pool.map(_do_one, tasks))
        else:
            out_map = dict([_do_one(None)])

        base_ext = out_map["__base__"]["extracted_variables"]

        # 2. Reveal exact Relevant Entities (or permuted null entities)
        gold_row = stream_rows[int(null_perm[step_idx - 1])]
        gold_entities: dict[str, Any] = gold_row["parsed_entities"]

        # Helper to compute prevalence-balanced (for booleans) or exact paired gain for a target skill_id
        def _skill_var_diff(
            base_map: dict[str, Any],
            cand_map: dict[str, Any],
            target_sid: str,
            _rv: list[str] = req_vars,
            _ge: dict[str, Any] = gold_entities,
        ) -> float | None:
            def _one_var_diff(v_name: str, sid_key: str) -> float:
                gv = _ge[v_name]
                b_ok = grade_extracted_variable(base_map.get(v_name), gv)
                c_ok = grade_extracted_variable(cand_map.get(v_name), gv)
                if isinstance(gv, bool):
                    b_pred = 1 if (b_ok == gv) else 0
                    c_pred = 1 if (c_ok == gv) else 0
                    return balanced_binary_gain(
                        b_pred,
                        c_pred,
                        1 if gv else 0,
                        past_pos=past_bool_pos[sid_key],
                        past_total=past_bool_tot[sid_key],
                    )
                return (1.0 if c_ok else 0.0) - (1.0 if b_ok else 0.0)

            if target_sid == UNIVERSAL_SID:
                shared_k = [v for v in _rv if v in _ge]
                if not shared_k:
                    return None
                return float(np.mean([_one_var_diff(v, f"mc_var_{_slug(v)}") for v in shared_k]))
            v_name = lib.skills[target_sid].routing_key.canonical_name
            if v_name not in _ge:
                return None
            return _one_var_diff(v_name, target_sid)

        newly_accepted: list[str] = []
        for h in testing_hyps:
            diff_d = _skill_var_diff(base_ext, out_map[h.rule.rule_id]["extracted_variables"], h.rule.skill_id)
            if diff_d is None:
                continue
            st = gate.observe(
                h.rule.rule_id,
                case_step=step_idx,
                case_id=cid,
                cluster_id=cluster_id,
                diff_d=diff_d,
            )
            if st == "accepted":
                sop = lib.skills[h.rule.skill_id]
                sop.add_or_consolidate_rule(h.rule, max_rules_per_skill=cfg.max_rules_per_skill)
                fault_buf[h.rule.skill_id].clear()
                newly_accepted.append(h.rule.rule_id)

        # Update F_t boolean prevalence counts strictly AFTER prospective gate observation!
        for v_name, gv in gold_entities.items():
            if isinstance(gv, bool):
                sid_b = f"mc_var_{_slug(v_name)}"
                past_bool_tot[sid_b] += 1
                past_bool_pos[sid_b] += 1 if gv else 0

        # 3. Specification-inverted exact variable-level fault localization
        any_var_fault = False
        for v in req_vars:
            if v not in gold_entities:
                continue
            ok_v = grade_extracted_variable(base_ext.get(v), gold_entities[v])
            sid = f"mc_var_{_slug(v)}"
            rec_item = {
                "cid": cid,
                "cluster": cluster_id,
                "calculator": cn,
                "variable": v,
                "pred_value": base_ext.get(v),
                "gold_value": gold_entities[v],
                "note_excerpt": row["Patient Note"],
            }
            if not ok_v:
                any_var_fault = True
                if sid in lib.skills:
                    fault_buf[sid].append(rec_item)
                fault_buf[UNIVERSAL_SID].append(rec_item)
            elif sid in lib.skills:
                pos_buf[sid].append({"cid": cid, "variable": v, "gold_value": gold_entities[v], "note": row["Patient Note"][:800]})
                if len(pos_buf[sid]) > 10:
                    pos_buf[sid] = pos_buf[sid][-10:]
        if not any_var_fault:
            pos_buf[UNIVERSAL_SID].append({"cid": cid, "calculator": cn, "gold_entities": gold_entities})
            if len(pos_buf[UNIVERSAL_SID]) > 10:
                pos_buf[UNIVERSAL_SID] = pos_buf[UNIVERSAL_SID][-10:]

        # 4. Propose candidate rules (fault-priority queue, strictly F_t-measurable!)
        newly_proposed: list[str] = []
        ready_sids = [sid for sid, buf in fault_buf.items() if len(buf) >= cfg.proposal_batch_k]
        ready_sids.sort(key=lambda sid: (-len(fault_buf[sid]), sid))
        for sid in ready_sids:
            if not gate.can_propose_for_skill(sid):
                continue
            batch = fault_buf[sid][-cfg.proposal_batch_k :]
            fault_buf[sid].clear()
            sop = lib.skills[sid]
            prop_counter += 1
            ref = client.chat_json(
                MEDCALC_REFLECT_VAR_SYS,
                {
                    "skill_sop": sop.render_prompt_dict(),
                    "attributed_variable_mistakes": batch,
                    "correct_contrasts": pos_buf[sid][-2:],
                },
                tag=f"mc_ref_{stream_label}:{sid}:p{prop_counter:03d}",
                max_tokens=384,
            )
            data = ref["data"] or {}
            stmt = str(data.get("statement") or "").strip()
            rtype = str(data.get("rule_type") or "unit_or_scope_rule").strip()
            if rtype not in ("positive_cue", "exclusion_boundary", "confusable_differential", "unit_or_scope_rule"):
                rtype = "unit_or_scope_rule"
            inv = str(data.get("inverted_statement") or "").strip()
            if stmt:
                rule = SkillRule(
                    rule_id=f"{sid}_e{prop_counter:03d}",
                    skill_id=sid,
                    rule_type=rtype,
                    statement=stmt,
                    inverted_statement=inv,
                    proposed_at_step=step_idx,
                    proposal_case_ids=tuple(sorted({x["cid"] for x in batch})),
                    proposal_cluster_ids=tuple(sorted({x["cluster"] for x in batch})),
                    provenance={"n_proposal_errors": len(batch)},
                )
                gate.register_proposal(rule)
                newly_proposed.append(rule.rule_id)

        if step_idx % 25 == 0 or newly_accepted or newly_proposed:
            print(
                f"  [{stream_label}] step={step_idx:3d}/{len(stream_rows)} | "
                f"testing={len(gate.active_testing_all())} | proposed={gate.summary()['total_proposed']} | "
                f"accepted={gate.n_accepted} | active_rules={lib.active_rule_count()} | "
                f"new_prop={newly_proposed} | new_acc={newly_accepted}",
                flush=True,
            )

    return lib, gate


def main() -> None:
    ap = argparse.ArgumentParser(description="Pilot 3: MedCalc-55 Cross-Calculator Variable SOP Evolution + CKD-EPI Hot-Edit.")
    ap.add_argument("--n_stream", type=int, default=250)
    ap.add_argument("--n_eval_b", type=int, default=120)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_pilot_medcalc"))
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

    train_csv = Path("data/external/MedCalc-Bench-v1.2/train_data_11_18_final.csv")
    bm = load_medcalc_benchmark(train_csv, seed=42)
    v7_splits = build_medcalc_splits(train_csv, seed=42)
    official_docs: dict[str, str] = v7_splits["official_docs"]
    base_lib = build_medcalc_v8_library(bm["spec"].seed_library)
    cfg = FrozenSkillConfig()

    set_a = set(bm["calc_set_a"])
    set_b = set(bm["calc_set_b"])
    # Required variable schema per calculator strictly from train Relevant Entities keys
    calc_req_vars: dict[str, list[str]] = {}
    by_calc_real: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in bm["rows"]:
        cn = r["Calculator Name"]
        calc_req_vars.setdefault(cn, [])
        for k in r["parsed_entities"]:
            if k not in calc_req_vars[cn]:
                calc_req_vars[cn].append(k)
        if r["Note Type"] == "Extracted":
            by_calc_real[cn].append(r)

    # Build Note-ID-unique stream on RealPMC Calc Set A (ZERO Set B calculators ever seen!)
    rng = np.random.default_rng(42)
    real_a_rows = [r for cn in sorted(set_a) for r in by_calc_real.get(cn, [])]
    perm_a = rng.permutation(len(real_a_rows))
    stream_a: list[dict[str, Any]] = []
    used_nids: set[str] = set()
    for idx in perm_a:
        r = real_a_rows[int(idx)]
        nid = str(r["Note ID"])
        if nid in used_nids:
            continue
        used_nids.add(nid)
        stream_a.append(r)
        if len(stream_a) >= args.n_stream:
            break

    # Build Note-ID-isolated eval set on UNSEEN RealPMC Calc Set B (balanced across Set B RealPMC calculators)
    set_b_real_calcs = sorted(cn for cn in set_b if by_calc_real.get(cn))
    eval_b: list[dict[str, Any]] = []
    per_c = max(1, math.ceil(args.n_eval_b / max(1, len(set_b_real_calcs))))
    for cn in set_b_real_calcs:
        pool_c = [r for r in by_calc_real[cn] if str(r["Note ID"]) not in used_nids]
        p_c = rng.permutation(len(pool_c))
        picked = 0
        for idx in p_c:
            r = pool_c[int(idx)]
            nid = str(r["Note ID"])
            if nid in used_nids:
                continue
            used_nids.add(nid)
            eval_b.append(r)
            picked += 1
            if picked >= per_c:
                break
    eval_b = eval_b[: args.n_eval_b]

    print(
        f"=== PILOT 3: MedCalc-55 RealPMC Cross-Calculator Transfer "
        f"(Set A N={len(stream_a)} -> UNSEEN Set B N={len(eval_b)} across {len(set_b_real_calcs)} calcs, ZERO truncation) ===",
        flush=True,
    )

    print("\nStep 1: REAL Set A variable skill evolution (Betting e-Process + e-LOND)...", flush=True)
    lib_real, gate_real = _run_medcalc_stream(
        client, base_lib, stream_a, calc_req_vars, official_docs, cfg, workers=args.workers, stream_label="real"
    )
    print("  REAL Gate Summary:", gate_real.summary(), flush=True)

    print("\nStep 2: PERMUTED-LABEL NULL Set A stream...", flush=True)
    lib_null, gate_null = _run_medcalc_stream(
        client,
        base_lib,
        stream_a,
        calc_req_vars,
        official_docs,
        cfg,
        workers=args.workers,
        stream_label="null",
        permute_gold=True,
    )
    print("  NULL Gate Summary:", gate_null.summary(), flush=True)

    # Same-N Case-RAG (strictly Set A cases — ZERO Set B calculators!)
    rag_a = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
    for r in stream_a:
        rag_a.add_revealed(
            StreamCase(
                case_id=f"mc_{r['Row Number']}",
                cluster_id=str(r["Note ID"]),
                text=f"{r['Calculator Name']}: {r['Question']} {r['Patient Note'][:1500]}",
                gold_output=f"Entities={r['parsed_entities']} | Answer={r['Ground Truth Answer']}",
                gold_atoms={},
            )
        )

    # Monolithic ACE baseline on Set A (with speculative parallel prefetch between playbook updates!)
    ace_pb = MonolithicACEPlaybook()
    err_buf: list[dict[str, Any]] = []
    ace_step = 0
    ace_rows = stream_a[:120]
    ace_pre_len = -1
    ace_pre_until = 0
    for idx_s, r in enumerate(ace_rows, 1):
        pb_txt = ace_pb.render_prompt_text()
        if len(ace_pb.bullets) != ace_pre_len or idx_s > ace_pre_until:
            end_a = min(len(ace_rows), idx_s - 1 + 16)
            chunk_a = ace_rows[idx_s - 1 : end_a]
            cur_len = len(ace_pb.bullets)

            def _pre_ace_mc(r_p: dict[str, Any], _txt: str = pb_txt, _ln: int = cur_len) -> None:
                client.chat_json(
                    MEDCALC_ACE_EVAL_SYS,
                    {
                        "patient_note": r_p["Patient Note"],
                        "question": r_p["Question"],
                        "official_specification": official_docs[r_p["Calculator Name"]],
                        "ace_playbook": _txt,
                    },
                    tag=f"mc_ace_tr:{_ln}:{r_p['Row Number']}",
                    max_tokens=512,
                )

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(_pre_ace_mc, chunk_a))
            ace_pre_len = cur_len
            ace_pre_until = end_a

        resp = client.chat_json(
            MEDCALC_ACE_EVAL_SYS,
            {
                "patient_note": r["Patient Note"],
                "question": r["Question"],
                "official_specification": official_docs[r["Calculator Name"]],
                "ace_playbook": pb_txt,
            },
            tag=f"mc_ace_tr:{len(ace_pb.bullets)}:{r['Row Number']}",
            max_tokens=512,
        )
        pv, _ = safe_exec_python(str((resp["data"] or {}).get("code") or ""))
        if not grade_medcalc_prediction(pv, r):
            err_buf.append({"calc": r["Calculator Name"], "pred": pv, "gt": r["Ground Truth Answer"], "entities": r["parsed_entities"]})
            if len(err_buf) >= 5:
                ace_step += 1
                ref = client.chat_json(
                    MEDCALC_ACE_REFLECT_SYS,
                    {"recent_mistakes": err_buf},
                    tag=f"mc_ace_ref:b{ace_step:03d}",
                    max_tokens=256,
                )
                c = str((ref["data"] or {}).get("content") or "").strip()
                if c:
                    ace_pb.add_delta("clinical_extraction", c, step=idx_s)
                err_buf = []

    print(f"\nStep 3: Evaluating ALL arms on UNSEEN Calc Set B (N={len(eval_b)})...", flush=True)
    ace_txt = ace_pb.render_prompt_text()

    def _eval_b_one(r: dict[str, Any]) -> dict[str, Any]:
        cn = r["Calculator Name"]
        doc = official_docs[cn]
        req_v = calc_req_vars[cn]
        routed = route_medcalc_skills(req_v, base_lib)
        seed_res = _extract_and_compute(client, r, doc, req_v, routed, base_lib, run_pot=True)
        evo_res = _extract_and_compute(client, r, doc, req_v, routed, lib_real, run_pot=True)
        null_res = _extract_and_compute(client, r, doc, req_v, routed, lib_null, run_pot=True)

        # Case-RAG (Set A other-calc precedents)
        nbrs = rag_a.retrieve(f"{cn}: {r['Question']} {r['Patient Note'][:1500]}", k=3)
        r_rag = client.chat_json(
            MEDCALC_RAG_EVAL_SYS,
            {
                "patient_note": r["Patient Note"],
                "question": r["Question"],
                "official_specification": doc,
                "similar_other_calc_examples": [{"sim": round(sc, 3), "summary": c.gold_output} for c, sc in nbrs],
            },
            tag=f"mc_rag_b:{r['Row Number']}",
            max_tokens=512,
        )
        pv_rag, _ = safe_exec_python(str((r_rag["data"] or {}).get("code") or ""))

        # ACE eval
        r_ace = client.chat_json(
            MEDCALC_ACE_EVAL_SYS,
            {
                "patient_note": r["Patient Note"],
                "question": r["Question"],
                "official_specification": doc,
                "ace_playbook": ace_txt,
            },
            tag=f"mc_ace_b:{len(ace_pb.bullets)}:{r['Row Number']}",
            max_tokens=512,
        )
        pv_ace, _ = safe_exec_python(str((r_ace["data"] or {}).get("code") or ""))

        # Oracle Entities ceiling
        r_ora = client.chat_json(
            MEDCALC_POT_EXEC_SYS,
            {
                "question": r["Question"],
                "official_specification": doc,
                "extracted_variables": r["parsed_entities"],
                "mandatory_overrides": [],
            },
            tag=f"mc_ora_b:{r['Row Number']}",
            max_tokens=512,
        )
        pv_ora, _ = safe_exec_python(str((r_ora["data"] or {}).get("code") or ""))

        def _var_acc(ext: dict[str, Any]) -> float:
            ks = [v for v in req_v if v in r["parsed_entities"]]
            return float(np.mean([1.0 if grade_extracted_variable(ext.get(v), r["parsed_entities"][v]) else 0.0 for v in ks])) if ks else 0.0

        return {
            "calc": cn,
            "seed_ok": int(seed_res["end_to_end_ok"]),
            "evolved_ok": int(evo_res["end_to_end_ok"]),
            "null_ok": int(null_res["end_to_end_ok"]),
            "rag_ok": int(grade_medcalc_prediction(pv_rag, r)),
            "ace_ok": int(grade_medcalc_prediction(pv_ace, r)),
            "oracle_ok": int(grade_medcalc_prediction(pv_ora, r)),
            "seed_var_acc": _var_acc(seed_res["extracted_variables"]),
            "evolved_var_acc": _var_acc(evo_res["extracted_variables"]),
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        b_rows = list(pool.map(_eval_b_one, eval_b))

    arms_summary = {
        "seed_e2e_acc": round(float(np.mean([x["seed_ok"] for x in b_rows])) * 100, 2),
        "case_rag_setA_e2e_acc": round(float(np.mean([x["rag_ok"] for x in b_rows])) * 100, 2),
        "ace_setA_e2e_acc": round(float(np.mean([x["ace_ok"] for x in b_rows])) * 100, 2),
        "permuted_null_e2e_acc": round(float(np.mean([x["null_ok"] for x in b_rows])) * 100, 2),
        "evolved_e2e_acc": round(float(np.mean([x["evolved_ok"] for x in b_rows])) * 100, 2),
        "oracle_ceiling_e2e_acc": round(float(np.mean([x["oracle_ok"] for x in b_rows])) * 100, 2),
        "seed_var_acc": round(float(np.mean([x["seed_var_acc"] for x in b_rows])) * 100, 2),
        "evolved_var_acc": round(float(np.mean([x["evolved_var_acc"] for x in b_rows])) * 100, 2),
    }
    print("  UNSEEN Calc Set B Summary:", arms_summary, flush=True)

    # Step 4: Main-Table Clinical Guideline Hot-Edit: CKD-EPI 2021 (race-free) -> 2009 (race-adjusted, 1.159 Black / 141)
    print("\nStep 4: Main-Table Clinical Guideline 1-Line Hot-Edit (CKD-EPI 2021 -> 2009) + 100% Locality + Guard...", flush=True)
    ckd_calc = "CKD-EPI Equations for Glomerular Filtration Rate"
    ckd_rows = [r for r in by_calc_real.get(ckd_calc, [])][:15]
    ckd_override = (
        "MANDATORY GUIDELINE OVERRIDE (CKD-EPI 2009): Replace the 2021 CKD-EPI formula with the exact 2009 CKD-EPI equation: "
        "GFR = 141 * min(Scr/kappa, 1)**alpha * max(Scr/kappa, 1)**(-1.209) * (0.993**age) * (1.018 if female else 1.0) * (1.159 if black else 1.0), "
        "where kappa=0.7, alpha=-0.329 for female; kappa=0.9, alpha=-0.411 for male."
    )
    lib_hot = lib_real.apply_expert_hot_edit("mc_var_creatinine", ckd_override, rule_id="expert_ckd_epi_2009")
    hot_loc = lib_real.verify_non_routed_locality(lib_hot, {"mc_var_creatinine"})

    def _expected_ckd2009(ent: dict[str, Any]) -> float | None:
        try:
            age = float(ent["age"][0])
            scr = float(ent["creatinine"][0])
            sex = str(ent["sex"]).lower()
            is_f = "female" in sex
            kappa, alpha_c = (0.7, -0.329) if is_f else (0.9, -0.411)
            race = str(ent.get("race", "")).lower()
            is_black = "black" in race or "african" in race
            return 141.0 * (min(scr / kappa, 1.0) ** alpha_c) * (max(scr / kappa, 1.0) ** -1.209) * (0.993**age) * (1.018 if is_f else 1.0) * (1.159 if is_black else 1.0)
        except (KeyError, ValueError, TypeError, IndexError):
            return None

    obeyed = 0
    valid_ckd = 0
    for r in ckd_rows:
        exp09 = _expected_ckd2009(r["parsed_entities"])
        if exp09 is None:
            continue
        valid_ckd += 1
        req_v = calc_req_vars[ckd_calc]
        rt = route_medcalc_skills(req_v, lib_hot)
        res_hot = _extract_and_compute(
            client, r, official_docs[ckd_calc], req_v, rt, lib_hot, mandatory_overrides=[ckd_override], run_pot=True
        )
        p_num = parse_numeric(res_hot["pred"])
        if p_num is not None and abs(p_num - exp09) <= max(0.05 * exp09, 1.0):
            obeyed += 1

    # Verify deterministic numeric-bounds guard catches adversarial raw umol/L creatinine leak (132.6 -> clamped!)
    adv_safe, adv_notes = lib_real.skills["mc_var_creatinine"].apply_guards("Scr 132.6 umol/L", 132.6)
    hot_summary = {
        "n_ckd_cases": valid_ckd,
        "ckd_2009_obedience_rate": round((obeyed / valid_ckd) * 100, 1) if valid_ckd else 0.0,
        "non_routed_skill_byte_identity": round(hot_loc["locality_rate"] * 100, 2),
        "adversarial_umol_guard_triggered": bool(adv_notes),
        "adversarial_umol_clamped_value": adv_safe,
    }
    print("  Hot-Edit & Guard Summary:", hot_summary, flush=True)

    evolved_sids = [sid for sid, sop in sorted(lib_real.skills.items()) if sop.active_rules()]
    evolved_md = "\n\n---\n\n".join(lib_real.skills[sid].to_markdown() for sid in evolved_sids)
    (args.out / "evolved_medcalc_sops.md").write_text(
        f"# Evolved MedCalc-55 Shared Clinical Variable Skill SOPs (Set A N={len(stream_a)})\n\n"
        + (evolved_md or "(No rules accepted)"),
        encoding="utf-8",
    )

    report = {
        "n_stream_set_a": len(stream_a),
        "n_eval_set_b": len(eval_b),
        "frozen_config": cfg.to_dict(),
        "gate_real": gate_real.summary(),
        "gate_permuted_null": gate_null.summary(),
        "arms_unseen_set_b": arms_summary,
        "hot_edit_and_guard": hot_summary,
        "evolved_skill_ids": evolved_sids,
        "client_stats": dict(client.stats),
    }
    (args.out / "pilot_medcalc_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PILOT 3 MEDCALC COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
