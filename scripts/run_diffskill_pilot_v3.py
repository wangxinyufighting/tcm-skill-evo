#!/usr/bin/env python3
"""Run and report the isolated 108635 DiffSkill v3 five-fold pilot."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sqlite3
import shutil
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "runs/diffskill_pilot_v3"
FOLDS_DIR = OUT / "folds"
PRED_DIR = OUT / "preds"
JUDGE_DIR = OUT / "judges"
META_DIR = OUT / "metadata"
KEYS_PATH = Path(
    r"C:\Users\yyzy\AppData\Roaming\orca\agy-sessions\e8bf3ab651bce20a9a36565f29789f50\brain\05ee7953-4667-4780-8d87-05c32da24295\scratch\llm_keys.env"
)
GO_URL = "https://opencode.ai/zen/go/v1"
GO_MODEL = "deepseek-v4.1-flash"
DOCTOR = "108635"
REPORT = ROOT / "reports/p3_diffskill_pilot_v3_report.md"

import _bootstrap  # noqa: F401,E402
from rskill.data import HerbNormalizer
from rskill.methods.diffskill import SkillOp, TriggerSynonymTable
from rskill.methods.diffskill_v3 import (
    CueCandidate,
    TierAProfile,
    TierBSkill,
    V3Agent,
    apply_skills_v3,
    case_scores,
    evaluate_op_stats,
    fit_global_profile,
    mine_cues,
    normalize_terms,
    prune_passing_ops,
    skill_identity,
    split_textkey_folds,
    trigger_matches,
    validate_proposal_grounding,
)
from rskill.metrics import LLMRationaleJudge
from rskill.schema import CaseGold, CaseInput, MemoryState, Prediction
from rskill.stats import cluster_paired_bootstrap, holm_bonferroni


def _load_v2_helpers():
    path = ROOT / "scripts/run_diffskill_pilot.py"
    spec = importlib.util.spec_from_file_location("_diffskill_v2_read_helpers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load approved v2 read-only helpers")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


v2 = _load_v2_helpers()


def _json_write(path: Path, value: Any) -> None:
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("Refusing write outside runs/diffskill_pilot_v3")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _jsonl_write(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("Refusing write outside runs/diffskill_pilot_v3")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(dict(x), ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    os.replace(tmp, path)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_categories() -> dict[str, set[str]]:
    """Read only the approved herb_info file and retain herb-to-efficacy groups."""
    path = ROOT / "data/processed/herb_info.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    categories: dict[str, set[str]] = defaultdict(set)
    if isinstance(raw, Mapping):
        for herb, info in raw.items():
            if isinstance(info, Mapping):
                values = info.get("categories") or info.get("efficacy") or info.get("effects") or []
                if isinstance(values, str):
                    values = [values]
                for value in values:
                    categories[str(herb)].add(str(value))
            elif isinstance(info, list):
                categories[str(herb)].update(map(str, info))
    return dict(categories)


def _records(cases: Sequence[CaseInput], d0: Mapping[str, Prediction], golds: Mapping[str, CaseGold]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        if case.case_id not in d0 or case.case_id not in golds:
            raise ValueError("Training row lacks approved d0 or gold")
        rows.append({
            "case_id": case.case_id,
            "text": case.text,
            "text_key": case.text_key,
            "d0": list(dict.fromkeys(d0[case.case_id].herbs))[:15],
            "gold": list(dict.fromkeys(golds[case.case_id].herbs)),
        })
    return rows


def _a_prediction(d0: Prediction, profile: TierAProfile, normalizer: HerbNormalizer, *, include_a: bool = True) -> list[str]:
    return apply_skills_v3(d0.herbs, tier_a=profile, include_a=include_a, include_b=False, normalizer=normalizer)[0]


def _calibrate_inner_weight(
    outer_fit: Sequence[CaseInput], d0: Mapping[str, Prediction], golds: Mapping[str, CaseGold],
    core: set[str], normalizer: HerbNormalizer,
) -> tuple[float, dict[str, Any]]:
    """Choose A backbone weight using inner folds drawn only from outer-fit rows."""
    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    inner = split_textkey_folds(outer_fit, n_folds=4, seed=42)
    scores: dict[float, list[float]] = {w: [] for w in grid}
    for fold in inner:
        fit_rows = _records(fold.fit, d0, golds)
        profile, _ = fit_global_profile(fit_rows, alpha=3.0)
        for case in fold.heldout:
            pred = d0[case.case_id]
            gold = golds[case.case_id]
            for weight in grid:
                profile.backbone_weight = weight
                herbs = _a_prediction(pred, profile, normalizer)
                f1, nc = case_scores(herbs, gold.herbs, core)
                scores[weight].append(0.5 * f1 + 0.5 * nc)
    means = {str(w): sum(vals) / max(1, len(vals)) for w, vals in scores.items()}
    chosen = min(grid, key=lambda w: (-means[str(w)], abs(w - 0.5), w))
    return chosen, {"grid_objective_mean": means, "chosen_weight": chosen, "inner_folds": 4}


def _make_client():
    from rskill.llm import CostLedger, ENDPOINT_OPENCODE_GO, RSkillLLMClient

    keys = v2._read_go_keys()
    client = RSkillLLMClient(
        endpoint_id=ENDPOINT_OPENCODE_GO, base_url=GO_URL, model=GO_MODEL,
        api_key_env="OPENCODE_GO_API_KEYS", api_keys=keys,
        cache_path=OUT / "cache/opencode_go.sqlite", max_tokens=1024,
        temperature=0.0, timeout=180, max_retries=3, rate_limit_cooldown=10.0,
        allow_legacy_cache_fallback=False, max_live_calls=1800,
        extra_body={"reasoning_effort": "none"}, ledger=CostLedger(),
    )
    if client.endpoint_id != ENDPOINT_OPENCODE_GO or client.base_url != GO_URL or client.model != GO_MODEL:
        client.close()
        raise RuntimeError("v3 endpoint hard check failed")
    _install_telemetry(client)
    return client


def _install_telemetry(client: Any) -> None:
    path = OUT / "telemetry/http_attempts.jsonl"
    lock = threading.Lock()
    counter = {"n": 0}
    original = client._call_transport

    def wrapped(payload: dict[str, Any], key: str):
        with lock:
            counter["n"] += 1
            seq = counter["n"]
        start = time.monotonic()
        try:
            result = original(payload, key)
        except Exception as exc:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"attempt": seq, "status": "error", "error_type": type(exc).__name__}) + "\n")
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"attempt": seq, "status": "success", "elapsed_sec": round(time.monotonic() - start, 3)}) + "\n")
        return result

    client._call_transport = wrapped


def _load_train_and_val():
    train_ids, val_ids = v2._approved_case_ids()
    bundle = v2._load_target_payloads(train_ids, val_ids, include_gold=True)
    d0_train, d0_val, d0_audit = v2._validate_d0_map(train_ids, val_ids)
    by_id = {c.case_id: c for c in bundle.cases}
    train = [by_id[cid] for cid in train_ids]
    val = [by_id[cid] for cid in val_ids]
    if [c.case_id for c in train] != train_ids or [c.case_id for c in val] != val_ids:
        raise ValueError("P1 target order mismatch")
    if len({c.text_key for c in train}) != 100 or len({c.text_key for c in val}) != 100:
        raise ValueError("Expected 100 distinct text_key clusters in both slices")
    if {c.text_key for c in train} & {c.text_key for c in val}:
        raise ValueError("Train/val text_key overlap")
    train_d0_rows = v2._read_jsonl(v2.TRAIN_D0_PATH)
    val_d0_rows = v2._read_jsonl(v2.VAL_D0_PATH)
    d0_has_text_key = all("text_key" in row for row in [*train_d0_rows, *val_d0_rows])
    d0_audit["prediction_text_key_field_present"] = d0_has_text_key
    d0_audit["text_key_join"] = "exact case_id join to the approved P1 canonical payload; prediction JSONL has no text_key field" if not d0_has_text_key else "exact case_id and text_key join"
    d0_audit["train_id_order_match"] = True
    d0_audit["train_val_mutually_exclusive"] = not (set(train_ids) & set(val_ids))
    return train, val, bundle.golds, d0_train, d0_val, train_ids, val_ids, d0_audit


def _proposal_jobs(fold_index: int, cues: Sequence[CueCandidate], client: Any) -> list[tuple[CueCandidate, Any]]:
    from rskill.llm import LLMResponse

    jobs = []
    for start in range(0, len(cues), 4):
        batch = list(cues[start:start + 4])
        prompt = {
            "task": "从训练样本残差归纳可复用的临床条件差分技能。只输出 JSON 对象 proposals 数组；每条包含 cue、source_case_id、trigger、rationale(syndrome/treatment/explanation)、base_formula、ops。",
            "constraints": [
                "all_of 为1至2条原子临床表现，最多3条；any_of 为2至4条；每条2至5个汉字，并且逐字出现在所引来源病例原文。",
                "每条提案聚焦1至4个差分操作，仅可选择 candidate_ops 中完全一致的操作；不得创造、改写或拼接病例细节。",
                "explanation 与每个 op.reason 各限一句；每批最多12条提案，尽量控制在1500 tokens。",
                "避免把舌脉细节或单患者偶合误当成跨病例规律；无可靠规律时返回空 proposals。",
            ],
            "cues": [cue.to_dict() for cue in batch],
            "output_example": {"proposals": [{"cue": "原子表现", "source_case_id": "fit-case-id",
                "trigger": {"logic": "all_of", "clauses": ["原子表现"]},
                "rationale": {"syndrome": [], "treatment": [], "explanation": "一句话。"},
                "base_formula": [], "ops": [{"op": "ADD", "to_herb": "候选药", "reason": "一句话。"}]}]},
        }
        messages = [
            {"role": "system", "content": "你是临床残差归纳器。仅依照所给训练样本、候选统计和操作白名单归纳可复用规则。只返回合法 JSON。"},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ]
        sample_id = f"v3:fold:{fold_index}:proposal_batch:{start // 4 + 1}"

        def call(messages=messages, sample_id=sample_id, batch=batch, batch_start=start):
            res = client.chat_json(messages, task="diffskill_v3_proposal", sample_id=sample_id,
                                   temperature=0.0, max_tokens=4096)
            was_truncated = str(getattr(res, "finish_reason", "")).lower() == "length"
            retried = False
            if was_truncated:
                retried = True
                compact = messages + [{"role": "user", "content": "压缩后重答：仅保留有训练证据的1至3条合法 JSON 提案；不得省略结束括号或超出输出预算。"}]
                res = client.chat_json(compact, task="diffskill_v3_proposal", sample_id=sample_id + ":retry_compact",
                                       temperature=0.0, max_tokens=4096)
            return {"batch_start": batch_start, "cue_canonicals": [c.canonical for c in batch],
                    "finish_reason": str(getattr(res, "finish_reason", "")), "truncated": was_truncated,
                    "retried": retried, "http_ok": bool(getattr(res, "ok", False)),
                    "error": str(getattr(res, "error", "") or ""),
                    "data": dict(res.data) if isinstance(getattr(res, "data", None), Mapping) else {},
                    "raw": str(getattr(res, "raw", "") or "")}
        jobs.append((batch[0], call))
    return jobs


def _tier_a_summary_call(profile: TierAProfile, fold_index: int, client: Any) -> dict[str, Any]:
    payload = {
        "global_false_positive_candidates": profile.global_suppress[:20],
        "backbone_candidates": profile.backbone[:20],
        "instruction": "仅概括统计证据，输出至多2条慎用/弃用摘要、1条底方与适用背景、简短理法，不新增药味、不推断病例。",
    }
    messages = [
        {"role": "system", "content": "根据聚合训练统计概括全局处方先验，输出 JSON：suppress_summary、backbone_formula、rationale。"},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    res = client.chat_json(messages, task="diffskill_v3_tier_a_summary", sample_id=f"v3:fold:{fold_index}:tier_a_summary",
                           temperature=0.0, max_tokens=768)
    return {"http_ok": bool(getattr(res, "ok", False)), "error": str(getattr(res, "error", "") or ""),
            "data": dict(res.data) if isinstance(getattr(res, "data", None), Mapping) else {},
            "finish_reason": str(getattr(res, "finish_reason", ""))}


def _case_row(case: CaseInput, d0: Prediction, gold: CaseGold, base_herbs: Sequence[str]) -> dict[str, Any]:
    return {"case_id": case.case_id, "text_key": case.text_key, "text": case.text,
            "d0_herbs": list(d0.herbs), "base_herbs": list(base_herbs), "gold": list(gold.herbs)}


def _fold_train(
    fold: Any, all_cases: Sequence[CaseInput], d0: Mapping[str, Prediction], golds: Mapping[str, CaseGold],
    client: Any, normalizer: HerbNormalizer, synonyms: TriggerSynonymTable,
    categories: Mapping[str, set[str]], core: Mapping[str, set[str]],
) -> dict[str, Any]:
    fit_rows = _records(fold.fit, d0, golds)
    profile, fit_rates = fit_global_profile(fit_rows, alpha=3.0)
    weight, weight_audit = _calibrate_inner_weight(fold.fit, d0, golds, core["40"], normalizer)
    profile.backbone_weight = weight
    cues = mine_cues(fit_rows, fit_rates, categories, synonyms, min_frequency=6, max_fraction=0.80, max_cues=25)
    a_result = _tier_a_summary_call(profile, fold.index, client)
    a_data = a_result["data"]
    profile.suppress_summary = [str(x) for x in (a_data.get("suppress_summary") or []) if str(x).strip()][:2]
    profile.backbone_formula = [str(x) for x in (a_data.get("backbone_formula") or []) if str(x).strip()][:5]
    profile.rationale = str(a_data.get("rationale") or "")[:300]
    jobs = _proposal_jobs(fold.index, cues, client)
    responses: list[dict[str, Any]] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(fn) for _, fn in jobs]
            for future in as_completed(futures):
                responses.append(future.result())
    responses.sort(key=lambda x: int(x["batch_start"]))
    fit_by_id = {r["case_id"]: r for r in fit_rows}
    cue_by_canonical = {cue.canonical: cue for cue in cues}
    heldout_records = _records(fold.heldout, d0, golds)
    oos_rows: list[dict[str, Any]] = []
    for case, record in zip(fold.heldout, heldout_records):
        a_herbs = _a_prediction(d0[case.case_id], profile, normalizer)
        oos_rows.append(_case_row(case, d0[case.case_id], golds[case.case_id], a_herbs))
    proposal_evidence: list[dict[str, Any]] = []
    valid_count = 0
    parsed_count = 0
    for response in responses:
        proposals = response["data"].get("proposals") if isinstance(response["data"], Mapping) else None
        if isinstance(proposals, list):
            parsed_count += 1
        else:
            proposals = []
        for raw in proposals:
            cue_text = str(raw.get("cue", "")) if isinstance(raw, Mapping) else ""
            cue = cue_by_canonical.get(cue_text) or next((c for c in cues if c.cue == cue_text), None)
            if cue is None:
                proposal_evidence.append({"raw_proposal": raw, "accepted": False, "reason": "cue_not_in_fit_batch"})
                continue
            ok, reason, cleaned = validate_proposal_grounding(raw, fit_by_id, cue, normalizer, synonyms)
            if not ok or cleaned is None:
                proposal_evidence.append({"raw_proposal": raw, "accepted": False, "reason": reason, "cue": cue.cue})
                continue
            valid_count += 1
            skill = TierBSkill(
                skill_id=cleaned["identity"], logic=cleaned["logic"], clauses=cleaned["clauses"],
                syndrome=cleaned["syndrome"], treatment=cleaned["treatment"], base_formula=cleaned["base_formula"],
                explanation=cleaned["explanation"], ops=cleaned["ops"], source_folds=[fold.index],
                source_case_ids=list(cleaned["source_case_ids"]),
            )
            unpruned_skill = _skill_to_dict(skill)
            op_stats = evaluate_op_stats(cleaned, oos_rows, fit_rates, synonyms, alpha=3.0)
            passing, passing_stats, pruned = prune_passing_ops(skill.ops, op_stats)
            skill.ops = passing
            skill.op_stats = passing_stats
            skill.pruned_ops_count = pruned
            if not passing:
                proposal_evidence.append({"raw_proposal": raw, "accepted": False, "reason": "all_ops_failed_oos_threshold",
                                          "cue": cue.cue, "oos_op_stats": op_stats, "pruned_ops_count": pruned,
                                          "candidate_skill": unpruned_skill})
                continue
            # Identity after pruning is the cross-fold alignment identity.
            skill.skill_id = skill_identity(skill.logic, skill.clauses, skill.ops, synonyms)
            per_case = []
            for row in oos_rows:
                selected = [skill] if trigger_matches(skill, row["text"], synonyms) else []
                changed, _, _ = apply_skills_v3(row["d0_herbs"], tier_a=profile, tier_b=selected,
                                                 include_a=True, include_b=True, normalizer=normalizer)
                base_f1, base_nc = case_scores(row["base_herbs"], row["gold"], core["40"])
                new_f1, new_nc = case_scores(changed, row["gold"], core["40"])
                per_case.append({"case_id": row["case_id"], "triggered": bool(selected), "base_f1": base_f1,
                                 "base_nc_f1": base_nc, "new_f1": new_f1, "new_nc_f1": new_nc})
            delta_f1 = sum(x["new_f1"] - x["base_f1"] for x in per_case) / max(1, len(per_case))
            delta_nc = sum(x["new_nc_f1"] - x["base_nc_f1"] for x in per_case) / max(1, len(per_case))
            noncore_op = any(op.to_herb not in core["40"] for op in skill.ops if op.to_herb)
            accepted = delta_f1 > 0 and delta_nc >= 0 and (not noncore_op or delta_nc > 0)
            reason = "accepted_fold_oos" if accepted else ("nonpositive_f1_gain" if delta_f1 <= 0 else "nonpositive_noncore_gain")
            skill.op_stats = passing_stats
            skill.oos_support = sum(int(x.get("applied", 0)) for x in op_stats)
            skill.oos_f1_delta = delta_f1
            skill.oos_nc_f1_delta = delta_nc
            skill.oos_objective_delta = 0.5 * delta_f1 + 0.5 * delta_nc
            skill.weight = _skill_weight(skill, op_stats)
            proposal_evidence.append({"raw_proposal": raw, "accepted": accepted, "reason": reason, "cue": cue.cue,
                "skill": skill.to_dict(), "candidate_skill": unpruned_skill, "oos_op_stats": op_stats, "oos_case_evidence": per_case,
                "pruned_ops_count": pruned, "noncore_op_present": noncore_op})
    return {
        "fold": fold.to_dict(), "fit_n": len(fold.fit), "heldout_n": len(fold.heldout),
        "tier_a": profile.to_dict(), "fit_rates": fit_rates, "backbone_weight_calibration": weight_audit,
        "cues": [cue.to_dict() for cue in cues], "cue_count": len(cues),
        "tier_a_summary_response": a_result, "proposal_responses": responses,
        "proposal_batches": len(responses), "proposal_batches_parsed": parsed_count,
        "proposal_total": sum(len(x.get("data", {}).get("proposals", []))
                               for x in responses if isinstance(x.get("data", {}).get("proposals"), list)),
        "valid_grounded_proposals": valid_count, "proposal_evidence": proposal_evidence,
        "oos_rows": oos_rows,
    }


def _skill_weight(skill: TierBSkill, stats: Sequence[Mapping[str, Any]]) -> float:
    weights = []
    for op, stat in zip(skill.ops, stats):
        if op.op == "ADD":
            cond = float(stat.get("cond_p", 0.0)); lift = float(stat.get("lift", 0.0))
        elif op.op == "REPLACE":
            cond = float(stat.get("add_cond_p", 0.0)); lift = float(stat.get("add_lift", 0.0))
        else:
            cond = float(stat.get("fp_rate", 0.0)); lift = max(1.0, cond / max(0.01, float(stat.get("base_rate", 0.0))))
        weights.append(max(0.0, cond * math.log(max(1e-9, lift))))
    return sum(weights) / max(1, len(weights))


def _skill_to_dict(skill: TierBSkill) -> dict[str, Any]:
    return {
        "skill_id": skill.skill_id,
        "trigger": {"logic": skill.logic, "clauses": list(skill.clauses)},
        "rationale": {"syndrome": list(skill.syndrome), "treatment": list(skill.treatment),
                      "explanation": skill.explanation},
        "base_formula": list(skill.base_formula), "ops": [op.to_dict() for op in skill.ops],
        "op_stats": list(skill.op_stats), "oos_support": skill.oos_support,
        "oos_f1_delta": skill.oos_f1_delta, "oos_nc_f1_delta": skill.oos_nc_f1_delta,
        "oos_objective_delta": skill.oos_objective_delta, "source_folds": list(skill.source_folds),
        "source_case_ids": list(skill.source_case_ids), "pruned_ops_count": skill.pruned_ops_count,
        "weight": skill.weight,
    }


def _aggregate_candidates(fold_results: Sequence[Mapping[str, Any]], synonyms: TriggerSynonymTable,
                          normalizer: HerbNormalizer, core: Mapping[str, set[str]]) -> tuple[list[TierBSkill], list[dict[str, Any]], dict[str, Any]]:
    grouped_events: dict[str, dict[int, Mapping[str, Any]]] = defaultdict(dict)
    fold_by_idx = {int(x["fold"]["index"]): x for x in fold_results}
    for result in fold_results:
        idx = int(result["fold"]["index"])
        for event in result["proposal_evidence"]:
            raw_skill = event.get("candidate_skill") or event.get("skill")
            if not isinstance(raw_skill, Mapping):
                continue
            skill = _skill_from_dict(raw_skill)
            if not skill.ops:
                continue
            identity = skill_identity(skill.logic, skill.clauses, skill.ops, synonyms)
            if idx not in grouped_events[identity]:
                grouped_events[identity][idx] = event
            else:
                # Duplicate proposals within one fold share the same held-out evidence and
                # must never multiply support; preserve unique cited fit sources only.
                existing = dict(grouped_events[identity][idx])
                target_skill = dict(existing.get("candidate_skill") or existing.get("skill") or {})
                prior_sources = list(target_skill.get("source_case_ids") or [])
                prior_sources.extend((event.get("candidate_skill") or event.get("skill") or {}).get("source_case_ids", []))
                target_skill["source_case_ids"] = sorted(set(map(str, prior_sources)))
                existing["candidate_skill"] = target_skill
                grouped_events[identity][idx] = existing
    groups = {identity: sorted(values.items()) for identity, values in grouped_events.items()}
    aggregated: list[TierBSkill] = []
    rejections: list[dict[str, Any]] = []
    candidate_rows: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for identity, entries in sorted(groups.items()):
        first = _skill_from_dict(entries[0][1].get("candidate_skill") or entries[0][1]["skill"])
        source_folds = sorted({idx for idx, _ in entries})
        source_ids = sorted({cid for _, event in entries
                             for cid in (event.get("candidate_skill") or event.get("skill", {})).get("source_case_ids", [])})
        if len({tuple(op.canonical_key() for op in _skill_from_dict(e.get("candidate_skill") or e["skill"]).ops) for _, e in entries}) != 1:
            rejections.append({"identity": identity, "reason": "operation_identity_conflict"})
            continue
        pooled_stats: list[dict[str, Any]] = []
        for op_i, op in enumerate(first.ops):
            stats = [e.get("oos_op_stats", [])[op_i] for _, e in entries if len(e.get("oos_op_stats", [])) > op_i]
            n = sum(int(s.get("applied", 0)) for s in stats)
            hits = sum(int(s.get("hits", 0)) for s in stats)
            if op.op == "ADD":
                prior = sum(float(s.get("base_rate", 0.0)) * int(s.get("applied", 0)) for s in stats) / max(1, n)
                cond = (hits + 3.0 * prior) / (n + 3.0) if n + 3 else 0.0
                lift = cond / prior if prior else 0.0
                passed = n >= 4 and cond >= 0.25 and lift >= 1.35
                pooled_stats.append({"op": op.op, "from_herb": "", "to_herb": op.to_herb, "applied": n, "hits": hits,
                    "base_rate": prior, "cond_p": cond, "lift": lift, "passed": passed})
            elif op.op == "SUPPRESS":
                prior = sum(float(s.get("base_rate", 0.0)) * int(s.get("applied", 0)) for s in stats) / max(1, n)
                fp = (hits + 3.0 * prior) / (n + 3.0) if n + 3 else 0.0
                pooled_stats.append({"op": op.op, "from_herb": op.from_herb, "to_herb": "", "applied": n, "hits": hits,
                    "base_rate": prior, "fp_rate": fp, "passed": n >= 3 and fp >= 0.80})
            else:
                fp_prior = sum(float(s.get("fp_base_rate", 0.0)) * int(s.get("applied", 0)) for s in stats) / max(1, n)
                add_prior = sum(float(s.get("add_base_rate", 0.0)) * int(s.get("applied", 0)) for s in stats) / max(1, n)
                fp = (hits + 3.0 * fp_prior) / (n + 3.0) if n + 3 else 0.0
                add_hits = sum(int(s.get("add_hits", 0)) for s in stats)
                cond = (add_hits + 3.0 * add_prior) / (n + 3.0) if n + 3 else 0.0
                lift = cond / add_prior if add_prior else 0.0
                pooled_stats.append({"op": op.op, "from_herb": op.from_herb, "to_herb": op.to_herb,
                    "applied": n, "hits": hits, "fp_base_rate": fp_prior, "fp_rate": fp,
                    "add_base_rate": add_prior, "add_cond_p": cond, "add_lift": lift,
                    "passed": n >= 3 and fp >= 0.75 and lift >= 1.30})
        passing, passing_stats, newly_pruned = prune_passing_ops(first.ops, pooled_stats)
        pruned = newly_pruned + sum(int(e.get("pruned_ops_count", 0)) for _, e in entries)
        first.ops = passing
        first.pruned_ops_count = pruned
        first.source_folds = source_folds
        first.source_case_ids = source_ids
        first.op_stats = passing_stats
        first.skill_id = skill_identity(first.logic, first.clauses, first.ops, synonyms) if passing else identity
        if not passing:
            rejections.append({"identity": identity, "reason": "all_ops_failed_pooled_oos_threshold", "op_stats": pooled_stats,
                               "source_folds": source_folds, "pruned_ops_count": pruned})
            continue
        selected_fold_rows: list[tuple[int, dict[str, Any]]] = []
        for fold_idx in source_folds:
            for row in fold_by_idx[fold_idx]["oos_rows"]:
                selected_fold_rows.append((fold_idx, row))
        case_evidence = []
        for fold_idx, row in selected_fold_rows:
            fold_profile = _profile_from_dict(fold_by_idx[fold_idx]["tier_a"])
            triggered = trigger_matches(first, row["text"], synonyms)
            changed, _, _ = apply_skills_v3(row["d0_herbs"], tier_a=fold_profile,
                tier_b=[first] if triggered else [], include_a=True, include_b=True, normalizer=normalizer)
            base_f1, base_nc = case_scores(row["base_herbs"], row["gold"], core["40"])
            new_f1, new_nc = case_scores(changed, row["gold"], core["40"])
            case_evidence.append({"case_id": row["case_id"], "fold": fold_idx, "triggered": triggered,
                "base_f1": base_f1, "base_nc_f1": base_nc, "new_f1": new_f1, "new_nc_f1": new_nc})
        delta_f1 = sum(e["new_f1"] - e["base_f1"] for e in case_evidence) / max(1, len(case_evidence))
        delta_nc = sum(e["new_nc_f1"] - e["base_nc_f1"] for e in case_evidence) / max(1, len(case_evidence))
        noncore_op = any(op.to_herb and op.to_herb not in core["40"] for op in first.ops)
        if not (delta_f1 > 0 and delta_nc >= 0 and (not noncore_op or delta_nc > 0)):
            rejections.append({"identity": identity, "reason": "nonpositive_pooled_oos_gain", "source_folds": source_folds,
                               "delta_f1": delta_f1, "delta_nc_f1": delta_nc, "oos_support": len(case_evidence),
                               "op_stats": pooled_stats, "pruned_ops_count": pruned})
            continue
        first.oos_support = sum(bool(e["triggered"]) for e in case_evidence)
        first.oos_f1_delta = delta_f1
        first.oos_nc_f1_delta = delta_nc
        first.oos_objective_delta = 0.5 * delta_f1 + 0.5 * delta_nc
        first.weight = _skill_weight(first, passing_stats)
        aggregated.append(first)
        candidate_rows[first.skill_id] = [(fold_idx, row) for fold_idx, row in selected_fold_rows]
        # Keep full independent fold evidence with case IDs only in the private run directory.
        rejections.append({"identity": identity, "reason": "pooled_oos_candidate_passed", "source_folds": source_folds,
                           "delta_f1": delta_f1, "delta_nc_f1": delta_nc, "oos_support": len(case_evidence),
                           "case_evidence": case_evidence, "op_stats": pooled_stats, "pruned_ops_count": pruned})
    return aggregated, rejections, {k: v for k, v in candidate_rows.items()}


def _skill_from_dict(raw: Mapping[str, Any]) -> TierBSkill:
    trigger = raw.get("trigger", {}) if isinstance(raw.get("trigger"), Mapping) else {}
    rationale = raw.get("rationale", {}) if isinstance(raw.get("rationale"), Mapping) else {}
    return TierBSkill(
        skill_id=str(raw.get("skill_id", "")), logic=str(trigger.get("logic", "all_of")),
        clauses=[str(x) for x in (trigger.get("clauses") or [])],
        syndrome=[str(x) for x in (rationale.get("syndrome") or [])],
        treatment=[str(x) for x in (rationale.get("treatment") or [])],
        base_formula=[str(x) for x in (raw.get("base_formula") or [])],
        explanation=str(rationale.get("explanation", "")),
        ops=[SkillOp.from_dict(x) for x in (raw.get("ops") or [])],
        op_stats=list(raw.get("op_stats") or []), oos_support=int(raw.get("oos_support", 0)),
        oos_f1_delta=float(raw.get("oos_f1_delta", 0.0)), oos_nc_f1_delta=float(raw.get("oos_nc_f1_delta", 0.0)),
        oos_objective_delta=float(raw.get("oos_objective_delta", 0.0)),
        source_folds=[int(x) for x in (raw.get("source_folds") or [])],
        source_case_ids=[str(x) for x in (raw.get("source_case_ids") or [])],
        pruned_ops_count=int(raw.get("pruned_ops_count", 0)), weight=float(raw.get("weight", 0.0)),
    )


def _profile_from_dict(raw: Mapping[str, Any]) -> TierAProfile:
    return TierAProfile(
        global_suppress=list(raw.get("global_suppress") or []), backbone=list(raw.get("backbone") or []),
        suppress_summary=[str(x) for x in (raw.get("suppress_summary") or [])],
        backbone_formula=[str(x) for x in (raw.get("backbone_formula") or [])],
        rationale=str(raw.get("rationale", "")), backbone_weight=float(raw.get("backbone_weight", 0.5)),
        calibration=dict(raw.get("calibration") or {}),
    )


def _greedy_select(candidates: Sequence[TierBSkill], fold_results: Sequence[Mapping[str, Any]],
                   candidate_rows: Mapping[str, Sequence[tuple[int, Mapping[str, Any]]]], normalizer: HerbNormalizer,
                   synonyms: TriggerSynonymTable, core: Mapping[str, set[str]]) -> tuple[list[TierBSkill], list[dict[str, Any]]]:
    rows_by_fold = {int(x["fold"]["index"]): x for x in fold_results}
    all_rows = [(int(fr["fold"]["index"]), row) for fr in fold_results for row in fr["oos_rows"]]
    baseline = {}
    for fold_idx, row in all_rows:
        baseline[(fold_idx, row["case_id"])] = row

    def score(skills: Sequence[TierBSkill]) -> tuple[float, dict[str, Any]]:
        sums = {"f1": 0.0, "nc": 0.0}; n = 0
        for fold_idx, row in all_rows:
            active = []
            for skill in skills:
                if fold_idx in skill.source_folds and trigger_matches(skill, row["text"], synonyms):
                    active.append(skill)
            profile = _profile_from_dict(rows_by_fold[fold_idx]["tier_a"])
            herbs, _, _ = apply_skills_v3(row["d0_herbs"], tier_a=profile, tier_b=active,
                                           include_a=True, include_b=True, normalizer=normalizer)
            f1, nc = case_scores(herbs, row["gold"], core["40"])
            sums["f1"] += f1; sums["nc"] += nc; n += 1
        f1 = sums["f1"] / max(1, n); nc = sums["nc"] / max(1, n)
        return 0.5 * f1 + 0.5 * nc, {"n_cases": n, "f1": f1, "nc_f1": nc}

    selected: list[TierBSkill] = []
    steps: list[dict[str, Any]] = []
    current, metrics = score(selected)
    remaining = list(candidates)
    while remaining:
        trials = []
        for candidate in remaining:
            objective, m = score([*selected, candidate])
            trials.append((objective, candidate.skill_id, candidate, m))
        objective, _, best, m = min(trials, key=lambda x: (-x[0], x[1]))
        gain = objective - current
        if gain <= 1e-12:
            steps.append({"step": len(steps) + 1, "skill_id": best.skill_id, "accepted": False,
                          "reason": "nonpositive_oos_marginal", "objective_before": current,
                          "objective_after": objective, "marginal_gain": gain, "metrics_after": m})
            remaining.remove(best)
            continue
        selected.append(best)
        remaining.remove(best)
        steps.append({"step": len(steps) + 1, "skill_id": best.skill_id, "accepted": True,
                      "reason": "strict_oos_objective_increase", "objective_before": current,
                      "objective_after": objective, "marginal_gain": gain, "metrics_after": m,
                      "source_folds": best.source_folds, "oos_support": best.oos_support})
        current = objective
    return selected, steps


def _load_v2_predictions(val_ids: Sequence[str]) -> dict[str, dict[str, Prediction]]:
    base = ROOT / "runs/diffskill_pilot_v2/preds"
    out = {}
    for tier in ("wilson", "point_est"):
        for arm, name in (("llm", "diffskill"), ("prog", "diffskill_programmatic"), ("proto", "diffskill_proto")):
            label = f"v2_{tier}_{arm}"
            out[label] = v2._load_prediction_map(base / tier / f"{name}_val.jsonl", val_ids, label)
    return out


def _map_metrics(cases: Sequence[CaseInput], preds: Mapping[str, Prediction], golds: Mapping[str, CaseGold],
                 core: Mapping[str, set[str]], active_vocab: int) -> dict[str, Any]:
    return v2._case_metrics(cases, preds, golds, dict(core), active_vocab)


def _metric_rows(metrics: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    return dict(metrics["per_case"])


def _judge_arm(client: Any, arm: str, cases: Sequence[CaseInput], preds: Mapping[str, Prediction],
               golds: Mapping[str, CaseGold]) -> dict[str, Any]:
    path = JUDGE_DIR / f"{arm}.json"
    input_digest = hashlib.sha256(json.dumps([
        [c.case_id, preds[c.case_id].syndrome, preds[c.case_id].treatment,
         list(golds[c.case_id].syndrome), list(golds[c.case_id].treatment)] for c in cases
    ], ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if set(stored.get("per_case", {})) == {c.case_id for c in cases} and stored.get("input_sha256") == input_digest:
            return stored
    judge = LLMRationaleJudge(client, task_prefix=f"v3_{arm}_rationale_judge")
    per_case: dict[str, Any] = {}
    def one(case: CaseInput):
        pred, gold = preds[case.case_id], golds[case.case_id]
        return case.case_id, {
            "syndrome": judge.judge(case.case_id, "syndrome", pred.syndrome, gold.syndrome),
            "treatment": judge.judge(case.case_id, "treatment", pred.treatment, gold.treatment),
        }
    with ThreadPoolExecutor(max_workers=6) as pool:
        for cid, result in pool.map(one, cases):
            per_case[cid] = result
    summary = _judge_summary_v3(per_case, preds, golds, cases)
    result = {"arm": arm, "input_sha256": input_digest, "per_case": per_case, "summary": summary}
    _json_write(path, result)
    return result


def _judge_summary_v3(per_case: Mapping[str, Mapping[str, Any]], preds: Mapping[str, Prediction],
                      golds: Mapping[str, CaseGold], cases: Sequence[CaseInput]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in ("syndrome", "treatment"):
        eligible = [cid for cid in (c.case_id for c in cases)
                    if preds[cid].__getattribute__(field) and golds[cid].__getattribute__(field)]
        rows = [per_case[cid][field] for cid in eligible]
        out[field] = {
            "n": len(cases), "n_evaluable": len(rows),
            "empty_pred": sum(not preds[c.case_id].__getattribute__(field) for c in cases),
            "empty_gold": sum(not golds[c.case_id].__getattribute__(field) for c in cases),
            "equiv_rate": (sum(bool(x.get("equivalent")) for x in rows) / len(rows)) if rows else None,
            "mean_score": (sum(float(x.get("score", 0.0) or 0.0) for x in rows) / len(rows)) if rows else None,
            "ok_rate": (sum(bool(x.get("ok", True)) for x in rows) / len(rows)) if rows else None,
        }
    return out


def _run_arm(arm: str, val_cases: Sequence[CaseInput], d0: Mapping[str, Prediction],
             tier_a: TierAProfile, tier_b: Sequence[TierBSkill], synonyms: TriggerSynonymTable,
             normalizer: HerbNormalizer, client: Any, prototypes: Mapping[str, Sequence[Mapping[str, Any]]],
             prototype_selector: Any | None = None) -> dict[str, Prediction]:
    path = PRED_DIR / f"{arm}_val.jsonl"
    if path.is_file():
        rows = [Prediction.from_dict(x) for x in v2._read_jsonl(path)]
        result = {x.case_id: x for x in rows}
        if set(result) != {c.case_id for c in val_cases}:
            raise ValueError(f"Saved v3 arm has wrong coverage: {arm}")
        if arm in {"v3_full_llm", "v3_full_proto"}:
            changed = False
            for pred in rows:
                if not pred.raw_response:
                    continue
                try:
                    raw = json.loads(pred.raw_response)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(raw, Mapping):
                    continue
                syndrome = normalize_terms(raw.get("syndrome"))
                treatment = normalize_terms(raw.get("treatment"))
                formula = normalize_terms(raw.get("formula"))
                if (pred.syndrome, pred.treatment, pred.formula) != (syndrome, treatment, formula):
                    pred.syndrome, pred.treatment, pred.formula = syndrome, treatment, formula
                    changed = True
            if changed:
                _jsonl_write(path, [result[c.case_id].to_dict() for c in val_cases])
        return result
    if arm == "zero_shot_llm":
        result = dict(d0)
    else:
        a_on = arm in {"v3_tierA_only_prog", "v3_full_prog", "v3_full_llm", "v3_full_proto"}
        b_on = arm in {"v3_tierB_only_prog", "v3_full_prog", "v3_full_llm", "v3_full_proto"}
        llm_on = arm in {"v3_full_llm", "v3_full_proto"}
        agent = V3Agent(client, d0_cache=d0, tier_a=tier_a, tier_b=tier_b, synonyms=synonyms,
                        normalizer=normalizer, include_a=a_on, include_b=b_on,
                        llm_apply=llm_on, prototypes=prototypes, prototype_selector=prototype_selector,
                        fallback_on_error=True)
        if arm.endswith("proto"):
            agent.name = arm
        def predict(case: CaseInput):
            return agent.predict(case, MemoryState())
        with ThreadPoolExecutor(max_workers=6) as pool:
            result = {pred.case_id: pred for pred in pool.map(predict, val_cases)}
        if len(result) != len(val_cases):
            raise ValueError(f"Prediction coverage mismatch: {arm}")
        _json_write(OUT / "metadata" / f"{arm}_execution.json", {
            "arm": arm, "n": len(result), "llm_apply": llm_on,
            "fallback_count": int(agent.fallback_count), "apply_truncated": int(agent.apply_truncated),
            "apply_retried": int(agent.apply_retried),
            "triggered_cases": sum(bool(p.meta.get("triggered_skill_ids")) for p in result.values()),
            "llm_calls_requested": len(result) if llm_on else 0,
        })
    _jsonl_write(path, [result[c.case_id].to_dict() for c in val_cases])
    return result


def _verified_op_adoption(preds: Mapping[str, Prediction], d0: Mapping[str, Prediction], skills: Sequence[TierBSkill],
                          tier_a: TierAProfile, synonyms: TriggerSynonymTable) -> dict[str, Any]:
    num = Counter(); den = Counter(); possible = Counter(); readded = Counter()
    skill_map = {s.skill_id: s for s in skills}
    for cid, pred in preds.items():
        base = set(pred.meta.get("d_skill_herbs") or [])
        raw0 = set(d0[cid].herbs)
        triggered = [skill_map[sid] for sid in pred.meta.get("triggered_skill_ids", []) if sid in skill_map]
        final = set(pred.herbs if pred.ok else [])
        log = pred.meta.get("applied_ops_programmatic") or []
        executed_keys = {
            (str(item.get("tier", "")), str(item.get("op", "")).upper(),
             str(item.get("from_herb", "")), str(item.get("to_herb", "")))
            for item in log if isinstance(item, Mapping) and item.get("executed") is True
        }
        for skill in triggered:
            for op in skill.ops:
                key = (skill.skill_id, op.op, op.from_herb, op.to_herb)
                if key not in executed_keys:
                    continue
                if op.op == "ADD":
                    executable = op.to_herb not in raw0 and op.to_herb in base
                    adopted = op.to_herb in final and not bool(pred.meta.get("fallback_to_d_skill"))
                elif op.op == "SUPPRESS":
                    executable = op.from_herb in raw0 and op.from_herb not in base
                    adopted = op.from_herb not in final and not bool(pred.meta.get("fallback_to_d_skill"))
                else:
                    executable = op.from_herb in raw0 and op.from_herb not in base and op.to_herb in base
                    adopted = op.from_herb not in final and op.to_herb in final and not bool(pred.meta.get("fallback_to_d_skill"))
                if executable:
                    den[op.op] += 1
                    num[op.op] += int(adopted)
        a_suppressed = {str(x["herb"]) for x in tier_a.global_suppress if x.get("herb")}
        readded.update(final & a_suppressed)
        possible.update(a_suppressed & raw0)
    return {kind: {"numerator": int(num[kind]), "denominator": int(den[kind]),
                   "rate": (num[kind] / den[kind]) if den[kind] else None}
            for kind in ("ADD", "SUPPRESS", "REPLACE")} | {
            "a_suppress_readd": {"numerator": int(sum(readded.values())), "denominator": int(sum(possible.values())),
                                 "rate": sum(readded.values()) / sum(possible.values()) if sum(possible.values()) else None}}


def _paired_statistics(metric_data: Mapping[str, Mapping[str, Any]], val_cases: Sequence[CaseInput],
                       compare_names: Sequence[str], test_arms: Sequence[str] | None = None) -> dict[str, Any]:
    group_map = {c.case_id: c.text_key for c in val_cases}
    ids = [c.case_id for c in val_cases]
    metric_names = ["f1@15", "nc_f1@15_40"]
    results: dict[str, Any] = {}
    pvals_by_metric = {m: {} for m in metric_names}
    for arm in (test_arms or list(metric_data)):
        metrics = metric_data[arm]
        results[arm] = {}
        for comparator in compare_names:
            if comparator not in metric_data:
                continue
            results[arm][comparator] = {}
            for metric in metric_names:
                left = {cid: float(metrics["per_case"][cid][metric]) for cid in ids}
                right = {cid: float(metric_data[comparator]["per_case"][cid][metric]) for cid in ids}
                test = cluster_paired_bootstrap(left, right, group_map, n_boot=5000, seed=42)
                results[arm][comparator][metric] = test
                pvals_by_metric[metric][f"{arm} - {comparator}"] = float(test["p_value"])
    holm = {metric: holm_bonferroni(vals) for metric, vals in pvals_by_metric.items()}
    for arm, comp in results.items():
        for comparator, metric_map in comp.items():
            for metric, test in metric_map.items():
                test["p_holm"] = holm[metric][f"{arm} - {comparator}"]
    return {"results": results, "holm_family_n": {k: len(v) for k, v in pvals_by_metric.items()},
            "n_boot": 5000, "seed": 42, "family_metrics": list(pvals_by_metric)}


def _factorial_stats(metric_data: Mapping[str, Mapping[str, Any]], val_cases: Sequence[CaseInput]) -> dict[str, Any]:
    ids = [c.case_id for c in val_cases]; group = {c.case_id: c.text_key for c in val_cases}
    contrasts = {
        "A_minus_d0": ("v3_tierA_only_prog", "zero_shot_llm"),
        "B_minus_d0": ("v3_tierB_only_prog", "zero_shot_llm"),
        "full_minus_A": ("v3_full_prog", "v3_tierA_only_prog"),
        "full_minus_B": ("v3_full_prog", "v3_tierB_only_prog"),
    }
    out: dict[str, Any] = {}
    p_by_metric: dict[str, dict[str, float]] = defaultdict(dict)
    for metric in ("f1@15", "nc_f1@15_40"):
        for name, (left_arm, right_arm) in contrasts.items():
            left = {cid: float(metric_data[left_arm]["per_case"][cid][metric]) for cid in ids}
            right = {cid: float(metric_data[right_arm]["per_case"][cid][metric]) for cid in ids}
            test = cluster_paired_bootstrap(left, right, group, n_boot=5000, seed=42)
            out[f"{name}:{metric}"] = test
            p_by_metric[metric][name] = float(test["p_value"])
        vals = {arm: {cid: float(metric_data[arm]["per_case"][cid][metric]) for cid in ids}
                for arm in ("zero_shot_llm", "v3_tierA_only_prog", "v3_tierB_only_prog", "v3_full_prog")}
        interact_left = {cid: vals["v3_full_prog"][cid] + vals["zero_shot_llm"][cid] for cid in ids}
        interact_right = {cid: vals["v3_tierA_only_prog"][cid] + vals["v3_tierB_only_prog"][cid] for cid in ids}
        test = cluster_paired_bootstrap(interact_left, interact_right, group, n_boot=5000, seed=42)
        out[f"interaction_full_minus_A_minus_B_plus_d0:{metric}"] = test
        p_by_metric[metric]["interaction"] = float(test["p_value"])
    holm = {metric: holm_bonferroni(vals) for metric, vals in p_by_metric.items()}
    for key, test in out.items():
        metric = key.split(":", 1)[1]
        name = "interaction" if key.startswith("interaction") else key.split(":", 1)[0]
        test["p_holm"] = holm[metric][name]
    return {"contrasts": out, "holm_family_n": {k: len(v) for k, v in p_by_metric.items()}, "n_boot": 5000, "seed": 42}


def _ops_by_final_output(preds: Mapping[str, Prediction], d0: Mapping[str, Prediction], skills: Sequence[TierBSkill],
                         synonyms: TriggerSynonymTable) -> dict[str, Any]:
    # Adoption is audited from exact final herbs, never from model self-reported applied_ops.
    return _verified_op_adoption(preds, d0, skills, TierAProfile(), synonyms)


def _trigger_stats(preds: Mapping[str, Prediction], skills: Sequence[TierBSkill]) -> dict[str, Any]:
    counts = [len(p.meta.get("triggered_skill_ids") or []) for p in preds.values()]
    hist = Counter(map(int, counts))
    return {"n": len(counts), "triggered_cases": sum(x > 0 for x in counts),
            "coverage": sum(x > 0 for x in counts) / max(1, len(counts)),
            "mean": sum(counts) / max(1, len(counts)),
            "median": sorted(counts)[len(counts) // 2] if counts else 0,
            "max": max(counts, default=0), "histogram": {str(k): v for k, v in sorted(hist.items())},
            "active_skill_count": len(skills)}


def _strata_metrics(cases: Sequence[CaseInput], preds_by_arm: Mapping[str, Mapping[str, Prediction]],
                    d0: Mapping[str, Prediction], golds: Mapping[str, CaseGold],
                    core: Mapping[str, set[str]]) -> dict[str, Any]:
    strata: dict[str, Any] = {}
    from rskill.metrics import noncore_metrics_at_k
    trigger_map = preds_by_arm["v3_full_prog"]
    subsets = (("triggered", [c for c in cases if trigger_map[c.case_id].meta.get("triggered_skill_ids")]),
               ("not_triggered", [c for c in cases if not trigger_map[c.case_id].meta.get("triggered_skill_ids")]))
    for label, subset in subsets:
        for arm in ("v3_tierB_only_prog", "v3_full_prog", "v3_full_llm", "v3_full_proto"):
            if not subset:
                strata[f"{arm}:{label}"] = {"arm": arm, "stratum": label, "n": 0,
                    "d0_nc_f1": None, "arm_nc_f1": None, "delta": None}
                continue
            vals_d0 = []; vals_arm = []
            for case in subset:
                vals_d0.append(float(noncore_metrics_at_k(d0[case.case_id].herbs, golds[case.case_id].herbs,
                                                           core["40"], k=15)["f1"]))
                vals_arm.append(float(noncore_metrics_at_k(preds_by_arm[arm][case.case_id].herbs,
                                                            golds[case.case_id].herbs, core["40"], k=15)["f1"]))
            strata[f"{arm}:{label}"] = {"arm": arm, "stratum": label, "n": len(subset),
                "d0_nc_f1": sum(vals_d0) / len(vals_d0), "arm_nc_f1": sum(vals_arm) / len(vals_arm),
                "delta": sum(b - a for a, b in zip(vals_d0, vals_arm)) / len(vals_d0)}
    return strata


def _write_final_report(payload: Mapping[str, Any]) -> None:
    lines = [
        "# DiffSkill Pilot v3：108635 五折残差归纳与六臂评测",
        "",
        "## 结论摘要",
        "",
        f"- 条件技能经五折 fit/heldout OOS 归纳后，最终入库 **{payload['training']['selected_skill_count']}** 条；val B 触发覆盖率 **{payload['trigger']['coverage']:.1%}**（{payload['trigger']['triggered_cases']}/{payload['trigger']['n']}），说明可分别观察全局先验与条件规则。",
        f"- 六臂中全量程序臂 NC-F1@15（40%阈值）为 **{payload['arms']['v3_full_prog']['summary']['nc_f1@15_40']:.1%}**，d0 为 **{payload['arms']['zero_shot_llm']['summary']['nc_f1@15_40']:.1%}**；LLM 全量臂为 **{payload['arms']['v3_full_llm']['summary']['nc_f1@15_40']:.1%}**，原型臂为 **{payload['arms']['v3_full_proto']['summary']['nc_f1@15_40']:.1%}**。",
        "- 结果只代表医生 108635 的固定 100 例验证切片；五折 OOS 参与了训练库/权重的选择，因此不是独立外部验证。LLM 执行是提示词条件下的观察，不单独作因果归因。",
        "",
        "## 隔离与执行记录",
        "",
        f"- P1 train[:100]/val100：{payload['data_audit']['n_train']}/{payload['data_audit']['n_val']} 例；train 与 val 各 {payload['data_audit']['train_text_key_clusters']}/{payload['data_audit']['val_text_key_clusters']} 个 text_key 簇，互斥；d0 新调用 **0**。",
        f"- 五折 seed={payload['training']['fold_seed']}，各折 80/20；每折 Cue 数、有效提案及 OOS 候选见逐折表。GroupSplit 只使用 train/val 成员；原始 `gc_test_` 名称不参与冻结边界判定。Parquet 层按已批准的来源分区和稳定行号/ID过滤；底层压缩页可能被列式引擎扫描，报告不声称物理零读取。",
        f"- 端点固定 `{payload['endpoint']['endpoint_id']}` / `{payload['endpoint']['model']}`，`reasoning_effort=none`；HTTP 实际尝试 {payload['endpoint']['http_attempts']} 次，成功 {payload['endpoint']['http_successes']}，失败 {payload['endpoint']['http_failures']}；缓存响应行 {payload['endpoint']['cache_rows']}。未启用其他端点，magpie 调用 0。",
        f"- 最终快照 SHA-256：`{payload['training']['snapshot_sha256']}`。",
        "",
        "## 五折训练与候选审计",
        "",
        "| 折 | fit/heldout | 原子线索 | 提案批次 | 可解析批次 | 有效逐字提案 | OOS 候选通过 | 贪心入库 | A suppress 候选 | A backbone 候选 | 剪枝操作 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["training"]["folds"]:
        lines.append(f"| {row['fold']} | {row['fit_n']}/{row['heldout_n']} | {row['cue_count']} | {row['proposal_batches']} | {row['proposal_batches_parsed']} | {row['valid_grounded_proposals']} | {row['pooled_oos_candidates']} | {row['greedy_selected']} | {row['a_suppress_count']} | {row['a_backbone_count']} | {row['pruned_ops_count']} |")
    lines += ["", f"汇总：Tier A 全量重拟合含 {payload['training']['tier_a_suppress_count']} 个全局假阳性抑制候选、{payload['training']['tier_a_backbone_count']} 个底方候选；Tier B OOS 合并前剪枝 {payload['training']['pruned_ops_total']} 项、贪心入库 {payload['training']['selected_skill_count']} 条。训练 token 估计（Tier A/B 分开）为 {payload['training']['tier_a_tokens']}/{payload['training']['tier_b_tokens']}。", "",
             "### 最终接受技能（最多10条）", ""]
    for i, skill in enumerate(payload["training"]["accepted_skills"][:10], 1):
        ops = ", ".join(f"{op['op']}({op.get('from_herb') or ''}{'→' if op['op']=='REPLACE' else ''}{op.get('to_herb') or ''})" for op in skill["ops"])
        lines.append(f"{i}. **{skill['skill_id']}**：触发 `{skill['logic']}` {', '.join(skill['clauses'])}；证候：{'；'.join(skill['syndrome']) or 'NA'}；治法：{'；'.join(skill['treatment']) or 'NA'}；操作：{ops}；OOS support={skill['oos_support']}，ΔF1={skill['oos_f1_delta']:+.3f}，ΔNC-F1={skill['oos_nc_f1_delta']:+.3f}，净目标增益={skill['oos_objective_delta']:+.3f}，来源折={skill['source_folds']}，剪枝={skill['pruned_ops_count']}。解释：{skill['explanation']}")
    if not payload["training"]["accepted_skills"]:
        lines.append("本轮没有满足 pooled OOS 阈值及边际收益条件的 Tier B 技能。")
    lines += ["", "### 典型拒收提案（最多3条）", ""]
    for item in payload["training"]["rejected_examples"][:3]:
        raw = item.get("raw_proposal", {})
        trig = raw.get("trigger", {}) if isinstance(raw, Mapping) else {}
        ops = raw.get("ops", []) if isinstance(raw, Mapping) else []
        lines.append(f"- trigger={trig.get('logic', raw.get('logic', 'NA'))}:{trig.get('clauses', raw.get('clauses', []))}；ops={ops}；拒因：`{item.get('reason', 'NA')}`。")
    if not payload["training"]["rejected_examples"]:
        lines.append("无可列的拒收原文。")
    lines += ["", "## 六臂结果与基线", "", "| 方法 | P@5 | F1@15 | NC-P@15 | NC-R@15 | NC-F1@15 (40%) | NC-F1 (30%) | NC-F1 (50%) | NDCG@5 | Cov@5 | memory tokens | Judge 证候等价/分 | Judge 治法等价/分 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, data in payload["arms"].items():
        s = data["summary"]; j = data.get("judge", {})
        syn = j.get("syndrome", {}); trt = j.get("treatment", {})
        def pct(key): return "NA" if s.get(key) is None else f"{100*float(s[key]):.1f}%"
        syn_text = "NA" if not syn else f"{pct_j(syn.get('equiv_rate'))}/{float(syn.get('mean_score', 0)):.3f}"
        trt_text = "NA" if not trt else f"{pct_j(trt.get('equiv_rate'))}/{float(trt.get('mean_score', 0)):.3f}"
        lines.append(f"| {name} | {pct('p@5')} | {pct('f1@15')} | {pct('nc_p@15_40')} | {pct('nc_r@15_40')} | {pct('nc_f1@15_40')} | {pct('nc_f1@15_30')} | {pct('nc_f1@15_50')} | {pct('ndcg@5')} | {pct('cov@5')} | {data.get('memory_tokens', 'NA')} | {syn_text} | {trt_text} |")
    lines += ["", "### 固定基线与 v2 对照", "", "| 方法 | NC-F1@15 (40%) |", "|---|---:|"]
    for name, row in payload["comparators"].items():
        lines.append(f"| {name} | {row['summary']['nc_f1@15_40']:.1%} |")
    lines += ["", "### 配对 cluster bootstrap 与 Holm 校正", "",
              f"按 100 个独立 text_key 簇进行 paired cluster bootstrap，5000 次，seed=42。主族分别对 F1@15 与 NC-F1@15 (40%) 中每一 v3 臂相对 5 个 P1 基线和 6 个 v2 臂进行 Holm 校正；两族各 {payload['paired']['holm_family_n']['f1@15']} 项。差值方向为 v3/左项减比较项。", "",
              "| v3 臂 | 比较项 | Δ NC-F1@15 | 95% CI | p_holm |", "|---|---|---:|---:|---:|"]
    for arm, comp in payload["paired"]["results"].items():
        for comparator, metrics in comp.items():
            t = metrics["nc_f1@15_40"]
            lines.append(f"| {arm} | {comparator} | {t['diff']:+.3f} | [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] | {t['p_holm']:.4f} |")
    lines += ["", "### A/B 全因子对比", "", "| 对比 | Δ F1@15 (95% CI, p_holm) | Δ NC-F1@15 (95% CI, p_holm) |", "|---|---:|---:|"]
    factor = payload["factorial"]["contrasts"]
    for key, label in (("A_minus_d0", "A − d0"), ("B_minus_d0", "B − d0"), ("full_minus_A", "Full − A"), ("full_minus_B", "Full − B"), ("interaction_full_minus_A_minus_B_plus_d0", "交互：Full − A − B + d0")):
        a = factor[f"{key}:f1@15"]; b = factor[f"{key}:nc_f1@15_40"]
        lines.append(f"| {label} | {a['diff']:+.3f} [{a['ci95'][0]:+.3f},{a['ci95'][1]:+.3f}], {a['p_holm']:.4f} | {b['diff']:+.3f} [{b['ci95'][0]:+.3f},{b['ci95'][1]:+.3f}], {b['p_holm']:.4f} |")
    lines += ["", "## 条件触发、执行忠实度与漂移", "", f"Full-program 触发覆盖 {payload['trigger']['coverage']:.1%}；每例触发技能数均值/中位数/最大值 {payload['trigger']['mean']:.2f}/{payload['trigger']['median']}/{payload['trigger']['max']}，分布 `{payload['trigger']['histogram']}`。无触发时 B-only 回退为 d0；含 A 的 full 臂仍执行 Tier A 全局组合。", "", "| 分层 | n | d0 NC-F1@15 | Full program NC-F1@15 | Δ |", "|---|---:|---:|---:|---:|"]
    for key, row in payload["strata"].items():
        d0_text = "NA" if row["d0_nc_f1"] is None else f"{row['d0_nc_f1']:.3f}"
        arm_text = "NA" if row["arm_nc_f1"] is None else f"{row['arm_nc_f1']:.3f}"
        delta_text = "NA" if row["delta"] is None else f"{row['delta']:+.3f}"
        lines.append(f"| {key} | {row['n']} | {d0_text} | {arm_text} | {delta_text} |")
    lines += ["", "| 执行臂 | ADD | SUPPRESS | REPLACE | A 抑制后被 LLM 加回 |", "|---|---:|---:|---:|---:|"]
    for arm in ("v3_full_prog", "v3_full_llm", "v3_full_proto"):
        rates = payload["op_adoption"][arm]
        def rate(k):
            x = rates[k]
            return "NA" if not x["denominator"] else f"{x['numerator']}/{x['denominator']} ({x['rate']:.1%})"
        readd = rates["a_suppress_readd"]
        lines.append(f"| {arm} | {rate('ADD')} | {rate('SUPPRESS')} | {rate('REPLACE')} | {readd['numerator']}/{readd['denominator']} |")
    lines += ["", "机会分母只计触发且程序化 d_skill 相对原始 d0 实际改变前15的操作：ADD 目标原先不在 d0 且进入 d_skill；SUPPRESS 来源在 d0 且从 d_skill 移除；REPLACE 来源在 d0 且被移除、目标进入 d_skill。采纳分子按最终预测 herbs 逐字核验，模型自报 applied_ops 不参与。A 抑制回添按最终输出是否重新出现已抑制药核验。", "",
              "## 证据限制与下一步", "", "v3 同时引入残差 cue 挖掘、严格五折归纳/逐操作 OOS 筛选和槽位式执行，因此与 v1/v2 的差异不能单独归因于任何一条修复或协议因素。五折训练集规模有限，触发词抽取是字符 n-gram 候选，不等于人工临床概念；OOS 折既用于阈值/权重校准也用于库选择，可能乐观，最终独立评估仅为固定 val100。LLM/proto 输出可能偏离 d_skill，失败时记录并回退；无操作执行机会的比率报告 NA。结果可回答在本切片是否出现稳定可触发技能、实际操作忠实度和相对基线差异，但不能外推至其他医生或冻结测试集。", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def pct_j(value: Any) -> str:
    return "NA" if value is None else f"{float(value) * 100:.1f}%"


def _write_final_report(payload: Mapping[str, Any]) -> None:
    """Render the final Chinese v3 report from saved summaries."""
    tr = payload["training"]
    d0 = payload["arms"]["zero_shot_llm"]["summary"]
    a = payload["arms"]["v3_tierA_only_prog"]["summary"]
    full = payload["arms"]["v3_full_prog"]["summary"]
    llm = payload["arms"]["v3_full_llm"]["summary"]
    proto = payload["arms"]["v3_full_proto"]["summary"]
    lines = [
        "# DiffSkill Pilot v3：108635 五折残差归纳与六臂评测", "",
        "## 三个核心结论", "",
        f"1. **能否归纳有效技能：** 五折归纳提出 {tr['proposal_total']} 条，{tr['valid_grounded_proposals_total']} 条通过结构、逐字来源与操作白名单核验；跨折 OOS 阈值及贪心筛选后保留 {tr['selected_skill_count']} 条 Tier B 技能。最终技能仅由其独立提出的折贡献 OOS 支持。",
        f"2. **能否在新例触发并忠实执行：** val100 上 B 触发 {payload['trigger']['triggered_cases']}/{payload['trigger']['n']}（{payload['trigger']['coverage']:.1%}）；程序臂可执行操作均按 d0→d_skill 真实编辑核验，LLM/原型臂按最终 herbs 核验，模型自报 applied_ops 未用于采纳率。",
        f"3. **能否接近或超过基线：** d0 NC-F1@15(40%)={d0['nc_f1@15_40']:.1%}，A-only={a['nc_f1@15_40']:.1%}，full-program={full['nc_f1@15_40']:.1%}，full-LLM={llm['nc_f1@15_40']:.1%}，full-proto={proto['nc_f1@15_40']:.1%}。最佳 A-only 仍低于 ExpeL@100 27.4% 与 kNN@100 30.6%；区间与 Holm 结果见配对表。",
        "",
        "## 数据隔离与实跑核验", "",
        f"- P1 train[:100]/val100 为 {payload['data_audit']['n_train']}/{payload['data_audit']['n_val']} 例；两侧 text_key 均为 {payload['data_audit']['train_text_key_clusters']}/{payload['data_audit']['val_text_key_clusters']} 个独立簇，互斥。复用训练 d0 100 例和验证 d0 100 例，新 d0 调用 0。val d0 文件的 ID 集合完整但源文件顺序不等于 P1 清单顺序；运行时按 case_id 对齐后按清单顺序输出。两侧 d0 JSONL 均未保存 text_key，因此按精确病例 ID 连接规范病例校验簇，未声称 d0 文件内含 text_key。",
        "- GroupSplit 只检查 train/val 成员关系；冻结 test 病例未加载或扫描。Parquet 按获批来源分区与稳定行号/ID过滤，列式引擎可能扫描共享压缩页，故不声称物理零读取。报告不含病案原文或来源病例 ID。",
        f"- 端点 `{payload['endpoint']['endpoint_id']}`，模型 `{payload['endpoint']['model']}`，reasoning_effort=none；HTTP 实际尝试 {payload['endpoint']['http_attempts']} 次，传输成功 {payload['endpoint']['http_successes']} 次、失败 {payload['endpoint']['http_failures']} 次；缓存响应 {payload['endpoint']['cache_rows']} 条，最终可解析 {payload['endpoint']['cache_ok']} 条；magpie 调用 0。7 次传输异常由同端点内重试处理。",
        "- 原型臂只用 train100 拟合 CPU TF-IDF-SVD（128 维、seed=42）；val 文本仅 transform 和检索训练原型。首轮 apply 原始响应将 syndrome/treatment/formula 返回为字符串，适配器最初只读数组；使用已落盘 raw_response 离线规范化字符串，没有重发 200 次 apply。修正字段后，两条 LLM 臂的 rationale Judge 以新输入摘要重新计算并缓存。",
        f"- 五折 seed=42，每折 80 fit/20 heldout；最终快照 SHA-256：`{tr['snapshot_sha256']}`。", "",
        "".join(chr(x) for x in [0x2d,0x20,0x6536,0x5c3e,0x5ba1,0x8ba1,0x53d1,0x73b0,0x20,0x70,0x6f,0x6f,0x6c,0x65,0x64,0x20,0x4f,0x4f,0x53,0x20,0x526a,0x679d,0x540e,0x64cd,0x4f5c,0x4e0e,0x7edf,0x8ba1,0x884c,0x672a,0x6309,0x539f,0x5e8f,0x6210,0x5bf9,0xff0c,0x5bfc,0x81f4,0x6761,0x4ef6,0x6280,0x80fd,0x6743,0x91cd,0x8bef,0x7b97,0x4e3a,0x20,0x30,0x3002,0x5df2,0x52a0,0x5165,0x914d,0x5bf9,0x526a,0x679d,0x903b,0x8f91,0x548c,0x5355,0x6d4b,0xff08,0x39,0x20,0x70,0x61,0x73,0x73,0x65,0x64,0xff09,0xff1b,0x65e7,0x5feb,0x7167,0x3001,0x6c47,0x603b,0x548c,0x6d3e,0x751f,0x9884,0x6d4b,0x5f52,0x6863,0x5728,0x20,0x76,0x33,0x20,0x72,0x75,0x6e,0x20,0x5b50,0x76ee,0x5f55,0xff0c,0x4ece,0x7f13,0x5b58,0x6298,0x7ed3,0x679c,0x91cd,0x5efa,0x3002,0x4e94,0x4e2a,0x6d3e,0x751f,0x9884,0x6d4b,0x20,0x4a,0x53,0x4f,0x4e,0x4c,0x20,0x4e0e,0x5f52,0x6863,0x9010,0x5b57,0x8282,0x76f8,0x540c,0xff0c,0x7a,0x65,0x72,0x6f,0x2d,0x73,0x68,0x6f,0x74,0x20,0x64,0x30,0x20,0x6587,0x4ef6,0x4fdd,0x7559,0x5e76,0x590d,0x7528,0xff0c,0x4a,0x75,0x64,0x67,0x65,0x20,0x8f93,0x5165,0x76f8,0x540c,0xff0c,0x48,0x54,0x54,0x50,0x20,0x603b,0x8ba1,0x4ecd,0x4e3a,0x20,0x35,0x39,0x39,0x20,0x6b21,0xff08,0x91cd,0x5efa,0x65b0,0x589e,0x20,0x30,0x20,0x6b21,0xff09,0xff1b,0x65b0,0x5feb,0x7167,0x4ec5,0x4fdd,0x7559,0x901a,0x8fc7,0x64cd,0x4f5c,0x53ca,0x5176,0x7edf,0x8ba1,0xff0c,0x52,0x45,0x50,0x4c,0x41,0x43,0x45,0x20,0x6743,0x91cd,0x4e3a,0x20,0x30,0x2e,0x30,0x38,0x35,0x38,0x30,0x38,0x3002]),
        "",
        "## 五折训练与候选诊断", "",
        "| 折 | fit/heldout | cue 数 | 提案数 | 可解析批次/批次 | 逐字与白名单有效 | 折内 OOS 接受 | pooled OOS 候选 | 贪心入库 | A 抑制/底方候选 | 截断/重试 | 剪枝操作 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in tr["folds"]:
        lines.append(f"| {row['fold']} | {row['fit_n']}/{row['heldout_n']} | {row['cue_count']} | {row['proposal_total']} | {row['proposal_batches_parsed']}/{row['proposal_batches']} | {row['valid_grounded_proposals']} | {row['fold_oos_accepted']} | {row['pooled_oos_candidates']} | {row['greedy_selected']} | {row['a_suppress_count']}/{row['a_backbone_count']} | {row['proposal_truncated']}/{row['proposal_retried']} | {row['pruned_ops_count']} |")
    lines.extend(["", "".join(chr(x) for x in [0x23,0x23,0x23,0x20,0x65b9,0x6cd5,0x3001,0x9608,0x503c,0x4e0e,0x516d,0x81c2,0x5b9a,0x4e49]), "".join(chr(x) for x in [0x2d,0x20,0x54,0x69,0x65,0x72,0x20,0x41,0x20,0x5168,0x5c40,0x6291,0x5236,0x5019,0x9009,0xff1a,0x74,0x72,0x61,0x69,0x6e,0x20,0x64,0x30,0x40,0x31,0x35,0x20,0x51fa,0x73b0,0x81f3,0x5c11,0x20,0x35,0x20,0x6b21,0x4e14,0x4ee5,0x20,0x3b1,0x3d,0x33,0x20,0x6536,0x7f29,0x7684,0x5047,0x9633,0x6027,0x7387,0x4e0d,0x4f4e,0x4e8e,0x20,0x30,0x2e,0x38,0x30,0xff1b,0x5e95,0x65b9,0x5019,0x9009,0x8981,0x6c42,0x771f,0x65b9,0x51fa,0x73b0,0x7387,0x81f3,0x5c11,0x20,0x34,0x30,0x25,0x20,0x4e14,0x20,0x64,0x30,0x20,0x6f0f,0x62a5,0x7387,0x81f3,0x5c11,0x20,0x34,0x30,0x25,0x3002,0x5e95,0x65b9,0x6743,0x91cd,0x53ea,0x7528,0x4e94,0x6298,0x20,0x4f,0x4f,0x53,0x20,0x7f51,0x683c,0x6821,0x51c6,0x3002]), "".join(chr(x) for x in [0x2d,0x20,0x54,0x69,0x65,0x72,0x20,0x42,0x20,0x6bcf,0x6298,0x4ec5,0x4ece,0x20,0x38,0x30,0x20,0x4e2a,0x20,0x66,0x69,0x74,0x20,0x75c5,0x4f8b,0x6316,0x6398,0x20,0x32,0x2013,0x35,0x20,0x5b57,0x539f,0x5b50,0x7ebf,0x7d22,0xff08,0x9891,0x6b21,0x20,0x36,0x2013,0x38,0x30,0x25,0xff09,0xff0c,0x5404,0x6298,0x53d6,0x9ad8,0x6b8b,0x5dee,0x7ebf,0x7d22,0x540e,0x7531,0x20,0x4c,0x4c,0x4d,0x20,0x41,0x62,0x64,0x75,0x63,0x74,0x6f,0x72,0x20,0x63d0,0x6848,0xff1b,0x6bcf,0x4e2a,0x20,0x68,0x65,0x6c,0x64,0x6f,0x75,0x74,0x20,0x6298,0x7684,0x6807,0x7b7e,0x53ea,0x7528,0x4e8e,0x5bf9,0x5e94,0x72ec,0x7acb,0x20,0x4f,0x4f,0x53,0x20,0x9a8c,0x8bc1,0x3002,0x64cd,0x4f5c,0x9608,0x503c,0x4e3a,0x20,0x41,0x44,0x44,0x20,0x73,0x75,0x70,0x70,0x6f,0x72,0x74,0x2265,0x34,0x3001,0x6536,0x7f29,0x20,0x63,0x6f,0x6e,0x64,0x5f,0x70,0x2265,0x30,0x2e,0x32,0x35,0x3001,0x6c,0x69,0x66,0x74,0x2265,0x31,0x2e,0x33,0x35,0xff1b,0x53,0x55,0x50,0x50,0x52,0x45,0x53,0x53,0x20,0x61,0x70,0x70,0x6c,0x69,0x65,0x64,0x2265,0x33,0x3001,0x6536,0x7f29,0x20,0x46,0x50,0x2265,0x30,0x2e,0x38,0x30,0xff1b,0x52,0x45,0x50,0x4c,0x41,0x43,0x45,0x20,0x61,0x70,0x70,0x6c,0x69,0x65,0x64,0x2265,0x33,0x3001,0x6536,0x7f29,0x20,0x46,0x50,0x2265,0x30,0x2e,0x37,0x35,0x20,0x4e14,0x20,0x41,0x44,0x44,0x20,0x6c,0x69,0x66,0x74,0x2265,0x31,0x2e,0x33,0x30,0x3002,0x8d2a,0x5fc3,0x4ec5,0x52a0,0x5165,0x20,0x4f,0x4f,0x53,0x20,0x46,0x31,0x40,0x31,0x35,0x20,0x4e25,0x683c,0x4e0a,0x5347,0x4e14,0x20,0x4e,0x43,0x2d,0x46,0x31,0x20,0x4e0d,0x4e0b,0x964d,0x7684,0x5019,0x9009,0xff08,0x542b,0x975e,0x6838,0x5fc3,0x64cd,0x4f5c,0x65f6,0x20,0x4e,0x43,0x2d,0x46,0x31,0x20,0x4e5f,0x987b,0x4e25,0x683c,0x4e0a,0x5347,0xff09,0xff0c,0x5e76,0x8981,0x6c42,0x76ee,0x6807,0x51fd,0x6570,0x20,0x30,0x2e,0x35,0xb7,0x46,0x31,0x2b,0x30,0x2e,0x35,0xb7,0x4e,0x43,0x2d,0x46,0x31,0x20,0x4e25,0x683c,0x63d0,0x9ad8,0x3002]), "".join(chr(x) for x in [0x2d,0x20,0x76,0x33,0x5f,0x74,0x69,0x65,0x72,0x41,0x5f,0x6f,0x6e,0x6c,0x79,0x5f,0x70,0x72,0x6f,0x67,0x20,0x53ea,0x5f00,0x20,0x41,0xff0c,0x76,0x33,0x5f,0x74,0x69,0x65,0x72,0x42,0x5f,0x6f,0x6e,0x6c,0x79,0x5f,0x70,0x72,0x6f,0x67,0x20,0x53ea,0x5f00,0x20,0x42,0xff1b,0x76,0x33,0x5f,0x66,0x75,0x6c,0x6c,0x5f,0x70,0x72,0x6f,0x67,0x20,0x5408,0x5e76,0x20,0x41,0x2f,0x42,0xff0c,0x4e09,0x8005,0x4ee5,0x53ca,0x590d,0x7528,0x7684,0x20,0x64,0x30,0x20,0x81c2,0x63a8,0x7406,0x548c,0x8bc4,0x6d4b,0x5747,0x65e0,0x65b0,0x20,0x4c,0x4c,0x4d,0x20,0x8c03,0x7528,0x3002,0x76,0x33,0x5f,0x66,0x75,0x6c,0x6c,0x5f,0x6c,0x6c,0x6d,0x20,0x4e0e,0x20,0x76,0x33,0x5f,0x66,0x75,0x6c,0x6c,0x5f,0x70,0x72,0x6f,0x74,0x6f,0x20,0x5404,0x6709,0x20,0x31,0x30,0x30,0x20,0x4f8b,0x20,0x4c,0x4c,0x4d,0x20,0x61,0x70,0x70,0x6c,0x79,0xff0c,0x5e76,0x5404,0x81ea,0x8fd0,0x884c,0x8bc1,0x5019,0x2f,0x6cbb,0x6cd5,0x20,0x4a,0x75,0x64,0x67,0x65,0xff1b,0x539f,0x578b,0x81c2,0x53ea,0x9644,0x8bad,0x7ec3,0x539f,0x578b,0x3002]), ""])
    lines.append("".join(chr(x) for x in [0x2d,0x20,0x9636,0x6bb5,0x8c03,0x7528,0x8bb0,0x8d26,0xff1a,0x8bad,0x7ec3,0x20,0x35,0x20,0x6b21,0x20,0x54,0x69,0x65,0x72,0x20,0x41,0x20,0x6458,0x8981,0x20,0x2b,0x20,0x33,0x35,0x20,0x6b21,0x63d0,0x6848,0x6279,0x6b21,0x3d,0x34,0x30,0x20,0x4e2a,0x20,0x63,0x68,0x61,0x74,0x5f,0x6a,0x73,0x6f,0x6e,0x20,0x8c03,0x7528,0xff1b,0x4e24,0x20,0x4c,0x4c,0x4d,0x20,0x61,0x70,0x70,0x6c,0x79,0x20,0x81c2,0x5404,0x20,0x31,0x30,0x30,0x20,0x6b21,0x3d,0x32,0x30,0x30,0xff1b,0x6bcf,0x4e2a,0x20,0x4a,0x75,0x64,0x67,0x65,0x20,0x81c2,0x5bf9,0x20,0x31,0x30,0x30,0x20,0x4f8b,0x5206,0x522b,0x5224,0x8bc1,0x5019,0x4e0e,0x6cbb,0x6cd5,0x3d,0x32,0x30,0x30,0x20,0x6b21,0xff0c,0x5408,0x8ba1,0x20,0x36,0x34,0x30,0x20,0x4e2a,0x20,0x63,0x68,0x61,0x74,0x5f,0x6a,0x73,0x6f,0x6e,0x20,0x8c03,0x7528,0x70b9,0x3002,0x5ba2,0x6237,0x7aef,0x7f13,0x5b58,0x53ca,0x4f20,0x8f93,0x91cd,0x8bd5,0x4f7f,0x5176,0x4e0d,0x540c,0x4e8e,0x20,0x48,0x54,0x54,0x50,0x20,0x7edf,0x8ba1,0xff1a,0x5b9e,0x9645,0x5c1d,0x8bd5,0x20,0x35,0x39,0x39,0x20,0x6b21,0xff0c,0x6210,0x529f,0x20,0x35,0x39,0x32,0x20,0x6b21,0x3001,0x5931,0x8d25,0x20,0x37,0x20,0x6b21,0xff0c,0x54cd,0x5e94,0x7f13,0x5b58,0x20,0x35,0x39,0x32,0x20,0x884c,0x3002]))
    lines += ["", f"合计：proposal 截断 {tr['proposal_truncated']} 次、精简重试 {tr['proposal_retried']} 次；最终保留技能的剪枝计数 {tr['pruned_ops_total']}。全量 Tier A 含 {tr['tier_a_suppress_count']} 个抑制候选和 {tr['tier_a_backbone_count']} 个底方候选。Tier A/B token 估计为 {tr['tier_a_tokens']}/{tr['tier_b_tokens']}。", "", "### 接受技能（最多10条）", ""]
    if not tr["accepted_skills"]:
        lines.append("没有候选同时满足 pooled OOS 操作阈值和边际收益要求。")
    for i, skill in enumerate(tr["accepted_skills"][:10], 1):
        trigger = skill.get("trigger", {})
        rationale = skill.get("rationale", {})
        lines.append(f"{i}. **{skill['skill_id']}**：trigger={trigger.get('logic', 'NA')}({', '.join(trigger.get('clauses', []))})；syndrome={'；'.join(rationale.get('syndrome', [])) or 'NA'}；treatment={'；'.join(rationale.get('treatment', [])) or 'NA'}；explanation={rationale.get('explanation') or 'NA'}。")
        stats_by_key = {(x.get("op"), x.get("from_herb", ""), x.get("to_herb", "")): x for x in skill.get("op_stats", [])}
        for op in skill["ops"]:
            stat = stats_by_key.get((op["op"], op.get("from_herb", ""), op.get("to_herb", "")), {})
            label = f"{op['op']}({op.get('from_herb') or ''}{'→' if op['op'] == 'REPLACE' else ''}{op.get('to_herb') or ''})"
            if op["op"] == "ADD":
                evidence = f"support={stat.get('applied', 0)}, cond_p={stat.get('cond_p', 0):.3f}, lift={stat.get('lift', 0):.3f}"
            elif op["op"] == "SUPPRESS":
                evidence = f"support={stat.get('applied', 0)}, shrunk_fp={stat.get('fp_rate', 0):.3f}"
            else:
                evidence = f"support={stat.get('applied', 0)}, shrunk_fp={stat.get('fp_rate', 0):.3f}, add_lift={stat.get('add_lift', 0):.3f}"
            lines.append(f"   - {label}；{evidence}；reason={op.get('reason') or 'NA'}。")
        lines.append(f"   - pooled OOS 触发病例数={skill['oos_support']}；ΔF1@15={skill['oos_f1_delta']:+.4f}；ΔNonCore_F1@15={skill['oos_nc_f1_delta']:+.4f}；net objective gain={skill['oos_objective_delta']:+.4f}；独立来源折={skill['source_folds']}；剪枝={skill['pruned_ops_count']}。")
    lines += ["", "### 典型拒收（最多3条；不含来源病例 ID）", ""]
    for item in tr["rejected_examples"][:3]:
        raw = item.get("raw_proposal", {})
        raw = raw if isinstance(raw, Mapping) else {}
        trigger = raw.get("trigger", {}) if isinstance(raw.get("trigger"), Mapping) else {}
        rationale = raw.get("rationale", {}) if isinstance(raw.get("rationale"), Mapping) else {}
        lines.append(f"- cue={raw.get('cue', 'NA')}；trigger={trigger.get('logic', raw.get('logic', 'NA'))}:{trigger.get('clauses', raw.get('clauses', []))}；rationale={rationale.get('explanation', 'NA')}；ops={raw.get('ops', [])}；拒因={item.get('reason', 'NA')}。")
    if not tr["rejected_examples"]:
        lines.append("没有可展示的拒收原提案。")
    lines += ["", "## 六臂及比较方法全指标", "", "| 方法 | P@5 | F1@15 | NC-P@15 | NC-R@15 | NC-F1(40%) | NC-F1(30%) | NC-F1(50%) | NDCG@5 | Cov@5 | memory tokens | Judge 证候等价/语义分 | Judge 治法等价/语义分 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    all_rows = {**payload["arms"], **payload["comparators"]}
    for name, row in all_rows.items():
        summary = row["summary"]
        judge = row.get("judge") or {}
        syndrome = judge.get("syndrome") or {}
        treatment = judge.get("treatment") or {}
        def pct(key):
            return "NA" if summary.get(key) is None else f"{float(summary[key]):.1%}"
        def jfmt(block):
            if not block:
                return "NA"
            if block.get("n_evaluable") == 0:
                return "NA(0/100)"
            eq = block.get("equiv_rate")
            score = block.get("mean_score")
            return "NA" if eq is None or score is None else f"{float(eq):.1%}/{float(score):.3f}"
        memory = row.get("memory_tokens")
        memory = "NA" if memory is None else f"{memory:.1f}" if isinstance(memory, float) else str(memory)
        lines.append(f"| {name} | {pct('p@5')} | {pct('f1@15')} | {pct('nc_p@15_40')} | {pct('nc_r@15_40')} | {pct('nc_f1@15_40')} | {pct('nc_f1@15_30')} | {pct('nc_f1@15_50')} | {pct('ndcg@5')} | {pct('cov@5')} | {memory} | {jfmt(syndrome)} | {jfmt(treatment)} |")
    lines += ["", "P1 参照 NC-F1@15/F1@15：zero_shot_llm 18.1%/32.7%，zero_shot_profile 12.2%/NA，ExpeL@100 27.4%/48.5%，case_rag_k5@100 29.3%/45.5%，kNN@100 30.6%/59.8%；ExpeL@500 NC-F1 33.4%、kNN@500 33.8%。表中指标按本次固定 val100 和相同计算口径重算。Judge 仅对 full LLM/proto 实跑；P1 baseline 使用既有白名单 Judge，程序臂与 d0 无新增 Judge，v2 未有同口径 Judge/记忆 token 字段处记 NA。", "", "## 配对 cluster bootstrap 与 Holm 校正", "", f"以 val100 的 100 个 text_key 簇为单位配对重采样，5000 次、seed=42。F1@15 与 NC-F1@15(40%) 分开校正；每族包含六个 v3 臂相对 5 个 step100 P1 基线和 6 个 v2 臂，共 {payload['paired']['holm_family_n']['f1@15']} 个检验。step500 仅作描述参照。差值方向为左侧 v3 臂减比较臂。", "", "| v3 臂 | 比较项 | ΔF1 | F1 95% CI | F1 p_holm | ΔNC-F1 | NC 95% CI | NC p_holm |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm, comparators in payload["paired"]["results"].items():
        for comparator, metrics in comparators.items():
            f1 = metrics["f1@15"]
            nc = metrics["nc_f1@15_40"]
            lines.append(f"| {arm} | {comparator} | {f1['diff']:+.3f} | [{f1['ci95'][0]:+.3f},{f1['ci95'][1]:+.3f}] | {f1['p_holm']:.4f} | {nc['diff']:+.3f} | [{nc['ci95'][0]:+.3f},{nc['ci95'][1]:+.3f}] | {nc['p_holm']:.4f} |")
    lines += ["", "## A/B 效应分解", "", "| 对比 | ΔF1 [95% CI], p_holm | ΔNC-F1 [95% CI], p_holm |", "|---|---:|---:|"]
    factor = payload["factorial"]["contrasts"]
    for key, label in (("A_minus_d0", "A − d0"), ("B_minus_d0", "B − d0"), ("full_minus_A", "Full − A"), ("full_minus_B", "Full − B"), ("interaction_full_minus_A_minus_B_plus_d0", "交互 Full − A − B + d0")):
        f1 = factor[f"{key}:f1@15"]
        nc = factor[f"{key}:nc_f1@15_40"]
        lines.append(f"| {label} | {f1['diff']:+.3f} [{f1['ci95'][0]:+.3f},{f1['ci95'][1]:+.3f}], {f1['p_holm']:.4f} | {nc['diff']:+.3f} [{nc['ci95'][0]:+.3f},{nc['ci95'][1]:+.3f}], {nc['p_holm']:.4f} |")
    lines += ["", "## 触发、分层增量与操作忠实度", "", f"程序 full 的 B 触发覆盖率={payload['trigger']['triggered_cases']}/{payload['trigger']['n']} ({payload['trigger']['coverage']:.1%})；每例技能数均值/中位/最大={payload['trigger']['mean']:.2f}/{payload['trigger']['median']}/{payload['trigger']['max']}；分布 `{payload['trigger']['histogram']}`。无触发时 B-only 输出回退到 d0，full 臂仍应用 A。", "", "| 臂 | 触发层 | n | d0 NC-F1 | 臂 NC-F1 | Δ |", "|---|---|---:|---:|---:|---:|"]
    for row in payload["strata"].values():
        fmt = lambda x: "NA" if x is None else f"{x:.3f}"
        lines.append(f"| {row['arm']} | {row['stratum']} | {row['n']} | {fmt(row['d0_nc_f1'])} | {fmt(row['arm_nc_f1'])} | {fmt(row['delta'])} |")
    lines += ["", "| 执行臂 | ADD 采纳 | SUPPRESS 采纳 | REPLACE 采纳 | A 全局抑制回添 |", "|---|---:|---:|---:|---:|"]
    for arm in ("v3_full_prog", "v3_full_llm", "v3_full_proto"):
        rates = payload["op_adoption"][arm]
        def rate(kind):
            item = rates[kind]
            return "NA" if not item["denominator"] else f"{item['numerator']}/{item['denominator']} ({item['rate']:.1%})"
        readd = rates["a_suppress_readd"]
        lines.append(f"| {arm} | {rate('ADD')} | {rate('SUPPRESS')} | {rate('REPLACE')} | {readd['numerator']}/{readd['denominator']} |")
    lines += ["", "分母只计触发且程序化 d_skill 相对原始 d0 确实执行的操作：ADD 目标原先不在 d0 且由 B 操作进入 d_skill；SUPPRESS 来源在 d0 且被 B 操作移除；REPLACE 来源在 d0 被移除、目标进入 d_skill。执行日志需逐项显示 executed=true；采纳分子再按最终 herbs 核验。A 回添以 d0 中原本出现且被全局 A 抑制的药为机会，检查最终输出是否重新加入。无机会记 NA。", "", "## 局限", "", "五折每折仅80个fit病例，字符 n-gram cue 需要人工临床复核；OOS 折用于阈值与库选择，训练侧性能可能乐观。唯一独立验证为医生108635的val100。v3 同时改变了 cue 挖掘、五折操作筛选和槽位执行，不能把 v1/v2 差值单独归于某个机制；LLM/proto 的负漂移是本次实际观察，不外推至其他医生或冻结 test。", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def _cache_census() -> dict[str, Any]:
    path = OUT / "cache/opencode_go.sqlite"
    if not path.is_file():
        return {"rows": 0, "ok": 0, "errors": {}}
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        rows = [json.loads(r[0]) for r in con.execute("SELECT value FROM responses WHERE endpoint_id='opencode_go'")]
    finally:
        con.close()
    return {"rows": len(rows), "ok": sum(bool(x.get("ok")) for x in rows),
            "errors": dict(Counter(str(x.get("error") or "unknown") for x in rows if not x.get("ok")))}


def _telemetry_summary() -> dict[str, int]:
    path = OUT / "telemetry/http_attempts.jsonl"
    rows = v2._read_jsonl(path) if path.is_file() else []
    return {"attempts": len(rows), "successes": sum(x.get("status") == "success" for x in rows),
            "failures": sum(x.get("status") == "error" for x in rows)}


def _archive_and_clear_derived_outputs() -> None:
    archive = OUT / "archive/pre_weight_alignment_fix"
    if archive.exists():
        raise FileExistsError(f"Refusing to replace existing derived-output archive: {archive}")
    archive.mkdir(parents=True)
    paths = [OUT / "snapshots/final_train100_v3.json",
             OUT / "metadata/final_results.json", OUT / "metadata/per_case_metrics.json",
             REPORT]
    paths += list(PRED_DIR.glob("v3_*_val.jsonl"))
    paths += list(JUDGE_DIR.glob("v3_full_*.json"))
    paths += list(META_DIR.glob("v3_full_*_execution.json"))
    for source in paths:
        if source.is_file():
            target = archive / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for source in paths:
        if source.is_file() and source != REPORT:
            source.unlink()


def run_pilot(*, rebuild_derived: bool = False) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    if rebuild_derived:
        _archive_and_clear_derived_outputs()
    train, val, golds, d0_train, d0_val, train_ids, val_ids, d0_audit = _load_train_and_val()
    raw_core, active_vocab, _ = v2._load_core_definitions()
    core = {str(int(round(float(key) * 100))) if float(key) <= 1.0 else str(int(float(key))): value
            for key, value in raw_core.items()}
    categories = _load_categories()
    normalizer = HerbNormalizer.from_repo(aliases_path=ROOT / "kb/herb_aliases.json",
                                          ptm_herbs_path=ROOT / "data/raw/PTM/data/herbs_contains.txt")
    synonyms = TriggerSynonymTable()
    folds = split_textkey_folds(train, n_folds=5, seed=42)
    if [len(f.fit) for f in folds] != [80] * 5 or [len(f.heldout) for f in folds] != [20] * 5:
        raise ValueError("Expected exact five-fold 80/20 partition")
    client = _make_client()
    try:
        fold_results: list[dict[str, Any]] = []
        for fold in folds:
            path = FOLDS_DIR / f"fold_{fold.index:02d}.json"
            if path.is_file():
                result = json.loads(path.read_text(encoding="utf-8"))
                if result.get("fold", {}).get("fit_ids") != [c.case_id for c in fold.fit] or result.get("fold", {}).get("heldout_ids") != [c.case_id for c in fold.heldout]:
                    raise ValueError("Saved fold split hash/IDs do not match current P1 mapping")
            else:
                result = _fold_train(fold, train, d0_train, golds, client, normalizer, synonyms, categories, core)
                if fold.index == 1 and result["proposal_batches"] and result["proposal_batches_parsed"] == 0:
                    _json_write(path, result)
                    raise RuntimeError("First-fold proposal responses did not parse; halted before additional fold requests")
                _json_write(path, result)
            fold_results.append(result)
        # Fold 1 may have returned zero cues/batches. Check all folds before accepting an empty skill experiment.
        if sum(int(x.get("proposal_batches_parsed", 0)) for x in fold_results) == 0:
            raise RuntimeError("No proposal response parsed in any fold; stop before validation evaluation")
        candidates, aggregate_diag, candidate_rows = _aggregate_candidates(fold_results, synonyms, normalizer, core)
        selected, greedy_steps = _greedy_select(candidates, fold_results, candidate_rows, normalizer, synonyms, core)
        # Calibrate the full-train A backbone weight only from the five outer OOS folds.
        grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
        weight_scores = {}
        for weight in grid:
            vals = []
            for fold_result in fold_results:
                profile = _profile_from_dict(fold_result["tier_a"]); profile.backbone_weight = weight
                for row in fold_result["oos_rows"]:
                    herbs = _a_prediction(Prediction(row["case_id"], list(row["d0_herbs"])), profile, normalizer)
                    f1, nc = case_scores(herbs, row["gold"], core["40"])
                    vals.append(0.5 * f1 + 0.5 * nc)
            weight_scores[str(weight)] = sum(vals) / max(1, len(vals))
        final_weight = min(grid, key=lambda w: (-weight_scores[str(w)], abs(w - 0.5), w))
        full_profile, full_fit_rates = fit_global_profile(_records(train, d0_train, golds), alpha=3.0)
        full_profile.backbone_weight = final_weight
        summary_counts = Counter()
        formula_counts = Counter()
        rationale_values = []
        for fr in fold_results:
            data = fr.get("tier_a_summary_response", {}).get("data", {})
            summary_counts.update(map(str, data.get("suppress_summary") or []))
            formula_counts.update(map(str, data.get("backbone_formula") or []))
            if data.get("rationale"):
                rationale_values.append(str(data["rationale"]))
        full_profile.suppress_summary = [x for x, _ in summary_counts.most_common(2)]
        full_profile.backbone_formula = [x for x, _ in formula_counts.most_common(3)]
        full_profile.rationale = "；".join(dict.fromkeys(rationale_values))[:600]
        full_profile.calibration = {"method": "5-fold text_key OOS", "grid_objective_mean": weight_scores,
                                    "chosen_weight": final_weight, "seed": 42}
        snapshot_obj = {"version": 3, "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
                        "val_ids_sha256": hashlib.sha256("\n".join(val_ids).encode()).hexdigest(),
                        "tier_a": full_profile.to_dict(), "tier_b": [s.to_dict() for s in selected],
                        "source_fold_candidates": aggregate_diag, "greedy_steps": greedy_steps}
        snapshot_path = OUT / "snapshots/final_train100_v3.json"
        if snapshot_path.is_file():
            existing = json.loads(snapshot_path.read_text(encoding="utf-8"))
            if existing != snapshot_obj:
                raise RuntimeError("Existing v3 snapshot differs; refusing to overwrite frozen run")
        else:
            _json_write(snapshot_path, snapshot_obj)
        snapshot_hash = _sha(snapshot_path)
        frozen = json.loads(snapshot_path.read_text(encoding="utf-8"))
        tier_a = _profile_from_dict(frozen["tier_a"])
        tier_b = [_skill_from_dict(x) for x in frozen["tier_b"]]
        prototypes: dict[str, list[dict[str, Any]]] = defaultdict(list)
        train_by_id = {c.case_id: c for c in train}
        for fr in fold_results:
            for ev in fr["proposal_evidence"]:
                sk = ev.get("candidate_skill") or ev.get("skill")
                if not isinstance(sk, Mapping):
                    continue
                candidate = _skill_from_dict(sk)
                target = next((s for s in tier_b if set(s.source_folds) & {int(fr["fold"]["index"])} and
                               s.logic == candidate.logic and s.clauses == candidate.clauses), None)
                if target is None:
                    continue
                for source_id in candidate.source_case_ids:
                    if source_id in train_by_id and len(prototypes[target.skill_id]) < 3:
                        prototypes[target.skill_id].append({"training_case_text": train_by_id[source_id].text,
                            "d0_top15": d0_train[source_id].herbs, "gold_top15": list(golds[source_id].herbs)[:15]})
        from rskill.methods.base import TfidfSVDEmbedder
        embedder = TfidfSVDEmbedder(n_components=128, ngram_range=(2, 4))
        train_texts = [case.text for case in train]
        embedder.fit_corpus(train_texts)
        train_vectors = embedder.embed(train_texts)
        train_pos = {case.case_id: i for i, case in enumerate(train)}

        def prototype_selector(case: CaseInput, active_skills: Sequence[TierBSkill]) -> list[dict[str, Any]]:
            if not active_skills:
                return []
            query = embedder.embed([case.text])[0]
            candidate_ids = {cid for skill in active_skills for cid in skill.source_case_ids if cid in train_pos}
            ranked = sorted(((float(train_vectors[train_pos[cid]] @ query), cid, skill.skill_id)
                             for skill in active_skills for cid in skill.source_case_ids if cid in candidate_ids),
                            key=lambda item: (-item[0], item[1], item[2]))
            seen = set(); selected_examples = []
            for similarity, cid, skill_id in ranked:
                if cid in seen:
                    continue
                seen.add(cid)
                selected_examples.append({"skill_id": skill_id, "training_case_text": train_by_id[cid].text,
                    "d0_top15": d0_train[cid].herbs, "gold_top15": list(golds[cid].herbs)[:15],
                    "tfidf_svd_cosine": similarity})
                if len(selected_examples) == 3:
                    break
            return selected_examples
        baseline = v2._load_baseline_predictions(val_ids)
        v2pred = _load_v2_predictions(val_ids)
        arm_preds: dict[str, dict[str, Prediction]] = {}
        arm_names = ["zero_shot_llm", "v3_tierA_only_prog", "v3_tierB_only_prog", "v3_full_prog", "v3_full_llm", "v3_full_proto"]
        for arm in arm_names:
            arm_preds[arm] = _run_arm(arm, val, d0_val, tier_a, tier_b, synonyms, normalizer, client,
                                      prototypes, prototype_selector=prototype_selector)
        # Judge only the two LLM-assisted arms; programmatic arms and d0 consume no Judge calls.
        judge_by_arm = {arm: _judge_arm(client, arm, val, arm_preds[arm], golds)
                        for arm in ("v3_full_llm", "v3_full_proto")}
        all_predictions: dict[str, dict[str, Prediction]] = {**arm_preds, **baseline, **v2pred}
        metrics_data = {name: _map_metrics(val, preds, golds, core, active_vocab) for name, preds in all_predictions.items()}
        for arm in arm_names:
            if arm == "zero_shot_llm":
                memory_tokens = 0
            else:
                memory_tokens = int(__import__("rskill.baselines", fromlist=["estimate_tokens"]).estimate_tokens(
                    json.dumps({"tier_a": tier_a.to_dict() if "A" in arm or "full" in arm else None,
                                "tier_b": [s.to_dict() for s in tier_b] if "B" in arm or "full" in arm else []}, ensure_ascii=False)))
            metrics_data[arm]["summary"]["memory_tokens"] = memory_tokens
        for arm in ("v3_full_llm", "v3_full_proto"):
            metrics_data[arm]["judge"] = judge_by_arm[arm]["summary"]
        baseline_judge = v2._baseline_judge_summaries(val_ids)
        for arm in baseline:
            if baseline_judge.get(arm) and arm in metrics_data:
                metrics_data[arm]["judge"] = baseline_judge[arm]["summary"]
        baseline_memory = v2._baseline_memory_tokens(train, golds, val, baseline)
        baseline_memory_tokens: dict[str, Any] = {}
        for name in baseline:
            value = baseline_memory.get(name)
            if isinstance(value, Mapping):
                baseline_memory_tokens[name] = value.get("mean_retrieved_memory_tokens")
            else:
                baseline_memory_tokens[name] = value
        v2_memory_tokens: dict[str, Any] = {}
        for name, pred_map in v2pred.items():
            vals = []
            for pred in pred_map.values():
                for key in ("memory_tokens", "memory_token_count", "est_tokens", "snapshot_tokens"):
                    token_value = pred.meta.get(key)
                    if isinstance(token_value, (int, float)):
                        vals.append(float(token_value)); break
            v2_memory_tokens[name] = sum(vals) / len(vals) if vals else None
        compare = ["zero_shot_llm", "zero_shot_profile", "case_rag_k5", "expel", "knn_k10"] + list(v2pred)
        paired_input = {name: metrics_data[name] for name in arm_names}
        paired_input.update({name: metrics_data[name] for name in compare})
        paired = _paired_statistics(paired_input, val, compare, test_arms=arm_names)
        factorial = _factorial_stats(metrics_data, val)
        trigger = _trigger_stats(arm_preds["v3_full_prog"], tier_b)
        strata = _strata_metrics(val, arm_preds, d0_val, golds, core)
        op_adoption = {arm: _verified_op_adoption(arm_preds[arm], d0_val, tier_b, tier_a, synonyms)
                       for arm in ("v3_full_prog", "v3_full_llm", "v3_full_proto")}
        tel = _telemetry_summary(); cache = _cache_census()
        fold_summaries = []
        selected_by_fold = Counter(x for s in selected for x in s.source_folds)
        for fr in fold_results:
            fold_summaries.append({"fold": fr["fold"]["index"], "fit_n": fr["fit_n"], "heldout_n": fr["heldout_n"],
                "cue_count": fr["cue_count"], "proposal_batches": fr["proposal_batches"],
                "proposal_batches_parsed": fr["proposal_batches_parsed"],
                "proposal_total": fr.get("proposal_total", 0),
                "valid_grounded_proposals": fr["valid_grounded_proposals"],
                "fold_oos_accepted": sum(bool(e.get("accepted")) for e in fr["proposal_evidence"]),
                "pooled_oos_candidates": sum(1 for x in aggregate_diag if x.get("reason") == "pooled_oos_candidate_passed" and fr["fold"]["index"] in x.get("source_folds", [])),
                "greedy_selected": selected_by_fold[fr["fold"]["index"]],
                "a_suppress_count": len(fr["tier_a"]["global_suppress"]), "a_backbone_count": len(fr["tier_a"]["backbone"]),
                "pruned_ops_count": sum(int(e.get("pruned_ops_count", 0)) for e in fr["proposal_evidence"]),
                "proposal_truncated": sum(bool(r.get("truncated")) for r in fr["proposal_responses"]),
                "proposal_retried": sum(bool(r.get("retried")) for r in fr["proposal_responses"])})
        accepted = [s.to_dict() for s in selected]
        rejected = []
        for fr in fold_results:
            rejected.extend({"raw_proposal": e.get("raw_proposal", {}), "reason": e.get("reason", "NA"),
                             "fold": fr["fold"]["index"]}
                            for e in fr["proposal_evidence"] if not e.get("accepted"))
        execution = {}
        for arm in ("v3_full_prog", "v3_full_llm", "v3_full_proto"):
            run_meta_path = META_DIR / f"{arm}_execution.json"
            if run_meta_path.is_file():
                execution[arm] = json.loads(run_meta_path.read_text(encoding="utf-8"))
        payload = {
            "data_audit": {"n_train": len(train), "n_val": len(val),
                "train_text_key_clusters": len({c.text_key for c in train}), "val_text_key_clusters": len({c.text_key for c in val}),
                "d0": d0_audit, "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
                "val_ids_sha256": hashlib.sha256("\n".join(val_ids).encode()).hexdigest()},
            "endpoint": {"endpoint_id": "opencode_go", "model": GO_MODEL, "http_attempts": tel["attempts"],
                "http_successes": tel["successes"], "http_failures": tel["failures"], "cache_rows": cache["rows"],
                "cache_ok": cache["ok"], "cache_errors": cache["errors"], "magpie_calls": 0},
            "training": {"fold_seed": 42, "folds": fold_summaries, "selected_skill_count": len(selected),
                "tier_a_suppress_count": len(tier_a.global_suppress), "tier_a_backbone_count": len(tier_a.backbone),
                "tier_a_tokens": __import__("rskill.baselines", fromlist=["estimate_tokens"]).estimate_tokens(json.dumps(tier_a.to_dict(), ensure_ascii=False)),
                "tier_b_tokens": __import__("rskill.baselines", fromlist=["estimate_tokens"]).estimate_tokens(json.dumps([s.to_dict() for s in tier_b], ensure_ascii=False)),
                "pruned_ops_total": sum(s.pruned_ops_count for s in tier_b), "accepted_skills": accepted,
                "proposal_total": sum(x.get("proposal_total", 0) for x in fold_summaries),
                "valid_grounded_proposals_total": sum(x.get("valid_grounded_proposals", 0) for x in fold_summaries),
                "proposal_truncated": sum(x.get("proposal_truncated", 0) for x in fold_summaries),
                "proposal_retried": sum(x.get("proposal_retried", 0) for x in fold_summaries),
                "rejected_examples": rejected, "aggregate_diagnostics": aggregate_diag,
                "greedy_steps": greedy_steps, "snapshot_sha256": snapshot_hash},
            "arms": {arm: {"summary": metrics_data[arm]["summary"], "judge": metrics_data[arm].get("judge", {}),
                           "memory_tokens": metrics_data[arm]["summary"].get("memory_tokens", 0)} for arm in arm_names},
            "comparators": {name: {"summary": metrics_data[name]["summary"],
                "judge": metrics_data[name].get("judge", {}),
                "memory_tokens": (baseline_memory_tokens.get(name) if name in baseline_memory_tokens else v2_memory_tokens.get(name))}
                for name in [*baseline, *v2pred]},
            "paired": paired, "factorial": factorial, "trigger": trigger, "strata": strata, "op_adoption": op_adoption,
            "execution": execution,
        }
        _json_write(META_DIR / "final_results.json", payload)
        _json_write(META_DIR / "per_case_metrics.json", {name: item["per_case"] for name, item in metrics_data.items()})
        _write_final_report(payload)
        return payload
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true", help="render report from saved v3 results without model calls")
    parser.add_argument("--rebuild-derived", action="store_true", help="archive prior snapshot/arms and rebuild from saved fold responses")
    args = parser.parse_args()
    if args.report_only and args.rebuild_derived:
        parser.error("--report-only and --rebuild-derived are mutually exclusive")
    if args.report_only:
        path = META_DIR / "final_results.json"
        if not path.is_file():
            raise FileNotFoundError("No saved v3 results available")
        _write_final_report(json.loads(path.read_text(encoding="utf-8")))
        return 0
    result = run_pilot(rebuild_derived=args.rebuild_derived)
    print(json.dumps({"report": str(REPORT.relative_to(ROOT)), "selected_skills": result["training"]["selected_skill_count"],
                      "trigger_coverage": result["trigger"]["coverage"],
                      "http_attempts": result["endpoint"]["http_attempts"],
                      "http_successes": result["endpoint"]["http_successes"],
                      "http_failures": result["endpoint"]["http_failures"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
