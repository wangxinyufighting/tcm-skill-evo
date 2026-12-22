"""Leakage-audited v3 DiffSkill primitives for fold-isolated residual induction.

This module is intentionally separate from the legacy DiffSkill implementation.
All case labels used by its mining and verifier functions must belong to the
explicit fit/held-out slices passed by the caller.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..data import HerbNormalizer
from ..methods.base import EvolvingAgent
from ..metrics import f1_at_k, noncore_metrics_at_k
from ..schema import CaseGold, CaseInput, MemoryState, Prediction
from .diffskill import SkillOp, TriggerSynonymTable


@dataclass(frozen=True)
class Fold:
    index: int
    fit: tuple[CaseInput, ...]
    heldout: tuple[CaseInput, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "fit_ids": [c.case_id for c in self.fit],
            "heldout_ids": [c.case_id for c in self.heldout],
            "fit_text_keys": sorted({c.text_key for c in self.fit}),
            "heldout_text_keys": sorted({c.text_key for c in self.heldout}),
        }


@dataclass
class TierAProfile:
    global_suppress: list[dict[str, Any]] = field(default_factory=list)
    backbone: list[dict[str, Any]] = field(default_factory=list)
    suppress_summary: list[str] = field(default_factory=list)
    backbone_formula: list[str] = field(default_factory=list)
    rationale: str = ""
    backbone_weight: float = 0.5
    calibration: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_suppress": list(self.global_suppress),
            "backbone": list(self.backbone),
            "suppress_summary": list(self.suppress_summary),
            "backbone_formula": list(self.backbone_formula),
            "rationale": self.rationale,
            "backbone_weight": float(self.backbone_weight),
            "calibration": dict(self.calibration),
        }


@dataclass
class TierBSkill:
    skill_id: str
    logic: str
    clauses: list[str]
    syndrome: list[str]
    treatment: list[str]
    base_formula: list[str]
    explanation: str
    ops: list[SkillOp]
    op_stats: list[dict[str, Any]] = field(default_factory=list)
    oos_support: int = 0
    oos_f1_delta: float = 0.0
    oos_nc_f1_delta: float = 0.0
    oos_objective_delta: float = 0.0
    source_folds: list[int] = field(default_factory=list)
    source_case_ids: list[str] = field(default_factory=list)
    pruned_ops_count: int = 0
    weight: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "trigger": {"logic": self.logic, "clauses": list(self.clauses)},
            "rationale": {
                "syndrome": list(self.syndrome),
                "treatment": list(self.treatment),
                "explanation": self.explanation,
            },
            "base_formula": list(self.base_formula),
            "ops": [op.to_dict() for op in self.ops],
            "op_stats": list(self.op_stats),
            "oos_support": int(self.oos_support),
            "oos_f1_delta": float(self.oos_f1_delta),
            "oos_nc_f1_delta": float(self.oos_nc_f1_delta),
            "oos_objective_delta": float(self.oos_objective_delta),
            "source_folds": list(self.source_folds),
            "source_case_ids": list(self.source_case_ids),
            "pruned_ops_count": int(self.pruned_ops_count),
            "weight": float(self.weight),
        }


@dataclass
class CueCandidate:
    cue: str
    canonical: str
    case_ids: list[str]
    frequency: int
    frequency_rate: float
    residual_score: float
    candidate_ops: list[dict[str, Any]]
    examples: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cue": self.cue,
            "canonical": self.canonical,
            "frequency": self.frequency,
            "frequency_rate": self.frequency_rate,
            "residual_score": self.residual_score,
            "candidate_ops": list(self.candidate_ops),
            "examples": list(self.examples),
        }


def prune_passing_ops(
    ops: Sequence[SkillOp], stats: Sequence[Mapping[str, Any]]
) -> tuple[list[SkillOp], list[dict[str, Any]], int]:
    """Keep passing operations and their statistics aligned by original index."""
    pairs = [(op, dict(stat)) for op, stat in zip(ops, stats) if bool(stat.get("passed"))]
    return [op for op, _ in pairs], [stat for _, stat in pairs], len(ops) - len(pairs)


def split_textkey_folds(cases: Sequence[CaseInput], *, n_folds: int = 5, seed: int = 42) -> list[Fold]:
    """Deterministically assign whole text_key clusters to balanced folds."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least two")
    if len({c.case_id for c in cases}) != len(cases):
        raise ValueError("duplicate case id in fold input")
    groups: dict[str, list[CaseInput]] = defaultdict(list)
    for case in cases:
        groups[case.text_key].append(case)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    heldout_keys: list[set[str]] = [set() for _ in range(n_folds)]
    for pos, key in enumerate(keys):
        heldout_keys[pos % n_folds].add(key)
    folds: list[Fold] = []
    for i, target in enumerate(heldout_keys):
        heldout = tuple(c for c in cases if c.text_key in target)
        fit = tuple(c for c in cases if c.text_key not in target)
        fit_ids = {c.case_id for c in fit}
        val_ids = {c.case_id for c in heldout}
        if fit_ids & val_ids or {c.text_key for c in fit} & {c.text_key for c in heldout}:
            raise AssertionError("fold text_key leakage")
        folds.append(Fold(i + 1, fit, heldout))
    if set().union(*(set(c.case_id for c in f.heldout) for f in folds)) != {c.case_id for c in cases}:
        raise AssertionError("fold held-out coverage mismatch")
    return folds


def empirical_bayes_rate(successes: int, applied: int, base_rate: float, *, alpha: float = 3.0) -> float:
    if applied < 0 or successes < 0 or successes > applied or alpha <= 0:
        raise ValueError("invalid empirical Bayes inputs")
    base = min(1.0, max(0.0, float(base_rate)))
    return (float(successes) + alpha * base) / (float(applied) + alpha)


def _unique_top15(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(x).strip() for x in items if str(x).strip()))[:15]


def normalize_terms(value: Any) -> list[str]:
    """Normalize rationale/formula fields returned either as arrays or delimited strings."""
    if isinstance(value, str):
        values: Sequence[Any] = re.split(r"[,，、;；\n]+", value)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        values = value
    else:
        values = ()
    return list(dict.fromkeys(str(x).strip() for x in values if str(x).strip()))


_HERB_FIELD_FRAGMENT = re.compile(
    r"[\"'](?P<field>name|herb)[\"']\s*:\s*[\"'](?P<value>[^\"'\r\n]+)[\"']",
    flags=re.IGNORECASE,
)


def _extract_herb_values(value: Any) -> tuple[list[str], int]:
    """Read herb names without ever stringifying structured or dirty objects.

    Complete JSON and Python literal containers are parsed with safe parsers.
    For a truncated container, only fully quoted values attached to an exact
    ``name`` or ``herb`` key are recoverable. Unknown mappings and all other
    non-string leaves are rejected and counted.
    """
    if isinstance(value, Mapping):
        for key in ("name", "herb"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return [candidate.strip()], 0
        return [], 1
    if isinstance(value, (list, tuple)):
        found: list[str] = []
        rejected = 0
        for item in value:
            values, count = _extract_herb_values(item)
            found.extend(values)
            rejected += count
        return found, rejected
    if not isinstance(value, str):
        return [], 1

    text = value.strip()
    if not text:
        return [], 0
    if text.startswith(("[", "{")):
        parsed: Any = None
        parsed_ok = False
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, str):
                nested, rejected = _extract_herb_values(parsed)
                if nested or rejected:
                    return nested, rejected
            if isinstance(parsed, (Mapping, list, tuple)):
                parsed_ok = True
                break
        if parsed_ok:
            return _extract_herb_values(parsed)
        # A clipped object is safe only when the field name and its quoted
        # scalar value are both complete. Do not pass the fragment itself on.
        fragments = re.findall(r"\{([^{}]*)(?:\}|$)", text)
        if fragments:
            recovered: list[str] = []
            rejected = 0
            for fragment in fragments:
                matches = list(_HERB_FIELD_FRAGMENT.finditer(fragment))
                names = [m.group("value").strip() for m in matches
                         if m.group("field").lower() == "name" and m.group("value").strip()]
                herbs = [m.group("value").strip() for m in matches
                         if m.group("field").lower() == "herb" and m.group("value").strip()]
                if names or herbs:
                    recovered.append((names or herbs)[0])
                else:
                    rejected += 1
            return recovered, rejected
        object_count = text.count("{")
        return [], max(1, object_count)
    return [text], 0


def normalize_herb_values(value: Any, normalizer: HerbNormalizer | None = None) -> tuple[list[str], int]:
    """Normalize safe herb values and return the count of rejected dirty items."""
    norm = normalizer or HerbNormalizer()
    values, rejected = _extract_herb_values(value)
    normalized: list[str] = []
    for herb in values:
        clean = norm.normalize(herb)
        if clean:
            normalized.append(clean)
        else:
            rejected += 1
    return _unique_top15(normalized), rejected


def _records_by_id(
    cases: Sequence[CaseInput], d0: Mapping[str, Prediction], golds: Mapping[str, CaseGold]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for case in cases:
        if case.case_id not in d0 or case.case_id not in golds:
            raise ValueError("fit record is missing d0 or gold")
        out.append({
            "case_id": case.case_id,
            "text": case.text,
            "text_key": case.text_key,
            "d0": _unique_top15(d0[case.case_id].herbs),
            "gold": list(dict.fromkeys(str(h).strip() for h in golds[case.case_id].herbs if str(h).strip())),
        })
    return out


def fit_global_profile(records: Sequence[Mapping[str, Any]], *, alpha: float = 3.0) -> tuple[TierAProfile, dict[str, Any]]:
    """Fit global Tier A suppress/backbone candidates from fit rows only."""
    if not records:
        raise ValueError("Tier A requires nonempty fit rows")
    n = len(records)
    d0_counts: Counter[str] = Counter()
    fp_counts: Counter[str] = Counter()
    gold_counts: Counter[str] = Counter()
    miss_counts: Counter[str] = Counter()
    d0_total = 0
    fp_total = 0
    for r in records:
        d0s = set(r["d0"])
        gold = set(r["gold"])
        d0_total += len(d0s)
        fp_total += len(d0s - gold)
        for h in d0s:
            d0_counts[h] += 1
            if h not in gold:
                fp_counts[h] += 1
        for h in gold:
            gold_counts[h] += 1
            if h not in d0s:
                miss_counts[h] += 1
    global_fp_rate = fp_total / float(max(1, d0_total))
    suppress: list[dict[str, Any]] = []
    for herb, applied in d0_counts.items():
        if applied < 5:
            continue
        fp_rate = empirical_bayes_rate(fp_counts[herb], applied, global_fp_rate, alpha=alpha)
        if fp_rate >= 0.80:
            suppress.append({
                "herb": herb, "applied": applied, "false_positive": fp_counts[herb],
                "global_fp_rate": global_fp_rate, "shrunk_fp_rate": fp_rate,
            })
    suppress.sort(key=lambda x: (-x["shrunk_fp_rate"], -x["applied"], x["herb"]))
    backbone: list[dict[str, Any]] = []
    for herb, count in gold_counts.items():
        prevalence = count / float(n)
        miss_rate = miss_counts[herb] / float(max(1, count))
        if prevalence >= 0.40 and miss_rate >= 0.40:
            backbone.append({
                "herb": herb, "prevalence": prevalence, "miss_rate": miss_rate,
                "miss_count": miss_counts[herb], "score": prevalence * miss_rate,
            })
    backbone.sort(key=lambda x: (-x["score"], -x["prevalence"], x["herb"]))
    profile = TierAProfile(global_suppress=suppress, backbone=backbone)
    rates = {
        "global_fp_rate": global_fp_rate,
        "fp_by_herb": {h: fp_counts[h] / float(max(1, d0_counts[h])) for h in d0_counts},
        "fp_applied_by_herb": dict(d0_counts),
        "fp_hits_by_herb": dict(fp_counts),
        "add_base_rate": {
            h: miss_counts[h] / float(max(1, n - sum(1 for r in records if h in set(r["d0"]))))
            for h in gold_counts
        },
        "add_applied_by_herb": {
            h: n - sum(1 for r in records if h in set(r["d0"])) for h in gold_counts
        },
        "add_hits_by_herb": dict(miss_counts),
    }
    return profile, rates


def cue_canonical(cue: str, synonyms: TriggerSynonymTable) -> str:
    variants = synonyms.variants(cue)
    return min(variants) if variants else str(cue).strip()


def cue_matches(cue: str, text: str, synonyms: TriggerSynonymTable) -> bool:
    return synonyms.match_clause(cue, text)


def _cue_surface_counts(records: Sequence[Mapping[str, Any]], synonyms: TriggerSynonymTable) -> tuple[dict[str, Counter[str]], dict[str, set[str]]]:
    surfaces: dict[str, Counter[str]] = defaultdict(Counter)
    cases: dict[str, set[str]] = defaultdict(set)
    for r in records:
        text = str(r["text"])
        found = set(re.findall(r"[\u4e00-\u9fff]{2,5}", text))
        canonical_in_case: set[str] = set()
        for phrase in found:
            key = cue_canonical(phrase, synonyms)
            canonical_in_case.add(key)
            surfaces[key][phrase] += 1
        for key in canonical_in_case:
            cases[key].add(str(r["case_id"]))
    return surfaces, cases


def _cue_operation_candidates(
    cue_records: Sequence[Mapping[str, Any]],
    fit_rates: Mapping[str, Any],
    categories: Mapping[str, set[str]],
    *,
    alpha: float = 3.0,
) -> list[dict[str, Any]]:
    if not cue_records:
        return []
    all_missed = {h for r in cue_records for h in set(r["gold"]) - set(r["d0"])}
    all_false = {h for r in cue_records for h in set(r["d0"]) - set(r["gold"])}
    candidates: list[dict[str, Any]] = []
    for herb in all_missed:
        applied = sum(herb not in set(r["d0"]) for r in cue_records)
        hits = sum(herb not in set(r["d0"]) and herb in set(r["gold"]) for r in cue_records)
        if applied < 4:
            continue
        base = float(fit_rates["add_base_rate"].get(herb, 0.0))
        if base <= 0:
            continue
        cond = empirical_bayes_rate(hits, applied, base, alpha=alpha)
        lift = cond / base
        if cond >= 0.25 and lift >= 1.35:
            candidates.append({"op": "ADD", "from_herb": "", "to_herb": herb, "applied": applied,
                               "hits": hits, "cond_p": cond, "lift": lift, "base_rate": base,
                               "score": hits * max(0.0, lift - 1.0)})
    for herb in all_false:
        applied = sum(herb in set(r["d0"]) for r in cue_records)
        hits = sum(herb in set(r["d0"]) and herb not in set(r["gold"]) for r in cue_records)
        if applied < 3:
            continue
        base = float(fit_rates["fp_by_herb"].get(herb, fit_rates.get("global_fp_rate", 0.0)))
        fp_rate = empirical_bayes_rate(hits, applied, base, alpha=alpha)
        if fp_rate >= 0.80:
            candidates.append({"op": "SUPPRESS", "from_herb": herb, "to_herb": "", "applied": applied,
                               "hits": hits, "fp_rate": fp_rate, "base_rate": base,
                               "score": hits * max(0.0, fp_rate - 0.5)})
    pair_set: set[tuple[str, str]] = set()
    for r in cue_records:
        d0s, gold = set(r["d0"]), set(r["gold"])
        for b in d0s - gold:
            for a in gold - d0s:
                if categories.get(a, set()) & categories.get(b, set()):
                    pair_set.add((b, a))
    for b, a in pair_set:
        applicable = [r for r in cue_records if b in set(r["d0"]) and a not in set(r["d0"])]
        if len(applicable) < 3:
            continue
        fp_hits = sum(b not in set(r["gold"]) for r in applicable)
        fp_base = float(fit_rates["fp_by_herb"].get(b, fit_rates.get("global_fp_rate", 0.0)))
        fp = empirical_bayes_rate(fp_hits, len(applicable), fp_base, alpha=alpha)
        add_hits = sum(a in set(r["gold"]) for r in applicable)
        add_base = float(fit_rates["add_base_rate"].get(a, 0.0))
        add_cond = empirical_bayes_rate(add_hits, len(applicable), add_base, alpha=alpha)
        lift = add_cond / add_base if add_base > 0 else 0.0
        if fp >= 0.75 and lift >= 1.30:
            candidates.append({"op": "REPLACE", "from_herb": b, "to_herb": a, "applied": len(applicable),
                               "hits": fp_hits, "fp_rate": fp, "add_cond_p": add_cond,
                               "add_base_rate": add_base, "lift": lift, "score": fp_hits * max(0.0, lift - 1.0)})
    candidates.sort(key=lambda x: (-float(x.get("score", 0.0)), -int(x.get("applied", 0)), x["op"], x.get("from_herb", ""), x.get("to_herb", "")))
    return candidates[:16]


def mine_cues(
    records: Sequence[Mapping[str, Any]],
    fit_rates: Mapping[str, Any],
    categories: Mapping[str, set[str]],
    synonyms: TriggerSynonymTable,
    *,
    min_frequency: int = 6,
    max_fraction: float = 0.80,
    max_cues: int = 25,
) -> list[CueCandidate]:
    """Mine fit-only 2-5 character clues and rank by explainable residual mass."""
    if not records:
        return []
    surfaces, cue_ids = _cue_surface_counts(records, synonyms)
    by_id = {str(r["case_id"]): r for r in records}
    candidates: list[CueCandidate] = []
    for canonical, ids in cue_ids.items():
        frequency = len(ids)
        rate = frequency / float(len(records))
        if frequency < min_frequency or rate > max_fraction:
            continue
        cue = sorted(surfaces[canonical].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        matched = [by_id[cid] for cid in sorted(ids)]
        op_candidates = _cue_operation_candidates(matched, fit_rates, categories)
        residual_score = sum(len(set(r["gold"]) - set(r["d0"])) + len(set(r["d0"]) - set(r["gold"])) for r in matched)
        residual_score += sum(float(x.get("score", 0.0)) for x in op_candidates)
        if residual_score <= 0 or not op_candidates:
            continue
        reps = sorted(matched, key=lambda r: (-len(set(r["gold"]) ^ set(r["d0"])), str(r["case_id"])))[:3]
        examples = [{
            "source_case_id": r["case_id"],
            "x": str(r["text"])[:1200],
            "d0_top15": list(r["d0"]),
            "y": list(r["gold"]),
        } for r in reps]
        candidates.append(CueCandidate(cue, canonical, sorted(ids), frequency, rate, residual_score, op_candidates, examples))
    candidates.sort(key=lambda c: (-c.residual_score, -c.frequency, c.canonical))
    selected: list[CueCandidate] = []
    selected_sets: list[set[str]] = []
    for candidate in candidates:
        cset = set(candidate.case_ids)
        if any(len(cset & prior) / float(max(1, len(cset | prior))) >= 0.75 for prior in selected_sets):
            continue
        selected.append(candidate)
        selected_sets.append(cset)
        if len(selected) >= max_cues:
            break
    return selected


def trigger_identity(logic: str, clauses: Sequence[str], synonyms: TriggerSynonymTable) -> tuple[str, tuple[str, ...]]:
    if logic not in {"all_of", "any_of"}:
        raise ValueError("unsupported trigger logic")
    canonical = sorted({cue_canonical(c, synonyms) for c in clauses if str(c).strip()})
    return logic, tuple(canonical)


def skill_identity(logic: str, clauses: Sequence[str], ops: Sequence[SkillOp], synonyms: TriggerSynonymTable) -> str:
    trigger = trigger_identity(logic, clauses, synonyms)
    key = {"trigger": [trigger[0], list(trigger[1])], "ops": sorted([list(op.canonical_key()) for op in ops])}
    return hashlib.sha256(json.dumps(key, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def validate_proposal_grounding(
    proposal: Mapping[str, Any],
    fit_records: Mapping[str, Mapping[str, Any]],
    cue: CueCandidate,
    normalizer: HerbNormalizer,
    synonyms: TriggerSynonymTable,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Enforce fit-only source citation, verbatim trigger grounding, and candidate ops."""
    source = str(proposal.get("source_case_id", "")).strip()
    source_record = fit_records.get(source)
    if source_record is None:
        return False, "source_not_in_fit", None
    trigger = proposal.get("trigger") if isinstance(proposal.get("trigger"), Mapping) else proposal
    logic = str(trigger.get("logic", "all_of")).strip()
    clauses = [str(x).strip() for x in (trigger.get("clauses") or []) if str(x).strip()]
    if logic not in {"all_of", "any_of"}:
        return False, "invalid_trigger_logic", None
    lower, upper = (1, 3) if logic == "all_of" else (2, 4)
    if not lower <= len(clauses) <= upper or any(not (2 <= len(c) <= 5) for c in clauses):
        return False, "invalid_clause_count_or_length", None
    if any(clause not in str(source_record["text"]) for clause in clauses):
        return False, "trigger_not_verbatim_in_cited_fit_case", None
    if not any(cue_matches(c, cue.cue, synonyms) or cue_matches(cue.cue, c, synonyms) for c in clauses):
        return False, "proposal_not_grounded_in_supplied_cue", None
    raw_ops = proposal.get("ops") or []
    if not isinstance(raw_ops, list) or not (1 <= len(raw_ops) <= 4):
        return False, "invalid_op_count", None
    ops: list[SkillOp] = []
    for raw_op in raw_ops:
        if not isinstance(raw_op, Mapping):
            return False, "malformed_op", None
        try:
            op = SkillOp.from_dict(raw_op).normalize(normalizer)
        except Exception:
            op = None
        if op is None:
            return False, "malformed_op", None
        if not any(op.canonical_key() == (str(c.get("op")), str(c.get("from_herb", "")), str(c.get("to_herb", ""))) for c in cue.candidate_ops):
            return False, "op_not_in_fit_residual_candidates", None
        ops.append(op)
    if len({op.canonical_key() for op in ops}) != len(ops):
        return False, "duplicate_op", None
    rationale = proposal.get("rationale") if isinstance(proposal.get("rationale"), Mapping) else proposal
    syndrome = [str(x).strip() for x in (rationale.get("syndrome") or []) if str(x).strip()]
    treatment = [str(x).strip() for x in (rationale.get("treatment") or []) if str(x).strip()]
    formula = [str(x).strip() for x in (proposal.get("base_formula") or rationale.get("base_formula") or []) if str(x).strip()]
    skill = {
        "identity": skill_identity(logic, clauses, ops, synonyms),
        "logic": logic,
        "clauses": clauses,
        "syndrome": syndrome,
        "treatment": treatment,
        "base_formula": formula,
        "explanation": str(rationale.get("explanation", proposal.get("explanation", ""))).strip(),
        "ops": ops,
        "source_case_ids": [source],
        "cue": cue.cue,
        "candidate_stats": [next(c for c in cue.candidate_ops if (c["op"], c.get("from_herb", ""), c.get("to_herb", "")) == op.canonical_key()) for op in ops],
    }
    return True, "valid", skill


def trigger_matches(skill: TierBSkill | Mapping[str, Any], text: str, synonyms: TriggerSynonymTable) -> bool:
    if isinstance(skill, TierBSkill):
        logic, clauses = skill.logic, skill.clauses
    else:
        t = skill.get("trigger", {})
        if isinstance(t, Mapping) and ("logic" in t or "clauses" in t):
            logic = str(t.get("logic", "all_of"))
            clauses = list(t.get("clauses", []))
        else:
            logic = str(skill.get("logic", "all_of"))
            clauses = list(skill.get("clauses", []))
    hits = [synonyms.match_clause(str(c), text) for c in clauses]
    if not hits:
        return False
    return all(hits) if logic == "all_of" else any(hits)


def apply_skills_v3(
    d0_herbs: Sequence[str],
    *,
    tier_a: TierAProfile | None = None,
    tier_b: Sequence[TierBSkill] = (),
    include_a: bool = True,
    include_b: bool = True,
    normalizer: HerbNormalizer | None = None,
) -> tuple[list[str], dict[str, list[str]], list[dict[str, Any]]]:
    """Compose slots transparently; B edits outrank A fill but do not expose d0 to LLM."""
    norm = normalizer or HerbNormalizer()
    base = _unique_top15([norm.normalize(h) for h in d0_herbs])
    rows: list[dict[str, Any]] = []
    for rank, herb in enumerate(base):
        rows.append({"herb": herb, "score": 1.0 - 0.45 * rank / 14.0, "protected": False, "source": [f"d0_rank_{rank + 1}"]})
    log: list[dict[str, Any]] = []
    active_b = list(tier_b) if include_b else []
    rescue = {op.to_herb for skill in active_b for op in skill.ops if op.op == "ADD"}
    suppressions: list[tuple[str, str]] = []
    if include_a and tier_a is not None:
        suppressions.extend((str(x["herb"]), "A_GLOBAL_SUPPRESS") for x in tier_a.global_suppress)
    for skill in active_b:
        suppressions.extend((op.from_herb, skill.skill_id) for op in skill.ops if op.op == "SUPPRESS")
    for herb, source in suppressions:
        if herb in {r["herb"] for r in rows} and herb not in rescue:
            rows = [r for r in rows if r["herb"] != herb]
            log.append({"tier": source, "op": "SUPPRESS", "from_herb": herb, "to_herb": "", "executed": True})
        else:
            log.append({"tier": source, "op": "SUPPRESS", "from_herb": herb, "to_herb": "", "executed": False})
    conditional_targets: set[str] = set()
    for skill in active_b:
        for op in skill.ops:
            if op.op not in {"ADD", "REPLACE"}:
                continue
            target = op.to_herb
            if target:
                conditional_targets.add(target)
            source_present = any(r["herb"] == op.from_herb for r in rows) if op.from_herb else True
            if op.op == "REPLACE" and not source_present:
                log.append({"tier": skill.skill_id, "op": op.op, "from_herb": op.from_herb, "to_herb": target, "executed": False})
                continue
            source_rank = next((i for i, r in enumerate(rows) if r["herb"] == op.from_herb), len(rows)) if op.from_herb else len(rows)
            if op.op == "REPLACE":
                rows = [r for r in rows if r["herb"] != op.from_herb]
            existing = next((r for r in rows if r["herb"] == target), None)
            if op.op == "ADD" and existing is not None:
                log.append({"tier": skill.skill_id, "op": op.op, "from_herb": "", "to_herb": target, "executed": False, "reason": "already_present"})
                continue
            score = 2.0 + max(0.0, float(skill.weight))
            if existing is not None:
                existing["protected"] = True
                existing["score"] = max(float(existing["score"]), score)
                existing["source"].append(f"{skill.skill_id}:{op.op}")
            elif target:
                rows.insert(min(source_rank, len(rows)), {"herb": target, "score": score, "protected": True, "source": [f"{skill.skill_id}:{op.op}"]})
            log.append({"tier": skill.skill_id, "op": op.op, "from_herb": op.from_herb, "to_herb": target, "executed": True})
    rows.sort(key=lambda r: (-float(r["score"]), r["herb"]))
    if include_a and tier_a is not None:
        for item in tier_a.backbone:
            herb = norm.normalize(str(item.get("herb", "")))
            if not herb or herb in {r["herb"] for r in rows}:
                continue
            score = float(tier_a.backbone_weight) * float(item.get("score", 0.0))
            if len(rows) < 15:
                rows.append({"herb": herb, "score": score, "protected": False, "source": ["A_BACKBONE"]})
            else:
                eligible = [(i, r) for i, r in enumerate(rows) if not r["protected"] and not r["source"][0].startswith("A_BACKBONE")]
                if eligible:
                    idx, lowest = min(eligible, key=lambda pair: float(pair[1]["score"]))
                    if score > float(lowest["score"]):
                        rows[idx] = {"herb": herb, "score": score, "protected": False, "source": ["A_BACKBONE"]}
            rows.sort(key=lambda r: (-float(r["score"]), r["herb"]))
    rows = rows[:15]
    source_map = {r["herb"]: list(r["source"]) for r in rows}
    return [r["herb"] for r in rows], source_map, log


def evaluate_op_stats(
    skill: Mapping[str, Any],
    base_rows: Sequence[Mapping[str, Any]],
    fit_rates: Mapping[str, Any],
    synonyms: TriggerSynonymTable,
    *,
    alpha: float = 3.0,
) -> list[dict[str, Any]]:
    stats: list[dict[str, Any]] = []
    ops: Sequence[SkillOp] = skill["ops"]
    for op in ops:
        applicable: list[Mapping[str, Any]] = []
        for r in base_rows:
            if not trigger_matches({"trigger": {"logic": skill["logic"], "clauses": skill["clauses"]}}, str(r["text"]), synonyms):
                continue
            base = set(r["base_herbs"])
            if (op.op == "ADD" and op.to_herb not in base) or (op.op in {"SUPPRESS", "REPLACE"} and op.from_herb in base):
                if op.op != "REPLACE" or op.to_herb not in base:
                    applicable.append(r)
        n = len(applicable)
        if op.op == "ADD":
            hits = sum(op.to_herb in set(r["gold"]) for r in applicable)
            prior = float(fit_rates.get("add_base_rate", {}).get(op.to_herb, 0.0))
            cond = empirical_bayes_rate(hits, n, prior, alpha=alpha)
            lift = cond / prior if prior > 0 else 0.0
            passed = n >= 4 and cond >= 0.25 and lift >= 1.35
            stat = {"op": op.op, "from_herb": "", "to_herb": op.to_herb, "applied": n, "hits": hits,
                    "base_rate": prior, "cond_p": cond, "lift": lift, "passed": passed}
        elif op.op == "SUPPRESS":
            hits = sum(op.from_herb not in set(r["gold"]) for r in applicable)
            prior = float(fit_rates.get("fp_by_herb", {}).get(op.from_herb, fit_rates.get("global_fp_rate", 0.0)))
            fp = empirical_bayes_rate(hits, n, prior, alpha=alpha)
            passed = n >= 3 and fp >= 0.80
            stat = {"op": op.op, "from_herb": op.from_herb, "to_herb": "", "applied": n, "hits": hits,
                    "base_rate": prior, "fp_rate": fp, "passed": passed}
        else:
            fp_hits = sum(op.from_herb not in set(r["gold"]) for r in applicable)
            fp_prior = float(fit_rates.get("fp_by_herb", {}).get(op.from_herb, fit_rates.get("global_fp_rate", 0.0)))
            fp = empirical_bayes_rate(fp_hits, n, fp_prior, alpha=alpha)
            add_hits = sum(op.to_herb in set(r["gold"]) for r in applicable)
            add_prior = float(fit_rates.get("add_base_rate", {}).get(op.to_herb, 0.0))
            add_cond = empirical_bayes_rate(add_hits, n, add_prior, alpha=alpha)
            lift = add_cond / add_prior if add_prior > 0 else 0.0
            passed = n >= 3 and fp >= 0.75 and lift >= 1.30
            stat = {"op": op.op, "from_herb": op.from_herb, "to_herb": op.to_herb, "applied": n,
                    "hits": fp_hits, "fp_base_rate": fp_prior, "fp_rate": fp, "add_base_rate": add_prior,
                    "add_hits": add_hits, "add_cond_p": add_cond, "add_lift": lift, "passed": passed}
        stats.append(stat)
    return stats


def case_scores(herbs: Sequence[str], gold: Sequence[str], core: set[str]) -> tuple[float, float]:
    f1 = f1_at_k(herbs, gold, 15)
    nc_f1 = noncore_metrics_at_k(herbs, gold, core, k=15)["f1"]
    return float(f1), float(nc_f1)


class V3Agent(EvolvingAgent):
    """Frozen v3 inference adapter with explicit Tier A/B selection and deterministic slotting."""

    name = "diffskill_v3"

    def __init__(
        self,
        llm_client: Any,
        *,
        d0_cache: Mapping[str, Prediction],
        tier_a: TierAProfile | None,
        tier_b: Sequence[TierBSkill],
        synonyms: TriggerSynonymTable,
        normalizer: HerbNormalizer | None = None,
        include_a: bool = True,
        include_b: bool = True,
        llm_apply: bool = False,
        prototypes: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        prototype_selector: Any | None = None,
        fallback_on_error: bool = True,
    ) -> None:
        super().__init__(llm_client, normalizer=normalizer, temperature=0.0, max_herbs=15)
        self.d0_cache = dict(d0_cache)
        self.tier_a = tier_a
        self.tier_b = list(tier_b)
        self.synonyms = synonyms
        self.include_a = bool(include_a)
        self.include_b = bool(include_b)
        self.llm_apply = bool(llm_apply)
        self.prototypes = dict(prototypes or {})
        self.prototype_selector = prototype_selector
        self.fallback_on_error = bool(fallback_on_error)
        self.fallback_count = 0
        self.apply_truncated = 0
        self.apply_retried = 0

    def _selected_skills(self, text: str) -> list[TierBSkill]:
        if not self.include_b:
            return []
        return [skill for skill in self.tier_b if trigger_matches(skill, text, self.synonyms)]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        d0 = self.d0_cache.get(case_input.case_id)
        if d0 is None:
            raise KeyError(f"missing read-only d0 prediction for {case_input.case_id}")
        selected = self._selected_skills(case_input.text)
        d_skill, source_map, applied = apply_skills_v3(
            d0.herbs, tier_a=self.tier_a, tier_b=selected, include_a=self.include_a,
            include_b=self.include_b, normalizer=self.normalizer,
        )
        meta = {
            "method": self.name,
            "apply_mode": "llm" if self.llm_apply else "programmatic",
            "d_skill_herbs": list(d_skill),
            "source_map": source_map,
            "triggered_skill_ids": [s.skill_id for s in selected],
            "applied_ops_programmatic": applied,
            "secondary_llm_called": bool(self.llm_apply),
            "fallback_to_d_skill": False,
            "suppressed_readded": [],
            "prototype_case_count": 0,
            "herb_parse_rejected_items": 0,
        }
        if not self.llm_apply:
            return Prediction(case_input.case_id, d_skill, list(d0.syndrome), list(d0.treatment), list(d0.formula),
                              ok=bool(d_skill), error="" if d_skill else "empty_prescription", meta=meta)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": (
                "你是中医处方锚定执行器。仅根据病例原文、程序已经排好槽的 d_skill、适用的技能操作与 Tier A 摘要生成最终处方。"
                "不得把明确抑制的药无故加回。只输出 JSON：syndrome、treatment、formula、herbs、reasoning、applied_ops。"
            )},
        ]
        b_context = [{"skill_id": s.skill_id, "trigger": s.clauses, "syndrome": s.syndrome,
                      "treatment": s.treatment, "ops": [op.to_dict() for op in s.ops]} for s in selected]
        a_context = self.tier_a.to_dict() if self.include_a and self.tier_a is not None else {}
        proto = []
        if self.include_b and self.name.endswith("proto") and self.prototype_selector is not None:
            proto = list(self.prototype_selector(case_input, selected) or [])[:3]
        elif self.include_b:
            for skill in selected:
                proto.extend(self.prototypes.get(skill.skill_id, []))
        proto = proto[:3]
        payload = {
            "case_text": case_input.text,
            "d_skill": d_skill,
            "triggered_tier_b": b_context,
            "tier_a_summary": {
                "suppress_summary": a_context.get("suppress_summary", []),
                "backbone_formula": a_context.get("backbone_formula", []),
                "rationale": a_context.get("rationale", ""),
            },
            "training_prototypes": proto if self.include_b and self.name.endswith("proto") else [],
        }
        if self.name.endswith("proto"):
            meta["prototype_case_count"] = len(payload["training_prototypes"])
        messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=False)})
        res = self.llm.chat_json(messages, task="diffskill_v3_apply", sample_id=f"v3:{self.name}:apply:{case_input.case_id}",
                                 temperature=0.0, max_tokens=2048)
        truncated = str(getattr(res, "finish_reason", "")).lower() == "length"
        if truncated or not bool(getattr(res, "ok", False)):
            retry_messages = messages + [{"role": "user", "content": "精简重试：完整返回四字段 JSON，最多15味，保留有依据的已抑制约束。"}]
            self.apply_retried += 1
            self.apply_truncated += int(truncated)
            res = self.llm.chat_json(retry_messages, task="diffskill_v3_apply", sample_id=f"v3:{self.name}:apply:{case_input.case_id}:retry_compact",
                                     temperature=0.0, max_tokens=2048)
        herbs: list[str] = []
        if bool(getattr(res, "ok", False)) and isinstance(getattr(res, "data", None), Mapping):
            raw_herbs = res.data.get("herbs")
            if raw_herbs is None:
                raw_herbs = []
            if isinstance(raw_herbs, str) and not raw_herbs.lstrip().startswith(("[", "{")):
                raw_herbs = [x.strip() for x in re.split(r"[,，、;；\n]+", raw_herbs) if x.strip()]
            herbs, rejected_items = normalize_herb_values(raw_herbs, self.normalizer)
            meta["herb_parse_rejected_items"] = rejected_items
        if not herbs:
            if not self.fallback_on_error:
                return Prediction(case_input.case_id, ok=False, error="invalid_llm_apply", meta=meta)
            self.fallback_count += 1
            meta["fallback_to_d_skill"] = True
            herbs = list(d_skill)
            data: Mapping[str, Any] = {}
        else:
            data = res.data
        suppressed = set()
        if self.include_a and self.tier_a is not None:
            suppressed.update(str(x["herb"]) for x in self.tier_a.global_suppress)
        for skill in selected:
            suppressed.update(op.from_herb for op in skill.ops if op.op == "SUPPRESS")
        meta["suppressed_readded"] = sorted(h for h in suppressed if h not in d_skill and h in herbs)
        return Prediction(
            case_input.case_id, herbs,
            normalize_terms(data.get("syndrome")),
            normalize_terms(data.get("treatment")),
            normalize_terms(data.get("formula")),
            reasoning=str(data.get("reasoning", "") or ""), ok=True,
            raw_response=str(getattr(res, "raw", "") or ""), meta=meta,
        )

    def update(self, memory: MemoryState, case_input: CaseInput, pred: Prediction, gold: CaseGold) -> None:
        raise RuntimeError("V3Agent is a frozen inference adapter; it cannot update online")

    def render_memory_text(self) -> str:
        return json.dumps({"tier_a": self.tier_a.to_dict() if self.tier_a else None,
                           "tier_b": [s.to_dict() for s in self.tier_b],
                           "include_a": self.include_a, "include_b": self.include_b}, ensure_ascii=False, sort_keys=True)

    def memory_entry_count(self) -> int:
        return int(bool(self.include_a and self.tier_a)) * int(bool(self.tier_a and (self.tier_a.global_suppress or self.tier_a.backbone))) + (len(self.tier_b) if self.include_b else 0)

    def export_state(self) -> dict[str, Any]:
        return {"version": 3, "include_a": self.include_a, "include_b": self.include_b,
                "tier_a": self.tier_a.to_dict() if self.tier_a else None,
                "tier_b": [s.to_dict() for s in self.tier_b]}

    def load_state(self, state: dict[str, Any]) -> None:
        raise RuntimeError("V3Agent state is constructed from an immutable checkpoint")

