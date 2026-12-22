#!/usr/bin/env python3
"""Offline v3 cache repair and train-only routing-bound experiments.

The cache repair path reads the existing SQLite cache with mode=ro and
immutable=1. The routing path fits every component on the approved train100;
val100 is transformed and scored only after each train-only system is fixed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import _bootstrap  # noqa: F401,E402
from rskill.data import HerbNormalizer
from rskill.methods.diffskill import SkillOp, TriggerSynonymTable
from rskill.methods.diffskill_v3 import (
    TierAProfile,
    TierBSkill,
    apply_skills_v3,
    cue_canonical,
    evaluate_op_stats,
    empirical_bayes_rate,
    fit_global_profile,
    normalize_herb_values,
    prune_passing_ops,
    skill_identity,
)
from rskill.schema import Prediction
from rskill.stats import cluster_paired_bootstrap
from rskill.baselines import estimate_tokens
from rskill.metrics import f1_at_k

import run_diffskill_pilot_v3 as v3  # noqa: E402


OUT = ROOT / "runs/diffskill_pilot_v3"
BOUND = OUT / "routing_bound"
CACHE = OUT / "cache/opencode_go.sqlite"
REPORT = ROOT / "reports/p3_v3_audit_and_routing_bound.md"
ARM_FILES = {
    "zero_shot_llm": "zero_shot_llm_val.jsonl",
    "v3_tierA_only_prog": "v3_tierA_only_prog_val.jsonl",
    "v3_tierB_only_prog": "v3_tierB_only_prog_val.jsonl",
    "v3_full_prog": "v3_full_prog_val.jsonl",
    "v3_full_llm": "v3_full_llm_val.jsonl",
    "v3_full_proto": "v3_full_proto_val.jsonl",
}
REPAIR_FILES = {
    "v3_full_llm": "clean_v3_full_llm_val.jsonl",
    "v3_full_proto": "clean_v3_full_proto_val.jsonl",
}
ALPHA = 3.0
ADD_MIN_SUPPORT = 4
ADD_MIN_SHRUNK = 0.25
ADD_MIN_LIFT = 1.35
SUPPRESS_MIN_SUPPORT = 3
SUPPRESS_MIN_SHRUNK = 0.80
REPLACE_MIN_SUPPORT = 3
REPLACE_MIN_SHRUNK_FP = 0.75
REPLACE_MIN_ADD_LIFT = 1.30


def _write_json(path: Path, data: Any) -> None:
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("Refusing write outside runs/diffskill_pilot_v3")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("Refusing write outside runs/diffskill_pilot_v3")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(dict(row), ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_cache_by_raw_hash() -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Read-only immutable cache scan; returns records indexed by raw digest."""
    uri = CACHE.resolve().as_uri() + "?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")
        records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        rows = conn.execute("SELECT key,value FROM responses WHERE endpoint_id=?", ("opencode_go",)).fetchall()
        for key, value in rows:
            item = json.loads(value)
            raw = item.get("raw")
            if isinstance(raw, str) and raw:
                records[_sha_text(raw)].append({"key": str(key), **item})
        return records, len(rows)
    finally:
        conn.close()


def _old_v3_normalize(raw_herbs: Any, normalizer: HerbNormalizer) -> list[str]:
    """Reproduce the pre-fix `str(dict)` normalization for exact audit counts."""
    value = raw_herbs or []
    if isinstance(value, str):
        value = [x.strip() for x in re.split(r"[,，、;；\n]+", value) if x.strip()]
    if not isinstance(value, (list, tuple)):
        try:
            value = list(value)
        except TypeError:
            value = []
    return list(dict.fromkeys(normalizer.normalize(str(item)) for item in value if str(item).strip()))[:15]


def _load_approved() -> tuple[Any, ...]:
    train, val, golds, d0_train, d0_val, train_ids, val_ids, audit = v3._load_train_and_val()
    if len(train) != 100 or len(val) != 100 or set(train_ids) & set(val_ids):
        raise ValueError("Approved v3 slices are not the expected disjoint 100/100")
    if len({case.text_key for case in train}) != 100 or len({case.text_key for case in val}) != 100:
        raise ValueError("Expected one distinct text_key cluster per approved case")
    raw_core, active_vocab, _ = v3.v2._load_core_definitions()
    core = {str(int(round(float(key) * 100))) if float(key) <= 1.0 else str(int(float(key))): value
            for key, value in raw_core.items()}
    normalizer = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb/herb_aliases.json",
        ptm_herbs_path=ROOT / "data/raw/PTM/data/herbs_contains.txt",
    )
    return train, val, golds, d0_train, d0_val, train_ids, val_ids, core, active_vocab, normalizer, audit


def _load_prediction_map(path: Path, expected_ids: Sequence[str]) -> dict[str, Prediction]:
    rows = _read_jsonl(path)
    preds = [Prediction.from_dict(row) for row in rows]
    result = {pred.case_id: pred for pred in preds}
    if len(preds) != len(result) or set(result) != set(expected_ids):
        raise ValueError(f"Prediction ID coverage mismatch: {path.name}")
    return result


def repair_cached_applies() -> dict[str, Any]:
    """Recover the two original apply responses by exact saved raw-response hash."""
    train, val, golds, d0_train, d0_val, train_ids, val_ids, core, active_vocab, normalizer, audit = _load_approved()
    cache_by_hash, cache_rows = _read_cache_by_raw_hash()
    arm_audit: dict[str, Any] = {}
    corrected: dict[str, dict[str, Prediction]] = {}
    new_rows: dict[str, list[dict[str, Any]]] = {}
    for arm, filename in REPAIR_FILES.items():
        old_rows = _read_jsonl(OUT / "preds" / ARM_FILES[arm])
        if len(old_rows) != 100 or {row.get("case_id") for row in old_rows} != set(val_ids):
            raise ValueError(f"Saved {arm} prediction coverage is not exactly val100")
        found: dict[str, Prediction] = {}
        repaired_rows: list[dict[str, Any]] = []
        exact_matches = ambiguous = missing = 0
        rows_with_structured_items = structured_items = old_items = changed_rows = changed_items = rejected = 0
        plain_rows_preserved = 0
        for old in old_rows:
            raw = str(old.get("raw_response") or "")
            matches = cache_by_hash.get(_sha_text(raw), []) if raw else []
            if len(matches) == 1:
                exact_matches += 1
            elif len(matches) > 1:
                ambiguous += 1
                continue
            else:
                missing += 1
                continue
            cached = matches[0]
            data = cached.get("data")
            if not cached.get("ok") or not isinstance(data, Mapping) or "herbs" not in data:
                raise ValueError(f"Exact cache response for {arm} lacks a successful herbs field")
            raw_herbs = data.get("herbs")
            raw_items = raw_herbs if isinstance(raw_herbs, (list, tuple)) else [raw_herbs]
            raw_items = [item for item in raw_items if item is not None and str(item).strip()]
            old_items += len(old.get("herbs") or [])
            dict_items = sum(isinstance(item, Mapping) for item in raw_items)
            if dict_items:
                rows_with_structured_items += 1
                structured_items += dict_items
            old_replayed = _old_v3_normalize(raw_herbs, normalizer)
            if old_replayed != list(old.get("herbs") or []):
                raise ValueError(f"Saved {arm} herbs do not match exact historical parser replay")
            herbs, rejected_count = normalize_herb_values(raw_herbs, normalizer)
            rejected += rejected_count
            if not dict_items and old_replayed != herbs:
                raise ValueError(f"Ordinary string herbs changed under the safe parser: {arm}")
            if not dict_items:
                plain_rows_preserved += 1
            if any(not isinstance(herb, str) for herb in herbs):
                raise ValueError("Safe herb parser emitted a non-string value")
            changed_items += sum(a != b for a, b in zip(old_replayed, herbs)) + abs(len(old_replayed) - len(herbs))
            if old_replayed != herbs:
                changed_rows += 1
            row = dict(old)
            meta = dict(row.get("meta") or {})
            meta.pop("prototype_case_ids", None)
            meta["herb_parse_rejected_items"] = int(rejected_count)
            meta["herb_parse_repaired_from_cache"] = True
            row["meta"] = meta
            row["herbs"] = herbs
            row["raw_response"] = ""
            row["cache_response_sha256"] = _sha_text(raw)
            repaired_rows.append(row)
            prediction_row = dict(row)
            prediction_row.pop("cache_response_sha256", None)
            found[str(old["case_id"])] = Prediction.from_dict(prediction_row)
        if exact_matches != 100 or ambiguous or missing or len(found) != 100:
            raise ValueError(f"{arm}: exact raw-response hash mapping failed (match={exact_matches}, ambiguous={ambiguous}, missing={missing})")
        corrected[arm] = found
        new_rows[arm] = repaired_rows
        arm_audit[arm] = {
            "cases": 100,
            "exact_raw_response_hash_matches": exact_matches,
            "ambiguous_matches": ambiguous,
            "missing_matches": missing,
            "rows_with_dict_herb_items": rows_with_structured_items,
            "dict_herb_items": structured_items,
            "historical_prediction_herb_items": old_items,
            "rows_without_dict_herb_items_preserved_exactly": plain_rows_preserved,
            "changed_prediction_rows": changed_rows,
            "changed_prediction_positions": changed_items,
            "rejected_dirty_items": rejected,
        }
        _write_jsonl(BOUND / "repair" / filename, repaired_rows)

    all_predictions: dict[str, dict[str, Prediction]] = {}
    for arm, filename in ARM_FILES.items():
        path = OUT / "preds" / filename
        all_predictions[arm] = corrected.get(arm) or _load_prediction_map(path, val_ids)
    metrics = {arm: v3._map_metrics(val, pred, golds, core, active_vocab)
               for arm, pred in all_predictions.items()}
    old_metrics = {arm: v3._map_metrics(val, _load_prediction_map(OUT / "preds" / ARM_FILES[arm], val_ids), golds, core, active_vocab)
                   for arm in ARM_FILES}
    original_results = json.loads((OUT / "metadata/final_results.json").read_text(encoding="utf-8"))
    saved_per_case = json.loads((OUT / "metadata/per_case_metrics.json").read_text(encoding="utf-8"))
    compare_names = [name for name in original_results["comparators"] if not name.endswith("_step500")]
    metric_data: dict[str, Any] = {arm: metrics[arm] for arm in ARM_FILES}
    for name in compare_names:
        per_case = saved_per_case.get(name)
        if not isinstance(per_case, Mapping) or set(per_case) != set(val_ids):
            raise ValueError(f"Saved comparator per-case metric coverage mismatch: {name}")
        metric_data[name] = {"per_case": per_case}
    corrected_paired = v3._paired_statistics(metric_data, val, compare_names, test_arms=list(ARM_FILES))
    snapshot = json.loads((OUT / "snapshots/final_train100_v3.json").read_text(encoding="utf-8"))
    tier_a = v3._profile_from_dict(snapshot["tier_a"])
    tier_b = [v3._skill_from_dict(item) for item in snapshot["tier_b"]]
    adoption: dict[str, Any] = {}
    for arm in ("v3_full_prog", "v3_full_llm", "v3_full_proto"):
        adoption[arm] = v3._verified_op_adoption(all_predictions[arm], d0_val, tier_b, tier_a, TriggerSynonymTable())
    group_metrics: dict[str, Any] = {}
    triggered_ids = {cid for cid, pred in corrected["v3_full_llm"].items() if pred.meta.get("triggered_skill_ids")}
    for arm in REPAIR_FILES:
        group_metrics[arm] = {}
        for group, ids in (("triggered", triggered_ids), ("untriggered", set(val_ids) - triggered_ids)):
            subset = [case for case in val if case.case_id in ids]
            subset_preds = {case.case_id: corrected[arm][case.case_id] for case in subset}
            group_metrics[arm][group] = v3._map_metrics(subset, subset_preds, golds, core, active_vocab)["summary"]
    paired_to_prog: dict[str, Any] = {}
    groups = {case.case_id: case.text_key for case in val}
    for arm in ("v3_full_llm", "v3_full_proto"):
        paired_to_prog[arm] = {}
        for metric in ("f1@15", "nc_f1@15_40"):
            left = {case.case_id: metrics[arm]["per_case"][case.case_id][metric] for case in val}
            right = {case.case_id: metrics["v3_full_prog"]["per_case"][case.case_id][metric] for case in val}
            paired_to_prog[arm][metric] = cluster_paired_bootstrap(left, right, groups, n_boot=5000, seed=42)
    results = {
        "audit": {"approved_train_n": len(train), "approved_val_n": len(val), "disjoint_text_key_n": [len({c.text_key for c in train}), len({c.text_key for c in val})],
                  "train_val_text_key_overlap": 0, "cache_sqlite_mode": "ro&immutable=1", "cache_rows": cache_rows,
                  "api_clients_instantiated": 0, "http_or_api_calls": 0, "approved_loader_audit": audit},
        "repair": arm_audit,
        "metrics_before": {arm: old_metrics[arm]["summary"] for arm in ARM_FILES},
        "metrics_after": {arm: metrics[arm]["summary"] for arm in ARM_FILES},
        "triggered_untriggered_after": group_metrics,
        "operation_adoption_after": adoption,
        "paired_to_full_program_after": paired_to_prog,
        "paired_vs_baselines_and_v2_after": corrected_paired,
        "comparators": {name: original_results["comparators"][name]["summary"] for name in compare_names},
        "original_report_metrics": {arm: original_results["arms"][arm]["summary"] for arm in ARM_FILES},
        "snapshot_sha256": original_results["training"]["snapshot_sha256"],
        "tier_a_count": {"suppression_herb_candidates": len(tier_a.global_suppress), "backbone_herb_candidates": len(tier_a.backbone), "structured_skill_count": 0},
        "tier_b_count": len(tier_b),
        "tier_b_skill": [{key: value for key, value in skill.to_dict().items() if key != "source_case_ids"}
                         for skill in tier_b],
        "tier_a_summary": list(tier_a.suppress_summary),
        "tier_a_backbone_formula": list(tier_a.backbone_formula),
        "tier_a_backbone_herbs": [item["herb"] for item in tier_a.backbone],
    }
    _write_json(BOUND / "repair" / "repair_metrics.json", results)
    return results


def repair_transition_audit() -> dict[str, Any]:
    """Compare saved dirty predictions with already-derived clean predictions offline."""
    _, val, golds, _, d0_val, _, val_ids, core, active_vocab, _, _ = _load_approved()
    snapshot = json.loads((OUT / "snapshots/final_train100_v3.json").read_text(encoding="utf-8"))
    tier_a = v3._profile_from_dict(snapshot["tier_a"])
    tier_b = [v3._skill_from_dict(raw) for raw in snapshot.get("tier_b", [])]
    synonyms = TriggerSynonymTable()
    old = {
        arm: _load_prediction_map(OUT / "preds" / ARM_FILES[arm], val_ids)
        for arm in ("v3_full_prog", "v3_full_llm", "v3_full_proto")
    }
    after = {
        "v3_full_prog": old["v3_full_prog"],
        "v3_full_llm": _load_prediction_map(BOUND / "repair" / REPAIR_FILES["v3_full_llm"], val_ids),
        "v3_full_proto": _load_prediction_map(BOUND / "repair" / REPAIR_FILES["v3_full_proto"], val_ids),
    }
    adoption_before = {
        arm: v3._verified_op_adoption(preds, d0_val, tier_b, tier_a, synonyms)
        for arm, preds in old.items()
    }
    adoption_after = {
        arm: v3._verified_op_adoption(preds, d0_val, tier_b, tier_a, synonyms)
        for arm, preds in after.items()
    }

    metric_before = {arm: v3._map_metrics(val, preds, golds, core, active_vocab)
                     for arm, preds in old.items()}
    metric_after = {arm: v3._map_metrics(val, preds, golds, core, active_vocab)
                    for arm, preds in after.items()}
    groups = {case.case_id: case.text_key for case in val}
    paired: dict[str, Any] = {}
    for arm in ("v3_full_llm", "v3_full_proto"):
        paired[arm] = {}
        for phase, metric_data in (("before", metric_before), ("after", metric_after)):
            paired[arm][phase] = {}
            for metric in ("f1@15", "nc_f1@15_40"):
                left = {case.case_id: float(metric_data[arm]["per_case"][case.case_id][metric]) for case in val}
                right = {case.case_id: float(metric_data["v3_full_prog"]["per_case"][case.case_id][metric]) for case in val}
                paired[arm][phase][metric] = cluster_paired_bootstrap(left, right, groups, n_boot=5000, seed=42)
    result = {
        "n": len(val),
        "pairing": "same val100 text_key; cluster paired bootstrap n_boot=5000, seed=42; contrast repaired arm minus full-program",
        "adoption_before": adoption_before,
        "adoption_after": adoption_after,
        "paired_to_full_program": paired,
        "nc_f1_before": {arm: metrics["summary"]["nc_f1@15_40"] for arm, metrics in metric_before.items()},
        "nc_f1_after": {arm: metrics["summary"]["nc_f1@15_40"] for arm, metrics in metric_after.items()},
        "api_clients_instantiated": 0,
        "http_or_api_calls": 0,
    }
    _write_json(BOUND / "repair_transition_metrics.json", result)
    return result


def _records(cases: Sequence[Any], d0: Mapping[str, Prediction], golds: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"case_id": case.case_id, "text": case.text, "text_key": case.text_key,
             "d0": list(dict.fromkeys(d0[case.case_id].herbs))[:15],
             "base_herbs": list(dict.fromkeys(d0[case.case_id].herbs))[:15],
             "gold": list(dict.fromkeys(golds[case.case_id].herbs))} for case in cases]


class CompletePhraseMatcher:
    """Match complete punctuation segments plus full static synonym entries."""

    _PUNCTUATION = re.compile(r"[，,。．.；;：:、！？!?（）()\[\]{}…\r\n]+")

    def __init__(self, synonyms: TriggerSynonymTable) -> None:
        self.synonyms = synonyms
        entries: set[str] = set()
        for group in synonyms.groups:
            entries.update(str(item) for item in group)
        for key, values in synonyms.llm_expansions.items():
            entries.add(str(key))
            entries.update(str(item) for item in values)
        aliases: dict[str, str] = {}
        for entry in entries:
            for variant in synonyms.variants(entry):
                surface = self._surface(variant)
                if 2 <= len(surface) <= 12:
                    aliases[surface] = cue_canonical(variant, synonyms)
        self.aliases = tuple(sorted(aliases.items(), key=lambda item: (-len(item[0]), item[0])))
        self.cache: dict[str, frozenset[str]] = {}

    @staticmethod
    def _surface(value: str) -> str:
        return re.sub(r"\s+", "", str(value).strip())

    def keys(self, text: str) -> frozenset[str]:
        cached = self.cache.get(text)
        if cached is not None:
            return cached
        found: set[str] = set()
        for raw_segment in self._PUNCTUATION.split(str(text)):
            segment = self._surface(raw_segment)
            if 2 <= len(segment) <= 12:
                found.add(cue_canonical(segment, self.synonyms))
            for alias, canonical in self.aliases:
                if alias in segment:
                    found.add(canonical)
        result = frozenset(found)
        self.cache[text] = result
        return result

    def matches(self, cue: str, text: str) -> bool:
        return cue_canonical(cue, self.synonyms) in self.keys(text)


def _assert_complete_phrase_contract() -> None:
    synonyms = TriggerSynonymTable(groups=[["发热", "身热"]], auto_word_order_prefixes=())
    matcher = CompletePhraseMatcher(synonyms)
    sample = "面色潮红，身热，扁桃体旁边有轻微齿样改变，观察到度肿大"
    keys = matcher.keys(sample)
    assert matcher.matches("发热", sample), "full synonym alias must canonicalize and match"
    assert matcher.matches("身热", "身热"), "source phrase and application matching must agree"
    assert not matcher.matches("边有轻微齿", sample), "arbitrary interior substring must not become a cue"
    assert not matcher.matches("度肿大", sample), "trailing substring must not become a cue"
    assert "边有轻微齿" not in keys and "度肿大" not in keys


def _batch_phrase_candidates(
    batch: Sequence[Any], matcher: CompletePhraseMatcher,
) -> tuple[list[str], dict[str, Any]]:
    cases_by_cue: dict[str, set[str]] = defaultdict(set)
    for case in batch:
        local = matcher.keys(case.text)
        for cue in local:
            if 2 <= len(cue) <= 12:
                cases_by_cue[cue].add(case.case_id)
    before = {cue: ids for cue, ids in cases_by_cue.items() if 2 <= len(ids) <= 16}
    remove: set[str] = set()
    cues = sorted(before)
    for short in cues:
        for long in cues:
            if len(long) <= len(short) or short not in long:
                continue
            if len(before[short] & before[long]) / max(1, len(before[short])) >= 0.80:
                remove.add(short)
                break
    kept = [cue for cue in cues if cue not in remove]
    ranked = sorted(kept, key=lambda cue: (-len(before[cue]), -len(cue), cue))
    limited = ranked[:100]
    spot_checks = {phrase: sum(cue == phrase for cue in kept) for phrase in ("度肿大", "边有轻微齿")}
    return limited, {"phrase_candidates_after_frequency": len(before), "contained_fragments_removed": len(remove),
                     "cues_after_cleaning": len(kept), "cues_removed_by_fixed_cap": max(0, len(kept) - len(limited)),
                     "exact_residual_spot_checks": spot_checks}


def _residual_ops(source_rows: Sequence[Mapping[str, Any]], *, cap_per_type: int = 12) -> list[SkillOp]:
    add = Counter()
    suppress = Counter()
    replace_ops = Counter()
    for row in source_rows:
        base, gold = set(row["d0"]), set(row["gold"])
        missing = gold - base
        false = base - gold
        add.update(missing)
        suppress.update(false)
        for source in false:
            for target in missing:
                replace_ops[(source, target)] += 1
    ops = [SkillOp("ADD", to_herb=herb) for herb, n in sorted(add.items(), key=lambda item: (-item[1], item[0]))[:cap_per_type] if n]
    ops += [SkillOp("SUPPRESS", from_herb=herb) for herb, n in sorted(suppress.items(), key=lambda item: (-item[1], item[0]))[:cap_per_type] if n]
    ops += [SkillOp("REPLACE", from_herb=source, to_herb=target)
            for (source, target), n in sorted(replace_ops.items(), key=lambda item: (-item[1], item[0]))[:cap_per_type] if n]
    return ops


def _op_quality(stat: Mapping[str, Any]) -> float:
    if stat.get("op") == "ADD":
        return float(stat.get("cond_p", 0.0)) * math.log(max(1.000001, float(stat.get("lift", 0.0))))
    if stat.get("op") == "SUPPRESS":
        prior = max(0.01, float(stat.get("base_rate", 0.0)))
        return float(stat.get("fp_rate", 0.0)) * math.log(max(1.000001, float(stat.get("fp_rate", 0.0)) / prior))
    prior = max(0.01, float(stat.get("fp_base_rate", 0.0)))
    return float(stat.get("fp_rate", 0.0)) * math.log(max(1.000001, float(stat.get("fp_rate", 0.0)) / prior)) + \
        float(stat.get("add_cond_p", 0.0)) * math.log(max(1.000001, float(stat.get("add_lift", 0.0))))


def _validate_lexical_candidates(
    train: Sequence[Any], d0: Mapping[str, Prediction], golds: Mapping[str, Any], matcher: CompletePhraseMatcher,
) -> tuple[list[TierBSkill], dict[str, Any], list[str]]:
    candidates: dict[str, tuple[TierBSkill, dict[str, Any]]] = {}
    stage = Counter()
    batch_rows: list[dict[str, Any]] = []
    spot_counts = {"度肿大": 0, "边有轻微齿": 0}
    for batch_index in range(5):
        source_cases = list(train[batch_index * 20:(batch_index + 1) * 20])
        source_ids = {case.case_id for case in source_cases}
        oob_cases = [case for case in train if case.case_id not in source_ids]
        if len(source_cases) != 20 or len(oob_cases) != 80:
            raise ValueError("Lexical route must use the ordered 5 x 20 / complement 80 partition")
        source_rows = _records(source_cases, d0, golds)
        oob_rows = _records(oob_cases, d0, golds)
        oob_ids = {str(row["case_id"]) for row in oob_rows}
        if source_ids & oob_ids:
            raise AssertionError("Lexical source and OOB evidence overlap")
        _, oob_rates = fit_global_profile(oob_rows, alpha=ALPHA)
        cues, phrase_audit = _batch_phrase_candidates(source_cases, matcher)
        for phrase, count in phrase_audit["exact_residual_spot_checks"].items():
            spot_counts[phrase] += count
        batch_count = Counter()
        for cue in cues:
            matching = [row for row in source_rows if matcher.matches(cue, str(row["text"]))]
            if len(matching) < 2:
                batch_count["removed_low_source_support"] += 1
                continue
            ops = _residual_ops(matching, cap_per_type=12)
            batch_count["source_operations"] += len(ops)
            if not ops:
                batch_count["cues_without_residual_operation"] += 1
                continue
            skill_stub = {"logic": "all_of", "clauses": [cue], "ops": ops}
            strict_oob_rows = [
                {**row, "text": cue if matcher.matches(cue, str(row["text"])) else ""}
                for row in oob_rows
            ]
            stats = evaluate_op_stats(skill_stub, strict_oob_rows, oob_rates, matcher.synonyms, alpha=ALPHA)
            kept_ops, kept_stats, pruned = prune_passing_ops(ops, stats)
            batch_count["oob_operations_evaluated"] += len(ops)
            batch_count["oob_operations_rejected"] += pruned
            for op, stat in zip(ops, stats):
                if stat.get("passed"):
                    batch_count["oob_operations_passed"] += 1
                    continue
                min_support = ADD_MIN_SUPPORT if op.op == "ADD" else (SUPPRESS_MIN_SUPPORT if op.op == "SUPPRESS" else REPLACE_MIN_SUPPORT)
                if int(stat.get("applied", 0)) < min_support:
                    batch_count["oob_rejected_low_support"] += 1
                else:
                    batch_count["oob_rejected_eb_or_lift"] += 1
            if not kept_ops:
                batch_count["cues_without_passing_oob_operation"] += 1
                continue
            ranked = sorted(zip(kept_ops, kept_stats), key=lambda pair: (-_op_quality(pair[1]), pair[0].canonical_key()))[:6]
            kept_ops = [op for op, _ in ranked]
            kept_stats = [dict(stat) for _, stat in ranked]
            identity = skill_identity("all_of", [cue], kept_ops, matcher.synonyms)
            skill = TierBSkill(
                skill_id=f"lex_{identity[:12]}", logic="all_of", clauses=[cue], syndrome=[], treatment=[],
                base_formula=[], explanation="train-only lexical residual card", ops=kept_ops,
                op_stats=kept_stats, oos_support=len({cid for row in oob_rows if matcher.matches(cue, str(row["text"]))
                                                    for cid in [str(row["case_id"])]}),
                source_folds=[batch_index + 1], weight=0.0,
            )
            skill.weight = v3._skill_weight(skill, kept_stats)
            audit = {"batch": batch_index + 1, "source_cases": len(source_ids), "oob_cases": len(oob_ids),
                     "source_oob_overlap": 0, "passing_operations": len(kept_ops),
                     "oob_operation_applications": sum(int(stat.get("applied", 0)) for stat in kept_stats),
                     "quality": sum(_op_quality(stat) for stat in kept_stats) / len(kept_stats)}
            if identity not in candidates or audit["quality"] > candidates[identity][1]["quality"]:
                candidates[identity] = (skill, audit)
            batch_count["candidate_skills_with_passing_oob_ops"] += 1
        stage.update(batch_count)
        batch_rows.append({"batch": batch_index + 1, "source_n": len(source_cases), "oob_n": len(oob_cases),
                           **phrase_audit, **dict(batch_count)})
    selected_candidates = sorted(candidates.values(), key=lambda pair: (-pair[1]["quality"], pair[0].skill_id))
    skills = [skill for skill, _ in selected_candidates]
    stage["deduplicated_candidates"] = len(skills)
    stage["raw_batch_candidate_entries"] = sum(row.get("candidate_skills_with_passing_oob_ops", 0) for row in batch_rows)
    examples = list(dict.fromkeys(skill.clauses[0] for skill in skills))[:12]
    return skills, {"stage_counts": dict(stage), "batches": batch_rows,
                    "candidate_audit": [audit for _, audit in selected_candidates],
                    "exact_residual_spot_checks": spot_counts}, examples


def _prediction_for_skills(
    case: Any, d0: Prediction, skills: Sequence[TierBSkill], profile: TierAProfile,
    matcher: CompletePhraseMatcher, normalizer: HerbNormalizer, *, include_a: bool, empty_d0: bool = False,
) -> tuple[Prediction, bool, bool]:
    active = [skill for skill in skills if matcher.matches(skill.clauses[0], case.text)]
    base = [] if empty_d0 else d0.herbs
    herbs, _, log = apply_skills_v3(base, tier_a=profile, tier_b=active, include_a=include_a,
                                    include_b=True, normalizer=normalizer)
    skill_ids = {skill.skill_id for skill in active}
    effective = any(item.get("executed") is True and item.get("tier") in skill_ids for item in log)
    return Prediction(case.case_id, herbs, ok=bool(herbs), error="" if herbs else "empty_prescription",
                      meta={"triggered_skill_ids": [skill.skill_id for skill in active],
                            "applied_ops_programmatic": log,
                            "d_skill_herbs": list(herbs),
                            "fallback_to_d_skill": False}), bool(active), effective


def _eval_skill_set(
    cases: Sequence[Any], d0: Mapping[str, Prediction], golds: Mapping[str, Any], skills: Sequence[TierBSkill],
    profile: TierAProfile, matcher: CompletePhraseMatcher, normalizer: HerbNormalizer,
    core: Mapping[str, set[str]], active_vocab: int, *, include_a: bool, empty_d0: bool = False,
) -> tuple[dict[str, Any], dict[str, Prediction], dict[str, Any]]:
    preds: dict[str, Prediction] = {}
    triggered = effective = output_lt15 = 0
    total_slots = 0
    for case in cases:
        pred, did_trigger, did_effect = _prediction_for_skills(case, d0[case.case_id], skills, profile,
                                                               matcher, normalizer, include_a=include_a,
                                                               empty_d0=empty_d0)
        preds[case.case_id] = pred
        triggered += int(did_trigger)
        effective += int(did_effect)
        total_slots += len(pred.herbs)
        output_lt15 += int(len(pred.herbs) < 15)
    metrics = v3._map_metrics(cases, preds, golds, core, active_vocab)
    return metrics, preds, {"triggered_cases": triggered, "trigger_coverage": triggered / max(1, len(cases)),
                           "effective_cases": effective, "effective_execution_coverage": effective / max(1, len(cases)),
                           "mean_output_slots": total_slots / max(1, len(cases)), "cases_with_lt15_slots": output_lt15}


def run_lexical_route(
    train: Sequence[Any], val: Sequence[Any], d0_train: Mapping[str, Prediction], d0_val: Mapping[str, Prediction],
    golds: Mapping[str, Any], profile: TierAProfile, synonyms: TriggerSynonymTable, normalizer: HerbNormalizer,
    core: Mapping[str, set[str]], active_vocab: int,
) -> dict[str, Any]:
    _assert_complete_phrase_contract()
    matcher = CompletePhraseMatcher(synonyms)
    candidates, candidate_audit, examples = _validate_lexical_candidates(train, d0_train, golds, matcher)
    pool = list(candidates[:40])
    cases_by_fold: dict[int, list[Any]] = {}
    for fold in range(1, 6):
        source_ids = {case.case_id for case in train[(fold - 1) * 20:fold * 20]}
        cases_by_fold[fold] = [case for case in train if case.case_id not in source_ids]
        if len(cases_by_fold[fold]) != 80:
            raise AssertionError("Each strict phrase candidate needs its complementary 80-case OOS set")

    def oob_f1(skills: Sequence[TierBSkill], fold: int) -> float:
        heldout = cases_by_fold[fold]
        values: list[float] = []
        for case in heldout:
            pred, _, _ = _prediction_for_skills(case, d0_train[case.case_id], skills, profile,
                                                matcher, normalizer, include_a=True)
            values.append(float(f1_at_k(pred.herbs, golds[case.case_id].herbs, 15)))
        return sum(values) / max(1, len(values))

    selected_by_fold: dict[int, list[TierBSkill]] = {fold: [] for fold in range(1, 6)}
    current_by_fold = {fold: oob_f1([], fold) for fold in range(1, 6)}
    chosen: list[TierBSkill] = []
    greedy_steps: list[dict[str, Any]] = []
    for step in range(min(40, len(pool))):
        best: tuple[float, str, TierBSkill, int, float, float] | None = None
        for candidate in pool:
            fold = int(candidate.source_folds[0])
            trial = [*selected_by_fold[fold], candidate]
            objective = oob_f1(trial, fold)
            gain = objective - current_by_fold[fold]
            item = (gain, candidate.skill_id, candidate, fold, current_by_fold[fold], objective)
            if best is None or item[:2] > best[:2]:
                best = item
        if best is None or best[0] <= 1e-12:
            break
        chosen.append(best[2])
        selected_by_fold[best[3]].append(best[2])
        pool.remove(best[2])
        current_by_fold[best[3]] = best[5]
        greedy_steps.append({"rank": len(chosen), "skill_id": best[2].skill_id,
                             "source_batch": best[3], "oos_n": 80,
                             "oob_f1_before": best[4], "oob_f1_after": best[5],
                             "oob_marginal_f1_gain": best[0]})
    grid_rows: list[dict[str, Any]] = []
    for requested_k in (5, 10, 20, 40):
        selected = chosen[:requested_k]
        for include_a in (True, False):
            metric, _, coverage = _eval_skill_set(val, d0_val, golds, selected, profile, matcher, normalizer,
                                                  core, active_vocab, include_a=include_a)
            skills_payload = [skill.to_dict() for skill in selected]
            b_tokens = estimate_tokens(json.dumps(skills_payload, ensure_ascii=False))
            a_tokens = estimate_tokens(json.dumps({"tier_a": profile.to_dict(), "tier_b": skills_payload}, ensure_ascii=False))
            grid_rows.append({"requested_k": requested_k, "actual_k": len(selected), "include_tier_a": include_a,
                              "metrics": metric["summary"], "coverage": coverage,
                              "tier_b_tokens": b_tokens, "tier_a_plus_b_tokens": a_tokens})
    return {"candidate_audit": candidate_audit, "greedy_selection": greedy_steps,
            "candidate_count": len(candidates), "greedy_shortlist_count": min(40, len(candidates)),
            "selected_count": len(chosen),
            "grid": grid_rows, "clean_phrase_examples": examples,
            "selected_spot_checks": {phrase: sum(phrase in skill.clauses for skill in chosen)
                                     for phrase in ("度肿大", "边有轻微齿")},
            "candidate_source_definition": "Complete punctuation segments (normalized 2-12 characters) or complete static TriggerSynonymTable word/alias entries found in a segment; no arbitrary character substrings.",
            "training_selection_rule": "Each ordered 20-case batch alone supplies phrase frequency and d0/gold residual operations; candidates are tested on its disjoint complementary 80 with EB alpha=3. The top 40 shortlist is ordered by OOB operation quality. Greedy marginal gains are fold-local: each candidate is compared on its own complementary 80 against d0+TierA and previously selected candidates from that same source batch only, using F1@15 (no evaluation core/vocabulary); candidates from other source batches are not applied in that fold's gain calculation. val100 is scored only after the selected order is frozen; cross-fold rule interactions are not estimated during selection."}


def _card_candidates(
    rows: Sequence[Mapping[str, Any]], global_rates: Mapping[str, Any], card_index: int,
) -> tuple[TierBSkill | None, dict[str, int]]:
    counts = Counter()
    add_herbs: set[str] = set()
    suppress_herbs: set[str] = set()
    replace_pairs: set[tuple[str, str]] = set()
    for row in rows:
        d0s, gold = set(row["d0"]), set(row["gold"])
        add_herbs.update(gold - d0s)
        suppress_herbs.update(d0s - gold)
        replace_pairs.update((source, target) for source in d0s - gold for target in gold - d0s)
    stats: list[tuple[SkillOp, dict[str, Any], float]] = []
    global_fp = float(global_rates.get("global_fp_rate", 0.0))
    for herb in sorted(add_herbs):
        applicable = [row for row in rows if herb not in set(row["d0"])]
        n = len(applicable)
        hits = sum(herb in set(row["gold"]) for row in applicable)
        base = float(global_rates.get("add_base_rate", {}).get(herb, 0.0))
        cond = empirical_bayes_rate(hits, n, base, alpha=ALPHA) if n else 0.0
        lift = cond / max(0.01, base)
        passed = n >= ADD_MIN_SUPPORT and cond >= ADD_MIN_SHRUNK and lift >= ADD_MIN_LIFT
        counts["add_candidates"] += 1
        counts["add_passed"] += int(passed)
        if passed:
            stat = {"op": "ADD", "from_herb": "", "to_herb": herb, "applied": n, "hits": hits,
                    "cond_p": cond, "base_rate": base, "lift": lift, "passed": True}
            stats.append((SkillOp("ADD", to_herb=herb), stat, cond * math.log(max(1.000001, lift))))
    for herb in sorted(suppress_herbs):
        applicable = [row for row in rows if herb in set(row["d0"])]
        n = len(applicable)
        hits = sum(herb not in set(row["gold"]) for row in applicable)
        base = float(global_rates.get("fp_by_herb", {}).get(herb, global_fp))
        fp = empirical_bayes_rate(hits, n, base, alpha=ALPHA) if n else 0.0
        passed = n >= SUPPRESS_MIN_SUPPORT and fp >= SUPPRESS_MIN_SHRUNK
        counts["suppress_candidates"] += 1
        counts["suppress_passed"] += int(passed)
        if passed:
            stat = {"op": "SUPPRESS", "from_herb": herb, "to_herb": "", "applied": n, "hits": hits,
                    "fp_rate": fp, "base_rate": base, "passed": True}
            stats.append((SkillOp("SUPPRESS", from_herb=herb), stat,
                          fp * math.log(max(1.000001, fp / max(0.01, base)))))
    for source, target in sorted(replace_pairs):
        applicable = [row for row in rows if source in set(row["d0"]) and target not in set(row["d0"])]
        n = len(applicable)
        fp_hits = sum(source not in set(row["gold"]) for row in applicable)
        add_hits = sum(target in set(row["gold"]) for row in applicable)
        fp_base = float(global_rates.get("fp_by_herb", {}).get(source, global_fp))
        add_base = float(global_rates.get("add_base_rate", {}).get(target, 0.0))
        fp = empirical_bayes_rate(fp_hits, n, fp_base, alpha=ALPHA) if n else 0.0
        cond = empirical_bayes_rate(add_hits, n, add_base, alpha=ALPHA) if n else 0.0
        lift = cond / max(0.01, add_base)
        passed = n >= REPLACE_MIN_SUPPORT and fp >= REPLACE_MIN_SHRUNK_FP and lift >= REPLACE_MIN_ADD_LIFT
        counts["replace_candidates"] += 1
        counts["replace_passed"] += int(passed)
        if passed:
            stat = {"op": "REPLACE", "from_herb": source, "to_herb": target, "applied": n,
                    "fp_rate": fp, "fp_base_rate": fp_base, "add_cond_p": cond, "add_lift": lift,
                    "passed": True}
            quality = fp * math.log(max(1.000001, fp / max(0.01, fp_base))) + cond * math.log(max(1.000001, lift))
            stats.append((SkillOp("REPLACE", from_herb=source, to_herb=target), stat, quality))
    stats.sort(key=lambda item: (-item[2], item[0].canonical_key()))
    chosen = stats[:6]
    counts["selected_operations"] = len(chosen)
    counts["passing_operations_before_cap"] = len(stats)
    if not chosen:
        return None, dict(counts)
    skill = TierBSkill(skill_id=f"card_{card_index:02d}", logic="all_of", clauses=[f"card_{card_index:02d}"],
                       syndrome=[], treatment=[], base_formula=[], explanation="train-only cluster residual card",
                       ops=[item[0] for item in chosen], op_stats=[item[1] for item in chosen],
                       weight=sum(item[2] for item in chosen) / len(chosen))
    return skill, dict(counts)


def _apply_routed(
    case: Any, d0: Prediction, selected: Sequence[tuple[TierBSkill, float]], profile: TierAProfile,
    normalizer: HerbNormalizer, *, include_a: bool, empty_d0: bool,
) -> tuple[Prediction, bool]:
    active = [replace(skill, weight=skill.weight * max(0.0, similarity)) for skill, similarity in selected if skill.ops]
    base = [] if empty_d0 else d0.herbs
    herbs, _, log = apply_skills_v3(base, tier_a=profile, tier_b=active, include_a=include_a,
                                    include_b=True, normalizer=normalizer)
    ids = {skill.skill_id for skill in active}
    effective = any(item.get("tier") in ids and item.get("executed") is True for item in log)
    return Prediction(case.case_id, herbs, ok=bool(herbs), error="" if herbs else "empty_prescription",
                      meta={"triggered_skill_ids": [skill.skill_id for skill in active],
                            "applied_ops_programmatic": log, "d_skill_herbs": list(herbs)}), effective


def _eval_routed(
    cases: Sequence[Any], d0: Mapping[str, Prediction], golds: Mapping[str, Any], similarities: Sequence[Sequence[float]],
    cards: Sequence[TierBSkill | None], profile: TierAProfile, normalizer: HerbNormalizer,
    core: Mapping[str, set[str]], active_vocab: int, *, route: str, composition: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    preds: dict[str, Prediction] = {}
    routed_nonempty = effective = slots = lt15 = 0
    empty_d0 = composition == "card_only_plus_bottom"
    include_a = composition in {"d0_plus_card_plus_A", "card_only_plus_bottom"}
    for row_i, case in enumerate(cases):
        ranked = sorted(range(len(cards)), key=lambda idx: (-float(similarities[row_i][idx]), idx))
        use = ranked[:1] if route == "top1" else ranked[:2]
        selected = [(cards[idx], float(similarities[row_i][idx])) for idx in use if cards[idx] is not None]
        routed_nonempty += int(bool(selected))
        pred, did_effect = _apply_routed(case, d0[case.case_id], selected, profile, normalizer,
                                         include_a=include_a, empty_d0=empty_d0)
        preds[case.case_id] = pred
        effective += int(did_effect)
        slots += len(pred.herbs)
        lt15 += int(len(pred.herbs) < 15)
    metrics = v3._map_metrics(cases, preds, golds, core, active_vocab)
    return metrics, {"routed_nonempty_cases": routed_nonempty,
                     "routed_nonempty_coverage": routed_nonempty / max(1, len(cases)),
                     "effective_operation_cases": effective,
                     "effective_operation_coverage": effective / max(1, len(cases)),
                     "mean_output_slots": slots / max(1, len(cases)), "cases_with_lt15_slots": lt15}


def run_cluster_routes(
    train: Sequence[Any], val: Sequence[Any], d0_train: Mapping[str, Prediction], d0_val: Mapping[str, Prediction],
    golds: Mapping[str, Any], profile: TierAProfile, normalizer: HerbNormalizer,
    core: Mapping[str, set[str]], active_vocab: int,
) -> dict[str, Any]:
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    train_rows = _records(train, d0_train, golds)
    _, global_rates = fit_global_profile(train_rows, alpha=ALPHA)
    grid: list[dict[str, Any]] = []
    card_audit: list[dict[str, Any]] = []
    for c_count in (5, 10, 15, 20):
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2,
                                     max_features=50000, sublinear_tf=True, norm="l2")
        x_train = vectorizer.fit_transform([case.text for case in train])
        model = KMeans(n_clusters=c_count, n_init=10, random_state=42, algorithm="lloyd")
        labels = model.fit_predict(x_train)
        cards: list[TierBSkill | None] = []
        counts_by_card: list[dict[str, int]] = []
        for card_idx in range(c_count):
            rows = [row for row, label in zip(train_rows, labels) if int(label) == card_idx]
            skill, audit = _card_candidates(rows, global_rates, card_idx)
            cards.append(skill)
            counts_by_card.append(audit)
        x_val = vectorizer.transform([case.text for case in val])
        similarities = cosine_similarity(x_val, model.cluster_centers_)
        card_texts = []
        for idx, skill in enumerate(cards):
            if skill is None:
                card_texts.append(f"Card {idx + 1}: no residual operation passed the training EB thresholds.")
            else:
                op_text = "; ".join(f"{op.op} {op.from_herb}->{op.to_herb}" for op in skill.ops)
                card_texts.append(f"Card {idx + 1}: {op_text}")
        pure_text_tokens = estimate_tokens("\n".join(card_texts))
        audit = {"C": c_count, "cards": c_count, "empty_cards": sum(skill is None for skill in cards),
                 "total_selected_operations": sum(len(skill.ops) for skill in cards if skill is not None),
                 "card_operation_counts": [len(skill.ops) if skill is not None else 0 for skill in cards],
                 "candidate_counts": {key: sum(item.get(key, 0) for item in counts_by_card)
                                      for key in ("add_candidates", "suppress_candidates", "replace_candidates",
                                                  "add_passed", "suppress_passed", "replace_passed",
                                                  "passing_operations_before_cap", "selected_operations")},
                 "pure_text_card_tokens": pure_text_tokens,
                 "token_estimator": "rskill.baselines.estimate_tokens over UTF-8 card headings and operation labels only; TF-IDF vectors/prototypes excluded"}
        card_audit.append(audit)
        for route in ("top1", "similarity_weighted_top2"):
            for composition in ("d0_plus_card", "d0_plus_card_plus_A", "card_only_plus_bottom"):
                metrics, coverage = _eval_routed(val, d0_val, golds, similarities, cards, profile, normalizer,
                                                 core, active_vocab, route=route, composition=composition)
                grid.append({"C": c_count, "route": route, "composition": composition,
                             "metrics": metrics["summary"], "coverage": coverage,
                             "pure_text_card_tokens": pure_text_tokens,
                             "empty_cards": audit["empty_cards"],
                             "total_selected_operations": audit["total_selected_operations"]})
    return {"card_audit": card_audit, "grid": grid,
            "train_only_fit": {"vectorizer": "char TF-IDF ngram_range=(2,5), min_df=2, max_features=50000, sublinear_tf=True, L2",
                               "clustering": "KMeans(n_init=10, random_state=42, lloyd), C in fixed grid [5,10,15,20]",
                               "routing": "cosine similarity to train-only cluster centroids; top1 or similarity-weighted top2",
                               "card_operation_thresholds": {"alpha": ALPHA, "ADD": [ADD_MIN_SUPPORT, ADD_MIN_SHRUNK, ADD_MIN_LIFT],
                                                              "SUPPRESS": [SUPPRESS_MIN_SUPPORT, SUPPRESS_MIN_SHRUNK],
                                                              "REPLACE": [REPLACE_MIN_SUPPORT, REPLACE_MIN_SHRUNK_FP, REPLACE_MIN_ADD_LIFT],
                                                              "max_operations_per_card": 6}},
            "val_used_for_selection": False}


def _tier_a_fold_oos(core: Mapping[str, set[str]], normalizer: HerbNormalizer) -> dict[str, Any]:
    f1_values: dict[str, float] = {}
    a_f1_values: dict[str, float] = {}
    nc_values: dict[str, float] = {}
    a_nc_values: dict[str, float] = {}
    fold_rows: list[dict[str, Any]] = []
    for fold_index in range(1, 6):
        data = json.loads((OUT / "folds" / f"fold_{fold_index:02d}.json").read_text(encoding="utf-8"))
        if int(data.get("fit_n", 0)) != 80 or int(data.get("heldout_n", 0)) != 20 or len(data.get("oos_rows", [])) != 20:
            raise ValueError("Existing Tier A fold artifact is not an 80/20 OOS slice")
        profile = v3._profile_from_dict(data["tier_a"])
        fold_f1 = []; fold_nc = []
        for row in data["oos_rows"]:
            cid = str(row["case_id"])
            d0 = list(row["d0_herbs"])
            gold = list(row["gold"])
            predicted = apply_skills_v3(d0, tier_a=profile, include_a=True, include_b=False,
                                        normalizer=normalizer)[0]
            d0_f1, d0_nc = v3.case_scores(d0, gold, core["40"])
            a_f1, a_nc = v3.case_scores(predicted, gold, core["40"])
            f1_values[cid] = d0_f1; a_f1_values[cid] = a_f1
            nc_values[cid] = d0_nc; a_nc_values[cid] = a_nc
            fold_f1.append(a_f1 - d0_f1); fold_nc.append(a_nc - d0_nc)
        fold_rows.append({"fold": fold_index, "n": len(data["oos_rows"]),
                          "mean_delta_f1": sum(fold_f1) / len(fold_f1),
                          "mean_delta_nc_f1": sum(fold_nc) / len(fold_nc),
                          "source_fit_n": 80, "heldout_n": 20})
    groups = {cid: cid for cid in f1_values}
    f1_test = cluster_paired_bootstrap(a_f1_values, f1_values, groups, n_boot=5000, seed=42)
    nc_test = cluster_paired_bootstrap(a_nc_values, nc_values, groups, n_boot=5000, seed=42)
    return {"folds": fold_rows, "pooled_n": len(f1_values), "pooled_delta_f1": f1_test,
            "pooled_delta_nc_f1": nc_test,
            "interpretation": "five independent held-out slices within train100; these folds also informed model selection and are not an external validation set"}


def _v2_point_est_operation_audit() -> dict[str, Any]:
    base = ROOT / "runs/diffskill_pilot_v2/preds/point_est"
    files = {"LLM": "diffskill_val.jsonl", "Proto LLM": "diffskill_proto_val.jsonl",
             "Programmatic": "diffskill_programmatic_val.jsonl"}
    result: dict[str, Any] = {}
    for label, filename in files.items():
        rows = _read_jsonl(base / filename)
        if len(rows) != 100:
            raise ValueError(f"v2 point-estimate output count mismatch: {label}")
        counts: dict[str, Counter] = defaultdict(Counter)
        for row in rows:
            ops = (row.get("meta") or {}).get("applied_ops") or []
            for op in ops:
                kind = str(op.get("op", "")).upper()
                if kind not in {"ADD", "SUPPRESS", "REPLACE"}:
                    continue
                if label == "Programmatic":
                    effect = str(op.get("effect", ""))
                    counts[kind]["denominator"] += 1
                    counts[kind]["numerator"] += int(effect in {"added_evicted_tail", "replaced_in_place", "suppressed"})
                elif isinstance(op.get("adopted"), bool):
                    counts[kind]["denominator"] += 1
                    counts[kind]["numerator"] += int(op["adopted"])
        result[label] = {kind: {"numerator": int(counts[kind]["numerator"]),
                                "denominator": int(counts[kind]["denominator"])}
                         for kind in ("ADD", "SUPPRESS", "REPLACE")}
    snapshot = json.loads((ROOT / "runs/diffskill_pilot_v2/snapshots/108635_point_est_step100.json").read_text(encoding="utf-8"))
    batch_diagnostics = snapshot.get("state", {}).get("batch_diagnostics", [])
    proposal_data = json.loads((ROOT / "runs/diffskill_pilot_v2/proposals/point_est.json").read_text(encoding="utf-8"))
    proposal_batches = Counter(int(item.get("batch_idx", -1)) for item in proposal_data.get("proposals", []))
    return {"per_case_logged_operation_entries": result,
            "point_est_batch_diagnostics_count": len(batch_diagnostics),
            "point_est_proposals_by_batch": dict(sorted(proposal_batches.items())),
            "existing_report_has_point_est_val_adoption_by_batch_table": False,
            "wilson_report_add_summary": "2/2 in reports/p3_diffskill_pilot_v2_report.md describes the Wilson default-validator section, not point-estimate per-case application entries"}


def _pct(summary: Mapping[str, Any], key: str) -> str:
    return f"{100.0 * float(summary[key]):.1f}%"


def _rate(item: Mapping[str, Any]) -> str:
    den = int(item.get("denominator", 0)); num = int(item.get("numerator", 0))
    raw_rate = item.get("rate")
    rate = float(num / den if den and raw_rate is None else (raw_rate or 0.0))
    return "NA" if not den else f"{num}/{den} ({100.0 * rate:.1f}%)"


def _best_nc_row(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not rows:
        raise ValueError("Cannot select a best route from an empty fixed grid")
    return max(rows, key=lambda row: float(row["metrics"]["nc_f1@15_40"]))


def _pct_value(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def _relative_statement(value: float, label: str, benchmark: float) -> str:
    if value > benchmark + 1e-12:
        return f"高于{label}"
    if value < benchmark - 1e-12:
        return f"低于{label}"
    return f"与{label}持平"


def _route_descriptor(row: Mapping[str, Any], *, kind: str) -> str:
    nc = float(row["metrics"]["nc_f1@15_40"])
    if kind == "cluster":
        a_on = "带 Tier A" if row["composition"] == "d0_plus_card_plus_A" else "不带 Tier A"
        if row["composition"] == "card_only_plus_bottom":
            a_on = "无 d0、带底方"
        route = "Top-1" if row["route"] == "top1" else "相似度加权 Top-2"
        return f"C={row['C']}，{route}，{a_on}，NC-F1={_pct_value(nc)}"
    return (f"请求K={row['requested_k']}，实际K={row['actual_k']}，"
            f"{'带 A' if row['include_tier_a'] else '不带 A'}，NC-F1={_pct_value(nc)}")


def _render_report(
    repair: Mapping[str, Any], routes: Mapping[str, Any], a_oos: Mapping[str, Any],
    repair_transition: Mapping[str, Any] | None = None,
) -> None:
    original = json.loads((OUT / "metadata/final_results.json").read_text(encoding="utf-8"))
    lines = [
        "# DiffSkill v3 离线审计与路由边界实验",
        "",
        "> **勘误（2026-12-21）：** v3_full_llm 与 v3_full_proto 原保存分数受 `herbs` 字典被 `str(dict)` 截断污染。本报告用只读 immutable SQLite 缓存按原始响应 SHA-256 唯一映射到 200 条 val 预测，修复后重算。原预测、原快照、原 SQLite、Judge 与旧汇总均保留；下文明确列出修复前后差异。",
        "",
        "## 执行范围与隔离",
        "",
        f"仅读取已批准 train100/val100、v3 快照、fold 结果、既有预测与汇总、指定的原始响应缓存；train/val 各为 100 个独立 text_key，交集 {repair['audit']['train_val_text_key_overlap']}。缓存通过 SQLite URI `mode=ro&immutable=1` 打开，原始响应只在内存中按 SHA-256 做精确比对；匹配后不写入原文件。API 客户端实例化 {repair['audit']['api_clients_instantiated']}，网络/API 请求 {repair['audit']['http_or_api_calls']}。新派生物仅写入 `runs/diffskill_pilot_v3/routing_bound/`。",
        "",
        "## herbs 解析修复与六臂复算",
        "",
        "每条旧预测必须由其 `raw_response` 的 SHA-256 命中唯一 SQLite 响应；没有按 JSONL 行号配对。修复器优先从 dict 的 `name`、再从 `herb` 取值；支持完整 JSON/Python literal 容器和字段名及值均完整的截断片段；未知对象或无法恢复片段拒绝并写入每条预测的拒绝计数。`ast.literal_eval` 与 JSON parser 均为安全解析，未调用 `eval`。",
        "",
        "| 臂 | 精确哈希匹配 | 含 dict 药物记录 | dict 药物项 | 旧预测药物项 | 修复后变更记录 | 拒绝脏项 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in REPAIR_FILES:
        audit = repair["repair"][arm]
        lines.append(f"| {arm} | {audit['exact_raw_response_hash_matches']}/100 | {audit['rows_with_dict_herb_items']}/100 | {audit['dict_herb_items']} | {audit['historical_prediction_herb_items']} | {audit['changed_prediction_rows']} | {audit['rejected_dirty_items']} |")
    lines += [
        "",
        "| 臂 | P@5 修前→修后 | F1@15 修前→修后 | NC-P@15 修前→修后 | NC-R@15 修前→修后 | NC-F1@15 修前→修后 | Cov@5 修前→修后 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in REPAIR_FILES:
        old = repair["metrics_before"][arm]; new = repair["metrics_after"][arm]
        lines.append(f"| {arm} | {_pct(old,'p@5')} → {_pct(new,'p@5')} | {_pct(old,'f1@15')} → {_pct(new,'f1@15')} | {_pct(old,'nc_p@15_40')} → {_pct(new,'nc_p@15_40')} | {_pct(old,'nc_r@15_40')} → {_pct(new,'nc_r@15_40')} | {_pct(old,'nc_f1@15_40')} → {_pct(new,'nc_f1@15_40')} | {_pct(old,'cov@5')} → {_pct(new,'cov@5')} |")
    lines += ["", "### 触发层与未触发层（修复后）", "", "| 臂 | 层 | n | F1@15 | NC-P@15 | NC-R@15 | NC-F1@15 |", "|---|---|---:|---:|---:|---:|---:|"]
    for arm, groups in repair["triggered_untriggered_after"].items():
        for group in ("triggered", "untriggered"):
            summary = groups[group]
            n = summary["n"]
            lines.append(f"| {arm} | {group} | {n} | {_pct(summary,'f1@15')} | {_pct(summary,'nc_p@15_40')} | {_pct(summary,'nc_r@15_40')} | {_pct(summary,'nc_f1@15_40')} |")
    if repair_transition is None:
        lines += ["", "### 操作采纳与 A 全局抑制回添（修复前后）", "", "| 臂 | REPLACE 修前 | REPLACE 修后 | A 回添修前 | A 回添修后 |", "|---|---:|---:|---:|---:|"]
        for arm in ("v3_full_prog", "v3_full_llm", "v3_full_proto"):
            rates = repair["operation_adoption_after"][arm]
            lines.append(f"| {arm} | NA | {_rate(rates['REPLACE'])} | NA | {_rate(rates['a_suppress_readd'])} |")
    else:
        lines += ["", "### REPLACE 采纳与 A 全局抑制回添（修复前后）", "",
                  "修复前/后均按同一份原始 Tier B 操作、d0、d_skill 与最终 herbs 重新核验。REPLACE 分母是已执行且来源药从 d_skill 移除、目标进入 d_skill 的机会；回添分母是 d0 含 A 全局抑制候选的药物-病例机会。", "",
                  "| 臂 | REPLACE 修前 | REPLACE 修后 | A 回添修前 | A 回添修后 |", "|---|---:|---:|---:|---:|"]
        for arm in ("v3_full_prog", "v3_full_llm", "v3_full_proto"):
            before = repair_transition["adoption_before"][arm]
            after = repair_transition["adoption_after"][arm]
            lines.append(f"| {arm} | {_rate(before['REPLACE'])} | {_rate(after['REPLACE'])} | {_rate(before['a_suppress_readd'])} | {_rate(after['a_suppress_readd'])} |")
    lines += [
        "",
        "REPLACE 的机会分母按程序已执行的 B 操作定义：d0 中有来源药、d_skill 中来源药被移除且目标药进入；最终采纳再检查输出 herbs 同时缺来源、含目标。A 回添分母是 val100 上 d0 含至少一个全局抑制候选的药物-病例机会，不是病例数。修复前表中的 0/411 指 v3_full_prog 的 A 回添率；411 是该臂的机会分母。修复后的 LLM/proto 分数和忠实度以本表为准。",
        "",
        "### 修复前后与 full-program 的配对区间",
        "",
        "按 val100 text_key 配对 bootstrap 5,000 次、seed=42；区间为各臂减 v3_full_prog。修复前项使用原始污染预测，修复后项使用干净预测。",
        "",
        "| 臂 | 阶段 | 指标 | Δ | 95% CI |",
        "|---|---|---|---:|---:|",
    ]
    if repair_transition is None:
        for arm in ("v3_full_llm", "v3_full_proto"):
            for metric in ("f1@15", "nc_f1@15_40"):
                t = repair["paired_to_full_program_after"][arm][metric]
                lines.append(f"| {arm} | after | {metric} | {t['diff']:+.3f} | [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] |")
    else:
        for arm in ("v3_full_llm", "v3_full_proto"):
            for phase in ("before", "after"):
                for metric in ("f1@15", "nc_f1@15_40"):
                    t = repair_transition["paired_to_full_program"][arm][phase][metric]
                    lines.append(f"| {arm} | {phase} | {metric} | {t['diff']:+.3f} | [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] |")

    lines += ["", "## 六臂主表（修复后）", "",
              "herbs 相关指标重新计算；Judge 治法/证候沿用已保存的 judge 文件，没有重跑。", "",
              "| 臂 | P@5 | F1@15 | NC-P@15 | NC-R@15 | NC-F1(40%) | NC-F1(30%) | NC-F1(50%) | NDCG@5 | Cov@5 | memory tokens | Judge证候等价/分 | Judge治法等价/分 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, summary in repair["metrics_after"].items():
        judge = original["arms"][arm].get("judge", {})
        syn = judge.get("syndrome", {}); trt = judge.get("treatment", {})
        syn_text = "NA" if not syn else f"{float(syn.get('equiv_rate', 0)):.1%}/{float(syn.get('mean_score', 0)):.3f}"
        trt_text = "NA" if not trt else f"{float(trt.get('equiv_rate', 0)):.1%}/{float(trt.get('mean_score', 0)):.3f}"
        memory = original["arms"][arm].get("memory_tokens", "NA")
        lines.append(f"| {arm} | {_pct(summary,'p@5')} | {_pct(summary,'f1@15')} | {_pct(summary,'nc_p@15_40')} | {_pct(summary,'nc_r@15_40')} | {_pct(summary,'nc_f1@15_40')} | {_pct(summary,'nc_f1@15_30')} | {_pct(summary,'nc_f1@15_50')} | {_pct(summary,'ndcg@5')} | {_pct(summary,'cov@5')} | {memory} | {syn_text} | {trt_text} |")
    lines += ["", "### 五个 P1 基线与六个 v2 对照的配对检验", "",
              f"F1@15 与 NC-F1@15(40%) 分别构成 Holm 族；每族 {repair['paired_vs_baselines_and_v2_after']['holm_family_n']['f1@15']} 项（6 个 v3 臂 × 11 个比较），每项按 100 个 text_key 簇 bootstrap 5,000 次、seed=42。step500 只作描述性参照。",
              "", "| v3 臂 | 比较项 | ΔF1 [95% CI] | F1 p_holm | ΔNC-F1 [95% CI] | NC p_holm |", "|---|---|---:|---:|---:|---:|"]
    for arm, comps in repair["paired_vs_baselines_and_v2_after"]["results"].items():
        for comparator, metrics in comps.items():
            f1 = metrics["f1@15"]; nc = metrics["nc_f1@15_40"]
            lines.append(f"| {arm} | {comparator} | {f1['diff']:+.3f} [{f1['ci95'][0]:+.3f},{f1['ci95'][1]:+.3f}] | {f1['p_holm']:.4f} | {nc['diff']:+.3f} [{nc['ci95'][0]:+.3f},{nc['ci95'][1]:+.3f}] | {nc['p_holm']:.4f} |")

    lines += ["", "### A/B 独立、边际与交互效应", "",
              "A−d0 是仅 A 的总效应；B−d0 是仅 B 的总效应；Full−A 表示在 A 已开时加入 B 的边际效应；Full−B 表示在 B 已开时加入 A 的边际效应。交互为 Full−A−B+d0。区间按同一 val100 配对 bootstrap，F1 与 NC-F1 分别在 5 项 Holm 族内校正。",
              "", "| 对照 | ΔF1 [95% CI] / p_holm | ΔNC-F1 [95% CI] / p_holm |", "|---|---:|---:|"]
    factor = original["factorial"]["contrasts"]
    for key, label in (("A_minus_d0", "A-only − d0"), ("B_minus_d0", "B-only − d0"),
                       ("full_minus_A", "Full-program − A-only（B边际）"),
                       ("full_minus_B", "Full-program − B-only（A边际）"),
                       ("interaction_full_minus_A_minus_B_plus_d0", "交互 Full − A − B + d0")):
        f1 = factor[f"{key}:f1@15"]; nc = factor[f"{key}:nc_f1@15_40"]
        lines.append(f"| {label} | {f1['diff']:+.3f} [{f1['ci95'][0]:+.3f},{f1['ci95'][1]:+.3f}] / {f1['p_holm']:.4f} | {nc['diff']:+.3f} [{nc['ci95'][0]:+.3f},{nc['ci95'][1]:+.3f}] / {nc['p_holm']:.4f} |")

    tier_b = repair["tier_b_skill"]
    lines += ["", "## A/B 原文、条数与五折 / 全量部署边界", "",
              f"五折各用 80 例生成/筛选、20 例 heldout。最终全量部署版本另以全部 train100 重拟合 Tier A；Tier B 合并五折候选后按 pooled OOS 和训练内贪心门槛入库。最终结构化技能总数为 **{repair['tier_a_count']['structured_skill_count'] + repair['tier_b_count']}**：Tier A 是聚合统计 profile，含 {repair['tier_a_count']['suppression_herb_candidates']} 个全局抑制药物候选、{repair['tier_a_count']['backbone_herb_candidates']} 个底方药物候选，但没有独立结构化 A Skill；Tier B 实际入库 {repair['tier_b_count']} 条。2381/374 是 Tier A/B 库 token 估计，不是技能条数。",
              "", "| 折 | fit/heldout | cue 数 | 提案数 | 有效逐字提案 | 折内 OOS 接受 | pooled OOS 候选 | 贪心入库 | A抑制/底方候选 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fold in original["training"]["folds"]:
        lines.append(f"| {fold['fold']} | {fold['fit_n']}/{fold['heldout_n']} | {fold['cue_count']} | {fold['proposal_total']} | {fold['valid_grounded_proposals']} | {fold['fold_oos_accepted']} | {fold['pooled_oos_candidates']} | {fold['greedy_selected']} | {fold['a_suppress_count']}/{fold['a_backbone_count']} |")
    lines += ["", "### 全量部署 Tier A：实际传入的摘要与底方字段", "",
              "`final_train100_v3.json` 中的 `tier_a.suppress_summary` 原样如下；这是最终全量 A 提示实际使用的摘要。", ""]
    for text in repair["tier_a_summary"]:
        lines.append(f"- {text}")
    lines += ["", f"快照 `tier_a.backbone_formula` 的实际字段是 `{json.dumps(repair['tier_a_backbone_formula'], ensure_ascii=False)}`。这是原字段本身，不是从 rationale 推断出的方名；它由折输出合并时将字符串按字符计数造成，不能当作有效方名。实际数值底方候选列表（Tier A `backbone`）为：{'、'.join(repair['tier_a_backbone_herbs'])}。字段未给出独立有效底方原文，所以这里不补写方名。", "",
              "### 唯一 Tier B 入库原文", ""]
    if tier_b:
        skill = tier_b[0]
        rationale = skill.get("rationale", {})
        ops_text = "; ".join("{}({}{}{})".format(
            op["op"], op.get("from_herb") or "", "→" if op["op"] == "REPLACE" else "",
            op.get("to_herb") or "") for op in skill.get("ops", []))
        lines += [f"- 技能 ID `{skill['skill_id']}`；trigger=`{skill['trigger']['logic']}({', '.join(skill['trigger']['clauses'])})`；唯一独立来源折 `{skill['source_folds']}`，不是五折重复复现。",
                  f"- 结构化 `rationale.syndrome`={json.dumps(rationale.get('syndrome', []), ensure_ascii=False)}；`rationale.treatment`={json.dumps(rationale.get('treatment', []), ensure_ascii=False)}。两字段在原快照中确为空数组；下方解释文本中的理法意思不能回填成结构化字段。",
                  f"- `base_formula` 原字段={json.dumps(skill.get('base_formula', []), ensure_ascii=False)}。这是快照中的 15 味药物数组，不是方名字符串；按字段原样展示。",
                  f"- `explanation`={rationale.get('explanation', '')}",
                  f"- 操作：{ops_text}；pooled OOS 触发支持={skill.get('oos_support')}；ΔF1@15={skill.get('oos_f1_delta', 0):+.6f}；ΔNC-F1@15={skill.get('oos_nc_f1_delta', 0):+.6f}。快照没有单例反事实字段，故仅报告 pooled OOS 聚合增益。"]
    lines += ["", "### Tier A 五折 heldout 增益", "",
              "按每折既有 80/20 heldout rows 逐例用该折 A profile 与同例 d0 配对重算；池化 100 条 heldout。它是训练内 OOS 证据，五折参与了权重/库筛选，不是独立外部验证。",
              "", "| 折 | n | ΔF1@15 | ΔNC-F1@15(40%) |", "|---:|---:|---:|---:|"]
    for fold in a_oos["folds"]:
        lines.append(f"| {fold['fold']} | {fold['n']} | {fold['mean_delta_f1']:+.4f} | {fold['mean_delta_nc_f1']:+.4f} |")
    lines += [f"", f"池化 100 例 A−d0：ΔF1@15={a_oos['pooled_delta_f1']['diff']:+.4f}，95% CI [{a_oos['pooled_delta_f1']['ci95'][0]:+.4f},{a_oos['pooled_delta_f1']['ci95'][1]:+.4f}]；ΔNC-F1@15={a_oos['pooled_delta_nc_f1']['diff']:+.4f}，95% CI [{a_oos['pooled_delta_nc_f1']['ci95'][0]:+.4f},{a_oos['pooled_delta_nc_f1']['ci95'][1]:+.4f}]。没有单条 A skill 的反事实，因为 A 是一组全局候选/排序 profile，不是独立技能列表。"]

    lexical = routes["lexical_strict"]
    substring = routes["lexical_substring_diagnostic"]
    lines += ["", "## 路线一：严格完整临床短语 + 五批互补 OOS", "",
              "严格候选只能是来源批文本按标点切出的完整分段（规范后 2–12 字），或静态 TriggerSynonymTable 中完整词/别名在分段内的完整命中；不会枚举分段内部任意字符子串。脚本启动时用合成短语断言确认同义别名规范匹配，并确认“边有轻微齿”“度肿大”一类非完整内部子串不会命中。训练批顺序固定为 5×20；词频只按当前来源批统计，词频 2–16，若短项被更长候选包含且 ≥80% 短项出现病例也出现该长项则去除。每批清理后候选最多100个；每个 cue 和每类操作最多提取12个来源 residual。ADD/SUPPRESS/REPLACE 仅从该 cue 的20条来源病例 d0/gold residual 提出，再在不重叠的互补80例按 α=3 EB 检验：ADD support≥4、收缩 cond_p≥0.25、lift≥1.35；SUPPRESS applied≥3、收缩 FP≥0.80；REPLACE applied≥3、收缩 FP≥0.75 且 ADD lift≥1.30。静态同义表未由 train/val 拟合；频数不跨来源批计算。", "",
              "先按互补80的操作质量选前40；随后每个候选的边际收益只在其自己的互补80例上计算，并只与同一来源批已选候选比较，使用 F1@15，不使用评测 core/NC-F1。跨来源批候选之间的联合作用不参与贪心估计；val100 不参与词频、阈值、候选排序或前缀选择，只在冻结前缀后做描述性网格评分。相较旧子串版，候选定义和训练选择范围都改变，因此两版分数差不能单独归因于短语粒度。", "",
              f"互补80门槛通过并去重的严格候选 {lexical['candidate_count']} 条；OOB 质量短名单 {lexical['greedy_shortlist_count']} 条；正边际增益训练选择 {lexical['selected_count']} 条。完整短语示例：{'、'.join(lexical['clean_phrase_examples']) or '无通过项'}。", "",
              "| 批次 | 来源例 | OOS例 | 频次后短语 | 清除包含残片 | 清理后cue | 来源操作候选 | OOS操作通过 | 支持不足 | EB/lift失败 | 有通过op的cue |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for batch in lexical["candidate_audit"]["batches"]:
        lines.append(f"| {batch['batch']} | {batch['source_n']} | {batch['oob_n']} | {batch['phrase_candidates_after_frequency']} | {batch['contained_fragments_removed']} | {batch['cues_after_cleaning']} / {batch.get('cues_removed_by_fixed_cap', 0)} cap移除 | {batch.get('source_operations', 0)} | {batch.get('oob_operations_passed', 0)} | {batch.get('oob_rejected_low_support', 0)} | {batch.get('oob_rejected_eb_or_lift', 0)} | {batch.get('candidate_skills_with_passing_oob_ops', 0)} |")
    lines.append(f"\n后置 spot-check（只核对清理结果，不参与选择）：`度肿大` 在短语池 exact count={lexical['candidate_audit']['exact_residual_spot_checks']['度肿大']}、入选技能 exact count={lexical['selected_spot_checks']['度肿大']}；`边有轻微齿` 对应 {lexical['candidate_audit']['exact_residual_spot_checks']['边有轻微齿']} / {lexical['selected_spot_checks']['边有轻微齿']}。")
    lines += ["", "### 严格完整短语版：保留训练选择前缀与固定 K 网格", "",
              "| Tier A | 请求K | 实际K | F1@15 | NC-P@15 | NC-R@15 | NC-F1@15 | TopK触发覆盖 | 操作执行覆盖 | TopK tokens | Tier A+TopK tokens |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in lexical["grid"]:
        summary = row["metrics"]; cov = row["coverage"]
        lines.append(f"| {'on' if row['include_tier_a'] else 'off'} | {row['requested_k']} | {row['actual_k']} | {_pct(summary,'f1@15')} | {_pct(summary,'nc_p@15_40')} | {_pct(summary,'nc_r@15_40')} | {_pct(summary,'nc_f1@15_40')} | {cov['trigger_coverage']:.1%} | {cov['effective_execution_coverage']:.1%} | {row['tier_b_tokens']} | {row['tier_a_plus_b_tokens']} |")
    lines += ["", "严格版 greedy 训练顺序（边际收益按同源批互补80；没有跨来源批的联合验证）：", "",
              "| rank | source batch | OOS n | skill id | OOB F1 前→后 | ΔOOB F1 |", "|---:|---:|---:|---|---:|---:|"]
    for step in lexical["greedy_selection"]:
        lines.append(f"| {step['rank']} | {step['source_batch']} | {step['oos_n']} | {step['skill_id']} | {step['oob_f1_before']:.4f}→{step['oob_f1_after']:.4f} | {step['oob_marginal_f1_gain']:+.4f} |")
    lines += ["", "### 已有任意子串版：仅作诊断参照", "",
              "这组数值来自旧候选器在标点分段中枚举任意 2–12 字连续子串；其旧 greedy 在全 train100 标签上计算 F1+NC-F1，并把评测 core 用于 NC 目标。候选粒度、收益评估数据范围与当前严格版均不同，故此表不是隔离短语粒度的单因素对照。", "",
              "| Tier A | 请求K | 实际K | F1@15 | NC-P@15 | NC-R@15 | NC-F1@15 | 触发覆盖 | 执行覆盖 | TopK tokens | Tier A+TopK tokens |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in substring["grid"]:
        summary = row["metrics"]; cov = row["coverage"]
        lines.append(f"| {'on' if row['include_tier_a'] else 'off'} | {row['requested_k']} | {row['actual_k']} | {_pct(summary,'f1@15')} | {_pct(summary,'nc_p@15_40')} | {_pct(summary,'nc_r@15_40')} | {_pct(summary,'nc_f1@15_40')} | {cov['trigger_coverage']:.1%} | {cov['effective_execution_coverage']:.1%} | {row['tier_b_tokens']} | {row['tier_a_plus_b_tokens']} |")

    cluster = routes["cluster"]
    lines += ["", "## 路线二：训练期 TF-IDF 聚类卡片与文本路由", "",
              "训练文本拟合 char TF-IDF（2–5 grams、min_df=2、max_features=50,000、sublinear TF、L2）及固定 seed=42 的 KMeans，C∈{5,10,15,20}。每卡只使用簇内训练 d0/y residual；按全 train EB prior、α=3 收缩和与路线一相同的预设阈值筛 ADD/SUPPRESS/REPLACE，每卡最多6项。val 文本只 transform，并按到训练中心的 cosine 走 Top1 或相似度加权 Top2。三个预测方式分别是 d0+卡片、d0+卡片+Tier A、仅卡片+底方（没有 d0）。没有 d0 时 SUPPRESS/REPLACE 缺少来源药而不能执行，只能由 ADD 和底方候选填充；输出未补足15味时保留实际长度。", "",
              "| C | 卡片数 | 空卡 | 候选ADD/SUP/REP | 过阈值ADD/SUP/REP | 选中操作数 | 文本卡片 tokens |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for audit in cluster["card_audit"]:
        cc = audit["candidate_counts"]
        lines.append(f"| {audit['C']} | {audit['cards']} | {audit['empty_cards']} | {cc['add_candidates']}/{cc['suppress_candidates']}/{cc['replace_candidates']} | {cc['add_passed']}/{cc['suppress_passed']}/{cc['replace_passed']} | {audit['total_selected_operations']} | {audit['pure_text_card_tokens']} |")
    lines += ["", "| C | 路由 | 预测组合 | F1@15 | NC-P@15 | NC-R@15 | NC-F1@15 | 非空卡路由覆盖 | 实际操作覆盖 | 平均输出味数 | <15味例数 | 卡片tokens |", "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in cluster["grid"]:
        summary = row["metrics"]; cov = row["coverage"]
        lines.append(f"| {row['C']} | {row['route']} | {row['composition']} | {_pct(summary,'f1@15')} | {_pct(summary,'nc_p@15_40')} | {_pct(summary,'nc_r@15_40')} | {_pct(summary,'nc_f1@15_40')} | {cov['routed_nonempty_coverage']:.1%} | {cov['effective_operation_coverage']:.1%} | {cov['mean_output_slots']:.2f} | {cov['cases_with_lt15_slots']} | {row['pure_text_card_tokens']} |")

    v2_ops = _v2_point_est_operation_audit()
    lines += ["", "## v2 点估计操作字段补查（只读）", "",
              "按 `runs/diffskill_pilot_v2/preds/point_est/` 的 per-case `meta.applied_ops` 条目逐项聚合：LLM/Proto 分母为有布尔 `adopted` 的操作条目，分子为 adopted=true；程序臂分母为有 `effect` 的操作条目，分子为 effect 表示实际执行的条目。它与 Wilson 小节既有 2/2 汇总不是同一个 experiment/分母。", "",
              "| v2 point-est arm | ADD | SUPPRESS | REPLACE |", "|---|---:|---:|---:|"]
    for arm, ops in v2_ops["per_case_logged_operation_entries"].items():
        lines.append(f"| {arm} | {_rate(ops['ADD'])} | {_rate(ops['SUPPRESS'])} | {_rate(ops['REPLACE'])} |")
    lines += [f"", f"point_est 有 {v2_ops['point_est_batch_diagnostics_count']} 个训练批次诊断记录；proposal JSON 按 batch 也有计数 `{v2_ops['point_est_proposals_by_batch']}`。既有报告的逐批表在 Wilson 小节；没有单独整理 point_est val 操作采纳的逐批表。Wilson 报告中的 ADD 2/2 是 Wilson 默认验证器，不能移用为 point_est 分母。"]

    benchmark = {
        "ExpeL": float(repair["comparators"]["expel"]["nc_f1@15_40"]),
        "kNN k10": float(repair["comparators"]["knn_k10"]["nc_f1@15_40"]),
        "v2 程序": float(repair["comparators"]["v2_point_est_prog"]["nc_f1@15_40"]),
    }
    strict_a = _best_nc_row([row for row in lexical["grid"] if row["include_tier_a"]])
    strict_no_a = _best_nc_row([row for row in lexical["grid"] if not row["include_tier_a"]])
    substring_a = _best_nc_row([row for row in substring["grid"] if row["include_tier_a"]])
    substring_no_a = _best_nc_row([row for row in substring["grid"] if not row["include_tier_a"]])
    cluster_global_best = _best_nc_row(routes["cluster"]["grid"])
    cluster_best = {
        composition: _best_nc_row([row for row in routes["cluster"]["grid"] if row["composition"] == composition])
        for composition in ("d0_plus_card", "d0_plus_card_plus_A", "card_only_plus_bottom")
    }
    strict_a_nc = float(strict_a["metrics"]["nc_f1@15_40"])
    substring_a_nc = float(substring_a["metrics"]["nc_f1@15_40"])
    cluster_a_nc = float(cluster_best["d0_plus_card_plus_A"]["metrics"]["nc_f1@15_40"])
    lines += ["", "## 结果解释、局限与 v4 建议", "",
              "六臂 clean score 仅代表该医生固定 val100。A-only 的 F1 增益大，NC-F1 配对区间跨0；B-only 的 F1 与 NC-F1 小幅下降。Full−A 与交互项按全因子配对结果解释，不能据单个被选入的 B 技能推断稳定临床规则。", "",
              f"路线分数按当前 JSON 网格动态取最大 NC-F1（只作固定 val100 描述，不回选训练库）：严格完整短语 A-on {_route_descriptor(strict_a, kind='lexical')}，A-off {_route_descriptor(strict_no_a, kind='lexical')}；旧任意子串 A-on {_route_descriptor(substring_a, kind='lexical')}、A-off {_route_descriptor(substring_no_a, kind='lexical')}。卡片全网格最高 {_route_descriptor(cluster_global_best, kind='cluster')}；分组合计的 d0+card 最佳 {_route_descriptor(cluster_best['d0_plus_card'], kind='cluster')}，d0+card+Tier A 最佳 {_route_descriptor(cluster_best['d0_plus_card_plus_A'], kind='cluster')}，仅卡片+底方最佳 {_route_descriptor(cluster_best['card_only_plus_bottom'], kind='cluster')}。与三个同医生基线的动态比较：严格短语 A-on NC-F1={_pct_value(strict_a_nc)}，{_relative_statement(strict_a_nc, 'ExpeL', benchmark['ExpeL'])}、{_relative_statement(strict_a_nc, 'kNN k10', benchmark['kNN k10'])}、{_relative_statement(strict_a_nc, 'v2 程序', benchmark['v2 程序'])}；旧子串 A-on NC-F1={_pct_value(substring_a_nc)}，{_relative_statement(substring_a_nc, 'ExpeL', benchmark['ExpeL'])}、{_relative_statement(substring_a_nc, 'kNN k10', benchmark['kNN k10'])}、{_relative_statement(substring_a_nc, 'v2 程序', benchmark['v2 程序'])}；d0+card+Tier A NC-F1={_pct_value(cluster_a_nc)}，{_relative_statement(cluster_a_nc, 'v2 程序', benchmark['v2 程序'])}、{_relative_statement(cluster_a_nc, 'ExpeL', benchmark['ExpeL'])}、{_relative_statement(cluster_a_nc, 'kNN k10', benchmark['kNN k10'])}。因此不能表述为低于三项参照。基线值从同一汇总读取：ExpeL={_pct_value(benchmark['ExpeL'])}，kNN k10={_pct_value(benchmark['kNN k10'])}，v2 point-est 程序={_pct_value(benchmark['v2 程序'])}。", "",
              "卡片不足15味时保留实际输出的去重药物列表，不填充到15；F1/NC 指标按该实际输出并在 top-15 口径下评分，报告路由覆盖、实际操作覆盖、平均输出味数和不足15例数。", "",
              "主要限制：每格固定 val100 仍小；严格短语候选的跨来源批联合作用没有在训练贪心内估计，严格版分数也可能受内部 OOB 选择影响；旧子串版还使用来源批标签参与 train100 贪心并用 core 的 NC-F1，所以两版差异不能解释为短语规则单一效应。路线二的无监督簇只表示文本相似度，不等同于证型；不同卡的 residual operation 可能被文本中心错误路由；卡片 token 是纯文本字段估计，不包括 sparse TF-IDF 索引。", "",
              "v4 建议：把完整短语/词表匹配规则固定后用嵌套训练外层估计候选与组合选择；再对 lexical/cluster route 用独立医生做外部验证；按药物层/操作层报告触发、执行、最终采纳三种覆盖；如需临床证型标签则另行标注，最后冻结模型与阈值再解封独立验证。", "",
              "## 离线复现", "", "```powershell", "$env:PYTHONDONTWRITEBYTECODE='1'", "python -B scripts/analyze_diffskill_routing_bound.py --strict-phrase-only", "python -B scripts/analyze_diffskill_routing_bound.py --render-only", "python -B -m pytest -p no:cacheprovider tests/test_diffskill_v3.py", "```", "",
              "脚本不创建 LLM client；缓存只以 `mode=ro&immutable=1` 打开。派生预测和 route JSON 仅写入 v3 `routing_bound/`。"]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true", help="render from existing routing_bound JSON without refitting")
    parser.add_argument("--strict-phrase-only", action="store_true", help="run only the strict complete-phrase lexical route and audit transitions")
    args = parser.parse_args()
    if args.render_only:
        repair = json.loads((BOUND / "repair/repair_metrics.json").read_text(encoding="utf-8"))
        routes = json.loads((BOUND / "route_results_strict_phrase.json").read_text(encoding="utf-8"))
        transition = json.loads((BOUND / "repair_transition_metrics.json").read_text(encoding="utf-8"))
        _render_report(repair, routes, routes["tier_a_fold_oos"], transition)
        print(json.dumps({"report": str(REPORT.relative_to(ROOT)), "render_only": True}, ensure_ascii=False))
        return 0
    original_routes = json.loads((BOUND / "route_results.json").read_text(encoding="utf-8"))
    train, val, golds, d0_train, d0_val, _, _, core, active_vocab, normalizer, _ = _load_approved()
    if args.strict_phrase_only:
        repair = json.loads((BOUND / "repair/repair_metrics.json").read_text(encoding="utf-8"))
    else:
        repair = repair_cached_applies()
        print("offline cache repair and corrected scoring complete", flush=True)
    snapshot = json.loads((OUT / "snapshots/final_train100_v3.json").read_text(encoding="utf-8"))
    profile = v3._profile_from_dict(snapshot["tier_a"])
    synonyms = TriggerSynonymTable()
    lexical = run_lexical_route(train, val, d0_train, d0_val, golds, profile, synonyms, normalizer, core, active_vocab)
    print("strict complete-phrase lexical route complete", flush=True)
    if args.strict_phrase_only:
        cluster = original_routes["cluster"]
        a_oos = original_routes["tier_a_fold_oos"]
    else:
        cluster = run_cluster_routes(train, val, d0_train, d0_val, golds, profile, normalizer, core, active_vocab)
        print("cluster train-only grid complete", flush=True)
        a_oos = _tier_a_fold_oos(core, normalizer)
    routes = {"lexical_strict": lexical,
              "lexical_substring_diagnostic": original_routes["lexical"],
              "cluster": cluster, "tier_a_fold_oos": a_oos,
              "cluster_val_used_for_selection": False}
    _write_json(BOUND / "route_results_strict_phrase.json", routes)
    transition = repair_transition_audit()
    _render_report(repair, routes, a_oos, transition)
    print(json.dumps({
        "report": str(REPORT.relative_to(ROOT)),
        "api_calls": transition["http_or_api_calls"],
        "lexical_candidate_count": lexical["candidate_count"],
        "lexical_selected_count": lexical["selected_count"],
        "strict_grid_rows": len(lexical["grid"]),
        "cluster_grid_rows_reused_or_refit": len(cluster["grid"]),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
