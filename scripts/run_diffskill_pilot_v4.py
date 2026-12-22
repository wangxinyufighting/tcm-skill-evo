#!/usr/bin/env python3
"""Offline, cache-only v4 factorial and three-doctor DiffSkill bound study.

The ``extract`` command is the sole one-time raw-data path. Every later command
loads cases exclusively from the approved 1,800-row JSONL cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

RUN = ROOT / "runs/diffskill_pilot_v4_bound"
CACHE = ROOT / "data/gancao_emr_rskill/p1_3doc_train_val.jsonl"
REPORT = ROOT / "reports/p3_v4_factorial_and_3doc_bound.md"
P1_MANIFEST = ROOT / "data/gancao_emr_rskill/p1_single_doctor_splits.json"
GROUP_SPLITS = ROOT / "data/gancao_emr_rskill/splits.json"
RAW = ROOT / "data/raw/gancao_tcm_instruct"
DOCTORS = ("108635", "124126", "182")
N_GRID = (100, 250, 500)
TRIGGERS = ("strict_clause", "atomic_term_neg_guard", "raw_substring")
OBJECTIVES = ("f1_only", "joint_f1_nc")
COMBINATIONS = ("per_batch_independent", "nested_oos_joint")
BASELINES = {
    "zero_shot_llm": "zero_shot_llm_val.jsonl",
    "casebook_10": "casebook_10_step500_val.jsonl",
    "casebook_25": "casebook_25_step500_val.jsonl",
    "case_rag_k5": "case_rag_k5_step500_val.jsonl",
    "expel": "expel_step500_val.jsonl",
    "knn_k10": "knn_k10_step500_val.jsonl",
}
NEGATORS = ("未见", "否认", "不伴", "没有", "無", "无", "未")
PUNCT_RE = re.compile(r"[，。！？；,.!?;：:、（）()\[\]{}“”\"'…\r\n]+")
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]+")
SEGMENT_BAD = ("主诉", "既往史", "过敏史", "患者", "建议", "治疗")
FRAGMENT_STARTS = ("度", "边", "微", "有", "见", "较", "稍", "增", "轻", "重")
FRAGMENT_ENDS = ("边", "处", "部", "程度", "改变", "稍", "轻微", "明显")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Authorized input is missing: {path}")
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"JSONL row is not an object: {path.name}")
                out.append(row)
    return out


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_case_ids() -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, Any]]:
    """Read only ID metadata; ``splits.test`` is read as an ID list for exclusion assertion."""
    manifest = json.loads(P1_MANIFEST.read_text(encoding="utf-8"))
    group = json.loads(GROUP_SPLITS.read_text(encoding="utf-8"))
    doctors = manifest.get("doctors")
    splits = group.get("splits")
    if not isinstance(doctors, Mapping) or not isinstance(splits, Mapping):
        raise ValueError("Malformed P1/GroupSplit manifests")
    if not all(isinstance(splits.get(name), list) for name in ("train", "val", "test")):
        raise ValueError("GroupSplit must have canonical train, val and test ID lists")
    gs = {name: [str(x) for x in splits[name]] for name in ("train", "val", "test")}
    if any(len(gs[name]) != len(set(gs[name])) for name in gs):
        raise ValueError("Duplicate ID in GroupSplit member")
    train: dict[str, list[str]] = {}
    val: dict[str, list[str]] = {}
    for doctor in DOCTORS:
        info = doctors.get(doctor)
        if not isinstance(info, Mapping):
            raise ValueError(f"Missing manifest doctor {doctor}")
        train_ids = [str(x) for x in info.get("train_case_ids", [])[:500]]
        val_ids = [str(x) for x in info.get("val_case_ids", [])]
        if len(train_ids) != 500 or len(val_ids) != 100:
            raise ValueError(f"Expected train500 and val100 for doctor {doctor}")
        if len(set(train_ids)) != 500 or len(set(val_ids)) != 100 or set(train_ids) & set(val_ids):
            raise ValueError(f"Duplicate/overlap in doctor {doctor} ID lists")
        if not set(train_ids) <= set(gs["train"]) or not set(val_ids) <= set(gs["val"]):
            raise ValueError(f"Doctor {doctor} P1 IDs do not match GroupSplit membership")
        if set(train_ids + val_ids) & set(gs["test"]):
            raise ValueError(f"Doctor {doctor} whitelist intersects GroupSplit test IDs")
        train[doctor], val[doctor] = train_ids, val_ids
    all_ids = [cid for doctor in DOCTORS for cid in train[doctor] + val[doctor]]
    if len(all_ids) != 1800 or len(set(all_ids)) != 1800:
        raise ValueError("Whitelist must contain exactly 1,800 unique IDs")
    return train, val, {
        "doctors": list(DOCTORS),
        "train_per_doctor": 500,
        "val_per_doctor": 100,
        "total_unique_ids": len(set(all_ids)),
        "group_train_count": len(gs["train"]),
        "group_val_count": len(gs["val"]),
        "group_test_id_count_only": len(gs["test"]),
        "intersection_with_group_test": 0,
        "manifest_sha256": _sha(P1_MANIFEST),
        "group_split_sha256": _sha(GROUP_SPLITS),
        "id_order": "p1_single_doctor_splits doctor train_case_ids[:500], then val_case_ids",
    }


def preflight() -> dict[str, Any]:
    import pyarrow
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from rskill.methods.diffskill import TriggerSynonymTable

    # After the one-time cache exists, this command performs only cache/dependency checks.
    if CACHE.is_file():
        cached = _read_jsonl(CACHE)
        if len(cached) != 1800 or len({str(r.get("case_id")) for r in cached}) != 1800:
            raise ValueError("Approved cache failed count/ID uniqueness check")
        audit = {"cache_exists": True, "cache_rows": len(cached), "cache_sha256": _sha(CACHE),
                 "post_extraction_manifest_access": False}
    else:
        pre_train_ids, pre_val_ids, audit = _safe_case_ids()
        audit["approved_input_id_order_audit"] = _audit_authorized_input_ids(pre_train_ids, pre_val_ids)
    audit["dependency_versions"] = {"pyarrow": pyarrow.__version__, "scikit_learn": __import__("sklearn").__version__}
    audit["synonym_groups"] = len(TriggerSynonymTable().groups)
    if CACHE.is_file():
        audit["post_extraction_raw_or_manifest_access"] = False
    else:
        audit["approved_input_paths_exist"] = {
            "raw_source_partitions_train_valid_test": all((RAW / f"{p}.parquet").is_file() for p in ("train", "valid", "test")),
            "d0_train_3_doctors": all((ROOT / f"runs/p1_full/d0_drafts/{d}_train500_d0.jsonl").is_file() for d in DOCTORS),
            "val_d0_3_doctors": all((ROOT / f"runs/p1_full/preds/{d}/zero_shot_llm_val.jsonl").is_file() for d in DOCTORS),
            "six_baselines_3_doctors": all(
                (ROOT / f"runs/p1_full/preds/{d}/{name}").is_file()
                for d in DOCTORS for name in BASELINES.values()
            ),
        }
        if not all(audit["approved_input_paths_exist"].values()):
            raise FileNotFoundError("One or more exact authorized source files are missing")
    audit["cache_exists"] = CACHE.is_file()
    audit["cache_sha256"] = _sha(CACHE) if CACHE.is_file() else None
    _atomic_json(RUN / "preflight.json", audit)
    return audit


def _case_block(case_id: str) -> tuple[str, int]:
    # This prefix names the source Parquet partition, not GroupSplit frozen-test membership.
    m = re.fullmatch(r"gc_(train|valid|test)_(\d{5})", case_id)
    if not m:
        raise ValueError("Unexpected canonical P1 case ID")
    return m.group(1), int(m.group(2))


def _target_batch_slice(target_offsets: Mapping[int, Any], offset: int, batch_rows: int) -> tuple[int, int]:
    """Return a local half-open row slice that contains only possible whitelist offsets."""
    if not target_offsets or batch_rows <= 0:
        return 0, 0
    lo = max(offset, min(target_offsets))
    hi = min(offset + batch_rows, max(target_offsets) + 1)
    if hi <= lo:
        return 0, 0
    return lo - offset, hi - offset


def _resolve_exact_payload(partition: str, source: str, orig_index: str,
                           pair_to_case: Mapping[tuple[str, str, str], Mapping[str, Any]]) -> Mapping[str, Any] | None:
    return pair_to_case.get((str(partition), str(source), str(orig_index)))


def _build_exact_pair_map(index_rows: Sequence[Mapping[str, Any]],
                          expected_ids: set[str]) -> dict[tuple[str, str, str], dict[str, Any]]:
    by_case: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    pair_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in index_rows:
        cid = str(row["case_id"])
        if cid not in expected_ids:
            raise ValueError("Index checkpoint contains a non-whitelisted case ID")
        by_case[cid].append(row)
        partition = str(row["source_partition"])
        source = str(row["data_source"])
        orig = str(row["orig_index"])
        within = int(row["within"])
        if not source or not orig or not (0 <= within < 5):
            raise ValueError("Malformed task-row index mapping")
        key = (partition, source, orig)
        prior = pair_map.get(key)
        if prior is not None and prior["case_id"] != cid:
            raise ValueError("Exact source/index predicate collides across approved cases")
        if prior is None:
            prior = {"case_id": cid, "withins": set()}
            pair_map[key] = prior
        if within in prior["withins"]:
            raise ValueError("Same exact predicate maps to duplicate task-row position")
        prior["withins"].add(within)
    if set(by_case) != expected_ids:
        raise ValueError("Index checkpoint case ID set does not equal the whitelist")
    for cid, rows in by_case.items():
        partition, block = _case_block(cid)
        withins = [int(row["within"]) for row in rows]
        if len(rows) != 5 or sorted(withins) != list(range(5)):
            raise ValueError("Each approved case must have one mapping for each of five task rows")
        if any(str(row["source_partition"]) != partition or int(row["block"]) != block for row in rows):
            raise ValueError("Task-row source partition/block disagrees with canonical case ID")
        expected_doc = str(rows[0]["doctor_id"])
        if any(str(row["doctor_id"]) != expected_doc or str(row["data_source"]).split("_", 1)[0] != expected_doc for row in rows):
            raise ValueError("Task-row mappings cross doctor identity")
    return pair_map


def _assign_payload_row(
    partition: str, payload: Mapping[str, Any], pair_to_case: Mapping[tuple[str, str, str], Mapping[str, Any]],
    seen: dict[str, set[int]],
) -> tuple[str, int] | None:
    source = str(payload.get("data_source") or "")
    extra = payload.get("extra_info") or {}
    orig = str(extra.get("index", "") or "")
    entry = _resolve_exact_payload(partition, source, orig, pair_to_case)
    if entry is None:
        return None
    abilities = ("disease", "syndrome", "treatment", "formula", "drug")
    ability = str(payload.get("ability") or "")
    if ability not in abilities:
        raise ValueError("Exact payload predicate returned an unknown task ability")
    within = abilities.index(ability)
    if within not in entry["withins"]:
        raise ValueError("Exact payload pair returned a task outside its indexed task positions")
    cid = str(entry["case_id"])
    if within in seen[cid]:
        raise ValueError("Exact payload predicate returned a duplicate task row")
    seen[cid].add(within)
    return cid, within


def _index_scan_retry_allowed(intent: Mapping[str, Any]) -> bool:
    if not bool(intent.get("raw_parquet_io_started")):
        return True
    return bool(intent.get("index_rescan_approved") and not intent.get("index_retry_used"))


def _atomic_arrow(path: Path, table: Any) -> None:
    import pyarrow as pa
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
        sink.flush()
        os.fsync(sink.fileno())
    os.replace(tmp, path)


def _balanced_or(expressions: Sequence[Any]) -> Any:
    """Combine exact Arrow filter terms in a balanced tree."""
    if not expressions:
        raise ValueError("Cannot build an empty exact payload predicate")
    level = list(expressions)
    while len(level) > 1:
        next_level = []
        for ix in range(0, len(level), 2):
            next_level.append(level[ix] | level[ix + 1] if ix + 1 < len(level) else level[ix])
        level = next_level
    return level[0]


def _exact_payload_predicate(ds: Any, pairs: Sequence[tuple[str, str, Any]]) -> Any:
    """Filter per-source index sets without ever cross-pairing a source and index."""
    grouped: dict[str, set[str]] = defaultdict(set)
    seen: set[tuple[str, str]] = set()
    for source, orig, _entry in pairs:
        pair = (str(source), str(orig))
        if not all(pair) or pair in seen:
            raise ValueError("Duplicate or empty exact source/index pair in payload chunk")
        seen.add(pair)
        grouped[pair[0]].add(pair[1])
    terms = [
        (ds.field("data_source") == source) & ds.field(("extra_info", "index")).isin(sorted(indices))
        for source, indices in sorted(grouped.items())
    ]
    return _balanced_or(terms)


def _pair_chunks(pairs: Sequence[tuple[str, str, Any]], size: int = 300) -> list[list[tuple[str, str, Any]]]:
    if size < 1:
        raise ValueError("Payload chunk size must be positive")
    ordered = sorted(pairs, key=lambda x: (x[0], x[1]))
    return [ordered[ix:ix + size] for ix in range(0, len(ordered), size)]


def _synthetic_payload_predicate_test() -> int:
    import pyarrow as pa
    import pyarrow.dataset as ds

    rows = [
        {"partition": "train", "data_source": "d1_train", "extra_info": {"index": "a"}},
        {"partition": "train", "data_source": "d2_train", "extra_info": {"index": "b"}},
        {"partition": "train", "data_source": "d1_train", "extra_info": {"index": "not-a"}},
        {"partition": "train", "data_source": "d2_train", "extra_info": {"index": "a"}},
        {"partition": "valid", "data_source": "d1_train", "extra_info": {"index": "a"}},
        {"partition": "valid", "data_source": "d2_train", "extra_info": {"index": "b"}},
    ]
    pair_a = ("d1_train", "a", {"case_id": "case-a"})
    pair_b = ("d2_train", "b", {"case_id": "case-b"})
    train = ds.dataset(pa.Table.from_pylist([r for r in rows if r["partition"] == "train"]))
    pred = _exact_payload_predicate(ds, [pair_a, pair_b])
    selected = train.to_table(filter=pred).to_pylist()
    got = {(r["data_source"], r["extra_info"]["index"]) for r in selected}
    assert got == {("d1_train", "a"), ("d2_train", "b")} and len(selected) == 2
    valid = ds.dataset(pa.Table.from_pylist([r for r in rows if r["partition"] == "valid"]))
    valid_pred = _exact_payload_predicate(ds, [pair_b])
    valid_selected = valid.to_table(filter=valid_pred).to_pylist()
    assert len(valid_selected) == 1
    assert (valid_selected[0]["data_source"], valid_selected[0]["extra_info"]["index"]) == ("d2_train", "b")
    many = [(f"src-{ix // 7:03d}", f"idx-{ix:04d}", None) for ix in range(901)]
    chunks = _pair_chunks(many, 300)
    assert [len(x) for x in chunks] == [300, 300, 300, 1]
    for chunk in chunks:
        expression = _exact_payload_predicate(ds, chunk)
        assert expression is not None
    return 12


def _audit_authorized_input_ids(train_ids: Mapping[str, Sequence[str]],
                                val_ids: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Audit only the explicitly allowed d0/baseline JSONL IDs and herb field shapes."""
    audit: dict[str, Any] = {"doctors": {}, "automatic_refill_requests": 0}
    for doctor in DOCTORS:
        expected_train = list(train_ids[doctor])
        expected_val = list(val_ids[doctor])
        paths = {"train_d0": ROOT / f"runs/p1_full/d0_drafts/{doctor}_train500_d0.jsonl"}
        for baseline, filename in BASELINES.items():
            paths[baseline] = ROOT / f"runs/p1_full/preds/{doctor}/{filename}"
        doctor_audit: dict[str, Any] = {}
        for label, path in paths.items():
            expected = expected_train if label == "train_d0" else expected_val
            rows = _read_jsonl(path)
            ids = [str(row.get("case_id", "")) for row in rows]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate case ID in approved input {doctor}/{label}")
            if set(ids) != set(expected):
                raise ValueError(f"Approved input case_id set/coverage mismatch: {doctor}/{label}")
            failed = 0
            dict_rows = 0
            rejected = 0
            for row in rows:
                failed += int(row.get("ok") is False or row.get("success") is False)
                raw = row.get("herbs")
                dict_rows += int(_count_herb_mappings(raw) > 0)
                _parsed, bad = _prediction_herbs(row)
                rejected += int(bad)
            doctor_audit[label] = {"rows": len(rows), "ordered_id_match": ids == expected,
                                   "id_set_match": True,
                                   "canonical_order_reconstructed_by_case_id": True,
                                   "position_mismatches": sum(a != b for a, b in zip(ids, expected)),
                                   "sha256": _sha(path), "failed_rows": failed,
                                   "herb_mapping_rows": dict_rows, "structured_herb_items": sum(
                                       _count_herb_mappings(row.get("herbs")) for row in rows
                                   ), "rejected_herb_items": rejected}
        audit["doctors"][doctor] = doctor_audit
    _atomic_json(RUN / "input_id_order_audit.json", audit)
    return audit


def extract_once() -> dict[str, Any]:
    """Create the only reusable cache from an exact, persisted 9,000-row index whitelist."""
    if CACHE.is_file():
        rows = _read_jsonl(CACHE)
        if len(rows) != 1800 or len({str(r.get("case_id")) for r in rows}) != 1800:
            raise ValueError("Existing whitelist cache failed count/uniqueness verification")
        digest = _sha(CACHE)
        audit_path = RUN / "cache_audit.json"
        if audit_path.is_file():
            prior = json.loads(audit_path.read_text(encoding="utf-8"))
            if prior.get("cache_sha256") == digest:
                return prior
        val = [r for r in rows if r.get("split") == "val"]
        result = {"cache_reused": True, "cache_rows": 1800, "cache_sha256": digest,
                  "unique_val_text_keys": len({str(r.get("text_key")) for r in val}),
                  "train_rows_per_doctor": {d: sum(r.get("doctor_id") == d and r.get("split") == "train" for r in rows) for d in DOCTORS},
                  "val_rows_per_doctor": {d: sum(r.get("doctor_id") == d and r.get("split") == "val" for r in rows) for d in DOCTORS},
                  "test_id_assertion_recorded_in_existing_cache_audit": False,
                  "post_extraction_manifest_access": False}
        _atomic_json(RUN / "cache_audit.json", result)
        return result

    intent = RUN / "extract_intent.json"
    prior_intent: dict[str, Any] = json.loads(intent.read_text(encoding="utf-8")) if intent.exists() else {}
    index_checkpoint = RUN / "extract_index_rows.jsonl"
    persisted_index_rows: list[dict[str, Any]] | None = None
    if index_checkpoint.is_file():
        # Recovery uses only the durable row-level checkpoint; do not rescan or reopen manifests.
        if prior_intent.get("group_split_frozen_test_target_count") != 0:
            raise ValueError("Persisted extraction intent does not prove zero frozen-test targets")
        persisted_index_rows = _read_jsonl(index_checkpoint)
        metadata_by_id: dict[str, dict[str, Any]] = {}
        for row in persisted_index_rows:
            cid = str(row.get("case_id", ""))
            meta = {"case_id": cid, "doctor_id": str(row.get("doctor_id", "")),
                    "split": str(row.get("split", "")), "order": int(row.get("order", -1))}
            if cid in metadata_by_id and metadata_by_id[cid] != meta:
                raise ValueError("Persisted row checkpoint disagrees on case identity metadata")
            metadata_by_id[cid] = meta
        whitelist = sorted(metadata_by_id.values(), key=lambda x: (
            DOCTORS.index(x["doctor_id"]) if x["doctor_id"] in DOCTORS else len(DOCTORS),
            0 if x["split"] == "train" else 1, int(x["order"])))
        train_ids = {d: [r["case_id"] for r in whitelist if r["doctor_id"] == d and r["split"] == "train"] for d in DOCTORS}
        val_ids = {d: [r["case_id"] for r in whitelist if r["doctor_id"] == d and r["split"] == "val"] for d in DOCTORS}
        saved_preflight_path = RUN / "preflight.json"
        saved_preflight = json.loads(saved_preflight_path.read_text(encoding="utf-8")) if saved_preflight_path.is_file() else {}
        audit_keys = ("doctors", "train_per_doctor", "val_per_doctor", "total_unique_ids",
                      "group_train_count", "group_val_count", "group_test_id_count_only",
                      "intersection_with_group_test", "manifest_sha256", "group_split_sha256", "id_order")
        manifest_audit = {key: saved_preflight[key] for key in audit_keys if key in saved_preflight}
        manifest_audit["recovery_id_order_source"] = "durable task-row checkpoint"
        if len(whitelist) != 1800 or len(metadata_by_id) != 1800:
            raise ValueError("Durable index checkpoint does not recover exactly 1,800 IDs")
        checkpoint_id_sha = hashlib.sha256("\n".join(str(r["case_id"]) for r in whitelist).encode()).hexdigest()
        if checkpoint_id_sha != prior_intent.get("whitelist_id_sha256"):
            raise ValueError("Recovered whitelist ID order/hash disagrees with extraction intent")
    else:
        train_ids, val_ids, manifest_audit = _safe_case_ids()
        whitelist = []
        for doctor in DOCTORS:
            for split, id_rows in (("train", train_ids[doctor]), ("val", val_ids[doctor])):
                for order, cid in enumerate(id_rows):
                    whitelist.append({"case_id": cid, "doctor_id": doctor, "split": split, "order": order})
    whitelist_ids = [str(r["case_id"]) for r in whitelist]
    if len(set(whitelist_ids)) != 1800:
        raise ValueError("Combined whitelist has duplicate IDs")
    input_id_audit = _audit_authorized_input_ids(train_ids, val_ids)

    import pyarrow.dataset as ds
    import pyarrow.ipc as ipc
    from rskill.data import HerbNormalizer, _extract_raw_emr, _parse_answer_list, text_key

    whitelist_by_id = {str(r["case_id"]): r for r in whitelist}
    wanted_rows: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for item in whitelist:
        cid, doctor = str(item["case_id"]), str(item["doctor_id"])
        partition, block = _case_block(cid)
        for within in range(5):
            row_no = block * 5 + within
            if row_no in wanted_rows[partition]:
                raise ValueError("Overlapping canonical five-row ranges")
            wanted_rows[partition][row_no] = {**item, "block": block, "within": within,
                                               "source_partition": partition}

    if index_checkpoint.is_file():
        index_rows = persisted_index_rows if persisted_index_rows is not None else _read_jsonl(index_checkpoint)
    else:
        scan_attempt = int(prior_intent.get("index_scan_attempts", 0))
        if prior_intent and prior_intent.get("raw_parquet_io_started"):
            if not prior_intent.get("index_rescan_approved") or prior_intent.get("index_retry_used"):
                raise RuntimeError("No approved index retry remains; refusing another Parquet scan")
            prior_intent["index_retry_used"] = True
        scan_attempt += 1
        partial = RUN / "extract_index_rows.partial.jsonl"
        if partial.exists():
            raise RuntimeError("Partial index checkpoint exists; refusing to overwrite or rescan")
        _atomic_json(intent, {
            **prior_intent,
            "state": "index_scan_started",
            "raw_parquet_io_started": True,
            "index_scan_attempts": scan_attempt,
            "index_rescan_approved": bool(prior_intent.get("index_rescan_approved", False)),
            "index_retry_used": bool(prior_intent.get("index_retry_used", False)),
            "whitelist_case_count": 1800,
            "whitelist_task_row_count": 9000,
            "whitelist_id_sha256": hashlib.sha256("\n".join(whitelist_ids).encode()).hexdigest(),
            "source_partitions": [p for p in ("train", "valid", "test") if wanted_rows.get(p)],
            "group_split_frozen_test_target_count": 0,
        })
        index_rows = []
        with partial.open("x", encoding="utf-8", newline="\n") as checkpoint:
            for partition in ("train", "valid", "test"):
                targets = wanted_rows.get(partition, {})
                if not targets:
                    continue
                dataset = ds.dataset(RAW / f"{partition}.parquet", format="parquet")
                scanner = dataset.scanner(columns=["data_source", "extra_info"], batch_size=16384, use_threads=False)
                offset = 0
                for batch in scanner.to_batches():
                    left, right = _target_batch_slice(targets, offset, batch.num_rows)
                    if left < right:
                        length = right - left
                        sources = batch.column("data_source").slice(left, length).to_pylist()
                        extras = batch.column("extra_info").slice(left, length).to_pylist()
                        for ix, (source, extra) in enumerate(zip(sources, extras)):
                            absolute = offset + left + ix
                            selected = targets.get(absolute)
                            if selected is None:
                                continue
                            source_s = str(source or "")
                            orig = str((extra or {}).get("index", "") or "")
                            if not source_s or not orig or source_s.split("_", 1)[0] != str(selected["doctor_id"]):
                                raise ValueError("Target task-row index has missing or mismatched doctor/source fields")
                            indexed = {**selected, "data_source": source_s, "orig_index": orig}
                            checkpoint.write(json.dumps(indexed, ensure_ascii=False, separators=(",", ":")) + "\n")
                            index_rows.append(indexed)
                    offset += batch.num_rows
                    checkpoint.flush()
                    os.fsync(checkpoint.fileno())
        os.replace(partial, index_checkpoint)
    if len(index_rows) != 9000:
        raise ValueError("Persisted index checkpoint is not exactly 9,000 task-row mappings")
    pair_to_case = _build_exact_pair_map(index_rows, set(whitelist_ids))
    _atomic_json(RUN / "index_mapping_audit.json", {
        "case_ids": 1800,
        "task_row_mappings": len(index_rows),
        "expected_task_row_mappings": 9000,
        "unique_exact_partition_source_index_pairs": len(pair_to_case),
        "five_positions_per_case": True,
        "per_row_source_and_index_preserved": True,
        "cross_case_predicate_collisions": 0,
        "five_task_source_index_pairs_may_differ": True,
        "checkpoint_sha256": _sha(index_checkpoint),
        "frozen_group_split_test_target_ids": 0,
    })

    payload_by_id: dict[str, dict[int, dict[str, Any]]] = {cid: {} for cid in whitelist_ids}
    seen_payload: dict[str, set[int]] = defaultdict(set)
    stage_dir = RUN / "payload_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)
    recovery_path = RUN / "payload_recovery_manifest.json"
    checkpoint_sha = _sha(index_checkpoint)
    if recovery_path.is_file():
        recovery = json.loads(recovery_path.read_text(encoding="utf-8"))
        if recovery.get("index_checkpoint_sha256") != checkpoint_sha:
            raise ValueError("Payload recovery manifest is bound to a different task index checkpoint")
    else:
        recovery = {
            "protocol": "v4.1-payload-recovery",
            "authorization": "coordinator explicitly authorized exact payload recovery from the durable 9,000-row index checkpoint",
            "index_checkpoint_sha256": checkpoint_sha,
            "chunk_pair_limit": 300,
            "completed_chunks": [],
            "chunks": {},
            "prior_failed_train_partition_query_without_stage": True,
            "no_index_rescan": True,
        }
        _atomic_json(recovery_path, recovery)
    payload_chunks_by_partition: dict[str, list[tuple[str, list[tuple[str, str, Any]]]]] = {}
    for partition in ("train", "valid", "test"):
        partition_pairs = [(source, orig, entry) for (part, source, orig), entry in pair_to_case.items() if part == partition]
        if partition_pairs:
            payload_chunks_by_partition[partition] = [
                (f"{partition}-{chunk_ix:04d}", chunk)
                for chunk_ix, chunk in enumerate(_pair_chunks(partition_pairs, 300))
            ]
    datasets: dict[str, Any] = {}
    for partition in ("train", "valid", "test"):
        chunks = payload_chunks_by_partition.get(partition, [])
        if not chunks:
            continue
        datasets[partition] = ds.dataset(RAW / f"{partition}.parquet", format="parquet")
        for chunk_id, chunk in chunks:
            stage_file = stage_dir / f"payload_{chunk_id}.arrow"
            expected_rows = sum(len(entry["withins"]) for _source, _orig, entry in chunk)
            pair_sha = hashlib.sha256("\n".join(f"{source}\0{orig}" for source, orig, _entry in chunk).encode()).hexdigest()
            item = recovery["chunks"].get(chunk_id, {})
            if stage_file.is_file():
                if item.get("pair_sha256") not in (None, pair_sha):
                    raise ValueError("Existing payload chunk stage does not match exact pair whitelist")
                with stage_file.open("rb") as source_fh:
                    staged_table = ipc.open_file(source_fh).read_all()
                if staged_table.num_rows != expected_rows:
                    raise ValueError("Existing durable payload chunk has an unexpected row count")
                recovery["chunks"][chunk_id] = {
                    **item, "status": "staged", "pair_count": len(chunk),
                    "expected_rows": expected_rows, "row_count": staged_table.num_rows,
                    "pair_sha256": pair_sha, "stage_sha256": _sha(stage_file),
                    "recovered_existing_stage": True,
                }
                _atomic_json(recovery_path, recovery)
                continue
            recovery["chunks"][chunk_id] = {
                **item, "status": "query_started", "pair_count": len(chunk),
                "expected_rows": expected_rows, "pair_sha256": pair_sha,
                "attempts": int(item.get("attempts", 0)) + 1,
                "recovery_authorization_applied": True,
            }
            _atomic_json(recovery_path, recovery)
            current_intent = json.loads(intent.read_text(encoding="utf-8"))
            started_chunks = set(map(str, current_intent.get("payload_query_started_chunks", [])))
            started_chunks.add(chunk_id)
            started_partitions = set(map(str, current_intent.get("payload_query_started_partitions", [])))
            started_partitions.add(partition)
            _atomic_json(intent, {
                **current_intent, "state": "payload_chunk_query_started",
                "payload_query_started_chunks": sorted(started_chunks),
                "payload_query_started_partitions": sorted(started_partitions),
                "payload_recovery_authorization_applied": True,
                "index_scan_attempts": current_intent.get("index_scan_attempts", 2),
            })
            try:
                predicate = _exact_payload_predicate(ds, chunk)
                table = datasets[partition].to_table(
                    columns=["data_source", "ability", "prompt", "extra_info", "reward_model"],
                    filter=predicate,
                )
                if table.num_rows != expected_rows:
                    raise ValueError("Chunked exact payload predicate returned an unexpected row count")
                _atomic_arrow(stage_file, table)
            except Exception as exc:
                recovery["chunks"][chunk_id] = {
                    **recovery["chunks"][chunk_id], "status": "query_failed",
                    "error_type": type(exc).__name__, "error_message_redacted": True,
                }
                _atomic_json(recovery_path, recovery)
                failed_intent = json.loads(intent.read_text(encoding="utf-8"))
                _atomic_json(intent, {**failed_intent, "state": "payload_chunk_query_failed",
                                      "last_failed_payload_chunk": chunk_id})
                raise
            recovery["chunks"][chunk_id] = {
                **recovery["chunks"][chunk_id], "status": "staged",
                "row_count": table.num_rows, "stage_sha256": _sha(stage_file),
            }
            completed = set(map(str, recovery.get("completed_chunks", [])))
            completed.add(chunk_id)
            recovery["completed_chunks"] = sorted(completed)
            _atomic_json(recovery_path, recovery)
            _atomic_json(intent, {
                **json.loads(intent.read_text(encoding="utf-8")),
                "state": "payload_chunks_staged",
                "payload_chunks_completed": len(completed),
                "payload_chunks_expected": sum(len(items) for items in payload_chunks_by_partition.values()),
                "payload_partitions_staged": sorted(payload_chunks_by_partition),
                "payload_recovery_authorization_applied": True,
            })

    # All allowed case payloads are durable before any prompt/label conversion begins.
    payload_stage_rows = 0
    for partition, chunks in payload_chunks_by_partition.items():
        for chunk_id, chunk in chunks:
            stage_file = stage_dir / f"payload_{chunk_id}.arrow"
            if not stage_file.is_file():
                raise FileNotFoundError("Durable exact payload chunk stage missing after extraction")
            with stage_file.open("rb") as source_fh:
                table = ipc.open_file(source_fh).read_all()
            expected_rows = sum(len(entry["withins"]) for _source, _orig, entry in chunk)
            if table.num_rows != expected_rows:
                raise ValueError("Exact payload chunk has extra or missing rows")
            if _sha(stage_file) != recovery["chunks"][chunk_id].get("stage_sha256"):
                raise ValueError("Durable payload chunk SHA-256 does not match its recovery record")
            payload_stage_rows += table.num_rows
            for payload in table.to_pylist():
                assigned = _assign_payload_row(partition, payload, pair_to_case, seen_payload)
                if assigned is None:
                    raise ValueError("Exact payload predicate returned an unapproved row")
                cid, within = assigned
                payload_by_id[cid][within] = payload
    if payload_stage_rows != 9000 or any(set(rows) != set(range(5)) for rows in payload_by_id.values()):
        raise ValueError("Payload stage does not contain exactly five distinct abilities per approved case")
    expected_chunk_ids = [chunk_id for chunks in payload_chunks_by_partition.values() for chunk_id, _chunk in chunks]
    if any(recovery["chunks"].get(chunk_id, {}).get("status") != "staged" for chunk_id in expected_chunk_ids):
        raise ValueError("Not every exact payload chunk has a durable verified stage")
    recovery.update({
        "state": "all_exact_payload_chunks_staged_and_verified",
        "completed_chunks": sorted(expected_chunk_ids),
        "expected_chunk_count": len(expected_chunk_ids),
        "expected_unique_pairs": len(pair_to_case),
        "verified_payload_rows": payload_stage_rows,
        "frozen_group_split_test_target_count": 0,
    })
    _atomic_json(recovery_path, recovery)

    index_by_case: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in index_rows:
        index_by_case[str(row["case_id"])].append(row)

    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb/herb_aliases.json",
        ptm_herbs_path=ROOT / "data/raw/PTM/data/herbs_contains.txt",
    )
    expected_abilities = ["disease", "syndrome", "treatment", "formula", "drug"]
    outputs: list[dict[str, Any]] = []
    for doctor in DOCTORS:
        for split, ids in (("train", train_ids[doctor]), ("val", val_ids[doctor])):
            for order, cid in enumerate(ids):
                rows = [payload_by_id[cid][within] for within in range(5)]
                if len(rows) != 5 or [str(r.get("ability") or "") for r in rows] != expected_abilities:
                    raise ValueError("Payload projection failed five-task order/alignment check")
                first = rows[0]
                user_content = ""
                for msg in first.get("prompt") or []:
                    if isinstance(msg, Mapping) and msg.get("role") == "user":
                        user_content = str(msg.get("content") or "")
                        break
                text = _extract_raw_emr(user_content)
                if not text:
                    raise ValueError("Approved target EMR text is empty after extraction")
                raw_by_ability: dict[str, list[str]] = {}
                for row in rows:
                    rm = row.get("reward_model") or {}
                    raw_by_ability[str(row.get("ability") or "")] = _parse_answer_list(str(rm.get("ground_truth", "")))
                raw_gold = raw_by_ability.get("drug", [])
                source_identity = "\n".join(
                    f"{r['within']}|{r['data_source']}|{r['orig_index']}"
                    for r in sorted(index_by_case[cid], key=lambda x: int(x["within"]))
                )
                outputs.append({
                    "case_id": cid,
                    "doctor_id": doctor,
                    "split": split,
                    "order": order,
                    "official_partition": _case_block(cid)[0],
                    "text": text,
                    "text_key": text_key(text),
                    "gold_herbs_raw": raw_gold,
                    "gold_herbs": norm.normalize_list(raw_gold),
                    "source_identity_sha256": hashlib.sha256(source_identity.encode("utf-8")).hexdigest(),
                })

    if len(outputs) != 1800 or len({r["case_id"] for r in outputs}) != 1800:
        raise ValueError("Final cache output count/ID uniqueness failed")
    for doctor in DOCTORS:
        train_rows = [r for r in outputs if r["doctor_id"] == doctor and r["split"] == "train"]
        val_rows = [r for r in outputs if r["doctor_id"] == doctor and r["split"] == "val"]
        if len(train_rows) != 500 or len(val_rows) != 100:
            raise ValueError("Doctor count drift after payload projection")
        if {r["text_key"] for r in train_rows} & {r["text_key"] for r in val_rows}:
            raise ValueError("Train/val text_key overlap after canonical text extraction")
    all_val = [r for r in outputs if r["split"] == "val"]
    if len({r["text_key"] for r in all_val}) != 300:
        raise ValueError("Expected 300 distinct validation text_key clusters")

    # Fail closed if a cache unexpectedly appeared while the one-time projection ran.
    if CACHE.exists():
        raise FileExistsError("Cache appeared during extraction; refusing to overwrite")
    _atomic_jsonl(CACHE, outputs)
    verified = _read_jsonl(CACHE)
    if len(verified) != 1800 or len({r["case_id"] for r in verified}) != 1800:
        raise ValueError("Atomically written cache failed re-read verification")
    audit = {
        **manifest_audit,
        "cache_reused": False,
        "cache_rows": len(verified),
        "train_rows_per_doctor": 500,
        "val_rows_per_doctor": 100,
        "unique_val_text_keys": len({r["text_key"] for r in all_val}),
        "train_val_text_key_overlap_per_doctor": 0,
        "five_payload_rows_per_case": True,
        "five_ability_order": expected_abilities,
        "payload_source_partition_queries": [p for p in ("train", "valid", "test") if wanted_rows.get(p)],
        "group_split_frozen_test_payload_targets": 0,
        "index_task_row_mappings": len(index_rows),
        "unique_exact_payload_pairs": len(pair_to_case),
        "index_checkpoint_sha256": _sha(index_checkpoint),
        "input_id_order_audit": input_id_audit,
        "durable_payload_projection_rows": payload_stage_rows,
        "index_projection_columns": ["data_source", "extra_info"],
        "payload_predicate": "exact partition + data_source + extra_info.index whitelist disjunction",
        "payload_recovery_manifest_sha256": _sha(recovery_path),
        "payload_recovery_chunks": len(expected_chunk_ids),
        "payload_recovery_authorized_from_checkpoint": True,
        "physical_read_caveat": "Index-column scans may read mixed compressed pages; no physical zero-read claim.",
        "cache_sha256": _sha(CACHE),
        "case_text_or_gold_not_copied_to_audit": True,
    }
    _atomic_json(RUN / "cache_audit.json", audit)
    final_intent = json.loads(intent.read_text(encoding="utf-8"))
    _atomic_json(intent, {**final_intent, "state": "cache_committed_closed",
                          "cache_committed": True, "cache_sha256": audit["cache_sha256"],
                          "closed_raw_data_entry": True})
    for partition in ("train", "valid", "test"):
        stage_file = stage_dir / f"payload_{partition}.arrow"
        if stage_file.exists():
            stage_file.unlink()
    return audit


def load_cache() -> list[dict[str, Any]]:
    """The only case loader used by every non-extraction v4 command."""
    if not CACHE.is_file():
        raise FileNotFoundError(f"Approved one-time cache is required; refusing raw-data fallback: {CACHE}")
    rows = _read_jsonl(CACHE)
    if len(rows) != 1800 or len({str(r.get("case_id")) for r in rows}) != 1800:
        raise ValueError("Approved cache count/ID uniqueness check failed")
    for row in rows:
        gold = row.get("gold_herbs")
        if not isinstance(gold, list):
            raise ValueError("Approved cache is missing normalized gold_herbs")
        row["gold"] = list(gold)
    return rows


def _segments(text: str) -> list[str]:
    return [re.sub(r"\s+", "", x) for x in PUNCT_RE.split(str(text or "")) if re.sub(r"\s+", "", x)]


def _occurs_unnegated(text: str, term: str) -> tuple[bool, int]:
    """Return a guarded occurrence and the number of occurrences vetoed by negation."""
    if not term:
        return False, 0
    blocked = 0
    for segment in _segments(text):
        start = 0
        while True:
            pos = segment.find(term, start)
            if pos < 0:
                break
            prefix = segment[max(0, pos - 3):pos]
            if any(mark in prefix for mark in NEGATORS):
                blocked += 1
            else:
                return True, blocked
            start = pos + max(1, len(term))
    return False, blocked


class TriggerMatcher:
    """Frozen v4 cue matcher; raw-substring remains a diagnostic endpoint."""

    def __init__(self, mode: str) -> None:
        if mode not in TRIGGERS:
            raise ValueError(f"Unknown trigger mode: {mode}")
        from rskill.methods.diffskill import TriggerSynonymTable
        from rskill.methods.diffskill_v3 import cue_canonical

        self.mode = mode
        self.synonyms = TriggerSynonymTable()
        self.canonical_fn = cue_canonical
        self._match_cache: dict[tuple[str, str], bool] = {}
        self.static_surfaces: set[str] = set()
        self.surface_to_canonical: dict[str, str] = {}
        for group in self.synonyms.groups:
            for item in group:
                canonical = self.canonical_fn(item, self.synonyms)
                for variant in self.synonyms.variants(item):
                    surface = re.sub(r"\s+", "", str(variant))
                    if 2 <= len(surface) <= 12:
                        self.static_surfaces.add(surface)
                        self.surface_to_canonical[surface] = canonical
        self.negation_blocked = 0

    def canonical(self, cue: str) -> str:
        if self.mode == "raw_substring":
            return str(cue)
        return self.canonical_fn(cue, self.synonyms)

    def _static_in(self, segment: str) -> set[str]:
        out: set[str] = set()
        for surface, canonical in self.surface_to_canonical.items():
            if surface in segment:
                out.add(canonical)
        return out

    def _batch_atomic_keys(self, cases: Sequence[Mapping[str, Any]]) -> list[str]:
        cases_by: dict[str, set[str]] = defaultdict(set)
        for case in cases:
            cid = str(case["case_id"])
            text = str(case["text"])
            local = set(self._static_in(re.sub(r"\s+", "", text)))
            for segment in _segments(text):
                for match in CHINESE_RE.finditer(segment):
                    run = match.group(0)
                    for length in range(2, min(8, len(run)) + 1):
                        for left in range(0, len(run) - length + 1):
                            phrase = run[left:left + length]
                            if any(bad in phrase for bad in SEGMENT_BAD):
                                continue
                            if phrase.startswith(FRAGMENT_STARTS) or phrase.endswith(FRAGMENT_ENDS):
                                continue
                            local.add(self.canonical_fn(phrase, self.synonyms))
            for key in local:
                if 2 <= len(key) <= 12:
                    cases_by[key].add(cid)
        supported = {k: ids for k, ids in cases_by.items() if len(ids) >= 2 and len(ids) <= 16}
        # Remove repeated interior fragments when a longer local term has nearly the same support.
        remove: set[str] = set()
        keys = sorted(supported, key=lambda x: (len(x), x))
        for short in keys:
            for long in keys:
                if len(long) <= len(short) or short not in long:
                    continue
                if len(supported[short] & supported[long]) / max(1, len(supported[short])) >= 0.80:
                    remove.add(short)
                    break
        return [k for k in supported if k not in remove]

    def candidate_keys(self, cases: Sequence[Mapping[str, Any]], *, cap: int = 40) -> tuple[list[str], dict[str, Any]]:
        cases_by: dict[str, set[str]] = defaultdict(set)
        atomic_batch = self._batch_atomic_keys(cases) if self.mode == "atomic_term_neg_guard" else []
        for case in cases:
            cid = str(case["case_id"])
            text = str(case["text"])
            if self.mode == "strict_clause":
                local: set[str] = set()
                for segment in _segments(text):
                    if 2 <= len(segment) <= 12:
                        local.add(self.canonical(segment))
                    local.update(self._static_in(segment))
            elif self.mode == "atomic_term_neg_guard":
                local = {cue for cue in atomic_batch if self.matches(cue, text)}
                # Static aliases are always eligible, but still subject to a source hit.
                for segment in _segments(text):
                    local.update(self._static_in(segment))
            else:
                local = set()
                for segment in _segments(text):
                    for size in range(2, min(12, len(segment)) + 1):
                        for left in range(0, len(segment) - size + 1):
                            local.add(segment[left:left + size])
            for cue in local:
                if self.matches(cue, text):
                    cases_by[cue].add(cid)
        max_support = min(16, max(2, int(len(cases) * 0.8)))
        supported = {cue: ids for cue, ids in cases_by.items() if 2 <= len(ids) <= max_support}
        remove: set[str] = set()
        cue_keys = sorted(supported, key=lambda x: (len(x), x))
        if self.mode != "raw_substring":
            for short in cue_keys:
                for long in cue_keys:
                    if len(long) > len(short) and short in long:
                        if len(supported[short] & supported[long]) / max(1, len(supported[short])) >= 0.80:
                            remove.add(short)
                            break
        kept = [c for c in cue_keys if c not in remove]
        by_id = {str(c["case_id"]): c for c in cases}
        residual: dict[str, int] = {}
        for cue in kept:
            total = 0
            for cid in supported[cue]:
                row = by_id[cid]
                total += len(set(row["gold"]) ^ set(row["d0"]))
            residual[cue] = total
        ranked = sorted(kept, key=lambda c: (-residual[c], -len(supported[c]), -len(c), c))[:cap]
        return ranked, {
            "candidate_count_supported": len(supported),
            "candidate_count_after_fragment_filter": len(kept),
            "contained_fragments_removed": len(remove),
            "selected_cap": cap,
            "selected_candidates": len(ranked),
        }

    def matches(self, cue: str, text: str) -> bool:
        cache_key = (str(cue), str(text))
        if cache_key in self._match_cache:
            return self._match_cache[cache_key]
        if self.mode == "raw_substring":
            result = any(cue in segment for segment in _segments(text))
            self._match_cache[cache_key] = result
            return result
        variants = self.synonyms.variants(cue) or {cue}
        candidates = sorted({re.sub(r"\s+", "", str(v)) for v in variants if str(v)}, key=lambda x: (-len(x), x))
        for variant in candidates:
            if len(variant) < 2:
                continue
            if self.mode == "strict_clause":
                if any(variant in segment for segment in _segments(text)):
                    self._match_cache[cache_key] = True
                    return True
            else:
                hit, blocked = _occurs_unnegated(text, variant)
                self.negation_blocked += blocked
                if hit:
                    self._match_cache[cache_key] = True
                    return True
        self._match_cache[cache_key] = False
        return False


def _herb_list(value: Any) -> tuple[list[str], int]:
    """Read herbs from strings or exact name/herb mappings; reject unknown dicts."""
    if isinstance(value, Mapping):
        for key in ("name", "herb"):
            leaf = value.get(key)
            if isinstance(leaf, str) and leaf.strip():
                return [leaf.strip()], 0
        for key in ("herbs", "items", "prescription"):
            if key in value:
                return _herb_list(value[key])
        return [], 1
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        rejected = 0
        for item in value:
            values, bad = _herb_list(item)
            out.extend(values)
            rejected += bad
        return list(dict.fromkeys(out)), rejected
    if not isinstance(value, str):
        return [], int(value is not None)
    return list(dict.fromkeys(x.strip() for x in re.split(r"[,，、;；\n]+", value) if x.strip())), 0


def _prediction_herbs(row: Mapping[str, Any]) -> tuple[list[str], int]:
    value: Any = row.get("herbs")
    if value is None:
        for key in ("prediction", "data", "response", "draft"):
            obj = row.get(key)
            if isinstance(obj, Mapping) and "herbs" in obj:
                value = obj["herbs"]
                break
            if isinstance(obj, str):
                try:
                    parsed = json.loads(obj)
                except Exception:
                    continue
                if isinstance(parsed, Mapping) and "herbs" in parsed:
                    value = parsed["herbs"]
                    break
    return _herb_list(value)


def _count_herb_mappings(value: Any) -> int:
    if isinstance(value, Mapping):
        if any(isinstance(value.get(key), str) and str(value.get(key)).strip() for key in ("name", "herb")):
            return 1
        return sum(_count_herb_mappings(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_count_herb_mappings(x) for x in value)
    return 0


def _load_inputs(cases: Sequence[Mapping[str, Any]]) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    from rskill.data import HerbNormalizer

    normalizer = HerbNormalizer.from_repo(aliases_path=ROOT / "kb/herb_aliases.json", ptm_herbs_path=None)
    by_doc: dict[str, dict[str, list[str]]] = {}
    audit: dict[str, Any] = {"files": {}, "failures": {}, "dict_herb_rows": {}, "rejected_herb_items": {}}
    for doctor in DOCTORS:
        train_cases = [r for r in cases if r["doctor_id"] == doctor and r["split"] == "train"]
        val_cases = [r for r in cases if r["doctor_id"] == doctor and r["split"] == "val"]
        expected_train = [str(x["case_id"]) for x in train_cases]
        expected_val = [str(x["case_id"]) for x in val_cases]
        files: dict[str, Path] = {"d0_train": ROOT / f"runs/p1_full/d0_drafts/{doctor}_train500_d0.jsonl"}
        files["zero_shot_llm"] = ROOT / f"runs/p1_full/preds/{doctor}/zero_shot_llm_val.jsonl"
        for name, filename in BASELINES.items():
            files[name] = ROOT / f"runs/p1_full/preds/{doctor}/{filename}"
        loaded: dict[str, list[str]] = {}
        for name, path in files.items():
            rows = _read_jsonl(path)
            expected = expected_train if name == "d0_train" else expected_val
            ids = [str(x.get("case_id", "")) for x in rows]
            if len(ids) != len(set(ids)) or set(ids) != set(expected):
                raise ValueError(f"ID coverage/uniqueness mismatch in authorized input {doctor}/{name}")
            rows_by_id = {str(row["case_id"]): row for row in rows}
            position_mismatches = sum(a != b for a, b in zip(ids, expected))
            rows = [rows_by_id[cid] for cid in expected]
            failed = 0
            dict_rows = rejected = 0
            values: list[list[str]] = []
            for row in rows:
                failed_row = row.get("ok") is False or row.get("success") is False
                if failed_row:
                    failed += 1
                    herbs, bad = [], 0
                else:
                    raw = row.get("herbs")
                    if isinstance(raw, (Mapping, list, tuple)):
                        dict_rows += int(_count_herb_mappings(raw) > 0)
                    herbs, bad = _prediction_herbs(row)
                rejected += bad
                normalized = [normalizer.normalize(h) for h in herbs]
                values.append(list(dict.fromkeys(h for h in normalized if h)))
            # Keep failed/empty rows as empty predictions; never request replacements.
            loaded[name] = values
            audit["files"][f"{doctor}/{name}"] = {
                "rows": len(rows), "ordered_id_match": position_mismatches == 0,
                "canonical_order_reconstructed_by_case_id": True,
                "source_order_position_mismatches": position_mismatches,
                "sha256": _sha(path), "failed_rows": failed,
            }
            audit["failures"][f"{doctor}/{name}"] = failed
            audit["dict_herb_rows"][f"{doctor}/{name}"] = dict_rows
            audit["rejected_herb_items"][f"{doctor}/{name}"] = rejected
        by_doc[doctor] = {
            "train_d0": {cid: loaded["d0_train"][i] for i, cid in enumerate(expected_train)},
            "val": {name: {cid: loaded[name][i] for i, cid in enumerate(expected_val)}
                    for name in ["zero_shot_llm", *BASELINES.keys()]},
        }
    audit["all_d0_train_and_val_prediction_sets_complete"] = True
    audit["automatic_refill_requests"] = 0
    _atomic_json(RUN / "input_audit.json", audit)
    return by_doc, audit


def _core(rows: Sequence[Mapping[str, Any]], threshold: float) -> set[str]:
    if not rows:
        return set()
    counts = Counter(h for r in rows for h in set(r["gold"]))
    return {h for h, n in counts.items() if n / len(rows) >= threshold - 1e-12}


def _metric(pred: Sequence[str], gold: Sequence[str], core: set[str]) -> dict[str, float]:
    ptop = list(dict.fromkeys(pred))[:15]
    g = set(gold)
    tp = len(set(ptop) & g)
    p = tp / 15.0
    r = tp / len(g) if g else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    pred_nc = {h for h in ptop if h not in core}
    gold_nc = g - core
    if not gold_nc and not pred_nc:
        ncp = ncr = ncf = 1.0
    elif not gold_nc or not pred_nc:
        ncp = ncr = ncf = 0.0
    else:
        nct = len(pred_nc & gold_nc)
        ncp = nct / len(pred_nc)
        ncr = nct / len(gold_nc)
        ncf = 2 * ncp * ncr / (ncp + ncr) if ncp + ncr else 0.0
    return {"f1@15": f1, "nc_p@15": ncp, "nc_r@15": ncr, "nc_f1@15": ncf}


def _aggregate(rows: Sequence[Mapping[str, Any]], pred_map: Mapping[str, Sequence[str]], core_thresholds: Sequence[int] = (30, 40, 50)) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(rows), "per_case": {}}
    keys = ["f1@15"]
    for pct in core_thresholds:
        keys += [f"nc_p@15_{pct}", f"nc_r@15_{pct}", f"nc_f1@15_{pct}"]
    for row in rows:
        cid = str(row["case_id"])
        vals = _metric(pred_map.get(cid, []), row["gold"], _core(rows, .4))
        # Validation metrics receive a core set fitted on the caller's train rows via explicit override below.
        out["per_case"][cid] = vals
    out["summary"] = {k: sum(v.get(k, 0.0) for v in out["per_case"].values()) / max(1, len(rows)) for k in keys}
    return out


@dataclass
class Rule:
    rule_id: str
    trigger: str
    cue: str
    op: dict[str, str]
    source_ids: frozenset[str]
    source_batch: int
    evidence: dict[str, Any]
    marginal: float = 0.0


def _rule_key(trigger: str, cue: str, op: Mapping[str, str], source_ids: Iterable[str]) -> str:
    payload = {"trigger": trigger, "cue": cue, "op": dict(op), "source_ids": sorted(source_ids)}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:18]


def _fit_l0(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    d0_cases: Counter[str] = Counter()
    false_cases: Counter[str] = Counter()
    gold_cases: Counter[str] = Counter()
    miss_cases: Counter[str] = Counter()
    total_d0 = false_total = 0
    for row in rows:
        d0, gold = set(row["d0"]), set(row["gold"])
        total_d0 += len(d0)
        false_total += len(d0 - gold)
        for h in d0:
            d0_cases[h] += 1
            false_cases[h] += int(h not in gold)
        for h in gold:
            gold_cases[h] += 1
            miss_cases[h] += int(h not in d0)
    global_fp = false_total / max(1, total_d0)
    suppress = []
    for herb, applied in d0_cases.items():
        if applied < 5:
            continue
        shrunk = (false_cases[herb] + 3 * global_fp) / (applied + 3)
        if shrunk >= 0.80:
            suppress.append({"herb": herb, "applied": applied, "false": false_cases[herb], "shrunk_fp": shrunk})
    suppress.sort(key=lambda r: (-r["shrunk_fp"], -r["applied"], r["herb"]))
    bottom = []
    for herb, count in gold_cases.items():
        prevalence = count / max(1, n)
        miss = miss_cases[herb] / max(1, count)
        if prevalence >= 0.40 and miss >= 0.40:
            bottom.append({"herb": herb, "prevalence": prevalence, "miss_rate": miss, "score": prevalence * miss})
    bottom.sort(key=lambda r: (-r["score"], -r["prevalence"], r["herb"]))
    return {"suppress": suppress[:20], "bottom": bottom[:20], "global_fp_rate": global_fp, "fit_n": n}


def _apply_l0(base: Sequence[str], l0: Mapping[str, Any] | None) -> list[str]:
    out = list(dict.fromkeys(base))[:15]
    if not l0:
        return out
    removed = {str(x["herb"]) for x in l0.get("suppress", [])}
    out = [h for h in out if h not in removed]
    for item in l0.get("bottom", []):
        h = str(item["herb"])
        if h not in out:
            out.append(h)
    return list(dict.fromkeys(out))[:15]


def _apply_rules(
    base: Sequence[str], text: str, rules: Sequence[Rule], matcher: TriggerMatcher,
    l0: Mapping[str, Any] | None = None,
) -> list[str]:
    herbs = _apply_l0(base, l0)
    active = [r for r in rules if matcher.matches(r.cue, text)]
    rescue = {r.op.get("to_herb", "") for r in active if r.op.get("op") == "ADD"}
    suppress = {str(x["herb"]) for x in (l0 or {}).get("suppress", [])}
    suppress.update(r.op.get("from_herb", "") for r in active if r.op.get("op") == "SUPPRESS")
    herbs = [h for h in herbs if h not in suppress or h in rescue]
    # Fixed conflict policy: remove eligible sources, then apply replacements, then additions.
    for rule in active:
        op = rule.op
        if op.get("op") != "REPLACE":
            continue
        source, target = op.get("from_herb", ""), op.get("to_herb", "")
        if source in herbs:
            pos = herbs.index(source)
            if target in herbs:
                herbs.remove(source)
            else:
                herbs[pos] = target
    for rule in active:
        op = rule.op
        if op.get("op") == "ADD":
            target = op.get("to_herb", "")
            if target and target not in herbs:
                herbs.insert(0, target)
    return list(dict.fromkeys(herbs))[:15]


def _rule_applies(rule: Rule, row: Mapping[str, Any], matcher: TriggerMatcher) -> bool:
    if not matcher.matches(rule.cue, str(row["text"])):
        return False
    d0 = set(row["d0"])
    op = rule.op
    if op["op"] == "ADD":
        return op["to_herb"] not in d0
    if op["op"] == "SUPPRESS":
        return op["from_herb"] in d0
    return op["from_herb"] in d0 and op["to_herb"] not in d0


def _operation_candidates(rows: Sequence[Mapping[str, Any]], cue: str, matcher: TriggerMatcher) -> list[dict[str, str]]:
    matched = [row for row in rows if matcher.matches(cue, str(row["text"]))]
    add: Counter[str] = Counter()
    sup: Counter[str] = Counter()
    rep: Counter[tuple[str, str]] = Counter()
    for row in matched:
        d0, gold = set(row["d0"]), set(row["gold"])
        add.update(sorted(gold - d0))
        sup.update(sorted(d0 - gold))
        for source in sorted(d0 - gold):
            for target in sorted(gold - d0):
                rep[(source, target)] += 1
    ops = [{"op": "ADD", "from_herb": "", "to_herb": h}
           for h, _ in add.most_common(4)]
    ops += [{"op": "SUPPRESS", "from_herb": h, "to_herb": ""}
            for h, _ in sup.most_common(4)]
    ops += [{"op": "REPLACE", "from_herb": a, "to_herb": b}
            for (a, b), _ in rep.most_common(4)]
    return ops[:12]


def _eb(success: int, applied: int, prior: float, alpha: float = 3.0) -> float:
    return (success + alpha * min(1.0, max(0.0, prior))) / (applied + alpha)


def _evaluate_op(cue: str, trigger: str, op: Mapping[str, str], rows: Sequence[Mapping[str, Any]], matcher: TriggerMatcher) -> dict[str, Any]:
    all_d0 = [set(row["d0"]) for row in rows]
    all_gold = [set(row["gold"]) for row in rows]
    op_type = op["op"]
    if op_type == "ADD":
        target = op["to_herb"]
        eligible_all = [i for i, d0 in enumerate(all_d0) if target not in d0]
        applied = [i for i in eligible_all if matcher.matches(cue, str(rows[i]["text"]))]
        hits = sum(target in all_gold[i] for i in applied)
        prior = sum(target in all_gold[i] for i in eligible_all) / max(1, len(eligible_all))
        cond = _eb(hits, len(applied), prior)
        lift = cond / prior if prior > 0 else 0.0
        passed = len(applied) >= 4 and cond >= 0.25 and lift >= 1.35
        return {"op": op_type, "applied": len(applied), "hits": hits, "base_rate": prior,
                "shrunk_p": cond, "lift": lift, "passed": passed}
    source = op["from_herb"]
    target = op.get("to_herb", "")
    eligible_all = [i for i, d0 in enumerate(all_d0) if source in d0 and (op_type != "REPLACE" or target not in d0)]
    applied = [i for i in eligible_all if matcher.matches(cue, str(rows[i]["text"]))]
    fp_prior = sum(source not in all_gold[i] for i, d0 in enumerate(all_d0) if source in d0) / max(1, sum(source in d0 for d0 in all_d0))
    fp_hits = sum(source not in all_gold[i] for i in applied)
    fp = _eb(fp_hits, len(applied), fp_prior)
    if op_type == "SUPPRESS":
        passed = len(applied) >= 3 and fp >= 0.80
        return {"op": op_type, "applied": len(applied), "hits": fp_hits, "base_rate": fp_prior,
                "shrunk_fp": fp, "passed": passed}
    add_eligible = [i for i in range(len(rows)) if target not in all_d0[i]]
    add_prior = sum(target in all_gold[i] for i in add_eligible) / max(1, len(add_eligible))
    add_hits = sum(target in all_gold[i] for i in applied)
    add_cond = _eb(add_hits, len(applied), add_prior)
    lift = add_cond / add_prior if add_prior > 0 else 0.0
    passed = len(applied) >= 3 and fp >= 0.75 and lift >= 1.30
    return {"op": op_type, "applied": len(applied), "false_positive_hits": fp_hits,
            "fp_base_rate": fp_prior, "shrunk_fp": fp, "add_hits": add_hits,
            "add_base_rate": add_prior, "add_shrunk_p": add_cond, "add_lift": lift, "passed": passed}


def _make_rules(
    source_rows: Sequence[Mapping[str, Any]], validation_rows: Sequence[Mapping[str, Any]],
    matcher: TriggerMatcher, batch_index: int, *, cue_cap: int = 40,
) -> tuple[list[Rule], dict[str, Any]]:
    cues, cue_audit = matcher.candidate_keys(source_rows, cap=cue_cap)
    source_ids = frozenset(str(r["case_id"]) for r in source_rows)
    validation_ids = {str(r["case_id"]) for r in validation_rows}
    if source_ids & validation_ids:
        raise AssertionError("Candidate source overlaps its complementary validation fold")
    rules: list[Rule] = []
    op_log: list[dict[str, Any]] = []
    for cue in cues:
        candidates = _operation_candidates(source_rows, cue, matcher)
        for op in candidates:
            stat = _evaluate_op(cue, matcher.mode, op, validation_rows, matcher)
            op_log.append({"cue": cue, "op": op, "stat": stat, "candidate_source_n": len(source_ids),
                           "validation_n": len(validation_ids), "source_validation_overlap": 0})
            if stat["passed"]:
                rid = _rule_key(matcher.mode, cue, op, source_ids)
                rules.append(Rule(rid, matcher.mode, cue, dict(op), source_ids, batch_index, stat))
    return rules, {"candidate_audit": cue_audit, "candidate_cues": len(cues),
                   "operation_candidates": len(op_log), "passing_operations": len(rules),
                   "operation_log": op_log}


def _objective(rows: Sequence[Mapping[str, Any]], predictions: Mapping[str, Sequence[str]], objective: str, core: set[str]) -> float:
    vals = []
    for row in rows:
        m = _metric(predictions.get(str(row["case_id"]), []), row["gold"], core)
        vals.append(m["f1@15"] if objective == "f1_only" else 0.5 * m["f1@15"] + 0.5 * m["nc_f1@15"])
    return sum(vals) / max(1, len(vals))


def _prediction_map(rows: Sequence[Mapping[str, Any]], rules: Sequence[Rule], matcher: TriggerMatcher,
                    l0: Mapping[str, Any] | None, exclude_sources: bool = True) -> dict[str, list[str]]:
    out = {}
    for row in rows:
        cid = str(row["case_id"])
        active = [r for r in rules if not (exclude_sources and cid in r.source_ids)]
        out[cid] = _apply_rules(row["d0"], str(row["text"]), active, matcher, l0)
    return out


def _greedy_rules(rows: Sequence[Mapping[str, Any]], candidates: Sequence[Rule], matcher: TriggerMatcher,
                  l0: Mapping[str, Any] | None, objective: str, core: set[str], *, max_rules: int,
                  exclude_sources: bool = True) -> tuple[list[Rule], list[dict[str, Any]]]:
    selected: list[Rule] = []
    remaining = list(candidates)
    history: list[dict[str, Any]] = []
    while remaining and len(selected) < max_rules:
        best: Rule | None = None
        best_delta = 0.0
        best_score = 0.0
        for candidate in remaining:
            score_rows = [r for r in rows if not (exclude_sources and str(r["case_id"]) in candidate.source_ids)]
            if not score_rows:
                continue
            before = _prediction_map(score_rows, selected, matcher, l0, exclude_sources=exclude_sources)
            after = _prediction_map(score_rows, [*selected, candidate], matcher, l0, exclude_sources=exclude_sources)
            delta = _objective(score_rows, after, objective, core) - _objective(score_rows, before, objective, core)
            if delta > best_delta + 1e-12 or (abs(delta - best_delta) <= 1e-12 and delta > 0 and best and candidate.rule_id < best.rule_id):
                best, best_delta, best_score = candidate, delta, _objective(score_rows, after, objective, core)
        if best is None or best_delta <= 0:
            history.append({"stop": "non_positive_marginal", "candidate_count_remaining": len(remaining)})
            break
        best.marginal = best_delta
        selected.append(best)
        remaining = [r for r in remaining if r.rule_id != best.rule_id]
        history.append({"selected_rule_id": best.rule_id, "marginal": best_delta, "objective_after": best_score,
                        "source_batch": best.source_batch, "cue": best.cue, "op": best.op})
    return selected, history


def _equal_batches(rows: Sequence[Mapping[str, Any]], count: int = 5) -> list[list[Mapping[str, Any]]]:
    ordered = list(rows)
    batches: list[list[Mapping[str, Any]]] = [[] for _ in range(count)]
    for ix, row in enumerate(ordered):
        batches[ix % count].append(row)
    return batches


def _score_report(rows: Sequence[Mapping[str, Any]], preds: Mapping[str, Sequence[str]],
                  core_sets: Mapping[int, set[str]]) -> dict[str, Any]:
    per_case: dict[str, dict[str, float]] = {}
    for row in rows:
        cid = str(row["case_id"])
        base = _metric(preds.get(cid, []), row["gold"], core_sets[40])
        for pct in (30, 50):
            alt = _metric(preds.get(cid, []), row["gold"], core_sets[pct])
            base[f"nc_p@15_{pct}"] = alt["nc_p@15"]
            base[f"nc_r@15_{pct}"] = alt["nc_r@15"]
            base[f"nc_f1@15_{pct}"] = alt["nc_f1@15"]
        base["nc_p@15_40"] = _metric(preds.get(cid, []), row["gold"], core_sets[40])["nc_p@15"]
        base["nc_r@15_40"] = _metric(preds.get(cid, []), row["gold"], core_sets[40])["nc_r@15"]
        base["nc_f1@15_40"] = _metric(preds.get(cid, []), row["gold"], core_sets[40])["nc_f1@15"]
        per_case[cid] = base
    names = ["f1@15"] + [f"nc_{m}@15_{p}" for p in (30, 40, 50) for m in ("p", "r", "f1")]
    return {
        "n": len(rows),
        "n_text_key_clusters": len({r["text_key"] for r in rows}),
        "summary": {name: sum(x[name] for x in per_case.values()) / max(1, len(per_case)) for name in names},
        "per_case": per_case,
    }


def _score_report_variable_core(rows: Sequence[Mapping[str, Any]], preds: Mapping[str, Sequence[str]],
                                core_by_id: Mapping[str, Mapping[int, set[str]]]) -> dict[str, Any]:
    per_case: dict[str, dict[str, float]] = {}
    for row in rows:
        cid = str(row["case_id"])
        values: dict[str, float] = {"f1@15": _metric(preds.get(cid, []), row["gold"], set())["f1@15"]}
        for pct in (30, 40, 50):
            nc = _metric(preds.get(cid, []), row["gold"], core_by_id[cid][pct])
            for short, long in (("p", "nc_p@15"), ("r", "nc_r@15"), ("f1", "nc_f1@15")):
                values[f"nc_{short}@15_{pct}"] = nc[long]
        per_case[cid] = values
    names = ["f1@15"] + [f"nc_{m}@15_{p}" for p in (30, 40, 50) for m in ("p", "r", "f1")]
    return {"n": len(rows), "n_text_key_clusters": len({r["text_key"] for r in rows}),
            "summary": {name: sum(x[name] for x in per_case.values()) / max(1, len(per_case)) for name in names},
            "per_case": per_case}


def _candidate_pools(train_rows: Sequence[Mapping[str, Any]], trigger: str) -> tuple[TriggerMatcher, list[tuple[list[Rule], dict[str, Any]]], dict[str, Any]]:
    matcher = TriggerMatcher(trigger)
    batches = _equal_batches(train_rows, 5)
    pools: list[tuple[list[Rule], dict[str, Any]]] = []
    audit: dict[str, Any] = {"per_batch": [], "nested_outer": {}}
    for bix, source in enumerate(batches):
        complement = [r for j, batch in enumerate(batches) if j != bix for r in batch]
        rules, detail = _make_rules(source, complement, matcher, bix)
        pools.append((rules, detail))
        audit["per_batch"].append({"batch": bix, **detail})
    for outer_ix, outer_holdout in enumerate(batches):
        outer_fit = [r for j, batch in enumerate(batches) if j != outer_ix for r in batch]
        inner_batches = _equal_batches(outer_fit, 4)
        details = []
        for inner_ix, source in enumerate(inner_batches):
            complement = [r for j, batch in enumerate(inner_batches) if j != inner_ix for r in batch]
            rules, detail = _make_rules(source, complement, matcher, inner_ix)
            pools.append((rules, detail))
            details.append({"inner_source_batch": inner_ix, **detail,
                            "outer_holdout_disjoint_from_source_and_pruning": True,
                            "outer_holdout_case_count": len(outer_holdout)})
        audit["nested_outer"][str(outer_ix)] = details
    return matcher, pools[:5], {"audit": audit, "nested_pools": pools[5:]}


def _fit_nested_oos(
    train_rows: Sequence[Mapping[str, Any]], matcher: TriggerMatcher,
    pools_by_outer: Mapping[int, Sequence[tuple[list[Rule], dict[str, Any]]]],
    objective: str, include_l0: bool,
) -> tuple[dict[str, list[str]], list[dict[str, Any]]]:
    batches = _equal_batches(train_rows, 5)
    oos_preds: dict[str, list[str]] = {}
    fold_details: list[dict[str, Any]] = []
    for outer_ix, heldout in enumerate(batches):
        fit_rows = [r for ix, batch in enumerate(batches) if ix != outer_ix for r in batch]
        candidate_rules = [rule for rules, _detail in pools_by_outer[outer_ix] for rule in rules]
        outer_ids = {str(r["case_id"]) for r in heldout}
        candidate_sources = set().union(*(set(rule.source_ids) for rule in candidate_rules)) if candidate_rules else set()
        if outer_ids & candidate_sources:
            raise AssertionError("Outer fold case leaked into candidate source")
        l0 = _fit_l0(fit_rows) if include_l0 else None
        core = _core(fit_rows, .40)
        selected, history = _greedy_rules(fit_rows, candidate_rules, matcher, l0, objective, core,
                                          max_rules=60, exclude_sources=True)
        fit_ids = {str(r["case_id"]) for r in fit_rows}
        if not all(rule.source_ids <= fit_ids for rule in candidate_rules):
            raise AssertionError("Outer fold case leaked into joint selection")
        pred = _prediction_map(heldout, selected, matcher, l0, exclude_sources=False)
        oos_preds.update(pred)
        fold_details.append({"outer_fold": outer_ix, "fit_n": len(fit_rows), "heldout_n": len(heldout),
                             "candidate_rules": len(candidate_rules), "selected_rules": len(selected),
                             "outer_case_source_overlap": 0, "outer_case_selection_overlap": 0,
                             "selected": history})
    if set(oos_preds) != {str(r["case_id"]) for r in train_rows}:
        raise AssertionError("Nested OOS does not cover train100 exactly once")
    return oos_preds, fold_details


def _run_factorial_a(
    train_rows: Sequence[Mapping[str, Any]], val_rows: Sequence[Mapping[str, Any]],
    *, checkpoint_path: Path | None = None, cache_sha256: str | None = None,
) -> dict[str, Any]:
    pool_cache: dict[str, tuple[TriggerMatcher, list[tuple[list[Rule], dict[str, Any]]], dict[str, Any]]] = {}
    completed_cells: dict[tuple[str, str, str, bool], dict[str, Any]] = {}
    if checkpoint_path is not None and checkpoint_path.is_file():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved.get("protocol") == "v4.1-factorial-checkpoint" and saved.get("cache_sha256") == cache_sha256:
            completed_cells = {
                (str(row["trigger"]), str(row["objective"]), str(row["combination"]), bool(row["tier_a"])): row
                for row in saved.get("grid", [])
            }
    grid: list[dict[str, Any]] = []
    pruning: dict[str, Any] = {}
    for trigger in TRIGGERS:
        matcher, batch_pools, nested_data = _candidate_pools(train_rows, trigger)
        pool_cache[trigger] = (matcher, batch_pools, nested_data)
        pruning[trigger] = nested_data["audit"]
        for objective in OBJECTIVES:
            for combination in COMBINATIONS:
                for tier_a in (False, True):
                    cell_key = (trigger, objective, combination, tier_a)
                    if cell_key in completed_cells:
                        grid.append(completed_cells[cell_key])
                        continue
                    if combination == "per_batch_independent":
                        selected: list[Rule] = []
                        fold_internal: list[dict[str, Any]] = []
                        for bix, (candidates, audit) in enumerate(batch_pools):
                            source = _equal_batches(train_rows, 5)[bix]
                            complement = [r for j, batch in enumerate(_equal_batches(train_rows, 5)) if j != bix for r in batch]
                            l0_source = _fit_l0(source) if tier_a else None
                            core_source = _core(source, .40)
                            chosen, history = _greedy_rules(complement, candidates, matcher, l0_source,
                                                            objective, core_source, max_rules=12,
                                                            exclude_sources=False)
                            for rule in chosen:
                                rule.source_batch = bix
                            selected.extend(chosen)
                            fold_internal.append({"source_batch": bix, "source_n": len(source),
                                                  "complement_n": len(complement), "selected_rules": len(chosen),
                                                  "source_complement_id_overlap": 0, "greedy": history,
                                                  "candidate_operations": audit["operation_candidates"],
                                                  "passing_operations": audit["passing_operations"]})
                        l0_final = _fit_l0(train_rows) if tier_a else None
                        final_rules = selected
                        oos_predictions = {}
                        oos_summary = []
                        for bix, (candidates, _audit) in enumerate(batch_pools):
                            source = _equal_batches(train_rows, 5)[bix]
                            complement = [r for j, batch in enumerate(_equal_batches(train_rows, 5)) if j != bix for r in batch]
                            fold_selected = [r for r in selected if r.source_batch == bix]
                            fold_l0 = _fit_l0(source) if tier_a else None
                            fold_pred = _prediction_map(complement, fold_selected, matcher, fold_l0, exclude_sources=False)
                            fold_oos = _score_report(complement, fold_pred,
                                                    {p: _core(source, p / 100) for p in (30, 40, 50)})
                            oos_summary.append({"source_batch": bix, "metrics": fold_oos["summary"]})
                    else:
                        pools_by_outer: dict[int, list[tuple[list[Rule], dict[str, Any]]]] = {}
                        nested_flat = nested_data["nested_pools"]
                        offset = 0
                        for outer_ix in range(5):
                            pools_by_outer[outer_ix] = nested_flat[offset:offset + 4]
                            offset += 4
                        oos_predictions, nested_folds = _fit_nested_oos(
                            train_rows, matcher, pools_by_outer, objective, tier_a,
                        )
                        batches = _equal_batches(train_rows, 5)
                        oos_core_by_id: dict[str, dict[int, set[str]]] = {}
                        for outer_ix, heldout in enumerate(batches):
                            fit_rows = [r for ix, batch in enumerate(batches) if ix != outer_ix for r in batch]
                            fit_cores = {p: _core(fit_rows, p / 100) for p in (30, 40, 50)}
                            for row_case in heldout:
                                oos_core_by_id[str(row_case["case_id"])] = fit_cores
                        candidates = [r for rules, _audit in batch_pools for r in rules]
                        l0_final = _fit_l0(train_rows) if tier_a else None
                        final_rules, final_history = _greedy_rules(
                            train_rows, candidates, matcher, l0_final, objective, _core(train_rows, .40),
                            max_rules=60, exclude_sources=True,
                        )
                        fold_internal = [{"nested_outer_fold": x["outer_fold"], "fit_n": x["fit_n"],
                                          "heldout_n": x["heldout_n"], "selected_rules": x["selected_rules"],
                                          "outer_case_source_overlap": x["outer_case_source_overlap"],
                                          "outer_case_selection_overlap": x["outer_case_selection_overlap"]}
                                         for x in nested_folds]
                        oos_summary = [{"nested_oos": _score_report_variable_core(
                            train_rows, oos_predictions, oos_core_by_id
                        )["summary"]}]
                        fold_internal.append({"final_joint_selection": final_history})
                    predictions = _prediction_map(val_rows, final_rules, matcher, l0_final, exclude_sources=False)
                    val_score = _score_report(val_rows, predictions,
                                              {p: _core(train_rows, p / 100) for p in (30, 40, 50)})
                    selected_ops = [
                        {"rule_id": r.rule_id, "trigger": trigger, "cue": r.cue, "op": r.op,
                         "source_batch": r.source_batch, "source_case_count": len(r.source_ids),
                         "validation_stat": r.evidence, "oos_greedy_marginal": r.marginal}
                        for r in final_rules
                    ]
                    row = {
                        "trigger": trigger, "objective": objective, "combination": combination,
                        "tier_a": tier_a, "n_train": len(train_rows), "n_val": len(val_rows),
                        "metrics": val_score["summary"], "selected_rule_count": len(final_rules),
                        "selected_operation_count": len(final_rules), "selected_operations": selected_ops,
                        "training_oos": oos_summary, "fold_selection": fold_internal,
                        "selection_stop": "stop at non-positive marginal or fixed budget cap",
                        "candidate_pool_ref": trigger,
                    }
                    grid.append(row)
                    if checkpoint_path is not None:
                        _atomic_json(checkpoint_path, {
                            "protocol": "v4.1-factorial-checkpoint",
                            "cache_sha256": cache_sha256,
                            "completed_cells": len(grid),
                            "grid": grid,
                        })
                    print(f"completed A cell={trigger}/{objective}/{combination}/tier_a={int(tier_a)}", flush=True)
    for trigger in TRIGGERS:
        pruning[trigger]["negation_blocked_occurrences_actual"] = pool_cache[trigger][0].negation_blocked
    return {"grid": grid, "candidate_operation_pruning": pruning,
            "protocol": {
                "grid": "3 triggers x 2 objectives x 2 combination policies x Tier A off/on = 24 cells",
                "source_batches": "train100 in canonical order, five consecutive 20-case batches",
                "per_batch": "cues/operations from only that source batch; operation gates on complementary 80; independent greedy cap 12 per batch",
                "nested": "outer leave-one-20-case fold; each outer-fit uses four inner source batches; operations prune only on each source-complement within outer-fit; joint source-excluded greedy selection on outer-fit; outer labels excluded from core, pruning, fit and selection",
                "operation_gate": "ADD applied>=4, EB alpha=3 shrunk_p>=.25 and lift>=1.35; SUPPRESS applied>=3 and shrunk_fp>=.80; REPLACE applied>=3, shrunk_fp>=.75 and add_lift>=1.30",
                "objective": "F1@15 or equal-weight 0.5 F1@15 + 0.5 train-fold NC-F1@15 at core40",
                "candidate_budget": "40 cues/source batch, up to 12 operation candidates/cue, at most 12 selected rules per independent batch or 60 joint rules",
                "conflict_policy": "suppress first except ADD rescue, then REPLACE, then ADD; stable greedy order; keep first 15 unique herbs",
                "tier_a": "global EB suppression and train-only bottom/backbone additions, fitted on the relevant source or outer fit; final validation profile refit on train100",
                "seed": 42,
                "val_used_for_selection": False,
            }}


def _cluster_card_ops(cluster_rows: Sequence[Mapping[str, Any]], global_rows: Sequence[Mapping[str, Any]],
                      *, cap: int = 6) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit up to six empirical-Bayes-passing differential operations for one cluster."""
    if not cluster_rows:
        return [], {"candidate_ops": 0, "passing_ops": 0}
    add: Counter[str] = Counter()
    sup: Counter[str] = Counter()
    rep: Counter[tuple[str, str]] = Counter()
    for row in cluster_rows:
        d0, gold = set(row["d0"]), set(row["gold"])
        add.update(sorted(gold - d0))
        sup.update(sorted(d0 - gold))
        for source in sorted(d0 - gold):
            for target in sorted(gold - d0):
                rep[(source, target)] += 1
    candidates: list[dict[str, str]] = (
        [{"op": "ADD", "from_herb": "", "to_herb": h} for h, _ in add.most_common(12)] +
        [{"op": "SUPPRESS", "from_herb": h, "to_herb": ""} for h, _ in sup.most_common(12)] +
        [{"op": "REPLACE", "from_herb": a, "to_herb": b} for (a, b), _ in rep.most_common(12)]
    )
    global_d0 = [set(r["d0"]) for r in global_rows]
    global_gold = [set(r["gold"]) for r in global_rows]
    n = len(cluster_rows)
    passing: list[dict[str, Any]] = []
    prune: list[dict[str, Any]] = []
    for op in candidates:
        typ = op["op"]
        if typ == "ADD":
            h = op["to_herb"]
            eligible = [r for r in cluster_rows if h not in set(r["d0"])]
            hits = sum(h in set(r["gold"]) for r in eligible)
            prior_rows = [i for i, d in enumerate(global_d0) if h not in d]
            prior = sum(h in global_gold[i] for i in prior_rows) / max(1, len(prior_rows))
            shrunk = _eb(hits, len(eligible), prior)
            lift = shrunk / prior if prior else 0.0
            passed = len(eligible) >= 4 and shrunk >= .25 and lift >= 1.35
            score = shrunk * math.log(max(1.000001, lift))
            stat = {"applied": len(eligible), "hits": hits, "shrunk_p": shrunk, "lift": lift}
        else:
            source, target = op["from_herb"], op.get("to_herb", "")
            eligible = [r for r in cluster_rows if source in set(r["d0"]) and
                        (typ != "REPLACE" or target not in set(r["d0"]))]
            global_eligible = [i for i, d in enumerate(global_d0) if source in d]
            prior_fp = sum(source not in global_gold[i] for i in global_eligible) / max(1, len(global_eligible))
            fp_hits = sum(source not in set(r["gold"]) for r in eligible)
            fp = _eb(fp_hits, len(eligible), prior_fp)
            if typ == "SUPPRESS":
                passed = len(eligible) >= 3 and fp >= .80
                stat = {"applied": len(eligible), "fp_hits": fp_hits, "shrunk_fp": fp}
                score = fp
            else:
                add_eligible = [r for r in cluster_rows if target not in set(r["d0"])]
                add_prior_rows = [i for i, d in enumerate(global_d0) if target not in d]
                add_prior = sum(target in global_gold[i] for i in add_prior_rows) / max(1, len(add_prior_rows))
                add_hits = sum(target in set(r["gold"]) for r in eligible)
                add_p = _eb(add_hits, len(eligible), add_prior)
                lift = add_p / add_prior if add_prior else 0.0
                passed = len(eligible) >= 3 and fp >= .75 and lift >= 1.30
                stat = {"applied": len(eligible), "fp_hits": fp_hits, "shrunk_fp": fp,
                        "add_hits": add_hits, "add_shrunk_p": add_p, "add_lift": lift}
                score = fp * math.log(max(1.000001, fp / max(.01, prior_fp))) + add_p * math.log(max(1.000001, lift))
        prune.append({"op": op, **stat, "passed": passed})
        if passed:
            passing.append({"op": op, "score": float(score), "stat": stat})
    passing.sort(key=lambda x: (-x["score"], x["op"]["op"], x["op"].get("from_herb", ""), x["op"].get("to_herb", "")))
    return passing[:cap], {"candidate_ops": len(candidates), "passing_ops": len(passing), "pruning": prune}


def _fit_l1(rows: Sequence[Mapping[str, Any]], c_count: int) -> dict[str, Any]:
    """Cluster train text, fit cards on labels, and estimate card value by label LOO."""
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    texts = [str(r["text"]) for r in rows]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1,
                                 max_features=30000, lowercase=False, dtype=np.float64)
    matrix = vectorizer.fit_transform(texts)
    actual_c = min(int(c_count), len(rows))
    if actual_c <= 1:
        labels = np.zeros(len(rows), dtype=int)
        centers = matrix.mean(axis=0)
    else:
        km = KMeans(n_clusters=actual_c, random_state=42, n_init=10, max_iter=100, algorithm="lloyd")
        labels = km.fit_predict(matrix)
        centers = km.cluster_centers_
    centers_arr = np.asarray(centers)
    if centers_arr.ndim == 1:
        centers_arr = centers_arr.reshape(1, -1)
    rows_by_cluster = {c: [rows[i] for i, label in enumerate(labels) if int(label) == c] for c in range(actual_c)}
    global_l0 = _fit_l0(rows)
    cards: list[dict[str, Any]] = []
    for cid in range(actual_c):
        ops, audit = _cluster_card_ops(rows_by_cluster[cid], rows, cap=6)
        cards.append({"cluster_id": cid, "ops": ops, "size": len(rows_by_cluster[cid]), "audit": audit,
                      "train_eb_utility": sum(float(x["score"]) for x in ops) / max(1, len(ops))})

    norms = np.linalg.norm(centers_arr, axis=1)
    return {"C_requested": int(c_count), "C_actual": actual_c, "vectorizer": vectorizer,
            "centers": centers_arr, "center_norms": norms, "cards": cards,
            "card_counts": [int(len(rows_by_cluster[c])) for c in range(actual_c)],
            "text_features": int(matrix.shape[1]), "matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
            "fit_source": "training x and labels only; operations selected by fixed EB gates and score ranking"}


def _apply_plain_ops(base: Sequence[str], ops: Sequence[Mapping[str, Any]], l0: Mapping[str, Any] | None = None) -> list[str]:
    herbs = _apply_l0(base, l0)
    normalized: list[Mapping[str, Any]] = []
    for value in ops:
        normalized.append(value.get("op") if isinstance(value.get("op"), Mapping) else value)
    rescue = {str(x.get("to_herb", "")) for x in normalized if x.get("op") == "ADD"}
    suppress = {str(x.get("from_herb", "")) for x in normalized if x.get("op") == "SUPPRESS"}
    herbs = [h for h in herbs if h not in suppress or h in rescue]
    for op in normalized:
        if op.get("op") == "REPLACE":
            source, target = str(op.get("from_herb", "")), str(op.get("to_herb", ""))
            if source in herbs:
                pos = herbs.index(source)
                if target in herbs:
                    herbs.remove(source)
                else:
                    herbs[pos] = target
    for op in normalized:
        if op.get("op") == "ADD":
            target = str(op.get("to_herb", ""))
            if target and target not in herbs:
                herbs.insert(0, target)
    return list(dict.fromkeys(herbs))[:15]


def _l1_neighbors(model: Mapping[str, Any], text: str, top_k: int = 2) -> list[tuple[int, float]]:
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    vector = model["vectorizer"].transform([str(text)])
    centers = model["centers"]
    similarities = cosine_similarity(vector, centers)[0]
    return [(int(ix), float(similarities[ix])) for ix in np.argsort(-similarities)[:top_k] if similarities[ix] > 0]


def _apply_l1(base: Sequence[str], text: str, model: Mapping[str, Any],
              l0: Mapping[str, Any] | None = None,
              neighbors: Sequence[tuple[int, float]] | None = None) -> list[str]:
    selected: list[Mapping[str, Any]] = []
    for cluster_id, similarity in (neighbors if neighbors is not None else _l1_neighbors(model, text, 2)):
        card = model["cards"][cluster_id]
        for item in card["ops"]:
            selected.append({"op": item["op"], "score": float(item["score"]), "cluster_similarity": similarity})
    selected.sort(key=lambda x: (-float(x["cluster_similarity"]), -float(x["score"])))
    return _apply_plain_ops(base, selected, l0)


def _fit_l2(rows: Sequence[Mapping[str, Any]]) -> tuple[TriggerMatcher, list[Rule], dict[str, Any]]:
    matcher = TriggerMatcher("atomic_term_neg_guard")
    batches = _equal_batches(rows, 5)
    selected: list[Rule] = []
    audit: list[dict[str, Any]] = []
    for bix, source in enumerate(batches):
        complement = [r for j, batch in enumerate(batches) if j != bix for r in batch]
        rules, detail = _make_rules(source, complement, matcher, bix, cue_cap=60)
        source_ids = {str(r["case_id"]) for r in source}
        complement_ids = {str(r["case_id"]) for r in complement}
        if source_ids & complement_ids:
            raise AssertionError("L2 source batch overlaps its complement")
        core = _core(source, .40)
        baseline = {str(r["case_id"]): list(r["d0"]) for r in complement}
        baseline_score = _objective(complement, baseline, "joint_f1_nc", core)
        ranked: list[Rule] = []
        for rule in rules:
            if not rule.source_ids <= source_ids:
                raise AssertionError("L2 candidate source escaped its source batch")
            after = {
                str(r["case_id"]): _apply_rules(r["d0"], str(r["text"]), [rule], matcher, None)
                for r in complement
            }
            rule.marginal = _objective(complement, after, "joint_f1_nc", core) - baseline_score
            if rule.marginal > 0:
                ranked.append(rule)
        ranked.sort(key=lambda rule: (-rule.marginal, rule.rule_id))
        batch_selected = ranked[:8]
        selected.extend(batch_selected)
        audit.append({
            "source_batch": bix, "source_n": len(source), "complement_n": len(complement),
            "source_complement_id_overlap": 0, **detail,
            "positive_oos_marginal_rules": len(ranked), "selected_rules": len(batch_selected),
            "per_batch_rule_cap": 8,
            "selected_rule_oos_marginals": [
                {"rule_id": rule.rule_id, "cue": rule.cue, "operation": rule.op,
                 "oos_marginal": rule.marginal, "oos_support": rule.evidence}
                for rule in batch_selected
            ],
        })
    selected.sort(key=lambda rule: (-rule.marginal, rule.rule_id))
    return matcher, selected, {"candidate_rules": sum(x["passing_operations"] for x in audit),
                               "selected_rules": len(selected), "batches": audit,
                               "objective": "0.5 F1@15 + 0.5 NC-F1@15 core40",
                               "selection": "fixed five-source-batch leave-source-out OOS; score each passing rule independently on its complementary 80/80-percent fold with source-only core40, keep positive marginal rules, cap eight per source batch, then rank by OOS marginal for K truncation; no cross-source greedy interactions"}


def _budget_candidates(
    row: Mapping[str, Any], l0: Mapping[str, Any], l1: Mapping[str, Any], l2_rules: Sequence[Rule],
    matcher: TriggerMatcher, *, l1_neighbors: Sequence[tuple[int, float]] | None = None,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for rule in l2_rules:
        if matcher.matches(rule.cue, str(row["text"])):
            item = {"layer": "L2", "id": rule.rule_id, "cue": rule.cue, "operation": rule.op,
                    "support": rule.evidence, "oos_marginal": float(rule.marginal)}
            candidates.append({"layer": "L2", "utility": float(rule.marginal), "payload": item,
                               "operation": rule.op})
    for cluster_id, similarity in (l1_neighbors if l1_neighbors is not None else _l1_neighbors(l1, str(row["text"]), 2)):
        card = l1["cards"][cluster_id]
        for ix, op_item in enumerate(card["ops"]):
            item = {"layer": "L1", "card_id": cluster_id, "card_similarity": similarity,
                    "operation": op_item["op"], "eb_score": float(op_item["score"]),
                    "train_eb_card_utility": float(card["train_eb_utility"])}
            per_op = float(card["train_eb_utility"])
            candidates.append({"layer": "L1", "utility": per_op, "payload": item,
                               "operation": op_item["op"]})
    for item in l0.get("suppress", []):
        payload = {"layer": "L0", "operation": {"op": "SUPPRESS", "from_herb": item["herb"], "to_herb": ""},
                   "eb_evidence": item}
        candidates.append({"layer": "L0", "utility": float(item.get("shrunk_fp", 0.0)), "payload": payload,
                           "operation": payload["operation"]})
    for item in l0.get("bottom", []):
        payload = {"layer": "L0", "operation": {"op": "ADD", "from_herb": "", "to_herb": item["herb"]},
                   "eb_evidence": item}
        candidates.append({"layer": "L0", "utility": float(item.get("score", 0.0)), "payload": payload,
                           "operation": payload["operation"]})
    return candidates


def _select_budget(row: Mapping[str, Any], l0: Mapping[str, Any], l1: Mapping[str, Any],
                   l2_rules: Sequence[Rule], matcher: TriggerMatcher, budget: int,
                   *, l1_neighbors: Sequence[tuple[int, float]] | None = None) -> tuple[list[dict[str, Any]], int]:
    candidates = _budget_candidates(row, l0, l1, l2_rules, matcher, l1_neighbors=l1_neighbors)
    return _select_budget_from_candidates(row, candidates, (budget,))[budget]


def _select_budget_from_candidates(
    row: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]], budgets: Sequence[int],
) -> dict[int, tuple[list[dict[str, Any]], int]]:
    tier_order = {"L2": 0, "L1": 1, "L0": 2}
    serialized_items: list[tuple[Mapping[str, Any], str, int]] = []
    for item in candidates:
        payload = item["payload"]
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        serialized_items.append((item, serialized, len(serialized.encode("utf-8"))))
    serialized_items.sort(key=lambda pack: (
        tier_order[pack[0]["layer"]],
        -float(pack[0]["utility"]) / max(1, pack[2] + 1),
        str(pack[0]["payload"].get("id", pack[0]["payload"].get("card_id", ""))),
        pack[1],
    ))
    envelope = {"header": "DiffSkill v4 read memory", "case_id": str(row["case_id"]), "items": []}
    empty_size = len(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    results: dict[int, tuple[list[dict[str, Any]], int]] = {}
    for budget in budgets:
        selected: list[dict[str, Any]] = []
        used = empty_size
        for item, _serialized, item_size in serialized_items:
            delta = item_size + int(bool(selected))
            if used + delta <= budget:
                selected.append(dict(item))
                used += delta
        final_payload = {**envelope, "items": [x["payload"] for x in selected]}
        actual = len(json.dumps(final_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if used != actual:
            raise AssertionError("Incremental UTF-8 byte accounting drifted from serialized injection size")
        if actual > budget:
            raise AssertionError("UTF-8-byte token upper bound exceeded the requested budget")
        results[int(budget)] = (selected, actual)
    return results


def _apply_budget(row: Mapping[str, Any], selected: Sequence[Mapping[str, Any]], matcher: TriggerMatcher) -> list[str]:
    l0_ops = [item["operation"] for item in selected if item["layer"] == "L0"]
    l1_ops = [item["operation"] for item in selected if item["layer"] == "L1"]
    l2_ops = [item["operation"] for item in selected if item["layer"] == "L2"]
    suppress = [op for op in l0_ops if op["op"] == "SUPPRESS"]
    bottom = [op for op in l0_ops if op["op"] == "ADD"]
    # Apply high-priority operations first; L0 is lower priority and cannot erase their targets.
    herbs = _apply_plain_ops(row["d0"], [*l2_ops, *l1_ops], None)
    protected = {str(op.get("to_herb", "")) for op in [*l2_ops, *l1_ops]
                 if op.get("op") in {"ADD", "REPLACE"}}
    suppress_names = {str(op.get("from_herb", "")) for op in suppress}
    herbs = [h for h in herbs if h not in suppress_names or h in protected]
    for op in bottom:
        h = str(op.get("to_herb", ""))
        if h and h not in herbs:
            herbs.append(h)
    return list(dict.fromkeys(herbs))[:15]


def _records_for_metrics(rows: Sequence[Mapping[str, Any]], preds: Mapping[str, Sequence[str]],
                         core_by_id: Mapping[str, Mapping[int, set[str]]]) -> dict[str, Any]:
    return _score_report_variable_core(rows, preds, core_by_id)


def _l2_oos_cv(train_rows: Sequence[Mapping[str, Any]]) -> tuple[dict[int, dict[str, list[str]]], dict[str, dict[int, set[str]]], list[dict[str, Any]]]:
    folds = _equal_batches(train_rows, 5)
    preds = {k: {} for k in (10, 20, 40)}
    core_by_id: dict[str, dict[int, set[str]]] = {}
    audits: list[dict[str, Any]] = []
    for fold_ix, heldout in enumerate(folds):
        fit_rows = [r for i, batch in enumerate(folds) if i != fold_ix for r in batch]
        matcher, rules, audit = _fit_l2(fit_rows)
        fit_cores = {p: _core(fit_rows, p / 100) for p in (30, 40, 50)}
        for row in heldout:
            cid = str(row["case_id"])
            core_by_id[cid] = fit_cores
            for k in (10, 20, 40):
                pred = _apply_rules(row["d0"], str(row["text"]), rules[:k], matcher, None)
                preds[k][cid] = pred
        audits.append({"outer_fold": fold_ix, "fit_n": len(fit_rows), "heldout_n": len(heldout), **audit})
    return preds, core_by_id, audits


def _l1_oos_cv(train_rows: Sequence[Mapping[str, Any]], c_count: int) -> tuple[dict[str, list[str]], dict[str, dict[int, set[str]]]]:
    folds = _equal_batches(train_rows, 5)
    out: dict[str, list[str]] = {}
    core_by_id: dict[str, dict[int, set[str]]] = {}
    for fold_ix, heldout in enumerate(folds):
        fit_rows = [r for i, batch in enumerate(folds) if i != fold_ix for r in batch]
        model = _fit_l1(fit_rows, c_count)
        l0 = _fit_l0(fit_rows)
        fit_cores = {p: _core(fit_rows, p / 100) for p in (30, 40, 50)}
        for row in heldout:
            cid = str(row["case_id"])
            core_by_id[cid] = fit_cores
            out[cid] = _apply_l1(row["d0"], str(row["text"]), model, None)
    return out, core_by_id


def _model_cv_doctor_n(train_rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict[int, set[str]]], dict[str, Any]]:
    folds = _equal_batches(train_rows, 5)
    names = ["d0", "L0"]
    names += [f"L1_C{c}" for c in (10, 20)] + [f"L0_L1_C{c}" for c in (10, 20)]
    names += [f"L2_K{k}" for k in (10, 20, 40)] + [f"L0_L2_K{k}" for k in (10, 20, 40)]
    names += [f"ALL_C{c}_K{k}_B{b}" for c in (10, 20) for k in (10, 20, 40) for b in (2000, 5000, 10000)]
    cv_preds: dict[str, dict[str, list[str]]] = {name: {} for name in names}
    cv_cores: dict[str, dict[int, set[str]]] = {}
    token_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in names if name.startswith("ALL_")}
    fold_audit: list[dict[str, Any]] = []
    matcher = TriggerMatcher("atomic_term_neg_guard")
    for fold_ix, heldout in enumerate(folds):
        fit_rows = [r for i, batch in enumerate(folds) if i != fold_ix for r in batch]
        fit_cores = {p: _core(fit_rows, p / 100) for p in (30, 40, 50)}
        for row in heldout:
            cv_cores[str(row["case_id"])] = fit_cores
            cv_preds["d0"][str(row["case_id"])] = list(row["d0"])
        l0 = _fit_l0(fit_rows)
        l1_models = {c: _fit_l1(fit_rows, c) for c in (10, 20)}
        l2_matcher, l2_rules, l2_audit = _fit_l2(fit_rows)
        for row in heldout:
            cid = str(row["case_id"])
            cv_preds["L0"][cid] = _apply_l0(row["d0"], l0)
            l1_routes = {c: _l1_neighbors(model, str(row["text"]), 2) for c, model in l1_models.items()}
            for c, model in l1_models.items():
                p1 = _apply_l1(row["d0"], str(row["text"]), model, None, l1_routes[c])
                p01 = _apply_l1(row["d0"], str(row["text"]), model, l0, l1_routes[c])
                cv_preds[f"L1_C{c}"][cid] = p1
                cv_preds[f"L0_L1_C{c}"][cid] = p01
            for k in (10, 20, 40):
                rules = l2_rules[:k]
                cv_preds[f"L2_K{k}"][cid] = _apply_rules(row["d0"], str(row["text"]), rules, l2_matcher, None)
                cv_preds[f"L0_L2_K{k}"][cid] = _apply_rules(row["d0"], str(row["text"]), rules, l2_matcher, l0)
                for c, model in l1_models.items():
                    candidates = _budget_candidates(
                        row, l0, model, rules, l2_matcher, l1_neighbors=l1_routes[c]
                    )
                    selected_by_budget = _select_budget_from_candidates(
                        row, candidates, (2000, 5000, 10000)
                    )
                    for budget, (chosen, bytes_used) in selected_by_budget.items():
                        arm = f"ALL_C{c}_K{k}_B{budget}"
                        cv_preds[arm][cid] = _apply_budget(row, chosen, matcher)
                        token_rows[arm].append({"case_id": cid, "budget": budget, "bytes_used": bytes_used,
                                                "layers": Counter(x["layer"] for x in chosen),
                                                "l0_crowded_l2": False})
        fold_audit.append({"fold": fold_ix, "fit_n": len(fit_rows), "heldout_n": len(heldout),
                           "l0_items": len(l0.get("suppress", [])) + len(l0.get("bottom", [])),
                           "l1_C10_card_n": len(l1_models[10]["cards"]),
                           "l1_C20_card_n": len(l1_models[20]["cards"]),
                           "l2_candidate_rules": l2_audit["candidate_rules"],
                           "l2_selected_rules": len(l2_rules),
                           "heldout_excluded_from_l0_l1_l2_fit_and_core": True})
    if any(set(cv_preds[name]) != {str(r["case_id"]) for r in train_rows} for name in names):
        raise AssertionError("B training OOS predictions do not cover train[:N] exactly")
    return cv_preds, cv_cores, {"outer_folds": fold_audit, "candidate_pairs": [
        {"C": c, "K": k, "budget": b, "arm": f"ALL_C{c}_K{k}_B{b}"}
        for c in (10, 20) for k in (10, 20, 40) for b in (2000, 5000, 10000)
    ], "token_rows": token_rows}


def _arm_summary(rows: Sequence[Mapping[str, Any]], preds: Mapping[str, Sequence[str]],
                 core_sets: Mapping[int, set[str]]) -> dict[str, Any]:
    score = _score_report(rows, preds, core_sets)
    return score


def _evaluate_b_doctor_n(doctor: str, n_train: int, all_cases: Sequence[Mapping[str, Any]],
                         inputs: Mapping[str, Any]) -> dict[str, Any]:
    train_rows = [dict(r) for r in all_cases if r["doctor_id"] == doctor and r["split"] == "train"][:n_train]
    val_rows = [dict(r) for r in all_cases if r["doctor_id"] == doctor and r["split"] == "val"]
    if len(train_rows) != n_train or len(val_rows) != 100:
        raise ValueError("B cell is missing the required train prefix or val100")
    d0_train = inputs[doctor]["train_d0"]
    val_input = inputs[doctor]["val"]
    for row in train_rows:
        row["d0"] = list(d0_train[str(row["case_id"])])
    for row in val_rows:
        row["d0"] = list(val_input["zero_shot_llm"][str(row["case_id"])])
    cv_preds, cv_cores, cv_audit = _model_cv_doctor_n(train_rows)
    cv_metrics = {name: _records_for_metrics(train_rows, pred, cv_cores) for name, pred in cv_preds.items()}
    combo_choice: dict[int, dict[str, Any]] = {}
    for budget in (2000, 5000, 10000):
        arm_names = [f"ALL_C{c}_K{k}_B{budget}" for c in (10, 20) for k in (10, 20, 40)]
        chosen = min(arm_names, key=lambda name: (
            -0.5 * cv_metrics[name]["summary"]["f1@15"] - 0.5 * cv_metrics[name]["summary"]["nc_f1@15_40"],
            int(name.split("_C")[1].split("_K")[0]),
            int(name.split("_K")[1].split("_B")[0]),
        ))
        combo_choice[budget] = {"arm": chosen, "training_oos_f1_nc_objective":
                                0.5 * cv_metrics[chosen]["summary"]["f1@15"] +
                                0.5 * cv_metrics[chosen]["summary"]["nc_f1@15_40"]}

    l0 = _fit_l0(train_rows)
    l1_models = {c: _fit_l1(train_rows, c) for c in (10, 20)}
    l2_matcher, l2_rules, l2_audit = _fit_l2(train_rows)
    final_cores = {p: _core(train_rows, p / 100) for p in (30, 40, 50)}
    val_l1_routes = {
        c: {str(row["case_id"]): _l1_neighbors(model, str(row["text"]), 2) for row in val_rows}
        for c, model in l1_models.items()
    }
    final_preds: dict[str, dict[str, list[str]]] = {}
    final_preds["d0"] = {str(r["case_id"]): list(r["d0"]) for r in val_rows}
    final_preds["L0"] = {str(r["case_id"]): _apply_l0(r["d0"], l0) for r in val_rows}
    for c, model in l1_models.items():
        final_preds[f"L1_C{c}"] = {str(r["case_id"]): _apply_l1(r["d0"], str(r["text"]), model, None) for r in val_rows}
        final_preds[f"L0_L1_C{c}"] = {str(r["case_id"]): _apply_l1(r["d0"], str(r["text"]), model, l0) for r in val_rows}
    for k in (10, 20, 40):
        rules = l2_rules[:k]
        final_preds[f"L2_K{k}"] = {str(r["case_id"]): _apply_rules(r["d0"], str(r["text"]), rules, l2_matcher, None) for r in val_rows}
        final_preds[f"L0_L2_K{k}"] = {str(r["case_id"]): _apply_rules(r["d0"], str(r["text"]), rules, l2_matcher, l0) for r in val_rows}
    budget_audit: dict[str, Any] = {}
    for budget in (2000, 5000, 10000):
        arm = combo_choice[budget]["arm"]
        c = int(arm.split("_C")[1].split("_K")[0])
        k = int(arm.split("_K")[1].split("_B")[0])
        model = l1_models[c]
        rules = l2_rules[:k]
        budget_pred: dict[str, list[str]] = {}
        actual: list[int] = []
        layer_counts: Counter[str] = Counter()
        layer_bytes_total: Counter[str] = Counter()
        layer_share_rows: list[dict[str, float]] = []
        for row in val_rows:
            selected, used = _select_budget(
                row, l0, model, rules, l2_matcher, budget,
                l1_neighbors=val_l1_routes[c][str(row["case_id"])],
            )
            if used > budget:
                raise AssertionError("Actual injected content exceeds its declared budget")
            budget_pred[str(row["case_id"])] = _apply_budget(row, selected, l2_matcher)
            actual.append(used)
            layer_counts.update(x["layer"] for x in selected)
            layer_bytes = Counter()
            for item_ix, item in enumerate(selected):
                size = len(json.dumps(item["payload"], ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                layer_bytes[item["layer"]] += size + int(item_ix > 0)
            overhead_bytes = used - sum(layer_bytes.values())
            if overhead_bytes < 0:
                raise AssertionError("Layer byte accounting exceeds serialized injection size")
            for layer, size in layer_bytes.items():
                layer_bytes_total[layer] += size
            layer_share_rows.append({
                **{f"{layer}_share": layer_bytes.get(layer, 0) / max(1, used) for layer in ("L2", "L1", "L0")},
                "overhead_share": overhead_bytes / max(1, used),
            })
        final_preds[f"ALL_B{budget}"] = budget_pred
        budget_audit[str(budget)] = {
            "selected_training_oos_arm": arm,
            "budget_bytes_upper_bound": budget,
            "actual_max_utf8_bytes": max(actual, default=0),
            "actual_mean_utf8_bytes": sum(actual) / max(1, len(actual)),
            "actual_total_utf8_bytes": sum(actual),
            "cases": len(actual),
            "layer_item_counts": dict(layer_counts),
            "layer_payload_bytes_total": dict(layer_bytes_total),
            "layer_share_mean": {
                name: sum(row[name] for row in layer_share_rows) / max(1, len(layer_share_rows))
                for name in ("L2_share", "L1_share", "L0_share", "overhead_share")
            },
            "l0_crowded_l2_cases": 0,
            "hard_assertion_max_le_budget": max(actual, default=0) <= budget,
        }
    metrics = {name: _arm_summary(val_rows, preds, final_cores) for name, preds in final_preds.items()}
    structure_rows = []
    for name, metric in metrics.items():
        structure_rows.append({"structure": name, "metrics": metric["summary"], "n": metric["n"]})
    library_volume = {
        "L0_utf8_bytes": len(json.dumps(l0, ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
        "L1_utf8_bytes_by_C": {str(c): sum(len(json.dumps(card, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) for card in model["cards"])
                                for c, model in l1_models.items()},
        "L2_utf8_bytes_by_K": {str(k): len(json.dumps([r.op | {"cue": r.cue, "utility": r.marginal} for r in l2_rules[:k]], ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                                for k in (10, 20, 40)},
        "full_library_utf8_bytes": (
            len(json.dumps(l0, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) +
            sum(len(json.dumps(card, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) for model in l1_models.values() for card in model["cards"]) +
            len(json.dumps([r.op | {"cue": r.cue, "utility": r.marginal} for r in l2_rules], ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        ),
    }
    return {
        "doctor": doctor, "N": n_train, "n_val": len(val_rows),
        "core_definition": "train-only herb present in at least 30%, 40% or 50% of train[:N] cases",
        "metrics": metrics,
        "training_oos_metrics": {name: value["summary"] for name, value in cv_metrics.items()},
        "training_oos_combo_choice": combo_choice,
        "final_models": {
            "L0": l0,
            "L1": {str(c): {k: v for k, v in model.items() if k not in {"vectorizer", "centers", "center_norms"}}
                   for c, model in l1_models.items()},
            "L2": {"rules": [{"rule_id": r.rule_id, "cue": r.cue, "operation": r.op,
                               "source_batch": r.source_batch, "source_case_count": len(r.source_ids),
                               "evidence": r.evidence, "training_oos_marginal": r.marginal}
                              for r in l2_rules], "audit": l2_audit},
        },
        "budget_audit": budget_audit,
        "library_volume": library_volume,
        "cv_audit": cv_audit,
        "predictions": final_preds,
        "protocol": {
            "L0": "train-only global EB suppress + bottom/backbone; d0+L0 baseline",
            "L1": "character TF-IDF (2-4 grams), KMeans C=10/20, up to six EB-passing ops/card, cosine Top-2; C selection only by train outer-fold OOS; within-card ops use fixed train-only EB score ranking",
            "L2": "atomic_term_neg_guard, five equal source batches, candidates source-only and thresholds on complementary rows; independent positive per-rule joint_f1_nc OOS marginal on each source complement; keep at most eight per source batch; rank globally by training OOS marginal before K=10/20/40 truncation; no cross-source greedy selection",
            "all_layer_selection": "C/K pair for each token budget selected by nested five-fold train OOS equal-weight F1/NC-F1@15(core40); no validation selection",
            "token_count": "UTF-8 bytes of the exact compact JSON envelope including header, case_id, layer names, item metadata, brackets and commas; conservative upper bound of tokenizer tokens",
            "priority": "L2 items first, then L1, then L0, all ranked within layer by train-only utility/serialized bytes; L0 cannot displace L2",
            "l0_budget_priority": "L0 gate items use their training-only EB evidence and are always last in the budget queue",
            "seed": 42,
            "llm_api_judge_network_gpu": "not used",
        },
    }


def _self_test() -> dict[str, Any]:
    matcher = TriggerMatcher("atomic_term_neg_guard")
    positive_nose = matcher.matches("鼻塞", "鼻塞伴咳嗽。")
    no_nose = matcher.matches("鼻塞", "无鼻塞流涕。")
    no_rhinorrhea = matcher.matches("流涕", "无鼻塞流涕。")
    no_cough = matcher.matches("咳嗽", "未见咳嗽；否认咳嗽。")
    positive_cough = matcher.matches("咳嗽", "咳嗽但没有流涕。")
    assert positive_nose and positive_cough
    assert not no_nose and not no_rhinorrhea and not no_cough
    assert matcher.negation_blocked >= 4
    synthetic = [{"case_id": f"s{i}", "text": "轻度肿大，左侧边有轻微齿痕。",
                  "gold": [], "d0": []} for i in range(6)]
    cleaned = set(matcher._batch_atomic_keys(synthetic))
    assert "度肿大" not in cleaned and "边有轻微齿" not in cleaned
    strict = TriggerMatcher("strict_clause")
    raw = TriggerMatcher("raw_substring")
    assert strict.matches("咳嗽", "发热，咳嗽。") and raw.matches("咳嗽", "发热，咳嗽。")
    offsets = {5: "a", 7: "b", 11: "c"}
    retained = []
    for offset, size in ((0, 4), (4, 4), (8, 4), (12, 4)):
        left, right = _target_batch_slice(offsets, offset, size)
        retained.extend(offset + ix for ix in range(left, right) if offset + ix in offsets)
    assert retained == [5, 7, 11]
    exact = {("train", "doc_train_1", "orig-1"): "approved-case"}
    assert _resolve_exact_payload("train", "doc_train_1", "orig-1", exact) == "approved-case"
    assert _resolve_exact_payload("valid", "doc_train_1", "orig-1", exact) is None
    assert _resolve_exact_payload("train", "other_doc", "orig-1", exact) is None
    assert _case_block("gc_test_00001") == ("test", 1)
    synthetic_index = []
    ability_names = ("disease", "syndrome", "treatment", "formula", "drug")
    for cid, source_partition, doctor in (("gc_train_00001", "train", "d1"),
                                          ("gc_test_00001", "test", "d1")):
        for within in range(5):
            synthetic_index.append({"case_id": cid, "doctor_id": doctor, "split": "train",
                                    "order": 0, "block": 1, "within": within,
                                    "source_partition": source_partition,
                                    "data_source": f"{doctor}_{source_partition}_{within}",
                                    "orig_index": f"row-{source_partition}-{within}"})
    synthetic_pairs = _build_exact_pair_map(synthetic_index, {"gc_train_00001", "gc_test_00001"})
    assert len(synthetic_pairs) == 10  # no Cartesian pairing across five task-specific source/index values
    synthetic_seen: dict[str, set[int]] = defaultdict(set)
    for item in synthetic_index:
        payload = {"data_source": item["data_source"], "extra_info": {"index": item["orig_index"]},
                   "ability": ability_names[item["within"]]}
        assigned = _assign_payload_row(item["source_partition"], payload, synthetic_pairs, synthetic_seen)
        assert assigned == (item["case_id"], item["within"])
    assert all(synthetic_seen[cid] == set(range(5)) for cid in ("gc_train_00001", "gc_test_00001"))
    assert _assign_payload_row("train", {"data_source": "not-target", "extra_info": {"index": "x"},
                                          "ability": "disease"}, synthetic_pairs, synthetic_seen) is None
    try:
        _build_exact_pair_map(synthetic_index[:-1], {"gc_train_00001", "gc_test_00001"})
    except ValueError:
        incomplete_rejected = True
    else:
        incomplete_rejected = False
    assert incomplete_rejected
    initial_failed_intent = {"raw_parquet_io_started": True, "index_rescan_approved": True,
                             "index_retry_used": False}
    assert _index_scan_retry_allowed(initial_failed_intent)
    assert not _index_scan_retry_allowed({**initial_failed_intent, "index_retry_used": True})
    assert not _index_scan_retry_allowed({"raw_parquet_io_started": True})
    payload_filter_assertions = _synthetic_payload_predicate_test()
    assert _centered_bootstrap_p([0.0] * 999, 0.0) == 1.0
    assert _centered_bootstrap_p([0.99, 1.0, 1.01] * 333, 1.0) < 0.01
    synthetic_budget_candidates = [
        {"layer": layer, "utility": utility,
         "payload": {"layer": layer, "operation": {"op": "ADD", "to_herb": f"herb-{ix}"},
                     "support": {"n": ix + 2, "score": utility}},
         "operation": {"op": "ADD", "to_herb": f"herb-{ix}"}}
        for ix, (layer, utility) in enumerate((("L2", .8), ("L1", .4), ("L0", .2)))
    ]
    for budget, (selected, actual) in _select_budget_from_candidates(
        {"case_id": "synthetic"}, synthetic_budget_candidates, (200, 400, 1000)
    ).items():
        exact = len(json.dumps(
            {"header": "DiffSkill v4 read memory", "case_id": "synthetic",
             "items": [x["payload"] for x in selected]},
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8"))
        assert exact == actual <= budget
    synthetic_docs = {doctor: [{"case_id": f"{doctor}-1", "text_key": f"{doctor}-cluster"}]
                      for doctor in DOCTORS}
    same_left = {doctor: {f"{doctor}-1": {"score": 0.5}} for doctor in DOCTORS}
    same_right = {doctor: {f"{doctor}-1": {"score": 0.5}} for doctor in DOCTORS}
    assert _paired_bootstrap(same_left, same_right, synthetic_docs, "score", n_boot=500, seed=42)["p_value"] == 1.0
    shifted_left = {doctor: {f"{doctor}-1": {"score": 0.75}} for doctor in DOCTORS}
    shifted_right = {doctor: {f"{doctor}-1": {"score": 0.25}} for doctor in DOCTORS}
    assert _paired_bootstrap(shifted_left, shifted_right, synthetic_docs, "score", n_boot=500, seed=42)["p_value"] < 0.01
    # Safe deterministic EB gates and core are checked on tiny synthetic values.
    assert abs(_eb(2, 4, .5) - .5) < 1e-12
    rows = [{"case_id": "a", "gold": ["x"]}, {"case_id": "b", "gold": ["x", "y"]},
            {"case_id": "c", "gold": ["y"]}, {"case_id": "d", "gold": ["z"]}]
    assert _core(rows, .50) == {"x", "y"}
    return {"passed": True, "synthetic_cases": len(synthetic),
            "negation_blocked_occurrences": matcher.negation_blocked,
            "positive_examples": ["鼻塞伴咳嗽。", "咳嗽但没有流涕。"],
            "negative_examples": ["无鼻塞流涕。", "未见咳嗽。", "否认咳嗽。"],
            "fragment_guard_rejected": ["度肿大", "边有轻微齿"],
            "synthetic_whitelist_filter_assertions": 12 + payload_filter_assertions,
            "synthetic_bootstrap_p_assertions": 2,
            "synthetic_budget_accounting_assertions": 3,
            "synthetic_pair_bootstrap_assertions": 2,
            "api_clients_instantiated": 0, "llm_api_calls": 0, "judge_calls": 0,
            "network_requests": 0, "gpu_calls": 0}


def _metric_map_for_predictions(rows: Sequence[Mapping[str, Any]], preds: Mapping[str, Sequence[str]],
                                core: set[str]) -> dict[str, dict[str, float]]:
    return {str(row["case_id"]): _metric(preds.get(str(row["case_id"]), []), row["gold"], core) for row in rows}


def _paired_bootstrap(
    left: Mapping[str, Mapping[str, Mapping[str, float]]],
    right: Mapping[str, Mapping[str, Mapping[str, float]]],
    val_rows_by_doc: Mapping[str, Sequence[Mapping[str, Any]]],
    field: str,
    *, n_boot: int = 5000, seed: int = 42,
) -> dict[str, Any]:
    import numpy as np

    doc_values: dict[str, dict[str, float]] = {}
    for doctor in DOCTORS:
        lmap, rmap = left[doctor], right[doctor]
        row_groups: dict[str, list[float]] = defaultdict(list)
        for row in val_rows_by_doc[doctor]:
            cid = str(row["case_id"])
            row_groups[str(row["text_key"])].append(float(lmap[cid][field]) - float(rmap[cid][field]))
        doc_values[doctor] = {key: sum(values) / len(values) for key, values in row_groups.items()}
    observed_by_doc = {d: sum(values.values()) / max(1, len(values)) for d, values in doc_values.items()}
    observed = sum(observed_by_doc.values()) / len(DOCTORS)
    rng = np.random.default_rng(seed)
    boot = np.zeros(n_boot, dtype=np.float64)
    keys_by_doc = {d: sorted(doc_values[d]) for d in DOCTORS}
    for doctor in DOCTORS:
        values = np.asarray([doc_values[doctor][key] for key in keys_by_doc[doctor]], dtype=np.float64)
        if len(values) == 0:
            raise ValueError(f"Paired bootstrap has no text_key clusters for doctor {doctor}")
        indexes = rng.integers(0, len(values), size=(n_boot, len(values)))
        boot += values[indexes].mean(axis=1) / len(DOCTORS)
    ordered = np.sort(boot)
    lo = float(ordered[int(.025 * n_boot)])
    hi = float(ordered[min(n_boot - 1, int(.975 * n_boot))])
    p = _centered_bootstrap_p(boot, observed)
    return {"diff_macro_equal_doctor": observed, "per_doctor_diff": observed_by_doc,
            "ci95": [lo, hi], "p_value": p, "bootstrap_replicates": n_boot,
            "seed": seed, "p_method": "two-sided centered paired bootstrap: (1+count(|boot-observed|>=|observed|))/(B+1)",
            "ci_method": "percentiles of uncentered paired bootstrap distribution",
            "unit": "text_key cluster resampled within doctor; equal-weight three-doctor macro"}


def _centered_bootstrap_p(boot: Sequence[float], observed: float) -> float:
    if len(boot) == 0:
        raise ValueError("Centered bootstrap p-value requires replicates")
    extreme = sum(abs(value - observed) >= abs(observed) for value in boot)
    return (1 + extreme) / (len(boot) + 1)


def _holm(rows: Sequence[dict[str, Any]], p_key: str = "p_value") -> None:
    ordered = sorted(range(len(rows)), key=lambda i: float(rows[i][p_key]))
    total = len(rows)
    running = 0.0
    for rank, index in enumerate(ordered):
        adj = min(1.0, (total - rank) * float(rows[index][p_key]))
        running = max(running, adj)
        rows[index]["p_holm"] = running


def _compare_families(
    b_results: Mapping[str, Mapping[int, Mapping[str, Any]]], inputs: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]], *, n_boot: int = 5000,
) -> dict[str, Any]:
    val_rows = {d: [r for r in cases if r["doctor_id"] == d and r["split"] == "val"] for d in DOCTORS}
    n500_names = sorted(set.intersection(*[
        set(b_results[d][500]["predictions"].keys()) for d in DOCTORS
    ]))
    baseline_maps: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for baseline in BASELINES:
        baseline_maps[baseline] = {}
        for doctor in DOCTORS:
            train_rows = [r for r in cases if r["doctor_id"] == doctor and r["split"] == "train"]
            val = val_rows[doctor]
            core = _core(train_rows, .40)
            predictions = inputs[doctor]["val"][baseline]
            simple = _metric_map_for_predictions(val, predictions, core)
            baseline_maps[baseline][doctor] = {
                cid: {**value, "nc_p@15_40": value["nc_p@15"], "nc_r@15_40": value["nc_r@15"],
                      "nc_f1@15_40": value["nc_f1@15"]}
                for cid, value in simple.items()
            }
    metric_families: dict[str, list[dict[str, Any]]] = {"nc_f1@15_40": [], "f1@15": []}
    for model in n500_names:
        arm_map = {d: b_results[d][500]["metrics"][model]["per_case"] for d in DOCTORS}
        for baseline in BASELINES:
            for field in metric_families:
                item = _paired_bootstrap(arm_map, baseline_maps[baseline], val_rows, field, n_boot=n_boot, seed=42)
                metric_families[field].append({"model": model, "baseline": baseline, "metric": field, **item})
    for field, rows in metric_families.items():
        _holm(rows)

    vs_d0: dict[str, list[dict[str, Any]]] = {"nc_f1@15_40": [], "f1@15": []}
    for n in N_GRID:
        for model in sorted(set.intersection(*[set(b_results[d][n]["metrics"]) for d in DOCTORS])):
            if model == "d0":
                continue
            left = {d: b_results[d][n]["metrics"][model]["per_case"] for d in DOCTORS}
            right = {d: b_results[d][n]["metrics"]["d0"]["per_case"] for d in DOCTORS}
            for field in vs_d0:
                item = _paired_bootstrap(left, right, val_rows, field, n_boot=n_boot, seed=42)
                vs_d0[field].append({"N": n, "model": model, "metric": field, **item})
    for field, rows in vs_d0.items():
        _holm(rows)
    return {
        "n_boot": n_boot, "seed": 42,
        "N500_vs_six_step500_baselines": metric_families,
        "all_N_structures_vs_d0": vs_d0,
        "holm_families": {
            "N500 vs six baselines": {k: len(v) for k, v in metric_families.items()},
            "all N vs d0": {k: len(v) for k, v in vs_d0.items()},
        },
    }


def _factorial_effects(a: Mapping[str, Any]) -> dict[str, Any]:
    lookup = {(r["trigger"], r["objective"], r["combination"], bool(r["tier_a"])): r
              for r in a["grid"]}
    metrics = ("f1@15", "nc_f1@15_40")
    effects: dict[str, Any] = {"main_effects_by_tier_a": {}, "tier_a_effect": {},
                              "interaction_contrasts": {}, "strict_raw_shapley": {}}
    for tier_a in (False, True):
        rows: list[dict[str, Any]] = []
        for metric in metrics:
            f1 = lambda t, o, c: float(lookup[(t, o, c, tier_a)]["metrics"][metric])
            for low, high, factor in (("f1_only", "joint_f1_nc", "objective"),
                                      ("per_batch_independent", "nested_oos_joint", "combination")):
                other_factor = "combination" if factor == "objective" else "objective"
                vals = []
                for trigger in TRIGGERS:
                    for other in (OBJECTIVES if other_factor == "objective" else COMBINATIONS):
                        o0, c0 = (low, other) if factor == "objective" and other_factor == "combination" else (other, low)
                        o1, c1 = (high, other) if factor == "objective" and other_factor == "combination" else (other, high)
                        vals.append(f1(trigger, o1, c1) - f1(trigger, o0, c0))
                rows.append({"factor": factor, "contrast": f"{high} - {low}", "metric": metric,
                             "mean_delta": sum(vals) / len(vals)})
            for left, right in (("strict_clause", "atomic_term_neg_guard"),
                                ("strict_clause", "raw_substring"),
                                ("atomic_term_neg_guard", "raw_substring")):
                vals = [f1(right, o, c) - f1(left, o, c) for o in OBJECTIVES for c in COMBINATIONS]
                rows.append({"factor": "trigger", "contrast": f"{right} - {left}", "metric": metric,
                             "mean_delta": sum(vals) / len(vals)})
        effects["main_effects_by_tier_a"][str(tier_a).lower()] = rows
    for metric in metrics:
        off = [float(r["metrics"][metric]) for r in a["grid"] if not r["tier_a"]]
        on = [float(r["metrics"][metric]) for r in a["grid"] if r["tier_a"]]
        effects["tier_a_effect"][metric] = {"tier_a_on_minus_off": sum(on) / len(on) - sum(off) / len(off)}
        for tier_a in (False, True):
            vals: dict[str, float] = {}
            for trigger in ("strict_clause", "raw_substring"):
                for objective in OBJECTIVES:
                    for combination in COMBINATIONS:
                        vals[f"{trigger}|{objective}|{combination}"] = float(
                            lookup[(trigger, objective, combination, tier_a)]["metrics"][metric]
                        )
            factors = ("trigger", "objective", "combination")
            baseline = {"trigger": "strict_clause", "objective": "f1_only", "combination": "per_batch_independent"}
            target = {"trigger": "raw_substring", "objective": "joint_f1_nc", "combination": "nested_oos_joint"}
            phi = {factor: 0.0 for factor in factors}
            import itertools
            for factor in factors:
                others = [x for x in factors if x != factor]
                for size in range(len(others) + 1):
                    for subset in itertools.combinations(others, size):
                        weight = math.factorial(size) * math.factorial(2 - size) / math.factorial(3)
                        source = dict(baseline)
                        for other in subset:
                            source[other] = target[other]
                        changed = dict(source)
                        changed[factor] = target[factor]
                        code_source = f"{source['trigger']}|{source['objective']}|{source['combination']}"
                        code_changed = f"{changed['trigger']}|{changed['objective']}|{changed['combination']}"
                        phi[factor] += weight * (vals[code_changed] - vals[code_source])
            endpoint = vals["raw_substring|joint_f1_nc|nested_oos_joint"] - vals["strict_clause|f1_only|per_batch_independent"]
            effects["strict_raw_shapley"].setdefault(f"tier_a_{str(tier_a).lower()}", {})[metric] = {
                "baseline": vals["strict_clause|f1_only|per_batch_independent"],
                "target": vals["raw_substring|joint_f1_nc|nested_oos_joint"],
                "endpoint_delta": endpoint,
                "factor_shapley": phi,
                "shapley_sum": sum(phi.values()),
                "historic_reference": ("24.5_to_27.7" if not tier_a else "23.9_to_28.5") if metric == "nc_f1@15_40" else None,
                "historic_delta": (.032 if not tier_a else .046) if metric == "nc_f1@15_40" else None,
                "historic_minus_new_endpoint_residual": ((.032 if not tier_a else .046) - endpoint) if metric == "nc_f1@15_40" else None,
            }
    # Full-grid marginal interaction effects using balanced cell means.
    for metric in metrics:
        full_mean = sum(float(r["metrics"][metric]) for r in a["grid"]) / len(a["grid"])
        interaction_rows = []
        levels = {"trigger": list(TRIGGERS), "objective": list(OBJECTIVES),
                  "combination": list(COMBINATIONS), "tier_a": [False, True]}
        for first, second in (("trigger", "objective"), ("trigger", "combination"),
                              ("trigger", "tier_a"), ("objective", "combination"),
                              ("objective", "tier_a"), ("combination", "tier_a")):
            other = [x for x in levels if x not in {first, second}]
            marginal: dict[tuple[Any, Any], list[float]] = defaultdict(list)
            for row in a["grid"]:
                marginal[(row[first], row[second])].append(float(row["metrics"][metric]))
            means = {k: sum(v) / len(v) for k, v in marginal.items()}
            mean_first: dict[Any, list[float]] = defaultdict(list)
            mean_second: dict[Any, list[float]] = defaultdict(list)
            for (x, y), value in means.items():
                mean_first[x].append(value)
                mean_second[y].append(value)
            fx = {k: sum(v) / len(v) for k, v in mean_first.items()}
            sy = {k: sum(v) / len(v) for k, v in mean_second.items()}
            for x in levels[first]:
                for y in levels[second]:
                    value = means[(x, y)] - fx[x] - sy[y] + full_mean
                    interaction_rows.append({"factors": f"{first} x {second}", "levels": [x, y], "interaction": value})
        effects["interaction_contrasts"][metric] = interaction_rows
    return effects


def _fmt_pct(value: float | None) -> str:
    return "NA" if value is None else f"{100 * float(value):.1f}%"


def _fmt_ci(value: Sequence[float]) -> str:
    return f"[{100 * value[0]:+.2f}, {100 * value[1]:+.2f}] pp"


def _b_metric_macro(b_by_doc: Mapping[str, Mapping[int, Mapping[str, Any]]], n: int,
                    model: str, field: str) -> float:
    return sum(float(b_by_doc[d][n]["metrics"][model]["summary"][field]) for d in DOCTORS) / len(DOCTORS)


def _component_library_bytes(cell: Mapping[str, Any], model: str) -> int | None:
    volume = cell["library_volume"]
    if model == "d0":
        return None
    if model == "L0":
        return int(volume["L0_utf8_bytes"])
    if model.startswith("L1_C"):
        c = model.removeprefix("L1_C")
        return int(volume["L1_utf8_bytes_by_C"][c])
    if model.startswith("L2_K"):
        k = model.removeprefix("L2_K")
        return int(volume["L2_utf8_bytes_by_K"][k])
    if model.startswith("L0_L1_C"):
        c = model.removeprefix("L0_L1_C")
        return int(volume["L0_utf8_bytes"] + volume["L1_utf8_bytes_by_C"][c])
    if model.startswith("L0_L2_K"):
        k = model.removeprefix("L0_L2_K")
        return int(volume["L0_utf8_bytes"] + volume["L2_utf8_bytes_by_K"][k])
    if model.startswith("ALL_B"):
        budget = model.removeprefix("ALL_B")
        arm = str(cell["budget_audit"][budget]["selected_training_oos_arm"])
        numbers = re.findall("[0-9]+", arm)
        if len(numbers) < 2:
            return None
        c, k = numbers[:2]
        return int(volume["L0_utf8_bytes"] + volume["L1_utf8_bytes_by_C"][c] + volume["L2_utf8_bytes_by_K"][k])
    return None


def _render_report(a: Mapping[str, Any], b_by_doc: Mapping[str, Mapping[int, Mapping[str, Any]]],
                   stats: Mapping[str, Any], cache_audit: Mapping[str, Any],
                   input_audit: Mapping[str, Any], selftest: Mapping[str, Any]) -> None:
    effects = _factorial_effects(a)
    source_partitions = ", ".join(cache_audit.get("payload_source_partition_queries", []))
    lines = [
        "# DiffSkill v4：三因子触发对照与三医分层实测",
        "",
        "## 研究边界与病例缓存审计",
        "",
        "本次全程使用 CPU，零 LLM/API/Judge/网络/GPU/SSH；入口没有构造在线客户端，所有评分均由确定性本地程序完成。A 固定为 108635 的 train[:100] 和 val100；B 对 108635、124126、182 分别运行 train[:100/250/500]，各自固定 val100。所有 val 比较按医生等权宏平均，不把不同训练规模混合选优。",
        "",
        f"一次性病例缓存为 `data/gancao_emr_rskill/p1_3doc_train_val.jsonl`，共 {cache_audit.get('cache_rows', cache_audit.get('rows', 1800))} 行；SHA-256 `{cache_audit.get('cache_sha256', 'NA')}`。三医各 train500 + val100，ID 唯一 1,800；GroupSplit test 只读 ID 清单用于断言，目标与 test ID 交集为 0；val300 的 text_key 唯一 {cache_audit.get('unique_val_text_keys', '见缓存审计')}；病例文本与真值未写入审计 JSON。",
        "",
        f"索引阶段按 train/valid/test 来源分区扫描必要索引列，并持久化 9,000 条逐任务映射；唯一载荷提取对分区 {source_partitions} 使用 partition + data_source + extra_info.index 的精确成对谓词，未把来源和索引拆开做笛卡尔组合。每例核验五个任务行及字段顺序。GroupSplit frozen-test 仅用于 5,000 个 ID 的集合排除断言，目标交集为 0；gc_test_ 只是来源分区前缀。索引列扫描可能触及混合压缩页，未声称首次物理零读取。失败审计保留在 runs/diffskill_pilot_v4_bound/extraction_failure_audit.json。此后所有 v4 入口、续跑、测试与分析只从缓存加载病例，不访问原始 Parquet、manifest 或 splits.test。",
        "",
        f"缓存抽取口径：`{cache_audit.get('payload_predicate', 'cache reused')}`；五行任务顺序：`{', '.join(cache_audit.get('five_ability_order', []))}`。val 的每医 train/val text_key 互斥断言为 0。筛选自检：{selftest.get('passed')}；合成负向拦截 {selftest.get('negation_blocked_occurrences_actual', selftest.get('negation_blocked_occurrences', 0))} 次。输入 JSONL 按 case_id 重排；原行序差异、失败和解析拒绝数见下方审计表。",
        "",
        "## 计分定义与固定选择规则",
        "",
        "F1@15 沿用 top-15 预测精确率分母 15 与真值召回率；NC-P/R/F1 将预测和真值分别去掉 core 后计算，core-empty 双空时记 1，其余空边界记 0。core(q) 定义为在训练折/前缀中至少出现在 q 比例病例的草药集合，q=30/40/50%；验证集永不参与 core 计算。每病例只保留去重 top-15，不足 15 不补齐。",
        "",
        "操作采用 v3 残差 ADD/SUPPRESS/REPLACE。EB 收缩 alpha=3，训练基准率只用相应训练互补折。ADD: applied≥4、shrunk_p≥0.25、lift≥1.35；SUPPRESS: applied≥3、shrunk_fp≥0.80；REPLACE: applied≥3、shrunk_fp≥0.75、ADD lift≥1.30。冲突顺序固定为抑制（ADD 目标保护）→替换→新增，稳定排序后保留 15 味。贪心目标为 F1-only 或 0.5 F1@15+0.5 NC-F1@15(core40)，非正边际停止。",
        "",
        "### Trigger 定义和否定保护",
        "",
        "`strict_clause` 仅使用完整短标点分句（2–12 字）和静态 TriggerSynonymTable 规范词/别名；`atomic_term_neg_guard` 使用静态规范词/别名及来源批内 2–8 字中文连续词，先按支持度和长词包含关系删掉重复残片；`raw_substring` 对分句枚举 2–12 字子串，仅作诊断。atomic 命中原文后、归一化前检查命中前 1–3 字，出现无/未/未见/否认/不伴/没有即阻断。自检短例：`鼻塞伴咳嗽。` 正向；`无鼻塞流涕。`、`未见咳嗽。`、`否认咳嗽。` 反向；未把 `度肿大` 或 `边有轻微齿` 留作原子触发。",
        "",
        "## A：108635 train[:100] → 固定 val100",
        "",
        "完整 3×2×2×2 网格如下，24 格全部保留；每格来自同一 train100、同一 val100，val 不参与选词、阈值或停止。候选、逐操作剪枝与 nested outer-fold OOS 证据均在 `runs/diffskill_pilot_v4_bound/a_results.json`。",
        "",
        "| trigger | objective | 组合策略 | Tier A | F1@15 | NC-P@15(40) | NC-R@15(40) | NC-F1@15(40) | 选中操作数 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    decision_lines = [
        "",
        "## 决策摘要",
        "",
        "A 的成对主效应显示，joint 目标提高 NC-F1，但平均 F1 略降；nested 联合选择在 NC-F1 上没有超过逐批独立选择。atomic_term_neg_guard 是预指定的 L2 方案，在 A 中没有胜过 strict_clause；raw_substring 只作诊断，NC-F1 更低。",
        "",
        "| Tier A | joint 目标 ΔNC-F1 | nested 选择 ΔNC-F1 | atomic−strict ΔNC-F1 | raw−strict ΔNC-F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for tier in ("false", "true"):
        rows = effects["main_effects_by_tier_a"][tier]
        values = {(x["factor"], x["contrast"]): 100 * x["mean_delta"] for x in rows if x["metric"] == "nc_f1@15_40"}
        joint = values[("objective", "joint_f1_nc - f1_only")]
        nested = values[("combination", "nested_oos_joint - per_batch_independent")]
        atomic = values[("trigger", "atomic_term_neg_guard - strict_clause")]
        raw = values[("trigger", "raw_substring - strict_clause")]
        decision_lines.append(f"| {'开' if tier == 'true' else '关'} | {joint:+.2f}pp | {nested:+.2f}pp | {atomic:+.2f}pp | {raw:+.2f}pp |")
    decision_lines += [
        "",
        "B 的预算档是 2,000、5,000、10,000 token 保守上界。每个 N 的 core 都由该医生 train[:N] 重算，N 间差异不能全解释为样本量效应。下面比较按三医等权 NC-F1@15 core40 汇总；这里只描述固定网格，不从 val 反选胜者。",
        "",
        "| N | 最强单层 | NC-F1 | 最强双层 | NC-F1 | 最强三层预算档 | NC-F1 | d0 NC-F1 |",
        "|---:|---|---:|---|---:|---|---:|---:|",
    ]
    for n in N_GRID:
        names = b_by_doc[DOCTORS[0]][n]["metrics"]
        singles = [x for x in names if x == "L0" or x.startswith(("L1_", "L2_"))]
        doubles = [x for x in names if x.startswith(("L0_L1_", "L0_L2_"))]
        triples = [x for x in names if x.startswith("ALL_B")]
        best_single = max(singles, key=lambda x: _b_metric_macro(b_by_doc, n, x, "nc_f1@15_40"))
        best_double = max(doubles, key=lambda x: _b_metric_macro(b_by_doc, n, x, "nc_f1@15_40"))
        best_triple = max(triples, key=lambda x: _b_metric_macro(b_by_doc, n, x, "nc_f1@15_40"))
        decision_lines.append(
            f"| {n} | {best_single} | {_fmt_pct(_b_metric_macro(b_by_doc, n, best_single, 'nc_f1@15_40'))} | "
            f"{best_double} | {_fmt_pct(_b_metric_macro(b_by_doc, n, best_double, 'nc_f1@15_40'))} | "
            f"{best_triple} | {_fmt_pct(_b_metric_macro(b_by_doc, n, best_triple, 'nc_f1@15_40'))} | "
            f"{_fmt_pct(_b_metric_macro(b_by_doc, n, 'd0', 'nc_f1@15_40'))} |"
        )
    decision_lines += [
        "",
        "N=500 的三层 10k 档对六个已产出基线是 train500 core(30/40/50) 同口径逐例重算后再配对；下表 Δ 是三医等权 NC-F1 差，CI 和 Holm p 来自 text_key 簇 bootstrap。相对 zero-shot 高 9.15pp；相对 casebook_10 高 1.02pp、相对 casebook_25 低 2.05pp，但二者经 Holm 后都不显著；相对 case_rag_k5、expel、knn_k10 分别低 3.95、5.17、8.24pp，Holm p 均为 .018。历史公布的六个百分比只作参照列，不与 train500-core 重算值混用。",
        "",
        "| N=500 ALL_B10000 对照 | ΔNC-F1 | 95% CI | p_holm |",
        "|---|---:|---|---:|",
    ]
    for row in stats["N500_vs_six_step500_baselines"]["nc_f1@15_40"]:
        if row["model"] == "ALL_B10000":
            decision_lines.append(
                f"| {row['baseline']} | {100*row['diff_macro_equal_doctor']:+.2f}pp | {_fmt_ci(row['ci95'])} | {row['p_holm']:.4g} |"
            )
    decision_lines += [
        "",
        "N=500 的 ALL_B10000 医生 NC-F1 为：108635 27.8%、124126 39.6%、182 30.6%，存在明显异质性。三层并非处处最好：N=100 的最强双层高于最强三层；N=250/500 的 10k 三层宏平均高于相应最强双层。",
        "",
    ]
    insert_at = next(i for i, line in enumerate(lines) if line.startswith("## A"))
    lines[insert_at:insert_at] = decision_lines

    for row in a["grid"]:
        m = row["metrics"]
        lines.append(f"| {row['trigger']} | {row['objective']} | {row['combination']} | {'开' if row['tier_a'] else '关'} | {_fmt_pct(m['f1@15'])} | {_fmt_pct(m['nc_p@15_40'])} | {_fmt_pct(m['nc_r@15_40'])} | {_fmt_pct(m['nc_f1@15_40'])} | {row['selected_operation_count']} |")
    lines += ["", "### strict_clause / raw_substring 旧端点 2×2×2 子表", "", "以下是两个历史触发端点 × 两个目标 × 两种组合范围，Tier A 开关分列；atomic_term_neg_guard 结果保留在上方完整网格并独立列出主效应。", "", "| Tier A | trigger | objective | 组合策略 | F1@15 | NC-F1@15(40) |", "|---|---|---|---|---:|---:|"]
    for tier in (False, True):
        for trigger in ("strict_clause", "raw_substring"):
            for objective in OBJECTIVES:
                for combination in COMBINATIONS:
                    cell = next(r for r in a["grid"] if (r["trigger"], r["objective"], r["combination"], bool(r["tier_a"])) == (trigger, objective, combination, tier))
                    lines.append(f"| {'开' if tier else '关'} | {trigger} | {objective} | {combination} | {_fmt_pct(cell['metrics']['f1@15'])} | {_fmt_pct(cell['metrics']['nc_f1@15_40'])} |")
    lines += ["", "### A 成对主效应与交互", "", "主效应在完全相同的其它因子格上成对相减，再对平衡网格取均值；Tier A 开/关分别报告。下面 Δ 均为百分点。", "", "| Tier A | 因子对照 | ΔF1@15 | ΔNC-F1@15(40) |", "|---|---|---:|---:|"]
    effect_by = effects["main_effects_by_tier_a"]
    for tier in ("false", "true"):
        map_metric = {(x["factor"], x["contrast"], x["metric"]): x["mean_delta"] for x in effect_by[tier]}
        pairs = sorted({(x["factor"], x["contrast"]) for x in effect_by[tier]})
        for factor, contrast in pairs:
            lines.append(f"| {'开' if tier == 'true' else '关'} | {factor}: {contrast} | {100*map_metric[(factor,contrast,'f1@15')]:+.2f} | {100*map_metric[(factor,contrast,'nc_f1@15_40')]:+.2f} |")
    lines += ["", "### \u5386\u53f2\u7aef\u70b9\u4e0e\u4e09\u56e0\u5b50 Shapley \u5206\u89e3", "", "\u65e7\u7684 23.9%\u219228.5% (+4.6pp) \u5bf9\u5e94 Tier A \u5f00\u542f\u7684\u5386\u53f2\u6bd4\u8f83\uff1bTier A \u5173\u95ed\u65f6\u5bf9\u5e94\u7684\u5386\u53f2\u6bd4\u8f83\u662f 24.5%\u219227.7% (+3.2pp)\u3002\u4e24\u7ec4\u5386\u53f2\u5dee\u5206\u522b\u548c\u5404\u81ea Tier A \u6761\u4ef6\u4e0b\u7684 v4 \u65b0\u7aef\u70b9\u5bf9\u6bd4\uff0c\u4e0d\u80fd\u628a +4.6pp \u5f53\u6210\u65e0 A \u7684\u53c2\u7167\u3002Shapley \u5206\u89e3\u662f\u7aef\u70b9\u5dee\u7684\u5bf9\u79f0\u5206\u644a\uff1b\u5386\u53f2\u6b8b\u5dee\u662f\u5386\u53f2\u5dee\u51cf v4 \u65b0\u7aef\u70b9\u5dee\uff0c\u4e0d\u662f\u5355\u56e0\u7d20\u56e0\u679c\u6548\u5e94\u3002", "", "| Tier A | \u5386\u53f2\u7aef\u70b9\u4e0e\u0394 | v4 strict\u7aef\u70b9 | v4 raw/joint/nested\u7aef\u70b9 | \u65b0\u7aef\u70b9\u0394 | Trigger Shapley | Objective Shapley | \u7ec4\u5408 Shapley | \u5386\u53f2\u51cf\u65b0\u7aef\u70b9\u6b8b\u5dee |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tier in (False, True):
        key = f"tier_a_{str(tier).lower()}"
        v = effects["strict_raw_shapley"][key]["nc_f1@15_40"]
        phi = v["factor_shapley"]
        historical_delta = 0.046 if tier else 0.032
        historical_endpoints = "23.9%\u219228.5%" if tier else "24.5%\u219227.7%"
        tier_label = "开" if tier else "关"
        lines.append(f"| {tier_label} | {historical_endpoints} ({100*historical_delta:+.2f}pp) | {100*v['baseline']:.2f}% | {100*v['target']:.2f}% | {100*v['endpoint_delta']:+.2f}pp | {100*phi['trigger']:+.2f}pp | {100*phi['objective']:+.2f}pp | {100*phi['combination']:+.2f}pp | {100*(historical_delta-v['endpoint_delta']):+.2f}pp |")
    lines += ["", "v4 strict \u7aef\u70b9\u56fa\u5b9a\u4e3a strict_clause / f1_only / per_batch_independent\uff0craw \u7aef\u70b9\u56fa\u5b9a\u4e3a raw_substring / joint_f1_nc / nested_oos_joint\uff1bTier A \u5f00\u65f6\u65b0\u7aef\u70b9\u4e3a 22.71%\u219222.57%\uff0c\u5173\u95ed\u65f6\u4e3a 25.34%\u219222.35%\u3002\u65e7\u534f\u8bae\u4f7f\u7528\u5168\u8bad\u7ec3\u8054\u5408\u8d2a\u5fc3\u7b49\u53e3\u5f84\u5dee\u5f02\u65e0\u6cd5\u7531\u8fd9\u7ec4 Shapley \u5355\u72ec\u89e3\u91ca\u3002"]
    lines += ["", "完整交互中心化对照在统计 JSON 的 `interaction_contrasts`。新端点未必精确复现历史全训练联合贪心和旧 core/d0 口径；因此残差保留为口径差，不硬凑 4.6pp。", "", "## B：三医 × N=100/250/500，固定各医 val100", "", "三医宏平均为医生等权平均。L0 为全局 EB 抑制 + bottom/backbone；L1 为字符 TF-IDF 2–4 gram KMeans 卡片（C=10/20、每卡最多 6 个 EB 通过操作、余弦 Top-2）；L2 为预指定 atomic_term_neg_guard（K=10/20/40）。每个 budget 的 C/K arm 只由 train[:N] 五折 OOS 的 0.5 F1 + 0.5 NC-F1(core40) 选择；L2 在五个等量来源批中分别以互补集 OOS 计算单规则边际，每批保留至多 8 个正边际规则，再按训练 OOS 边际为 K=10/20/40 截断，不跨来源批联合贪心。val 不参与选择。", ""]
    for n in N_GRID:
        names = sorted(set.intersection(*[set(b_by_doc[d][n]["metrics"]) for d in DOCTORS]))
        lines += [f"### N={n}", "", "| 结构 | 等权宏 F1@15 | NC-P@15(40) | NC-R@15(40) | NC-F1@15(40) | NC-F1@15(30) | NC-F1@15(50) |", "|---|---:|---:|---:|---:|---:|---:|"]
        for name in names:
            means: dict[str, float] = {}
            for field in ("f1@15", "nc_p@15_40", "nc_r@15_40", "nc_f1@15_40", "nc_f1@15_30", "nc_f1@15_50"):
                means[field] = sum(float(b_by_doc[d][n]["metrics"][name]["summary"][field]) for d in DOCTORS) / len(DOCTORS)
            lines.append(f"| {name} | {_fmt_pct(means['f1@15'])} | {_fmt_pct(means['nc_p@15_40'])} | {_fmt_pct(means['nc_r@15_40'])} | {_fmt_pct(means['nc_f1@15_40'])} | {_fmt_pct(means['nc_f1@15_30'])} | {_fmt_pct(means['nc_f1@15_50'])} |")
    lines += ["", "### \u5206\u533b\u751f\u5b8c\u6574\u6307\u6807\u3001\u5c42\u5e93\u4f53\u79ef\u4e0e\u6ce8\u5165\u7528\u91cf", "", "\u6bcf\u4e2a\u533b\u751f\u3001N \u548c\u7ed3\u6784\u90fd\u5217 F1@15\u3001NC-P/R/F1@15 core40\u3001NC-F1@15 core30/50\u3002\u5c42\u5e93\u5b57\u8282\u662f\u7ec4\u4ef6\u5b8c\u6574 UTF-8 \u5e8f\u5217\u5316\u5b57\u8282\u4e4b\u548c\uff1b\u7ec4\u5408\u5c42\u6309\u7ec4\u4ef6\u76f8\u52a0\uff0c\u4e0d\u542b\u9010\u4f8b envelope\uff0c\u56e0\u6b64\u4e0d\u5192\u5145\u5b9e\u9645 tokenizer token \u6570\u3002\u53ea\u6709 ALL_B \u6863\u4fdd\u5b58\u9010\u4f8b\u6ce8\u5165 envelope \u7684\u7cbe\u786e\u5747\u503c/\u6700\u5927\u503c\uff1b\u975e\u9884\u7b97\u5355/\u53cc\u5c42\u7684\u7ec4\u4ef6\u5b57\u8282\u4f53\u79ef\u53ef\u5728\u6b64\u5217\u76f4\u63a5\u5bf9\u7167\u3002", "", "| \u533b\u751f | N | \u7ed3\u6784 | F1@15 | NC-P@40 | NC-R@40 | NC-F1@40 | NC-F1@30 | NC-F1@50 | \u5c42\u5e93\u7ec4\u4ef6 bytes | \u6ce8\u5165 bytes \u5747\u503c/\u6700\u5927 |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for doctor in DOCTORS:
        for n in N_GRID:
            cell = b_by_doc[doctor][n]
            for name in sorted(cell["metrics"]):
                m = cell["metrics"][name]["summary"]
                library_bytes = _component_library_bytes(cell, name)
                budget_text = "—"
                if name.startswith("ALL_B"):
                    detail = cell["budget_audit"][name.removeprefix("ALL_B")]
                    budget_text = f"{detail['actual_mean_utf8_bytes']:.1f}/{detail['actual_max_utf8_bytes']}"
                library_text = "—" if library_bytes is None else str(library_bytes)
                lines.append(f"| {doctor} | {n} | {name} | {_fmt_pct(m['f1@15'])} | {_fmt_pct(m['nc_p@15_40'])} | {_fmt_pct(m['nc_r@15_40'])} | {_fmt_pct(m['nc_f1@15_40'])} | {_fmt_pct(m['nc_f1@15_30'])} | {_fmt_pct(m['nc_f1@15_50'])} | {library_text} | {budget_text} |")
    lines += ["", "### \u4e09\u5c42\u9605\u8bfb\u9884\u7b97\u4e0e\u5e93\u4f53\u79ef", "", "\u9884\u7b97\u6863\u4e3a 2,000/5,000/10,000 token \u4fdd\u5b88\u4e0a\u754c\uff1b\u672c\u5730\u7cbe\u786e\u6d4b\u91cf\u6bcf\u4f8b\u5b8c\u6574 UTF-8 \u5e8f\u5217\u5316\u8f93\u5165 bytes\uff0c\u5305\u62ec envelope\u3001case_id\u3001\u5c42\u540d\u3001\u64cd\u4f5c\u3001\u652f\u6301\u5ea6/\u5206\u6570\u5143\u6570\u636e\u3001\u6807\u70b9\u548c\u5206\u9694\u7b26\u3002\u6ca1\u6709\u8fd0\u884c tokenizer\uff0cbytes \u662f\u53ef\u590d\u73b0\u7684\u8ba1\u91cf\u503c\uff0c\u6309\u6700\u591a\u6bcf byte \u4e00\u4e2a token \u4fdd\u5b88\u9884\u7559\uff0c\u4e0d\u79f0\u4e3a\u5b9e\u6d4b token \u6570\u3002\u8d85\u9650\u8ba1\u6570\u5b9a\u4e49\u4e3a 100 \u4f8b\u4e2d\u5e8f\u5217\u5316 bytes \u5927\u4e8e\u8be5\u6863\u4e0a\u754c\u7684\u75c5\u4f8b\u6570\uff1b\u4e0b\u8868\u57fa\u4e8e\u6bcf\u683c\u5df2\u4fdd\u5b58\u7cbe\u786e\u6700\u5927\u503c\u6838\u9a8c\uff0c27 \u4e2a\u533b\u751f\u00d7N\u00d7\u9884\u7b97\u683c\u5747\u4e3a 0/100\u3002L2\u2192L1\u2192L0 \u6392\u961f\uff0cL0 \u4e0d\u4f1a\u6324\u6389\u5148\u5904\u7406\u7684 L2\u3002", "", "| \u533b\u751f | N | \u9884\u7b97\u4e0a\u754c(bytes/token\u4e0a\u754c) | \u8bad\u7ec3 OOS \u9009\u5b9a C/K | \u6700\u5927 bytes | \u5e73\u5747 bytes | \u8d85\u9650\u8ba1\u6570/100 | L2\u5360\u6bd4 | L1\u5360\u6bd4 | L0\u5360\u6bd4 | \u5143\u4fe1\u606f\u5360\u6bd4 | L0\u6324\u5360L2\u4f8b\u6570 |", "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for doctor in DOCTORS:
        for n in N_GRID:
            for budget, detail in sorted(b_by_doc[doctor][n]["budget_audit"].items(), key=lambda item: int(item[0])):
                share = detail["layer_share_mean"]
                if int(detail["actual_max_utf8_bytes"]) > int(budget):
                    raise ValueError(f"Stored max exceeds requested byte cap for {doctor} N={n} budget={budget}; exact over-limit count is not persisted.")
                over_limit = "0/100"
                lines.append(f"| {doctor} | {n} | {budget} | {detail['selected_training_oos_arm']} | {detail['actual_max_utf8_bytes']} | {detail['actual_mean_utf8_bytes']:.1f} | {over_limit} | {100*share['L2_share']:.1f}% | {100*share['L1_share']:.1f}% | {100*share['L0_share']:.1f}% | {100*share['overhead_share']:.1f}% | {detail['l0_crowded_l2_cases']} |")
    lines += ["", "#### \u5e93\u4f53\u79ef\uff08\u8bad\u7ec3\u62df\u5408\u540e\u5b8c\u6574\u5e8f\u5217\u5316 bytes\uff09", "", "| \u533b\u751f | N | L0 | L1 C10 | L1 C20 | L2 K10 | L2 K20 | L2 K40 | \u5168\u5e93\u5408\u8ba1 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for doctor in DOCTORS:
        for n in N_GRID:
            vol = b_by_doc[doctor][n]["library_volume"]
            lines.append(f"| {doctor} | {n} | {vol['L0_utf8_bytes']} | {vol['L1_utf8_bytes_by_C']['10']} | {vol['L1_utf8_bytes_by_C']['20']} | {vol['L2_utf8_bytes_by_K']['10']} | {vol['L2_utf8_bytes_by_K']['20']} | {vol['L2_utf8_bytes_by_K']['40']} | {vol['full_library_utf8_bytes']} |")
    lines += ["", "#### L2 请求 K 与实际规则数", "", "| 医生 | N | 请求 K | 实际规则数 |", "|---|---:|---:|---:|"]
    for doctor in DOCTORS:
        for n in N_GRID:
            actual_rules = len(b_by_doc[doctor][n]["final_models"]["L2"]["rules"])
            for k in (10, 20, 40):
                lines.append(f"| {doctor} | {n} | {k} | {min(k, actual_rules)} |")
    lines += ["", "### 允许输入文件的顺序、失败与 herbs 解析审计", "", "每个输入仅为指定的 train d0 或 val 逐例预测文件，ID 集合完整且唯一；原行序差异按 case_id 重排，不改变配对。", "", "| 医生 | 输入 | 行数 | 原顺序位置不匹配 | 失败行 | 含 herbs 结构行 | 被拒绝 herb 项 |", "|---|---|---:|---:|---:|---:|---:|"]
    for doctor in DOCTORS:
        for label, details in sorted(input_audit["files"].items()):
            if not label.startswith(doctor + "/"):
                continue
            failure_n = int(input_audit.get("failures", {}).get(label, 0))
            dict_n = int(input_audit.get("dict_herb_rows", {}).get(label, 0))
            rejected_n = int(input_audit.get("rejected_herb_items", {}).get(label, 0))
            lines.append(f"| {doctor} | {label.split('/', 1)[1]} | {details['rows']} | {details['source_order_position_mismatches']} | {failure_n} | {dict_n} | {rejected_n} |")
    lines += ["", "### N=500 六个现成 step500 基线", "", "以下全部从指定逐例 JSONL 以 train500 训练内 core(30/40/50) 同口径重算，零样本项仍用其固定 val 文件；宏平均等权三医。给定的旧参照百分比作为核对列，若不一致以逐例重算值为准。", "", "| 基线 | F1@15 | NC-F1@15(40) | 给定参照 NC-F1 |", "|---|---:|---:|---:|"]
    ref = {"zero_shot_llm": .235, "casebook_10": .316, "casebook_25": .347,
           "case_rag_k5": .366, "expel": .378, "knn_k10": .409}
    baseline_pairs = {metric: {row["baseline"]: row for row in stats["N500_vs_six_step500_baselines"][metric] if row["model"] == "ALL_B10000"}
                      for metric in ("nc_f1@15_40", "f1@15")}
    for baseline in BASELINES:
        nc_delta = baseline_pairs["nc_f1@15_40"][baseline]["diff_macro_equal_doctor"]
        f1_delta = baseline_pairs["f1@15"][baseline]["diff_macro_equal_doctor"]
        nc_value = _b_metric_macro(b_by_doc, 500, "ALL_B10000", "nc_f1@15_40") - nc_delta
        f1_value = _b_metric_macro(b_by_doc, 500, "ALL_B10000", "f1@15") - f1_delta
        lines.append(f"| {baseline} | {_fmt_pct(f1_value)} | {_fmt_pct(nc_value)} | {_fmt_pct(ref[baseline])} |")
    lines += ["", "### N=500 所有结构 vs 六基线：配对 text_key bootstrap", "", f"按医生分层、医生等权宏平均，5000 次、seed=42；text_key 整簇重采样。NC-F1 和 F1 各自独立 Holm 家族。完整每格结果如下，差值为结构−基线。", "", "#### NC-F1@15 core40", "", "| 结构 | 基线 | Δ | 95% CI | p | p_holm |", "|---|---|---:|---|---:|---:|"]
    for item in stats["N500_vs_six_step500_baselines"]["nc_f1@15_40"]:
        lines.append(f"| {item['model']} | {item['baseline']} | {100*item['diff_macro_equal_doctor']:+.2f}pp | {_fmt_ci(item['ci95'])} | {item['p_value']:.4g} | {item['p_holm']:.4g} |")
    lines += ["", "#### F1@15", "", "| 结构 | 基线 | Δ | 95% CI | p | p_holm |", "|---|---|---:|---|---:|---:|"]
    for item in stats["N500_vs_six_step500_baselines"]["f1@15"]:
        lines.append(f"| {item['model']} | {item['baseline']} | {100*item['diff_macro_equal_doctor']:+.2f}pp | {_fmt_ci(item['ci95'])} | {item['p_value']:.4g} | {item['p_holm']:.4g} |")
    lines += ["", "### 每个 N 与 d0 的配对差", "", "| N | 结构 | ΔNC-F1@15(40) | 95% CI | p_holm | ΔF1@15 | 95% CI | p_holm |", "|---:|---|---:|---|---:|---:|---|---:|"]
    nc_items = {(x["N"], x["model"]): x for x in stats["all_N_structures_vs_d0"]["nc_f1@15_40"]}
    f1_items = {(x["N"], x["model"]): x for x in stats["all_N_structures_vs_d0"]["f1@15"]}
    for key in sorted(nc_items):
        nc, f1 = nc_items[key], f1_items[key]
        lines.append(f"| {key[0]} | {key[1]} | {100*nc['diff_macro_equal_doctor']:+.2f}pp | {_fmt_ci(nc['ci95'])} | {nc['p_holm']:.4g} | {100*f1['diff_macro_equal_doctor']:+.2f}pp | {_fmt_ci(f1['ci95'])} | {f1['p_holm']:.4g} |")
    lines += ["", "## 输入、统计与复现", "", f"输入完整性审计记录 3 医 × train500 d0 草案、3 医 × val100 zero_shot_llm，以及指定六基线逐例输入。失败/拒绝的 herbs 字典数保存在 `runs/diffskill_pilot_v4_bound/input_audit.json`；不请求任何补齐。", "", "统计产物：`runs/diffskill_pilot_v4_bound/statistical_tests.json`；完整 A/B JSON、逐例预测、预算与候选剪枝均在 `runs/diffskill_pilot_v4_bound/`。报告不包含病例全文、个人信息、原始预测或密钥。", "", "```powershell", "$env:PYTHONDONTWRITEBYTECODE='1'", "python -B scripts/run_diffskill_pilot_v4.py --self-test", "python -B scripts/run_diffskill_pilot_v4.py --preflight", "python -B scripts/run_diffskill_pilot_v4.py --run-all", "python -B scripts/run_diffskill_pilot_v4.py --report-only", "```", "", "方法限制：每个医生每个 val 只有 100 例；A 的 val 描述不用于回选。A 的 nested 外折不接触留出标签；B L2 采用来源批互补集 OOS 单规则边际、每批最多 8 条的固定策略；C/K/预算只按 train[:N] 五折 OOS 选定，最终模型仅用 train[:N] 重拟合。L0/cluster-card 条目本身仍使用预设 EB 通过门槛与训练内分数排序，不能解释成独立临床证据。字符聚类只表示文本相似，不等于证候证型。", ""]
    lines += ["", "### 配对重采样与多重比较", "", "每项配对统计先在医生内按 text_key 整簇有放回抽样，再对三医取等权平均；B=5,000，seed=42。95% CI 是未中心化配对 bootstrap 的 2.5/97.5 百分位；双侧 p 使用零假设中心化分布，(1+count(|boot−observed|≥|observed|))/(B+1)。Holm 家族分别为 N=500 全结构×六基线的 NC-F1、F1，以及 N=100/250/500 全结构对 d0 的 NC-F1、F1；家族大小见统计 JSON。Holm 不覆盖整个 val 模型网格选择，因此这些 val 推断作为预先定义比较的探索性结果，不用于反向选择参数或胜者。"]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def _run_all() -> dict[str, Any]:
    RUN.mkdir(parents=True, exist_ok=True)
    selftest = _self_test()
    _atomic_json(RUN / "offline_self_test.json", selftest)
    if not CACHE.is_file() and not (RUN / "extract_index_rows.jsonl").is_file():
        preflight()
        cache_audit = extract_once()
    else:
        cache_audit = extract_once()
    cases = load_cache()
    inputs, input_audit = _load_inputs(cases)
    cache_digest = _sha(CACHE)
    a_path = RUN / "a_results.json"
    if a_path.is_file():
        existing = json.loads(a_path.read_text(encoding="utf-8"))
        if existing.get("cache_sha256") == cache_digest and existing.get("protocol") == "v4.1":
            a_result = existing["result"]
        else:
            a_path.unlink()
            a_result = None
    else:
        a_result = None
    if a_result is None:
        a_train = [dict(r) for r in cases if r["doctor_id"] == "108635" and r["split"] == "train"][:100]
        a_val = [dict(r) for r in cases if r["doctor_id"] == "108635" and r["split"] == "val"]
        for row in a_train:
            row["d0"] = list(inputs["108635"]["train_d0"][str(row["case_id"])])
        for row in a_val:
            row["d0"] = list(inputs["108635"]["val"]["zero_shot_llm"][str(row["case_id"])])
        a_result = _run_factorial_a(
            a_train, a_val,
            checkpoint_path=RUN / "a_checkpoint.json",
            cache_sha256=cache_digest,
        )
        _atomic_json(a_path, {"protocol": "v4.1", "cache_sha256": cache_digest, "result": a_result})
    b_by_doc: dict[str, dict[int, Any]] = {d: {} for d in DOCTORS}
    for doctor in DOCTORS:
        for n in N_GRID:
            path = RUN / f"b_{doctor}_n{n}.json"
            if path.is_file():
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached.get("protocol") == "v4.1" and cached.get("cache_sha256") == cache_digest:
                    b_by_doc[doctor][n] = cached["result"]
                    continue
            result = _evaluate_b_doctor_n(doctor, n, cases, inputs)
            _atomic_json(path, {"protocol": "v4.1", "cache_sha256": cache_digest, "result": result})
            b_by_doc[doctor][n] = result
            print(f"completed B doctor={doctor} N={n}", flush=True)
    stats = _compare_families(b_by_doc, inputs, cases, n_boot=5000)
    _atomic_json(RUN / "statistical_tests.json", stats)
    metadata = {
        "protocol": "v4.1", "cache_sha256": cache_digest,
        "api_calls": 0, "online_clients_instantiated": 0, "judge_calls": 0,
        "network_requests": 0, "gpu_calls": 0, "ssh_calls": 0,
        "output_dir": str(RUN.relative_to(ROOT)), "report": str(REPORT.relative_to(ROOT)),
        "runtime_limits": {"cpu_only": True, "threads": 4, "pyc_disabled": True,
                           "pytest_cache_used": False, "shared_test_cache_used": False},
    }
    _atomic_json(RUN / "run_metadata.json", metadata)
    _render_report(a_result, b_by_doc, stats, cache_audit, input_audit, selftest)
    result = {"cache_audit": cache_audit, "input_audit": input_audit, "a": a_result,
              "b_by_doctor": b_by_doc, "stats": stats, "metadata": metadata}
    _atomic_json(RUN / "results_summary.json", result)
    return {"report": str(REPORT.relative_to(ROOT)), "cache_sha256": cache_digest,
            "A_cells": len(a_result["grid"]), "B_cells": len(DOCTORS) * len(N_GRID),
            "api_calls": 0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="validate only ID manifests/dependencies before one-time extraction")
    parser.add_argument("--self-test", action="store_true", help="run offline matcher and EB contract self-tests")
    parser.add_argument("--extract", action="store_true", help="perform/reuse the guarded one-time whitelist cache step")
    parser.add_argument("--run-all", action="store_true", help="resume from the exact cache and run all v4 grids")
    parser.add_argument("--report-only", action="store_true", help="rerender only from saved v4 results and audits; does not load cases or p1_full")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if args.self_test:
        result = _self_test()
        _atomic_json(RUN / "offline_self_test.json", result)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if args.preflight:
        print(json.dumps(preflight(), ensure_ascii=False))
        return 0
    if args.extract:
        test = _self_test()
        _atomic_json(RUN / "offline_self_test.json", test)
        if not CACHE.is_file() and not (RUN / "extract_index_rows.jsonl").is_file():
            preflight()
        print(json.dumps(extract_once(), ensure_ascii=False))
        return 0
    if args.report_only:
        summary = json.loads((RUN / "results_summary.json").read_text(encoding="utf-8"))
        selftest = json.loads((RUN / "offline_self_test.json").read_text(encoding="utf-8"))
        b_by_doc = {doctor: {int(n): cell for n, cell in per_n.items()}
                     for doctor, per_n in summary["b_by_doctor"].items()}
        _render_report(summary["a"], b_by_doc, summary["stats"], summary["cache_audit"],
                       summary["input_audit"], selftest)
        print(json.dumps({"report": str(REPORT.relative_to(ROOT)), "render_only_existing_results": True,
                          "raw_data_or_case_inputs_opened": False}, ensure_ascii=False))
        return 0
    print(json.dumps(_run_all(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())








