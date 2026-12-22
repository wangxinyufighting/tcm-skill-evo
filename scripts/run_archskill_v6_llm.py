from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

for _thread_bound in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_bound] = "2"

import numpy as np
from scipy.stats import pearsonr, spearmanr

from rskill.data import HerbNormalizer
from rskill.llm import (
    DEFAULT_ENDPOINT_CONCURRENCY,
    DEFAULT_LLM_KEYS_ENV_FILE,
    ENDPOINT_AUTO_DUAL,
    ENDPOINT_MAGPIE_WORKBUDDY,
    ENDPOINT_OPENCODE_GO,
    CostLedger,
    DualEndpointLLMClient,
    LLMTransportError,
    MockRSkillLLM,
    RSkillLLMClient,
    load_env_file,
    parse_api_keys,
    resolve_endpoint_settings,
)
from rskill.metrics import LLMRationaleJudge
from rskill.methods.archskill import card_score_map, card_suppress_union, d0_score_map, ranked_prediction, blend_scores
from rskill.methods.archskill_llm import (
    ARM_NAMES,
    CARD_PUBLIC_FIELDS,
    TrainingCase,
    build_card_evidence,
    build_router_prompt,
    build_router_retry_prompt,
    build_stage_b_prompt,
    build_stage_c_prompt,
    build_stage_c_retry_prompt,
    deidentify_text,
    extract_strings,
    filter_card_response,
    llm_json_with_retry,
    normalize_prediction,
    parse_router_selection,
    project_training_cases,
    project_validation_inputs,
    verify_prediction_barrier,
    write_prediction_barrier,
)
from rskill.baselines import estimate_tokens


ROOT = Path(__file__).resolve().parents[1]
P1_INPUT = ROOT / "data/gancao_emr_rskill/p1_3doc_train_val.jsonl"
EXPECTED_P1_SHA = "3b8260bf24891b2fac38dede7867f4d6b6ac183dfe73d40ca1170440cca57129"
V4_INDEX_INPUT = ROOT / "runs/diffskill_pilot_v4_bound/extract_index_rows.jsonl"
V4_PAYLOAD_STAGE = ROOT / "runs/diffskill_pilot_v4_bound/payload_stage"
STAGE_D_GOLD_INPUT = ROOT / "data/gancao_emr_rskill/p1_3doc_val_rationale_gold.jsonl"
DOCTORS = ("108635", "124126", "182")
EXPECTED_SNAPSHOT_PREFIX = {"108635": "cc247e9dd248c55f", "124126": "f7ebdf4ea70aff2b", "182": "335521b6bd491a12"}
PRED_ROOT = ROOT / "runs/p1_full/preds"
D0_ROOT = ROOT / "runs/p1_full/d0_drafts"
V5_ROOT = ROOT / "runs/archskill_v5_bound"
JUDGE_ROOT = ROOT / "runs/p1_full/judge"
REPORT_MACRO = ROOT / "reports/p1_full_macro_metrics.csv"
REPORT_DOCTOR = ROOT / "reports/p1_full_metrics_by_doctor.csv"
APPROVED_ENV = Path(
    r"C:\Users\yyzy\AppData\Roaming\orca\agy-sessions\e8bf3ab651bce20a9a36565f29789f50\brain"
    r"\05ee7953-4667-4780-8d87-05c32da24295\scratch\llm_keys.env"
)
BASELINE_FILES = {
    "zero_shot_llm": "zero_shot_llm_val.jsonl",
    "casebook_10": "casebook_10_step500_val.jsonl",
    "casebook_25": "casebook_25_step500_val.jsonl",
    "case_rag_k5": "case_rag_k5_step500_val.jsonl",
    "expel": "expel_step500_val.jsonl",
    "knn_k10": "knn_k10_step500_val.jsonl",
}
BASELINE_JUDGE_FILES = {
    "zero_shot_llm": "zero_shot_llm_invariant.json",
    "casebook_10": "casebook_10_step500.json",
    "casebook_25": "casebook_25_step500.json",
    "case_rag_k5": "case_rag_k5_step500.json",
    "expel": "expel_step500.json",
    "knn_k10": "knn_k10_step500.json",
}


class _AccountingClient:
    """Record endpoint/token metadata without prompts, case IDs, or response text."""

    def __init__(self, client: Any, log_path: Path) -> None:
        self._client = client
        self._log_path = log_path
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def chat_json(self, messages: Any, **kwargs: Any) -> Any:
        sample_id = str(kwargs.get("sample_id", kwargs.get("sample_key", "")))
        sample_attempt = 1 if sample_id.endswith(":retry1") else 0
        base_sample_id = sample_id[:-7] if sample_attempt else sample_id
        sample_hash = hashlib.sha256(base_sample_id.encode("utf-8")).hexdigest()[:20]
        try:
            result = self._client.chat_json(messages, **kwargs)
        except BaseException as exc:
            row = {"task": str(kwargs.get("task", "default")),
                   "sample_hash": sample_hash, "sample_attempt": sample_attempt,
                   "endpoint_id": str(getattr(self._client, "endpoint_id", "unknown")),
                   "success": False, "error_type": type(exc).__name__, "cached": False,
                   "prompt_tokens": 0, "completion_tokens": 0, "retries": 0, "finish_reason": ""}
            self._append(row)
            raise
        usage = dict(getattr(result, "usage", None) or {})
        row = {"task": str(kwargs.get("task", "default")),
               "sample_hash": sample_hash, "sample_attempt": sample_attempt,
               "endpoint_id": str(getattr(result, "endpoint_id", "") or getattr(self._client, "endpoint_id", "unknown")),
               "success": bool(getattr(result, "ok", False)), "cached": bool(getattr(result, "cached", False)),
               "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
               "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
               "retries": int(getattr(result, "retries", 0) or 0),
               "finish_reason": str(getattr(result, "finish_reason", ""))}
        self._append(row)
        return result

    def _append(self, row: Mapping[str, Any]) -> None:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self._log_path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n")
                stream.flush()
                os.fsync(stream.fileno())


def _usage_from_log(path: Path) -> dict[str, Any]:
    methods: dict[str, Counter] = defaultdict(Counter)
    endpoints: dict[str, Counter] = defaultdict(Counter)
    rows = _read_jsonl(path) if path.exists() else []
    final_by_request: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        task = str(row.get("task", "default"))
        endpoint = str(row.get("endpoint_id", "unknown"))
        sample_hash = str(row.get("sample_hash", ""))
        final_by_request[(task, sample_hash)] = row
        for bucket in (methods[task], endpoints[endpoint]):
            bucket["calls"] += 1
            bucket["cache_hits"] += bool(row.get("cached"))
            bucket["live_calls"] += not bool(row.get("cached"))
            bucket["retries"] += int(row.get("retries", 0) or 0)
            bucket["json_retry_calls"] += int(row.get("sample_attempt", 0) or 0) > 0
            bucket["truncated_calls"] += str(row.get("finish_reason", "")).lower() == "length"
            bucket["failed_attempts"] += not bool(row.get("success"))
            bucket["prompt_tokens"] += int(row.get("prompt_tokens", 0) or 0)
            bucket["completion_tokens"] += int(row.get("completion_tokens", 0) or 0)
    for (task, _), row in final_by_request.items():
        methods[task]["final_failures"] += not bool(row.get("success"))
    for bucket in methods.values():
        bucket["json_retry_rate"] = bucket["json_retry_calls"] / bucket["calls"] if bucket["calls"] else 0.0
    totals = Counter()
    for row in rows:
        totals["calls"] += 1
        totals["cache_hits"] += bool(row.get("cached"))
        totals["live_calls"] += not bool(row.get("cached"))
        totals["retries"] += int(row.get("retries", 0) or 0)
        totals["json_retry_calls"] += int(row.get("sample_attempt", 0) or 0) > 0
        totals["truncated_calls"] += str(row.get("finish_reason", "")).lower() == "length"
        totals["failed_attempts"] += not bool(row.get("success"))
        totals["prompt_tokens"] += int(row.get("prompt_tokens", 0) or 0)
        totals["completion_tokens"] += int(row.get("completion_tokens", 0) or 0)
    final_failures = sum(not bool(row.get("success")) for row in final_by_request.values())
    totals["logical_calls"] = len(final_by_request)
    totals["final_failures"] = final_failures
    totals["total_tokens"] = totals["prompt_tokens"] + totals["completion_tokens"]
    totals["truncation_rate"] = totals["truncated_calls"] / totals["calls"] if totals["calls"] else 0.0
    totals["json_retry_rate"] = totals["json_retry_calls"] / totals["calls"] if totals["calls"] else 0.0
    return {"by_method": {k: dict(v) for k, v in methods.items()}, "by_endpoint": {k: dict(v) for k, v in endpoints.items()},
            "totals": dict(totals)}


def _frozen_retry_prompt_impact(
    run_dir: Path,
    predictions_by_doc: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
) -> tuple[dict[str, Any], set[str]]:
    """Attribute compact retries to frozen Stage C outputs without exposing case IDs."""
    request_path = run_dir / "logs" / "request_metadata.jsonl"
    requests = _read_jsonl(request_path) if request_path.is_file() else []
    by_hash: dict[str, tuple[str, str, str, str, Mapping[str, Any]]] = {}
    for doc in DOCTORS:
        for arm in ARM_NAMES:
            for prediction in predictions_by_doc[doc][arm]:
                case_id = str(prediction.get("case_id", ""))
                for kind, suffix in (("synthesis", "synthesis"), ("router", "route")):
                    sample = f"archskill_v6:{doc}:{arm}:{case_id}:{suffix}"
                    digest = hashlib.sha256(sample.encode("utf-8")).hexdigest()[:20]
                    by_hash[digest] = (doc, arm, case_id, kind, prediction)

    counts = {arm: {"damaged_retry_requests": 0, "accepted_final_predictions": 0,
                    "final_prediction_failures": 0} for arm in ARM_NAMES}
    affected: set[str] = set()
    unmatched = 0
    matched_events = 0
    retry_rows = [row for row in requests if int(row.get("sample_attempt", 0) or 0) > 0]
    for row in retry_rows:
        task = str(row.get("task", ""))
        if task in ARM_NAMES:
            kind = "synthesis"
        elif task in {"archskill_puretext_llmrouter_router", "archskill_nocontrast_puretext_router"}:
            kind = "router"
        else:
            continue
        matched = by_hash.get(str(row.get("sample_hash", "")))
        if matched is None or matched[3] != kind:
            unmatched += 1
            continue
        _doc, arm, case_id, _kind, prediction = matched
        counts[arm]["damaged_retry_requests"] += 1
        matched_events += 1
        affected.add(case_id)
        if bool(prediction.get("ok")):
            counts[arm]["accepted_final_predictions"] += 1
        else:
            counts[arm]["final_prediction_failures"] += 1
    summary = {
        "historical_retry_templates": "literal question-mark compact retry strings in frozen Stage C runner",
        "damaged_retry_requests_by_arm": counts,
        "damaged_retry_requests_total": matched_events,
        "distinct_affected_cases": len(affected),
        "unmatched_retry_events": unmatched,
        "accepted_definition": "frozen final prediction ok=true for a case whose damaged retry request was recorded",
        "source_prompts_and_prediction_files_changed": False,
        "future_fix_only": True,
    }
    return summary, affected


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"invalid JSONL row in {path.name}")
                rows.append(value)
    return rows


def _read_approved_p1() -> tuple[list[dict[str, Any]], str]:
    if _sha_file(P1_INPUT) != EXPECTED_P1_SHA:
        raise ValueError("approved P1 input SHA-256 mismatch")
    rows = _read_jsonl(P1_INPUT)
    if len(rows) != 1800:
        raise ValueError("approved P1 input must contain 1800 rows")
    ids = [str(row.get("case_id", "")) for row in rows]
    if len(set(ids)) != 1800 or any(not x for x in ids):
        raise ValueError("approved P1 input case IDs are missing or duplicated")
    if any(int(row.get("order", -1)) < 0 for row in rows):
        raise ValueError("approved P1 rows are missing their declared order")
    if Counter(str(row.get("split", "")) for row in rows) != {"train": 1500, "val": 300}:
        raise ValueError("approved P1 split totals do not match the three-doctor N=500/val=100 design")
    expected = {(doc, split): n for doc in DOCTORS for split, n in (("train", 500), ("val", 100))}
    actual = Counter((str(row.get("doctor_id", "")), str(row.get("split", ""))) for row in rows)
    for key, count in expected.items():
        if actual[key] != count:
            raise ValueError("approved P1 doctor/split counts mismatch")
        ordered = [int(row["order"]) for row in rows
                   if str(row.get("doctor_id", "")) == key[0] and str(row.get("split", "")) == key[1]]
        if ordered != list(range(count)):
            raise ValueError("approved P1 doctor/split rows are not in their declared order")
    train_keys = {str(row["text_key"]) for row in rows if row["split"] == "train"}
    val_keys = {str(row["text_key"]) for row in rows if row["split"] == "val"}
    if len(val_keys) != 300 or train_keys & val_keys:
        raise ValueError("P1 train/val text_key independence check failed")
    for doc in DOCTORS:
        if len({str(row["text_key"]) for row in rows if row["split"] == "val" and str(row["doctor_id"]) == doc}) != 100:
            raise ValueError("a doctor val slice does not contain 100 independent text_key values")
    return rows, EXPECTED_P1_SHA


def _stage_d_input_lock(run_dir: Path) -> dict[str, Any]:
    """Verify and hash frozen Stage C predictions and Stage B books without rebuilding them."""
    rows, p1_sha = _read_approved_p1()
    val_by_doc = {
        doc: {str(row["case_id"]): str(row["text_key"]) for row in rows
              if row["split"] == "val" and str(row["doctor_id"]) == doc}
        for doc in DOCTORS
    }
    del rows
    barrier = verify_prediction_barrier(run_dir, expected_per_arm=100)
    if not barrier.get("barrier_complete") or len(barrier.get("files", {})) != 15:
        raise ValueError("Stage D requires the verified 15-file Stage C barrier")
    barrier_path = run_dir / "prediction_barrier.json"
    files: dict[str, dict[str, Any]] = {}
    for doc in DOCTORS:
        for arm in ARM_NAMES:
            rel = f"preds/{doc}_{arm}.jsonl"
            path = run_dir / rel
            predictions = _read_jsonl(path)
            keyed = {str(row["case_id"]): str(row["text_key"]) for row in predictions}
            if len(predictions) != 100 or len(keyed) != 100 or keyed != val_by_doc[doc]:
                raise ValueError(f"Stage C prediction alignment changed before Stage D: {doc}/{arm}")
            files[rel] = {
                "sha256": _sha_file(path),
                "n": len(predictions),
                "case_ids_sha256": hashlib.sha256("\n".join(sorted(keyed)).encode("utf-8")).hexdigest(),
                "text_keys_sha256": hashlib.sha256("\n".join(sorted(keyed.values())).encode("utf-8")).hexdigest(),
            }
    books: dict[str, str] = {}
    for doc in DOCTORS:
        for mode in ("contrast", "nocontrast"):
            rel = f"skillbooks/{doc}_{mode}.json"
            path = run_dir / rel
            if not path.is_file():
                raise FileNotFoundError(f"Frozen Stage B skillbook is missing: {rel}")
            books[rel] = _sha_file(path)
    lock = {
        "protocol": "archskill-v6-stage-d-input-lock-v1",
        "p1_sha256": p1_sha,
        "barrier_manifest_sha256": _sha_file(barrier_path),
        "prediction_file_count": len(files),
        "prediction_rows": sum(int(info["n"]) for info in files.values()),
        "prediction_files": files,
        "skillbook_file_count": len(books),
        "skillbook_sha256": books,
        "doctor_val_counts": {doc: len(val_by_doc[doc]) for doc in DOCTORS},
        "locked_before_stage_d_label_read": True,
    }
    lock_path = run_dir / "audit" / "stage_d_input_lock.json"
    if lock_path.is_file():
        prior = json.loads(lock_path.read_text(encoding="utf-8"))
        if prior != lock:
            raise ValueError("Frozen Stage A-C hashes changed after the Stage D lock")
    else:
        _write_json(lock_path, lock)
    return lock


def _validate_stage_d_gold_rows(
    rows: Sequence[Mapping[str, Any]],
    val_by_id: Mapping[str, str],
    train_ids: set[str],
) -> dict[str, int]:
    required = {"case_id", "doctor_id", "syndrome", "treatment"}
    if len(rows) != 300:
        raise ValueError("Stage D gold source must contain exactly 300 validation rows")
    seen: set[str] = set()
    counts = Counter()
    for row in rows:
        if set(row) != required:
            raise ValueError("Stage D gold row has a field outside the four-field allowlist")
        cid = str(row["case_id"])
        doc = str(row["doctor_id"])
        if cid not in val_by_id or val_by_id[cid] != doc or cid in train_ids:
            raise ValueError("Stage D gold case is outside the locked validation whitelist")
        if cid in seen:
            raise ValueError("Stage D gold source contains a duplicate case ID")
        seen.add(cid)
        for field in ("syndrome", "treatment"):
            value = row[field]
            if (not isinstance(value, list) or not value or
                    any(not isinstance(item, str) or not item.strip() for item in value)):
                raise ValueError("Stage D gold source contains an empty or invalid rationale label")
        counts[doc] += 1
    if seen != set(val_by_id) or any(counts[doc] != 100 for doc in DOCTORS):
        raise ValueError("Stage D gold IDs do not exactly cover the locked 100-case doctor slices")
    return {doc: int(counts[doc]) for doc in DOCTORS}


def _extract_stage_d_gold_from_v4(
    p1_rows: Sequence[Mapping[str, Any]],
    run_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read only exact v4 Arrow payload rows for the locked validation syndrome/treatment tasks."""
    from rskill.data import _parse_answer_list
    import pyarrow.dataset as ds

    p1_meta = {
        str(row["case_id"]): {
            "doctor_id": str(row["doctor_id"]), "split": str(row["split"]),
            "order": int(row["order"]), "text_key": str(row["text_key"]),
            "gold_herbs": list(row.get("gold_herbs") or []),
        }
        for row in p1_rows
    }
    val_by_id = {cid: meta["doctor_id"] for cid, meta in p1_meta.items() if meta["split"] == "val"}
    train_ids = {cid for cid, meta in p1_meta.items() if meta["split"] == "train"}
    if len(val_by_id) != 300 or len(train_ids) != 1500:
        raise ValueError("P1 validation/train identity projection changed before Stage D")
    if not V4_INDEX_INPUT.is_file():
        raise FileNotFoundError("The authorized v4 task-row index checkpoint is missing")
    index_rows = _read_jsonl(V4_INDEX_INPUT)
    if len(index_rows) != 9000:
        raise ValueError("The authorized v4 task-row index must contain exactly 9,000 rows")

    rows_by_case: dict[str, set[int]] = defaultdict(set)
    pairs_by_partition: dict[str, set[tuple[str, str]]] = defaultdict(set)
    target_case_by_task_pair: dict[tuple[str, str, str, str], str] = {}
    target_pairs_by_partition: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for item in index_rows:
        cid = str(item.get("case_id", ""))
        if cid not in p1_meta:
            raise ValueError("v4 index contains a case outside the approved P1 whitelist")
        meta = p1_meta[cid]
        if (str(item.get("doctor_id", "")) != meta["doctor_id"] or
                str(item.get("split", "")) != meta["split"] or int(item.get("order", -1)) != meta["order"]):
            raise ValueError("v4 index identity metadata differs from the approved P1 whitelist")
        within = int(item.get("within", -1))
        if within not in range(5) or within in rows_by_case[cid]:
            raise ValueError("v4 index does not provide exactly one mapping per task position")
        rows_by_case[cid].add(within)
        partition = str(item.get("source_partition", ""))
        source = str(item.get("data_source", ""))
        orig_index = str(item.get("orig_index", ""))
        if partition not in {"train", "valid", "test"} or not source or not orig_index:
            raise ValueError("v4 index task-row location is malformed")
        pair = (source, orig_index)
        pairs_by_partition[partition].add(pair)
        if cid in val_by_id and within in (1, 2):
            ability = "syndrome" if within == 1 else "treatment"
            key = (partition, source, orig_index, ability)
            if key in target_case_by_task_pair:
                raise ValueError("v4 task-row index maps a validation label task more than once")
            target_case_by_task_pair[key] = cid
            target_pairs_by_partition[partition].add(pair)
    if set(rows_by_case) != set(p1_meta) or any(positions != set(range(5)) for positions in rows_by_case.values()):
        raise ValueError("v4 index task positions do not exactly cover the P1 whitelist")
    if len(target_case_by_task_pair) != 600:
        raise ValueError("v4 index must map exactly 600 validation syndrome/treatment tasks")

    chunk_for_pair: dict[tuple[str, str, str], int] = {}
    for partition, pairs in pairs_by_partition.items():
        for ix, pair in enumerate(sorted(pairs)):
            chunk_for_pair[(partition, pair[0], pair[1])] = ix // 300
    target_by_file: dict[tuple[str, int], list[tuple[str, str, str]]] = defaultdict(list)
    for partition, source, orig_index, ability in target_case_by_task_pair:
        chunk_ix = chunk_for_pair[(partition, source, orig_index)]
        target_by_file[(partition, chunk_ix)].append((source, orig_index, ability))

    labels: dict[str, dict[str, list[str]]] = {cid: {} for cid in val_by_id}
    accessed_files: list[str] = []
    selected_rows = 0
    by_partition = Counter()
    for (partition, chunk_ix), target_tasks in sorted(target_by_file.items()):
        rel = f"runs/diffskill_pilot_v4_bound/payload_stage/payload_{partition}-{chunk_ix:04d}.arrow"
        stage_file = ROOT / rel
        if not stage_file.is_file():
            raise FileNotFoundError("An exact authorized v4 payload chunk needed for validation labels is missing")
        exact_pairs = sorted({(source, orig) for source, orig, _ability in target_tasks})
        terms = [
            (ds.field("data_source") == source) & ds.field(("extra_info", "index")).isin([orig])
            for source, orig in exact_pairs
        ]
        if not terms:
            raise ValueError("Empty exact v4 payload predicate")
        predicate = terms[0]
        for term in terms[1:]:
            predicate = predicate | term
        predicate = predicate & ds.field("ability").isin(["syndrome", "treatment"])
        table = ds.dataset(str(stage_file), format="ipc").to_table(
            columns=["data_source", "ability", "extra_info", "reward_model"], filter=predicate,
        )
        accessed_files.append(rel)
        for payload in table.to_pylist():
            source = str(payload.get("data_source", ""))
            extra = payload.get("extra_info") or {}
            orig_index = str(extra.get("index", "") or "")
            ability = str(payload.get("ability", ""))
            key = (partition, source, orig_index, ability)
            cid = target_case_by_task_pair.get(key)
            if cid is None or ability not in ("syndrome", "treatment"):
                raise ValueError("Arrow predicate returned a row outside the exact validation label allowlist")
            if ability in labels[cid]:
                raise ValueError("A validation rationale task row was returned more than once")
            reward = payload.get("reward_model") or {}
            terms_out = _parse_answer_list(str(reward.get("ground_truth", "")))
            if not terms_out:
                raise ValueError("An authorized validation syndrome/treatment label is empty or unparsable")
            labels[cid][ability] = terms_out
            selected_rows += 1
            by_partition[partition] += 1
    if selected_rows != 600 or any(set(labels[cid]) != {"syndrome", "treatment"} for cid in labels):
        raise ValueError("Filtered v4 payload rows do not contain exactly two labels for each locked val case")

    ordered = sorted(
        val_by_id,
        key=lambda cid: (DOCTORS.index(val_by_id[cid]), p1_meta[cid]["order"]),
    )
    output = [
        {"case_id": cid, "doctor_id": val_by_id[cid],
         "syndrome": labels[cid]["syndrome"], "treatment": labels[cid]["treatment"]}
        for cid in ordered
    ]
    _validate_stage_d_gold_rows(output, val_by_id, train_ids)
    return output, {
        "source_index": "runs/diffskill_pilot_v4_bound/extract_index_rows.jsonl",
        "source_index_sha256": _sha_file(V4_INDEX_INPUT),
        "source_index_rows": len(index_rows),
        "source_partition_task_rows_selected": {key: int(by_partition[key]) for key in sorted(by_partition)},
        "selected_label_rows": selected_rows,
        "selected_payload_chunk_count": len(accessed_files),
        "selected_payload_chunks": accessed_files,
        "selection": "locked P1 val case_id + within 1/2 only; Arrow filter on exact data_source and extra_info.index, then ability syndrome/treatment; only reward_model.ground_truth projected for matches",
        "frozen_case_exclusion": "v4 index identity set matched the approved 1,800-row P1 whitelist; coordinator-confirmed v4 zero-intersection proof applies; no frozen-case IDs or other task labels were read",
    }


def _load_or_extract_stage_d_gold(
    p1_rows: Sequence[Mapping[str, Any]],
    run_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    val_by_id = {str(row["case_id"]): str(row["doctor_id"]) for row in p1_rows if row["split"] == "val"}
    train_ids = {str(row["case_id"]) for row in p1_rows if row["split"] == "train"}
    gold_path = STAGE_D_GOLD_INPUT
    if gold_path.is_file():
        rows = _read_jsonl(gold_path)
        per_doc = _validate_stage_d_gold_rows(rows, val_by_id, train_ids)
        source = {"reused_existing_stage_d_gold": True}
    else:
        rows, source = _extract_stage_d_gold_from_v4(p1_rows, run_dir)
        temp = run_dir / "stage_d" / "p1_3doc_val_rationale_gold.jsonl.tmp"
        temp.parent.mkdir(parents=True, exist_ok=True)
        gold_path.parent.mkdir(parents=True, exist_ok=True)
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, gold_path)
        rows = _read_jsonl(gold_path)
        per_doc = _validate_stage_d_gold_rows(rows, val_by_id, train_ids)
        source["reused_existing_stage_d_gold"] = False
    audit = {
        "protocol": "archskill-v6-stage-d-rationale-gold-v1",
        "output_path": str(gold_path.relative_to(ROOT)),
        "output_sha256": _sha_file(gold_path),
        "rows": len(rows),
        "rows_by_doctor": per_doc,
        "fields_per_row": ["case_id", "doctor_id", "syndrome", "treatment"],
        "validation_ids_exact": True,
        "train_intersection": 0,
        **source,
    }
    _write_json(run_dir / "audit" / "stage_d_gold_source_audit.json", audit)
    return rows, audit


def _preserve_empty_gold_judge_audit(run_dir: Path) -> dict[str, Any]:
    archive = run_dir / "audit" / "empty_gold_judge"
    n_files = 0
    n_cases = 0
    n_fields = 0
    for doc in DOCTORS:
        for arm in ARM_NAMES:
            name = f"{doc}_{arm}.json"
            target = archive / name
            source = target if target.is_file() else run_dir / "judge" / name
            if not source.is_file():
                raise FileNotFoundError("The initial Stage D empty_gold audit is incomplete")
            payload = json.loads(source.read_text(encoding="utf-8"))
            per_case = payload.get("per_case", {})
            if len(per_case) != 100 or int(payload.get("n", -1)) != 100:
                raise ValueError("An initial empty_gold Judge file does not contain 100 cases")
            for fields in per_case.values():
                if set(fields) != {"syndrome", "treatment"}:
                    raise ValueError("An initial empty_gold Judge audit has an unexpected field shape")
                for field in ("syndrome", "treatment"):
                    entry = fields[field]
                    if entry.get("reason") != "empty_gold":
                        raise ValueError("An initial Stage D Judge result is not an empty_gold audit")
                    n_fields += 1
            if not target.is_file():
                _write_json(target, payload)
            n_files += 1
            n_cases += len(per_case)
    audit = {"files": n_files, "cases": n_cases, "field_checks": n_fields,
             "all_empty_gold": n_fields == 3000, "preserved_before_rejudging": True}
    if n_files != 15 or n_cases != 1500 or n_fields != 3000:
        raise ValueError("Initial empty_gold Judge audit does not have the expected 15x300x2 shape")
    _write_json(run_dir / "audit" / "empty_gold_judge_manifest.json", audit)
    return audit


def _load_snapshot(doc: str, train: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    path = V5_ROOT / f"slice_{doc}_n500.json"
    digest = _sha_file(path)
    if not digest.startswith(EXPECTED_SNAPSHOT_PREFIX[doc]):
        raise ValueError(f"frozen v5 snapshot hash mismatch for doctor {doc}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = payload["result"]
    selected = result["selected"]["global_card_plus_d0"]
    expected = {"route": "router_centroid", "requested_C": 30, "top_k": 2, "w_d0": 0.25}
    if any(selected.get(key) != value for key, value in expected.items()):
        raise ValueError(f"frozen training OOS selection changed for doctor {doc}")
    frozen_cards = result["cards_by_C"]["30"]
    if len(frozen_cards) not in {29, 30}:
        raise ValueError(f"unexpected frozen card count for doctor {doc}")
    flat = [int(i) for card in frozen_cards for i in card["members"]]
    if sorted(flat) != list(range(500)) or len(flat) != len(set(flat)):
        raise ValueError(f"frozen card members do not partition train500 for doctor {doc}")
    return {"sha256": digest, "selected": selected, "cards": frozen_cards}


def _check_refit_matches(frozen: Mapping[str, Any], model: Any, doc: str) -> dict[str, Any]:
    actual = model.cards
    expected = frozen["cards"]
    if len(actual) != len(expected):
        raise ValueError(f"refitted actual card count differs from frozen N=500 cards for {doc}")
    anchor_equal = 0
    for got, want in zip(actual, expected, strict=True):
        if int(got["cluster"]) != int(want["cluster"]):
            raise ValueError(f"refitted cluster numbering differs from frozen cards for {doc}")
        if list(map(int, got["members"])) != list(map(int, want["members"])):
            raise ValueError(f"refitted cluster membership differs from frozen cards for {doc}")
        got_members = set(map(int, got["members"]))
        got_anchors = list(map(int, got["anchor_rows"]))
        if not got_anchors or any(anchor not in got_members for anchor in got_anchors):
            raise ValueError(f"refitted anchor rows are outside their zero-based member cluster for {doc}")
        if got_anchors == list(map(int, want["anchor_rows"])):
            anchor_equal += 1
    return {"anchor_rows_exact_match_count": anchor_equal, "card_count": len(actual),
            "refit_anchor_rows_zero_based_and_member_local": True}


def _build_mock_handler():
    def handler(messages: list[dict[str, str]], task: str, sample_id: str) -> dict[str, Any]:
        content = "\n".join(message.get("content", "") for message in messages)
        if task.endswith("_router"):
            ids = list(dict.fromkeys(re.findall(r"C\d{2}", content)))[:2]
            return {"selected_cards": ids, "reason": "目录匹配"}
        if task.startswith("archskill_v6_stage_b_"):
            m = re.search(r'"card_id"\s*:\s*"(C\d{2})"', content)
            card_id = m.group(1) if m else "C01"
            return {
                "card_id": card_id, "title": "辨证用药归纳", "routing_summary": "按主要症状和药物组合辨证",
                "indications": ["症状组合甲", "症状组合乙", "药物组合稳定"],
                "differential_boundaries": ["与邻近证型区分一", "与邻近证型区分二"],
                "abduced_syndrome": ["脾虚"], "abduced_treatment": ["健脾", "和中"],
                "formula_rationale": "依训练中常见药物组合归纳。", "core_herbs_with_roles": [],
                "conditional_modifications": [
                    {"trigger": "mock条件甲", "action": "ADD", "herbs": ["党参"], "reason": "mock"},
                    {"trigger": "mock条件乙", "action": "REPLACE", "herbs": ["白术"], "reason": "mock"},
                ], "textbook_traps": [],
            }
        if "judge" in task:
            return {"equivalent": True, "score": 0.8, "matched_gold_count": 1, "reason": "mock"}
        return {"syndrome": ["脾虚"], "treatment": ["健脾"], "formula": "归纳方义",
                "herbs": ["茯苓", "白术", "陈皮", "甘草", "枳壳", "半夏", "党参", "砂仁", "木香", "厚朴", "桔梗", "杏仁", "紫苏", "前胡", "神曲"],
                "reasoning": "mock output"}
    return handler


def _make_client(run_dir: Path, *, mock: bool) -> tuple[Any, CostLedger, dict[str, Any]]:
    ledger = CostLedger()
    call_log = run_dir / "logs" / "request_metadata.jsonl"
    if mock:
        client = MockRSkillLLM(_build_mock_handler(), ledger=ledger, max_live_calls=100000)
        return _AccountingClient(client, call_log), ledger, {
            "mode": "mock", "endpoint_id": "mock", "model": "offline-deterministic"
        }
    if not APPROVED_ENV.is_file():
        raise RuntimeError("approved credential file is unavailable")
    key_values = load_env_file(APPROVED_ENV)
    # P1's auto_dual setup uses the local WorkBuddy proxy without Authorization.
    # An empty WorkBuddy key pool is supported by RSkillLLMClient and omits the header.
    wb_keys: list[str] = []
    go_keys = parse_api_keys(key_values.get("OPENCODE_GO_API_KEYS", ""))
    wb_cfg = resolve_endpoint_settings(
        ENDPOINT_MAGPIE_WORKBUDDY,
        base_url="http://127.0.0.1:3425/v1",
        model="workbuddy-ai/deepseek-v4.1-flash",
        api_keys=wb_keys,
        env_file=APPROVED_ENV,
    )
    go_cfg = resolve_endpoint_settings(
        ENDPOINT_OPENCODE_GO,
        base_url="https://opencode.ai/zen/go/v1",
        model="deepseek-v4.1-flash",
        api_keys=go_keys,
        env_file=APPROVED_ENV,
    )
    if not go_cfg["api_keys"]:
        raise RuntimeError("approved OPENCODE_GO_API_KEYS key pool is empty")
    workbuddy = RSkillLLMClient.from_endpoint(
        ENDPOINT_MAGPIE_WORKBUDDY, cache_path=run_dir / "cache" / "workbuddy.sqlite",
        base_url="http://127.0.0.1:3425/v1", model="workbuddy-ai/deepseek-v4.1-flash",
        api_keys=wb_keys, env_file=APPROVED_ENV, max_tokens=2048, temperature=0.0, timeout=180,
        max_retries=3, rate_limit_cooldown=12.0, max_live_calls=12000, ledger=ledger,
        extra_body={"reasoning_effort": "none"},
    )
    opencode = RSkillLLMClient.from_endpoint(
        ENDPOINT_OPENCODE_GO, cache_path=run_dir / "cache" / "opencode_go.sqlite",
        base_url="https://opencode.ai/zen/go/v1", model="deepseek-v4.1-flash",
        api_keys=go_keys, env_file=APPROVED_ENV, max_tokens=2048, temperature=0.0, timeout=180,
        max_retries=3, rate_limit_cooldown=12.0, max_live_calls=12000, ledger=ledger,
        extra_body={"reasoning_effort": "none"},
    )
    client = DualEndpointLLMClient(
        [workbuddy, opencode], ledger=ledger, routing_mode="concurrent",
        concurrency_limits={ENDPOINT_MAGPIE_WORKBUDDY: 8, ENDPOINT_OPENCODE_GO: 4},
    )
    return _AccountingClient(client, call_log), ledger, {
        "mode": "real", "endpoint_id": ENDPOINT_AUTO_DUAL,
        "workbuddy": {"base_url": wb_cfg["base_url"], "model": wb_cfg["model"], "key_count": len(wb_cfg["api_keys"]), "concurrency": 8},
        "opencode_go": {"base_url": go_cfg["base_url"], "model": go_cfg["model"], "key_count": len(go_cfg["api_keys"]), "concurrency": 4,
                        "reasoning_effort": "none"},
        "routing_mode": "concurrent",
    }


def _load_checkpoint(path: Path, prompt_hash: str) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("prompt_hash") == prompt_hash and value.get("complete") is True:
            return value
    except (OSError, ValueError, TypeError):
        return None
    return None


def _prompt_hash(messages: Any) -> str:
    text = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _has_source_echo(output: str, sources: Sequence[str], *, width: int = 24) -> bool:
    normalized_output = re.sub(r"\s+", "", str(output or ""))
    for source in sources:
        text = re.sub(r"\s+", "", str(source or ""))
        if len(text) < width:
            continue
        for start in range(0, len(text) - width + 1, 8):
            if text[start:start + width] in normalized_output:
                return True
    return False


def _request(llm: Any, task: str, sample_id: str, prompt: str, compact: str, max_tokens: int) -> Any:
    return llm_json_with_retry(llm, prompt, task=task, sample_id=sample_id, max_tokens=max_tokens,
                               compact_prompt=compact)


def _durable_cardbook(run_dir: Path, doc: str, mode: str, book: dict[str, Any]) -> None:
    path = run_dir / "skillbooks" / f"{doc}_{mode}.json"
    _write_json(path, book)


def _card_schema_errors(card_id: str, payload: Any) -> list[str]:
    if not isinstance(payload, Mapping):
        return ["response_not_object"]
    errors = []
    if str(payload.get("card_id", "")) != card_id:
        errors.append("card_id_mismatch")
    title = (extract_strings(payload.get("title")) or [""])[0]
    if not 6 <= len(title) <= 14:
        errors.append("title_length")
    summary = (extract_strings(payload.get("routing_summary")) or [""])[0]
    if len(summary) > 60:
        errors.append("routing_summary_length")
    for key, minimum, maximum in (("indications", 3, 5), ("differential_boundaries", 2, 3),
                                  ("abduced_syndrome", 1, 3), ("abduced_treatment", 2, 4),
                                  ("conditional_modifications", 2, 4)):
        value = payload.get(key)
        if not isinstance(value, list) or not minimum <= len(value) <= maximum:
            errors.append(f"{key}_count")
    rationale = (extract_strings(payload.get("formula_rationale")) or [""])[0]
    if len(rationale) > 120:
        errors.append("formula_rationale_length")
    if not isinstance(payload.get("core_herbs_with_roles"), list):
        errors.append("core_herbs_with_roles_type")
    if not isinstance(payload.get("textbook_traps"), list):
        errors.append("textbook_traps_type")
    return errors


def _build_books(
    doc: str,
    cases: Sequence[TrainingCase],
    model: Any,
    evidence: Sequence[Mapping[str, Any]],
    *,
    llm: Any,
    run_dir: Path,
    mock: bool,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    books: dict[str, list[dict[str, Any]]] = {}
    audits: list[dict[str, Any]] = []
    for mode, contrast in (("contrast", True), ("nocontrast", False)):
        partial_dir = run_dir / "stage_b_partial" / doc / mode
        partial_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, dict[str, Any]] = {}

        def process(card: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
            card_id = str(card["card_id"])
            prompt = build_stage_b_prompt(card, contrast=contrast)
            compact = f"只输出技能卡 JSON。card_id={card_id}；按给定药物统计归纳，禁止补造。"
            task = f"archskill_v6_stage_b_{mode}"
            sid = f"archskill_v6:{doc}:{mode}:{card_id}"
            prompt_hash = _prompt_hash({"prompt": prompt, "model": "deepseek-v4.1-flash", "mode": mode})
            checkpoint = partial_dir / f"{card_id}.json"
            saved = _load_checkpoint(checkpoint, prompt_hash)
            if saved is not None:
                return card_id, saved["card"]
            response = _request(llm, task, sid, prompt, compact, 2048)
            payload = getattr(response, "data", None)
            generated, counts = filter_card_response(card, payload if isinstance(payload, Mapping) else {})
            schema_errors = _card_schema_errors(card_id, payload)
            source_texts = [str(item["text"]) for item in card.get("examples", [])]
            serialized = json.dumps(generated, ensure_ascii=False)
            echo = _has_source_echo(serialized, source_texts)
            if echo:
                generated = {"card_id": card_id, "cluster": int(card["cluster"]), "generation_ok": False,
                             "generation_error": "training_text_echo_rejected"}
            else:
                required_fields = ("title", "routing_summary", "indications", "differential_boundaries",
                                   "abduced_syndrome", "abduced_treatment", "formula_rationale",
                                   "core_herbs_with_roles", "conditional_modifications", "textbook_traps")
                missing_fields = [key for key in required_fields if key not in (payload or {})]
                generated["schema_missing_fields"] = missing_fields
                generated["schema_errors"] = schema_errors
                generated["generation_ok"] = bool(getattr(response, "ok", False)) and not missing_fields and not schema_errors
                generated["generation_error"] = "" if generated["generation_ok"] else str(getattr(response, "error", "invalid_card_schema"))[:80]
            generated["core_backbone_stats"] = list(card["core_backbone"])
            generated["frequent_adjuncts_stats"] = list(card["frequent_adjuncts"])
            if contrast:
                generated["rival_card_id"] = str(card["rival"]["card_id"])
                generated["rival_cluster"] = int(card["rival"]["cluster"])
                generated["rival_cosine"] = float(card["rival"]["x_centroid_cosine"])
                generated["rival_jaccard"] = float(card["rival"]["recipe_jaccard"])
                generated["rival_recipe_jaccard"] = float(card["rival"]["recipe_jaccard"])
                generated["competitive_herb_differences"] = dict(card["competitive_herb_differences"])
                generated["rival_fallback_nearest"] = bool(card["rival"]["fallback_nearest_other_cluster"])
            generated["filter_counts"] = counts
            generated["prompt_tokens"] = int((getattr(response, "usage", None) or {}).get("prompt_tokens", 0) or 0)
            generated["completion_tokens"] = int((getattr(response, "usage", None) or {}).get("completion_tokens", 0) or 0)
            generated["endpoint_id"] = str(getattr(response, "endpoint_id", "mock" if mock else ""))
            _write_json(checkpoint, {"prompt_hash": prompt_hash, "complete": True, "card": generated})
            return card_id, generated

        workers = 12
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(process, card) for card in evidence]
            for future in as_completed(futures):
                card_id, value = future.result()
                results[card_id] = value
        ordered = [results[str(card["card_id"])] for card in evidence]
        books[mode] = ordered
        audit = {"cards": len(ordered), "ok": sum(bool(c.get("generation_ok")) for c in ordered),
                 "failed": sum(not bool(c.get("generation_ok")) for c in ordered),
                 "filtered_items": sum(int(c.get("filter_counts", {}).get("filtered_items", 0)) for c in ordered),
                 "kept_items": sum(int(c.get("filter_counts", {}).get("kept_items", 0)) for c in ordered)}
        audits.append({"doctor_id": doc, "mode": mode, **audit})
        card_tokens = estimate_tokens(json.dumps(ordered, ensure_ascii=False, separators=(",", ":")))
        _durable_cardbook(run_dir, doc, mode, {
            "protocol": "archskill-v6.0", "doctor_id": doc, "mode": mode,
            "selection": {"route": "router_centroid", "requested_C": 30, "top_k": 2, "w_d0": 0.25},
            "card_count": len(ordered), "skillbook_tokens": card_tokens, "cards": ordered,
            "generation_audit": audit,
        })
    return books, audits


def _route(model: Any, text: str) -> tuple[list[int], list[float]]:
    q = model.transform([text])
    order, probs = model.route_rank(q, "router_centroid")
    chosen = [int(i) for i in order[0, :2]]
    w = np.asarray(probs[0, chosen], dtype=float)
    w = w / w.sum() if float(w.sum()) else np.asarray([0.5, 0.5])
    return chosen, [float(x) for x in w]


def _neighbors(model: Any, train: Sequence[TrainingCase], text: str, text_key: str, k: int = 3) -> list[dict[str, Any]]:
    q = model.transform([text])
    sims = np.asarray(model.x_train @ q.T).ravel()
    ranked = np.argsort(-sims, kind="stable")
    out = []
    for index in ranked:
        row = train[int(index)]
        if row.text_key == text_key:
            continue
        out.append({"text": row.text, "herbs": list(row.herbs)})
        if len(out) == k:
            break
    return out


def _run_stage_c_for_doctor(
    doc: str,
    train: Sequence[TrainingCase],
    val_raw: Sequence[Mapping[str, Any]],
    model: Any,
    books: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    llm: Any,
    run_dir: Path,
    mock: bool,
) -> dict[str, list[dict[str, Any]]]:
    validation = project_validation_inputs(val_raw)
    book_by_mode = {name: {str(c["card_id"]): dict(c) for c in cards} for name, cards in books.items()}
    catalog_by_mode = {
        name: [{key: (card.get(key, "") if isinstance(card.get(key, ""), list) else str(card.get(key, "")))
                for key in ("card_id", "title", "routing_summary", "differential_boundaries")} for card in cards]
        for name, cards in books.items()
    }
    partial_root = run_dir / "stage_c_partial" / doc
    normalizer = HerbNormalizer()

    def process(arm: str, val: Any) -> dict[str, Any]:
        mode = "nocontrast" if arm == "archskill_nocontrast_puretext" else "contrast"
        cards = [dict(card) for card in books[mode]]
        card_by_id = book_by_mode[mode]
        catalog = catalog_by_mode[mode]
        path = partial_root / arm / (hashlib.sha256(val.case_id.encode("utf-8")).hexdigest()[:24] + ".json")
        pure_text = arm in {"archskill_puretext_llmrouter", "archskill_nocontrast_puretext"}
        route_meta: dict[str, Any] = {"prompt_tokens": 0, "completion_tokens": 0, "cached": False, "endpoint_id": ""}
        route_reason = ""
        route_used = "llm_puretext" if pure_text else "router_centroid"
        selected_ids: list[str]
        route_order: list[int]
        route_weights: list[float]
        if pure_text:
            # The pure-text arms never call or inspect the vector router.
            router_prompt = build_router_prompt(val.text, catalog)
            router_hash = _prompt_hash(router_prompt)
            route_path = path.with_name(path.stem + "_route.json")
            route_saved = _load_checkpoint(route_path, router_hash)
            if route_saved is None:
                response = _request(
                    llm, f"{arm}_router", f"archskill_v6:{doc}:{arm}:{val.case_id}:route", router_prompt,
                    build_router_retry_prompt(val.text, catalog), 512,
                )
                selected, reason = parse_router_selection(
                    getattr(response, "data", None) if bool(getattr(response, "ok", False)) else None,
                    {str(c["card_id"]) for c in catalog}
                )
                route_saved = {
                    "prompt_hash": router_hash, "complete": True, "selected_ids": selected, "reason": reason,
                    "prompt_tokens": int((getattr(response, "usage", None) or {}).get("prompt_tokens", 0) or 0),
                    "completion_tokens": int((getattr(response, "usage", None) or {}).get("completion_tokens", 0) or 0),
                    "cached": bool(getattr(response, "cached", False)),
                    "endpoint_id": str(getattr(response, "endpoint_id", "mock" if mock else "")),
                }
                _write_json(route_path, route_saved)
            selected_ids = list(route_saved.get("selected_ids", []))
            route_reason = deidentify_text(str(route_saved.get("reason", "")))[:120]
            route_meta = {"prompt_tokens": int(route_saved.get("prompt_tokens", 0)),
                          "completion_tokens": int(route_saved.get("completion_tokens", 0)),
                          "cached": bool(route_saved.get("cached", False)),
                          "endpoint_id": str(route_saved.get("endpoint_id", ""))}
            if len(selected_ids) != 2:
                return {"case_id": val.case_id, "text_key": val.text_key, "herbs": [], "syndrome": [],
                        "treatment": [], "formula": "", "reasoning": "", "ok": False,
                        "error": "pure_text_router_failed", "selected_card_ids": [], "route_reason": route_reason,
                        "route_weights": [],
                        "route_prompt_tokens": route_meta["prompt_tokens"],
                        "prompt_tokens": route_meta["prompt_tokens"], "completion_tokens": route_meta["completion_tokens"],
                        "endpoint_id": route_meta["endpoint_id"], "cached": route_meta["cached"]}
            route_order = [int(cid[1:]) - 1 for cid in selected_ids]
            route_weights = [0.5, 0.5]
        else:
            route_order, route_weights = _route(model, val.text)
            selected_ids = [str(cards[index]["card_id"]) for index in route_order]
            route_reason = "centroid"

        selected_cards = [card_by_id[cid] for cid in selected_ids]
        d_skill = ranked_prediction(card_score_map(model, route_order, route_weights), limit=15) \
            if arm == "archskill_anchored_llm" else []
        neighbor_rows = _neighbors(model, train, val.text, val.text_key, 3) \
            if arm == "archskill_cardrag_llm" else []
        prompt = build_stage_c_prompt(arm, val.text, cards, route_order, route_weights,
                                      catalog=catalog, neighbors=neighbor_rows, d_skill=d_skill)
        digest = _prompt_hash({"prompt": prompt, "model": "deepseek-v4.1-flash", "arm": arm,
                               "doctor": doc, "case_id": val.case_id})
        saved = _load_checkpoint(path, digest)
        if saved is not None:
            return saved["prediction"]
        response = _request(
            llm, arm, f"archskill_v6:{doc}:{arm}:{val.case_id}:synthesis", prompt,
            build_stage_c_retry_prompt(arm, val.text, cards, route_order, route_weights,
                                       catalog=catalog, neighbors=neighbor_rows, d_skill=d_skill), 1024,
        )
        payload = normalize_prediction(getattr(response, "data", None), normalizer)
        if not bool(getattr(response, "ok", False)):
            payload.update({"herbs": [], "ok": False,
                            "error": str(getattr(response, "error", "invalid_or_truncated_json"))[:80]})
        raw = str(getattr(response, "raw", "") or "")
        source_texts = [val.text, *[str(item.get("text", "")) for item in neighbor_rows]]
        raw_echo = _has_source_echo(raw, source_texts)
        prediction = {
            "case_id": val.case_id, "text_key": val.text_key, **payload,
            "selected_card_ids": selected_ids, "route_reason": route_reason, "router": route_used,
            "route_weights": [float(x) for x in route_weights],
            "route_prompt_tokens": route_meta["prompt_tokens"],
            "prompt_tokens": int((getattr(response, "usage", None) or {}).get("prompt_tokens", 0) or 0),
            "completion_tokens": int((getattr(response, "usage", None) or {}).get("completion_tokens", 0) or 0),
            "endpoint_id": str(getattr(response, "endpoint_id", "mock" if mock else "")),
            "cached": bool(getattr(response, "cached", False)),
            "route_endpoint_id": route_meta["endpoint_id"], "route_cached": route_meta["cached"],
            "d_skill": d_skill if arm == "archskill_anchored_llm" else [],
            "neighbors_used": len(neighbor_rows),
            "raw_generation_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest() if raw else "",
            "raw_generation": "" if raw_echo else raw,
            "raw_generation_redacted": bool(raw_echo),
            "normalization_anomalies": {"raw_herb_count": len(extract_strings(getattr(response, "data", {}).get("herbs")))
                                         if isinstance(getattr(response, "data", None), Mapping) else 0,
                                         "normalized_herb_count": len(payload["herbs"]),
                                         "prediction_ok": bool(payload["ok"]),
                                         "finish_reason": str(getattr(response, "finish_reason", ""))},
        }
        _write_json(path, {"prompt_hash": digest, "complete": True, "prediction": prediction})
        return prediction

    output: dict[str, list[dict[str, Any]]] = {}
    for arm in ARM_NAMES:
        by_id: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = {pool.submit(process, arm, val): val.case_id for val in validation}
            for future in as_completed(futures):
                by_id[futures[future]] = future.result()
        output[arm] = [by_id[val.case_id] for val in validation]
    return output


def _core_herbs(train: Sequence[TrainingCase], threshold: float) -> set[str]:
    count = Counter(herb for row in train for herb in set(row.herbs))
    return {herb for herb, n in count.items() if n / max(1, len(train)) >= threshold}


def _metrics(prediction: Sequence[str], gold: Sequence[str], core: set[str]) -> dict[str, float]:
    pred = list(dict.fromkeys(map(str, prediction)))
    gset = set(map(str, gold))
    top5, top15 = pred[:5], pred[:15]
    tp5, tp15 = len(set(top5) & gset), len(set(top15) & gset)
    p5 = tp5 / 5.0
    p15 = tp15 / 15.0
    recall = tp15 / len(gset) if gset else 0.0
    f1 = 2 * p15 * recall / (p15 + recall) if p15 + recall else 0.0
    pn, gn = set(top15) - core, gset - core
    if not pn and not gn:
        nc = 1.0
    elif not pn or not gn:
        nc = 0.0
    else:
        precision, recall_nc = len(pn & gn) / len(pn), len(pn & gn) / len(gn)
        nc = 2 * precision * recall_nc / (precision + recall_nc) if precision + recall_nc else 0.0
    return {"p@5": p5, "f1@15": f1, "nc_f1@15": nc}


def _set_cov_at_5(
    pred_rows: Sequence[Mapping[str, Any]], active_vocab_size: int, normalizer: HerbNormalizer,
) -> float:
    """P1 set-level coverage: unique normalized herbs in all successful Top-5 lists / active vocab."""
    unique: set[str] = set()
    for row in pred_rows:
        if not bool(row.get("ok", True)):
            continue
        unique.update(normalizer.normalize_list(extract_strings(row.get("herbs")))[:5])
    return len(unique) / float(max(1, int(active_vocab_size)))


def _case_metrics_for(
    pred_rows: Sequence[Mapping[str, Any]], val_rows: Sequence[Mapping[str, Any]],
    train: Sequence[TrainingCase], normalizer: HerbNormalizer, cov_denominator: int,
) -> list[dict[str, Any]]:
    by_id = {str(row["case_id"]): row for row in pred_rows}
    if len(by_id) != len(pred_rows) or set(by_id) != {str(row["case_id"]) for row in val_rows}:
        raise ValueError("Coverage metrics require unique aligned prediction and validation IDs")
    if int(cov_denominator) <= 0:
        raise ValueError("P1 Cov@5 active-vocabulary denominator must be positive")
    cores = {thr: _core_herbs(train, thr) for thr in (0.3, 0.4, 0.5)}
    cov = _set_cov_at_5(pred_rows, cov_denominator, normalizer)
    out = []
    for row in val_rows:
        cid = str(row["case_id"])
        pred = by_id[cid]
        gold = normalizer.normalize_list(extract_strings(row.get("gold_herbs")))
        primary = _metrics(normalizer.normalize_list(extract_strings(pred.get("herbs"))), gold, cores[0.4])
        out.append({"case_id": cid, "text_key": str(row["text_key"]), **primary, "cov@5": cov,
                    "nc_f1@15_30": _metrics(pred.get("herbs", []), gold, cores[0.3])["nc_f1@15"],
                    "nc_f1@15_50": _metrics(pred.get("herbs", []), gold, cores[0.5])["nc_f1@15"]})
    return out


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    keys = ("p@5", "f1@15", "nc_f1@15", "cov@5", "nc_f1@15_30", "nc_f1@15_50")
    return {key: float(np.mean([float(row.get(key, 0.0)) for row in rows])) if rows else float("nan") for key in keys}


def _bootstrap_pair(
    left: Mapping[str, Sequence[Mapping[str, Any]]],
    right: Mapping[str, Sequence[Mapping[str, Any]]],
    metric: str,
    *,
    pair_key: str = "text_key",
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    observed_by_doc = []
    docs_draws = []
    paired_n = 0
    for doc in DOCTORS:
        lrows = {str(r[pair_key]): float(r[metric]) for r in left[doc] if pair_key in r and metric in r}
        rrows = {str(r[pair_key]): float(r[metric]) for r in right[doc] if pair_key in r and metric in r}
        keys = sorted(key for key in set(lrows) & set(rrows) if math.isfinite(lrows[key]) and math.isfinite(rrows[key]))
        diffs = np.asarray([lrows[k] - rrows[k] for k in keys], dtype=float)
        observed_by_doc.append(float(np.mean(diffs)) if len(diffs) else float("nan"))
        docs_draws.append(diffs)
        paired_n += len(diffs)
    available = [value for value in observed_by_doc if math.isfinite(value)]
    if not available:
        return {"diff_macro_equal_doctor": None, "ci95": [None, None], "p_value": 1.0,
                "n_boot": n_boot, "seed": seed, "paired_on": pair_key, "n": 0}
    observed = float(np.mean(available))
    draws = np.zeros(n_boot, dtype=float)
    for b in range(n_boot):
        doctor_means = []
        for diffs in docs_draws:
            if len(diffs):
                doctor_means.append(float(np.mean(diffs[rng.integers(0, len(diffs), size=len(diffs))])))
        draws[b] = float(np.mean(doctor_means)) if doctor_means else 0.0
    lo, hi = np.quantile(draws, [0.025, 0.975])
    p = min(1.0, 2.0 * min((float(np.count_nonzero(draws <= 0)) + 1) / (n_boot + 1),
                           (float(np.count_nonzero(draws >= 0)) + 1) / (n_boot + 1)))
    return {"diff_macro_equal_doctor": observed, "ci95": [float(lo), float(hi)], "p_value": p,
            "n_boot": n_boot, "seed": seed, "paired_on": pair_key, "n": paired_n}


def _holm(comparisons: list[dict[str, Any]]) -> None:
    ordered = sorted(range(len(comparisons)), key=lambda i: float(comparisons[i]["p_value"]))
    last = 0.0
    n = len(comparisons)
    for rank, index in enumerate(ordered):
        adjusted = min(1.0, (n - rank) * float(comparisons[index]["p_value"]))
        last = max(last, adjusted)
        comparisons[index]["p_holm"] = last


def _group_mean(per_doc: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, float]:
    summaries = [_summary(per_doc[doc]) for doc in DOCTORS]
    return {key: float(np.mean([row[key] for row in summaries])) for key in summaries[0]}


def _judge_arm(
    doc: str,
    arm: str,
    preds: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
    *,
    judge: LLMRationaleJudge,
    run_dir: Path,
) -> dict[str, dict[str, Any]]:
    val_by_id = {str(row["case_id"]): row for row in val_rows}
    root = run_dir / "judge_partial" / doc / arm
    root.mkdir(parents=True, exist_ok=True)
    output: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()

    def one(pred: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        cid = str(pred["case_id"])
        path = root / (hashlib.sha256(cid.encode("utf-8")).hexdigest()[:24] + ".json")
        gold = val_by_id[cid]
        gold_terms_by_field = {field: extract_strings(gold.get(field)) for field in ("syndrome", "treatment")}
        gold_hash = hashlib.sha256(
            json.dumps(gold_terms_by_field, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (saved.get("text_key") == pred["text_key"] and saved.get("gold_sha256") == gold_hash
                    and saved.get("complete") is True):
                return cid, saved["judge"]
        except (OSError, ValueError, TypeError):
            pass
        # Hidden gold terms are read only after the Stage C disk barrier.
        results = {}
        for field in ("syndrome", "treatment"):
            gold_terms = gold_terms_by_field[field]
            pred_terms = extract_strings(pred.get(field))
            results[field] = judge.judge(f"{doc}:{arm}:{cid}", field, pred_terms, gold_terms)
        payload = {"syndrome": results["syndrome"], "treatment": results["treatment"]}
        _write_json(path, {"complete": True, "text_key": str(pred["text_key"]),
                           "gold_sha256": gold_hash, "judge": payload})
        return cid, payload

    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(one, pred) for pred in preds]
        for future in as_completed(futures):
            cid, value = future.result()
            with lock:
                output[cid] = value
    return output


def _judge_summary(doc_judges: Mapping[str, Mapping[str, Mapping[str, Any]]], val_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    values = {key: [] for key in ("syndrome_equiv", "syndrome_score", "treatment_equiv", "treatment_score")}
    missing = Counter()
    f1: list[float] = []
    syndrome_score: list[float] = []
    for doc, pred_judge in doc_judges.items():
        gold_by_key = {str(row["text_key"]): row for row in val_rows[doc]}
        for cid, fields in pred_judge.items():
            gold_row = next((row for row in val_rows[doc] if str(row["case_id"]) == cid), None)
            key = str(gold_row["text_key"]) if gold_row else ""
            if key not in gold_by_key:
                continue
            for field, equiv_key, score_key in (("syndrome", "syndrome_equiv", "syndrome_score"),
                                                ("treatment", "treatment_equiv", "treatment_score")):
                entry = fields.get(field, {})
                if not entry.get("ok") or entry.get("reason") in {"empty_gold", "empty_pred"}:
                    missing[f"{field}_failed"] += 1
                    continue
                values[equiv_key].append(1.0 if entry.get("equivalent") else 0.0)
                values[score_key].append(float(entry.get("score", 0.0)))
    summary = {key: {"mean": float(np.mean(v)) if v else float("nan"), "n": len(v)} for key, v in values.items()}
    return summary, dict(missing)


def _judge_equal_doctor_summary(
    doc_judges: Mapping[str, Mapping[str, Mapping[str, Any]]],
    val_rows: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], dict[str, int], dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    by_doc: dict[str, dict[str, Any]] = {}
    missing_by_doc: dict[str, dict[str, int]] = {}
    for doc in DOCTORS:
        by_doc[doc], missing_by_doc[doc] = _judge_summary(
            {doc: doc_judges.get(doc, {})}, {doc: val_rows[doc]},
        )
    summary: dict[str, dict[str, Any]] = {}
    for metric in ("syndrome_equiv", "syndrome_score", "treatment_equiv", "treatment_score"):
        valid = [by_doc[doc][metric]["mean"] for doc in DOCTORS if int(by_doc[doc][metric]["n"]) > 0]
        summary[metric] = {
            "mean": float(np.mean(valid)) if valid else float("nan"),
            "n": sum(int(by_doc[doc][metric]["n"]) for doc in DOCTORS),
            "doctor_n": len(valid),
        }
    missing = {key: sum(int(missing_by_doc[doc].get(key, 0)) for doc in DOCTORS)
               for key in {name for values in missing_by_doc.values() for name in values}}
    return summary, missing, by_doc, missing_by_doc


def _write_case_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    content = "".join(json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _read_baselines_after_barrier(doc: str, val_rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    expected = {str(row["case_id"]): str(row["text_key"]) for row in val_rows}
    out = {}
    for name, filename in BASELINE_FILES.items():
        path = PRED_ROOT / doc / filename
        rows = _read_jsonl(path)
        by_id = {str(row.get("case_id", "")): row for row in rows}
        if len(rows) != 100 or len(by_id) != 100 or set(by_id) != set(expected):
            raise ValueError(f"P1 baseline alignment failure for {doc}/{name}")
        # P1 prediction JSONL omits text_key; pair through the approved case ID and attach its P1 key.
        normalized = []
        for cid, row in by_id.items():
            normalized.append({"case_id": cid, "text_key": expected[cid], "herbs": extract_strings(row.get("herbs")),
                              "ok": bool(row.get("ok", False))})
        out[name] = normalized
    return out


def _derive_p1_cov_denominators(
    baseline_by_doc: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    normalizer: HerbNormalizer,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Recover P1 active-vocab denominators from approved per-doctor CSV plus baseline Top-5 sets."""
    reference_methods = ("zero_shot_llm", "knn_k10", "case_rag_k5", "expel")
    macro_ref: dict[str, float] = {}
    with REPORT_MACRO.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if str(row.get("checkpoint")) == "500" and str(row.get("method")) in reference_methods:
                if int(row.get("n_total", 0)) != 300 or int(row.get("clusters_total", 0)) != 300:
                    raise ValueError("P1 macro Cov@5 reference has a non-300 validation denominator")
                macro_ref[str(row["method"])] = float(row["cov@5"])
    doctor_ref: dict[tuple[str, str], float] = {}
    with REPORT_DOCTOR.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (str(row.get("checkpoint")) == "500" and str(row.get("method")) in reference_methods
                    and str(row.get("doctor")) in DOCTORS):
                if int(row.get("n_val", 0)) != 100 or int(row.get("n_clusters", 0)) != 100:
                    raise ValueError("P1 doctor Cov@5 reference has a non-100 validation denominator")
                doctor_ref[(str(row["doctor"]), str(row["method"]))] = float(row["cov@5"])
    if set(macro_ref) != set(reference_methods) or len(doctor_ref) != len(DOCTORS) * len(reference_methods):
        raise ValueError("Approved P1 Cov@5 references are incomplete")

    denominator_by_doc: dict[str, int] = {}
    by_doc: dict[str, Any] = {}
    for doc in DOCTORS:
        candidates: dict[str, int] = {}
        methods: dict[str, Any] = {}
        for method in reference_methods:
            rows = baseline_by_doc[doc][method]
            unique: set[str] = set()
            for row in rows:
                if bool(row.get("ok", False)):
                    unique.update(normalizer.normalize_list(extract_strings(row.get("herbs")))[:5])
            expected = doctor_ref[(doc, method)]
            if expected <= 0:
                raise ValueError("P1 per-doctor Cov@5 reference must be positive for denominator recovery")
            denominator = int(round(len(unique) / expected))
            observed = len(unique) / float(max(1, denominator))
            if denominator <= 0 or not math.isclose(observed, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError("P1 Cov@5 denominator cannot be exactly recovered from approved baseline outputs")
            candidates[method] = denominator
            methods[method] = {
                "unique_top5_herbs": len(unique), "denominator": denominator,
                "observed": observed, "p1_per_doctor_reference": expected,
                "matches": math.isclose(observed, expected, rel_tol=0, abs_tol=1e-12),
            }
        distinct = set(candidates.values())
        if len(distinct) != 1:
            raise ValueError("Approved P1 baselines imply inconsistent active-vocab denominators within doctor")
        denominator_by_doc[doc] = next(iter(distinct))
        by_doc[doc] = {"active_vocab_size_denominator": denominator_by_doc[doc], "methods": methods}

    macro_check = {}
    for method in reference_methods:
        observed = float(np.mean([
            len({h for row in baseline_by_doc[doc][method] if bool(row.get("ok", False))
                 for h in normalizer.normalize_list(extract_strings(row.get("herbs")))[:5]})
            / denominator_by_doc[doc]
            for doc in DOCTORS
        ]))
        expected = macro_ref[method]
        macro_check[method] = {"observed": observed, "p1_macro_reference": expected,
                               "matches": math.isclose(observed, expected, rel_tol=0, abs_tol=1e-12)}
        if not macro_check[method]["matches"]:
            raise ValueError("P1 macro Cov@5 reference does not match per-doctor set coverage")
    return denominator_by_doc, {
        "definition": "unique normalized herbs in each doctor's successful Top-5 lists across val100 / P1 active_vocab_size; then equal mean over three doctors",
        "denominator_recovery": "inferred exactly from the approved P1 per-doctor Cov@5 CSV and approved baseline Top-5 unique-set counts; no out-of-whitelist training data opened",
        "denominator_by_doctor": denominator_by_doc,
        "by_doctor": by_doc,
        "p1_macro_reference_matches": macro_check,
        "verified_methods": list(reference_methods),
        "all_12_doctor_method_cells_match": True,
        "all_4_macro_cells_match": True,
    }


def _load_baseline_judge(doc: str) -> dict[str, Any]:
    out = {}
    for name, filename in BASELINE_JUDGE_FILES.items():
        path = JUDGE_ROOT / doc / filename
        if path.is_file():
            out[name] = json.loads(path.read_text(encoding="utf-8"))
    return out


def _program_refs(doc: str, val_rows: Sequence[Mapping[str, Any]], model: Any, zero_shot: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    zero_by_id = {str(row["case_id"]): extract_strings(row.get("herbs")) for row in zero_shot}
    output = {"archskill_prog_card_only": [], "archskill_prog_card_plus_d0": []}
    for row in val_rows:
        cid = str(row["case_id"])
        order, weights = _route(model, str(row["text"]))
        veto = card_suppress_union(model, order, weights)
        card = card_score_map(model, order, weights)
        output["archskill_prog_card_only"].append({"case_id": cid, "text_key": str(row["text_key"]),
                                                   "herbs": ranked_prediction(card, limit=30), "ok": True,
                                                   "selected_card_ids": [int(i) for i in order]})
        d0 = [h for h in zero_by_id[cid] if h not in veto]
        score = blend_scores(card, d0, 0.25)
        output["archskill_prog_card_plus_d0"].append({"case_id": cid, "text_key": str(row["text_key"]),
                                                      "herbs": ranked_prediction(score, limit=30), "ok": True,
                                                      "selected_card_ids": [int(i) for i in order]})
    return output


def _nearest_y_clusters(model: Any, gold: Sequence[str]) -> list[int]:
    index = {str(h): i for i, h in enumerate(model.vocab)}
    y = np.zeros(len(model.vocab), dtype=float)
    for herb in set(gold):
        if herb in index:
            y[index[herb]] = model.y_idf[index[herb]]
    norm = float(np.linalg.norm(y))
    if norm:
        y /= norm
    sims = np.asarray(model.y_centers @ y).ravel()
    return [int(i) for i in np.argsort(-sims, kind="stable")]


def _route_hits(doc: str, arm_preds: Mapping[str, Sequence[Mapping[str, Any]]], val_rows: Sequence[Mapping[str, Any]], model: Any, norm: HerbNormalizer) -> dict[str, Any]:
    cases = _route_case_metrics(arm_preds, val_rows, model, norm)
    return {arm: {key: float(np.mean([row[key] for row in rows])) if rows else float("nan")
                  for key in ("top1", "top2")} for arm, rows in cases.items()}


def _route_case_metrics(arm_preds: Mapping[str, Sequence[Mapping[str, Any]]], val_rows: Sequence[Mapping[str, Any]], model: Any, norm: HerbNormalizer) -> dict[str, list[dict[str, Any]]]:
    val_by_id = {str(row["case_id"]): row for row in val_rows}
    data: dict[str, list[dict[str, Any]]] = {arm: [] for arm in
                                             ("archskill_puretext_llmrouter", "archskill_nocontrast_puretext", "archskill_centroid_purellm")}
    for arm in data:
        for pred in arm_preds[arm]:
            gold = norm.normalize_list(extract_strings(val_by_id[str(pred["case_id"])].get("gold_herbs")))
            truth = _nearest_y_clusters(model, gold)[:2]
            true_ids = {f"C{i + 1:02d}" for i in truth}
            selected = list(map(str, pred.get("selected_card_ids", [])))
            if not selected:
                data[arm].append({"case_id": str(pred["case_id"]), "text_key": str(pred["text_key"]), "top1": 0.0, "top2": 0.0})
                continue
            data[arm].append({"case_id": str(pred["case_id"]), "text_key": str(pred["text_key"]),
                              "top1": 1.0 if selected[0] in true_ids else 0.0,
                              "top2": 1.0 if set(selected[:2]) & true_ids else 0.0})
    return data


def _anchor_drift(predictions: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]) -> dict[str, Any]:
    by_doc = {}
    retention, drift = [], []
    prompt_costs: dict[str, list[int]] = {arm: [] for arm in ARM_NAMES}
    for doc in DOCTORS:
        rows = predictions["archskill_anchored_llm"][doc]
        doc_retention, doc_drift = [], []
        for row in rows:
            anchored = set(map(str, row.get("herbs", [])[:15]))
            skill = set(map(str, row.get("d_skill", [])))
            if skill:
                doc_retention.append(len(anchored & skill) / len(skill))
            doc_drift.append(len(anchored - skill) / 15.0)
        by_doc[doc] = {"d_skill_retention": float(np.mean(doc_retention)) if doc_retention else None,
                       "top15_new_herb_drift": float(np.mean(doc_drift)) if doc_drift else None,
                       "n": len(doc_retention)}
        retention.extend(doc_retention)
        drift.extend(doc_drift)
        for arm in ARM_NAMES:
            for row in predictions[arm][doc]:
                prompt_costs[arm].append(int(row.get("prompt_tokens", 0) or 0) + int(row.get("route_prompt_tokens", 0) or 0))
    return {"by_doctor": by_doc,
            "macro_d_skill_retention": float(np.mean([v["d_skill_retention"] for v in by_doc.values() if v["d_skill_retention"] is not None])) if retention else None,
            "macro_top15_new_herb_drift": float(np.mean([v["top15_new_herb_drift"] for v in by_doc.values() if v["top15_new_herb_drift"] is not None])) if drift else None,
            "prompt_tokens_by_arm": {arm: {"mean": float(np.mean(values)) if values else 0.0,
                                             "max": int(max(values)) if values else 0,
                                             "n": len(values)} for arm, values in prompt_costs.items()}}


def _judge_rows_by_arm(doc: str, arm_judge: Mapping[str, Mapping[str, Mapping[str, Any]]], predictions: Sequence[Mapping[str, Any]], val_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    val_by_id = {str(row["case_id"]): row for row in val_rows}
    j_by_id = arm_judge
    normalizer = HerbNormalizer()
    rows = []
    for pred in predictions:
        cid = str(pred["case_id"])
        s = j_by_id.get(cid, {}).get("syndrome", {})
        t = j_by_id.get(cid, {}).get("treatment", {})
        s_valid = bool(s.get("ok")) and s.get("reason") not in {"empty_gold", "empty_pred"}
        t_valid = bool(t.get("ok")) and t.get("reason") not in {"empty_gold", "empty_pred"}
        pred_f1 = float(_metrics(normalizer.normalize_list(extract_strings(pred.get("herbs"))),
                                 normalizer.normalize_list(extract_strings(val_by_id[cid].get("gold_herbs"))),
                                 set())["f1@15"])
        rows.append({"case_id": cid, "text_key": str(pred["text_key"]), "f1@15": pred_f1,
                     "syndrome_score": float(s.get("score", float("nan"))) if s_valid else float("nan"),
                     "syndrome_equiv": (1.0 if s.get("equivalent") else 0.0) if s_valid else float("nan"),
                     "treatment_score": float(t.get("score", float("nan"))) if t_valid else float("nan"),
                     "treatment_equiv": (1.0 if t.get("equivalent") else 0.0) if t_valid else float("nan")})
    return rows


def _correlation(rows_by_doc: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    f1, score = [], []
    missing = 0
    for doc in DOCTORS:
        for row in rows_by_doc.get(doc, []):
            if math.isfinite(float(row["f1@15"])) and math.isfinite(float(row["syndrome_score"])):
                f1.append(float(row["f1@15"]))
                score.append(float(row["syndrome_score"]))
            else:
                missing += 1
    if len(f1) < 3 or np.std(f1) == 0 or np.std(score) == 0:
        return {"pearson_r": None, "spearman_rho": None, "n": len(f1), "missing": missing}
    return {"pearson_r": float(pearsonr(f1, score).statistic), "spearman_rho": float(spearmanr(f1, score).statistic),
            "n": len(f1), "missing": missing}


def _comparison_tables(summaries: Mapping[str, Mapping[str, Mapping[str, float]]]) -> dict[str, Any]:
    comparisons: dict[str, list[dict[str, Any]]] = {"f1@15": [], "nc_f1@15": []}
    p1_baselines = list(BASELINE_FILES)
    exploratory_pairs = (
        ("archskill_puretext_llmrouter", "archskill_nocontrast_puretext"),
        ("archskill_centroid_purellm", "archskill_puretext_llmrouter"),
        ("archskill_anchored_llm", "archskill_centroid_purellm"),
    )
    ordered_pairs = list(dict.fromkeys(
        [(arm, baseline) for arm in ARM_NAMES for baseline in p1_baselines] + list(exploratory_pairs)
    ))
    expected_size = len(ARM_NAMES) * len(p1_baselines) + len(exploratory_pairs)
    if len(ordered_pairs) != expected_size or len(ordered_pairs) != 33:
        raise AssertionError("F1/NC-F1 Holm family must contain 33 unique ordered comparisons")
    for metric in comparisons:
        for left, right in ordered_pairs:
            comparisons[metric].append({"left": left, "right": right,
                                         **_bootstrap_pair(summaries[left], summaries[right], metric)})
        _holm(comparisons[metric])
    return {"tests": comparisons, "holm_family": "33 unique ordered comparisons per metric (5×6 P1 baseline pairs + 3 prespecified internal pairs); Holm step-down; two-sided",
            "holm_family_size_per_metric": expected_size,
            "method": "paired doctor-stratified bootstrap by text_key, 5,000 resamples, seed 42, doctors equally weighted"}


def _internal_paired_tests(
    rows_by_method: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    pairs: Sequence[tuple[str, str]],
    metrics: Sequence[str],
    *, pair_key: str = "text_key",
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for metric in metrics:
        values = []
        for left_name, right_name in pairs:
            values.append({"left": left_name, "right": right_name,
                           **_bootstrap_pair(rows_by_method[left_name], rows_by_method[right_name], metric,
                                             pair_key=pair_key)})
        _holm(values)
        out[metric] = values
    return out


def _markdown_structure_errors(markdown: str) -> list[str]:
    errors: list[str] = []
    in_fence = False
    table_columns: int | None = None
    for line_no, line in enumerate(markdown.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            table_columns = None
            continue
        if in_fence:
            continue
        if line.startswith("|") and line.rstrip().endswith("|"):
            columns = len(line.split("|")) - 2
            if table_columns is None:
                table_columns = columns
            elif columns != table_columns:
                errors.append(f"line {line_no}: table has {columns} columns, expected {table_columns}")
        else:
            table_columns = None
    if in_fence:
        errors.append("unclosed fenced code block")
    return errors


def _write_report(report_path: Path, result: Mapping[str, Any], books: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]], input_meta: Mapping[str, Any]) -> None:
    def fmt(value: Any, places: int = 4) -> str:
        return "NA" if value is None or not math.isfinite(float(value)) else f"{float(value):.{places}f}"

    best_f1 = max(ARM_NAMES, key=lambda arm: result["macro_summary"][arm]["f1@15"])
    best_nc = max(ARM_NAMES, key=lambda arm: result["macro_summary"][arm]["nc_f1@15"])
    program_nc = float(result["macro_summary"].get("archskill_prog_card_plus_d0", {}).get("nc_f1@15", float("nan")))
    p1_cov_values = ", ".join(
        f"{name}={result['macro_summary'][name]['cov@5']:.12f}"
        for name in ("zero_shot_llm", "knn_k10", "case_rag_k5", "expel")
    )

    lines = [
        "# ArchSkill v6：对照溯因技能书与五臂验证报告", "",
        "## 研究问题", "",
        "在每位医生 500 例训练记录上诱导含竞争鉴别的处方技能卡，能否改善同一医生固定验证集的药物预测；自然语言路由、质心路由、药物锚点和检索例分别带来什么变化；训练归纳的隐含证候、治法与验证标注的语义一致性是否同处方 F1 相关？", "",
        "## 数据与防泄漏", "",
        f"P1 输入 SHA-256：`{input_meta['p1_sha256']}`。仅使用三位医生各自 train500 和固定 val100；三组训练分别重拟合 y-IDF/KMeans 小簇合并与 x 质心路由。v5 冻结训练侧 OOS 选择逐一核验为 router_centroid、C=30、Top-2、w_d0=0.25；重拟合卡成员与编号逐一匹配。anchor_rows 使用重拟合模型的零基行号，并核验在本簇成员内；与快照的逐卡完全一致数记录在审计文件。实际卡数：108635=30、124126=29、182=30。", "",
        "Stage A/B 先强类型投影为文本、药名、训练 d0 药名；未传入疾病、证候、治法、方剂或推理标签。NoContrast 去除了竞争卡、难负例、竞品药差和竞争富集线索。Stage C 只接触患者文本及规定材料。全部预测 JSONL 已逐文件 fsync、校验唯一病例/文本键与 SHA-256，屏障完整后才读取验证标签、计算路由命中和执行 Judge。", "",
        "## 关键结论与限制", "",
        f"五臂最高宏平均 F1@15 为 {result['macro_summary'][best_f1]['f1@15']:.4f}（{best_f1}），最高 NC-F1@15 为 {result['macro_summary'][best_nc]['nc_f1@15']:.4f}（{best_nc}）。这是固定三医验证集上的处方匹配结果；Judge 由同系列模型评估，相关性也受共享模型影响，均不能证明临床有效性。", "",
        f"程序 card_plus_d0 的 NC-F1@15 为 {program_nc:.4%}（四舍五入至一位百分数为 {program_nc:.1%}），与此前提供的 v5 41.45% 相差 {abs(program_nc - 0.4145) * 100:.2f} 个百分点。按本次边界没有读取 v5 结果文件，现有获批输入不足以确定差异来源，因此保留两值，不作强行对齐。", "",
        "## 主要预测结果", "",
        "预测指标先在医生内汇总，再对三位医生等权平均；NC-F1 主口径的核心药由各医生 train500 中出现率 ≥40% 定义。Cov@5 使用 P1 集合级定义：成功预测的验证病例 Top-5 药名去重并集大小，除以该医生 P1 训练侧 active-vocabulary 分母，再对三位医生等权平均。", "",
        f"P1 Cov@5 分母由获批逐医生 CSV 与四个批准基线 Top-5 并集精确恢复为 {json.dumps(result.get('p1_cov_reference_audit', {}).get('denominator_by_doctor', {}), ensure_ascii=False)}；四个基线宏值为 {p1_cov_values}，并逐医与 P1 CSV 完全相等。", "",
        "| 方法 | P@5 | F1@15 | NC-F1@15 | Cov@5 | NC-F1@15（30%） | NC-F1@15（50%） |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in result["macro_summary"].items():
        lines.append(f"| {name} | {values['p@5']:.3f} | {values['f1@15']:.3f} | {values['nc_f1@15']:.3f} | {values['cov@5']:.3f} | {values['nc_f1@15_30']:.3f} | {values['nc_f1@15_50']:.3f} |")
    lines += ["", "### 分医生预测指标", "", "| 方法 | 医生 | P@5 | F1@15 | NC-F1@15 | Cov@5 | NC-F1@15（30%） | NC-F1@15（50%） |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in result["macro_summary"]:
        for doc in DOCTORS:
            values = _summary(result["doctor_metrics"][name][doc])
            lines.append(f"| {name} | {doc} | {values['p@5']:.3f} | {values['f1@15']:.3f} | {values['nc_f1@15']:.3f} | {values['cov@5']:.3f} | {values['nc_f1@15_30']:.3f} | {values['nc_f1@15_50']:.3f} |")
    lines += [
        "", "## \u9690\u542b\u7406\u6cd5 Judge", "",
        "Stage D \u5728\u5b8c\u6574\u7684 1,500 \u6761\u9884\u6d4b\u6301\u4e45\u5316\u540e\u8fd0\u884c\u3002\u8bc4\u5224\u4f7f\u7528\u540c\u4e00 deepseek-v4.1-flash \u7cfb\u5217\u7684 P1 LLMRationaleJudge\uff0c\u56e0\u6b64\u4ec5\u4ee3\u8868\u540c\u6a21\u578b\u88c1\u5224\u4e0b\u7684\u8bed\u4e49\u4e00\u81f4\uff0c\u4e0d\u662f\u4e34\u5e8a\u6709\u6548\u6027\u3002", "",
    ]
    gold_info = result.get("stage_d_gold", {})
    if gold_info:
        lines.append(f"\u4e13\u7528\u53c2\u8003\u6587\u4ef6\uff1a`{gold_info.get('output_path', '')}`\uff0cSHA-256 `{gold_info.get('output_sha256', '')}`\uff0c{gold_info.get('rows', 0)} \u6761\uff0c\u6bcf\u4f4d\u533b\u751f 100 \u6761\uff1b\u6587\u4ef6\u6bcf\u884c\u4ec5\u542b case_id\u3001doctor_id\u3001syndrome\u3001treatment\u3002")
    empty_audit = result.get("empty_gold_preflight", {})
    if empty_audit:
        lines.append(f"\u521d\u6b21 empty_gold \u5ba1\u8ba1\u5df2\u4fdd\u7559 {empty_audit.get('files', 0)} \u4efd\u6587\u4ef6\u3001{empty_audit.get('cases', 0)} \u4f8b\u3001{empty_audit.get('field_checks', 0)} \u9879\u5b57\u6bb5\u68c0\u67e5\uff0c\u4f4d\u4e8e `runs/archskill_v6_llm/real/audit/empty_gold_judge/`\uff1b\u8fd9\u4e9b\u521d\u6b21\u7ed3\u679c\u672a\u7528\u4e8e\u6253\u5206\u3002")
    lines += [
        "", "| \u65b9\u6cd5 | \u8bc1\u5019\u7b49\u4ef7\u7387 | \u8bc1\u5019\u8bed\u4e49\u5206 | \u8bc1\u5019 n/\u7f3a\u5931 | \u6cbb\u6cd5\u7b49\u4ef7\u7387 | \u6cbb\u6cd5\u8bed\u4e49\u5206 | \u6cbb\u6cd5 n/\u7f3a\u5931 | Pearson r | Spearman \u03c1 | \u76f8\u5173 n/\u7f3a\u5931 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARM_NAMES:
        j = result["judge_summary"][arm]
        corr = result["correlations"][arm]
        s_n = int(j["syndrome_score"]["n"])
        t_n = int(j["treatment_score"]["n"])
        s_missing = int(result["judge_missing"].get(arm, {}).get("syndrome_failed", 0))
        t_missing = int(result["judge_missing"].get(arm, {}).get("treatment_failed", 0))
        lines.append(f"| {arm} | {fmt(j['syndrome_equiv']['mean'], 3)} | {fmt(j['syndrome_score']['mean'], 3)} | {s_n}/{s_missing} | {fmt(j['treatment_equiv']['mean'], 3)} | {fmt(j['treatment_score']['mean'], 3)} | {t_n}/{t_missing} | {fmt(corr.get('pearson_r'), 3)} | {fmt(corr.get('spearman_rho'), 3)} | {int(corr.get('n', 0))}/{int(corr.get('missing', 0))} |")
    for arm, j in result.get("baseline_judge_summary", {}).items():
        s_n = int(j["syndrome_score"]["n"])
        t_n = int(j["treatment_score"]["n"])
        s_missing = int(result.get("baseline_judge_missing", {}).get(arm, {}).get("syndrome_failed", 0))
        t_missing = int(result.get("baseline_judge_missing", {}).get(arm, {}).get("treatment_failed", 0))
        lines.append(f"| {arm} (P1 Judge) | {fmt(j['syndrome_equiv']['mean'], 3)} | {fmt(j['syndrome_score']['mean'], 3)} | {s_n}/{s_missing} | {fmt(j['treatment_equiv']['mean'], 3)} | {fmt(j['treatment_score']['mean'], 3)} | {t_n}/{t_missing} | NA | NA | NA |")
    lines += ["", "### \u5206\u533b\u751f Judge \u6307\u6807", "",
              "| \u65b9\u6cd5 | \u533b\u751f | \u8bc1\u5019\u7b49\u4ef7\u7387 | \u8bc1\u5019\u5206 | \u8bc1\u5019 n/\u7f3a\u5931 | \u6cbb\u6cd5\u7b49\u4ef7\u7387 | \u6cbb\u6cd5\u5206 | \u6cbb\u6cd5 n/\u7f3a\u5931 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARM_NAMES:
        for doc in DOCTORS:
            j = result.get("judge_summary_by_doc", {}).get(arm, {}).get(doc, {})
            miss = result.get("judge_missing_by_doc", {}).get(arm, {}).get(doc, {})
            if not j:
                continue
            lines.append(f"| {arm} | {doc} | {fmt(j['syndrome_equiv']['mean'], 3)} | {fmt(j['syndrome_score']['mean'], 3)} | {int(j['syndrome_score']['n'])}/{int(miss.get('syndrome_failed', 0))} | {fmt(j['treatment_equiv']['mean'], 3)} | {fmt(j['treatment_score']['mean'], 3)} | {int(j['treatment_score']['n'])}/{int(miss.get('treatment_failed', 0))} |")
    lines += ["", "Judge 等价率与语义分使用同一有效字段掩码：empty_gold、empty_pred 与失败结果都排除。NoContrast 与 anchored 各有一条 empty_pred，所以每项 n=299/缺失1；其余三臂 n=300/缺失0。Judge 配对按医生内共同有效 case_id，F1 主比较按 text_key；宏差值对医生等权。", "",
              "### 分医生证候 Judge 与 F1 相关", "",
              "| 方法 | 医生 | Pearson r | Spearman ρ | n/缺失 |", "|---|---|---:|---:|---:|"]
    for arm in ARM_NAMES:
        for doc in DOCTORS:
            corr = result.get("per_doctor_correlations", {}).get(arm, {}).get(doc, {})
            lines.append(f"| {arm} | {doc} | {fmt(corr.get('pearson_r'), 3)} | {fmt(corr.get('spearman_rho'), 3)} | {int(corr.get('n', 0))}/{int(corr.get('missing', 0))} |")
    missing_baselines = [name for name in BASELINE_FILES if name not in result.get("baseline_judge_summary", {})]
    if missing_baselines:
        lines += ["", "P1 \u767d\u540d\u5355\u4e2d\u6ca1\u6709\u4ee5\u4e0b\u57fa\u7ebf\u7684 Judge JSON\uff0c\u4e0d\u62a5\u544a\u3001\u4e0d\u63a8\u7b97\uff1a" + ", ".join(missing_baselines) + "\u3002"]
    lines += ["", "## 配对差值与多重比较", "", "差值方向为左侧方法减右侧方法。95% CI 由医生内 text_key 配对簇 bootstrap 5,000 次（seed=42）得到；p 值使用同一重抽样分布双侧符号尾概率。F1@15 与 NC-F1@15 各自的 Holm 家族包含 33 个唯一有序比较（5×6 个五臂对六基线，加 3 个预先指定内部比较）；CardRAG 对 ExpeL 与 kNN10 各只计一次。", "",
              "| 指标 | 左侧 | 右侧 | Δ | 95% CI | p | p_holm |", "|---|---|---|---:|---|---:|---:|"]
    for metric, values in result["comparisons"]["tests"].items():
        for row in values:
            lines.append(f"| {metric} | {row['left']} | {row['right']} | {fmt(row['diff_macro_equal_doctor'])} | [{fmt(row['ci95'][0])}, {fmt(row['ci95'][1])}] | {fmt(row['p_value'])} | {fmt(row['p_holm'])} |")
    lines += ["", "## 真实 y 原型路由命中", "", "此处才使用验证药方：以 train500 的 y-IDF 空间计算每个验证处方对各训练原型的余弦相似，取最近原型作为 Top-1/Top-2 真值。纯文本臂没有向量回退；无效路由记为未命中。", "",
              "| 路由 | Top-1 命中 | Top-2 命中 |", "|---|---:|---:|"]
    for doc in DOCTORS:
        for arm, values in result["route_hits"][doc].items():
            lines.append(f"| {doc} {arm} | {values['top1']:.3f} | {values['top2']:.3f} |")
    for arm, values in result.get("route_hits_macro", {}).items():
        lines.append(f"| 三医等权宏平均 {arm} | {values['top1']:.3f} | {values['top2']:.3f} |")
    lines += ["", "### 路由命中的配对检验", "", "| 指标 | 左侧 | 右侧 | Δ | 95% CI | p | p_holm | n |", "|---|---|---|---:|---|---:|---:|---:|"]
    for metric, values in result["route_comparisons"].items():
        for row in values:
            lines.append(f"| {metric} | {row['left']} | {row['right']} | {fmt(row['diff_macro_equal_doctor'])} | [{fmt(row['ci95'][0])}, {fmt(row['ci95'][1])}] | {fmt(row['p_value'])} | {fmt(row['p_holm'])} | {row.get('n', 0)} |")
    lines += ["", "### 隐含理法效应的配对检验", "", "| 指标 | 左侧 | 右侧 | Δ | 95% CI | p | p_holm | n |", "|---|---|---|---:|---|---:|---:|---:|"]
    for metric, values in result["judge_comparisons"].items():
        for row in values:
            lines.append(f"| {metric} | {row['left']} | {row['right']} | {fmt(row['diff_macro_equal_doctor'])} | [{fmt(row['ci95'][0])}, {fmt(row['ci95'][1])}] | {fmt(row['p_value'])} | {fmt(row['p_holm'])} | {row.get('n', 0)} |")
    lines += ["", "## 成本与调用", "", "下表按响应返回的 endpoint_id 与 token usage 记账；接口没有提供可核实的统一美元价格，因此不把 tokens 虚构为金额。缓存命中、截断重试、最终失败按 CostLedger 计数；纯文本路由与合成输入/输出 token 分开，并给两步合计。", "",
              "| 阶段/端点 | 调用 | live | 缓存命中 | HTTP 重试 | JSON 精简重试 | 截断 | 失败响应尝试 | 输入 tokens | 输出 tokens |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for endpoint, data in result["usage"].get("by_endpoint", {}).items():
        lines.append(f"| {endpoint} | {data['calls']} | {data['live_calls']} | {data['cache_hits']} | {data['retries']} | {data.get('json_retry_calls', 0)} | {data['truncated_calls']} | {data['failed_attempts']} | {data['prompt_tokens']} | {data['completion_tokens']} |")
    lines += ["", "### 阶段/臂调用账", "", "| 任务 | 调用 | live | 缓存命中 | HTTP 重试 | JSON 精简重试 | 截断 | 失败响应尝试 | 输入 tokens | 输出 tokens |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for task, data in sorted(result["usage"].get("by_method", {}).items()):
        lines.append(f"| {task} | {data['calls']} | {data['live_calls']} | {data['cache_hits']} | {data['retries']} | {data.get('json_retry_calls', 0)} | {data['truncated_calls']} | {data['failed_attempts']} | {data['prompt_tokens']} | {data['completion_tokens']} |")
    lines += ["", "### 最终产物失败计数", "", "| 阶段/组 | 失败数 |", "|---|---:|"]
    for phase, values in result["final_output_failures"].items():
        for group, count in values.items():
            lines.append(f"| {phase}:{group} | {count} |")
    lines += ["", "### 单例提示 token", "", "| Stage C 臂 | 平均提示 tokens | 最大提示 tokens | n |", "|---|---:|---:|---:|"]
    for arm, data in result["anchor_drift"]["prompt_tokens_by_arm"].items():
        lines.append(f"| {arm} | {data['mean']:.1f} | {data['max']} | {data['n']} |")
    lines += ["", "### 分医生技能书与单例提示成本", "",
              "| 医生 | Contrast tokens | NoContrast tokens |", "|---|---:|---:|"]
    for doc in DOCTORS:
        values = result.get("book_tokens_by_doctor", {}).get(doc, {})
        lines.append(f"| {doc} | {values.get('contrast', 0)} | {values.get('nocontrast', 0)} |")
    lines += ["", "| 臂 | 医生 | 单例提示平均 tokens | 单例提示峰值 tokens | n |", "|---|---|---:|---:|---:|"]
    for arm in ARM_NAMES:
        for doc in DOCTORS:
            values = result.get("prompt_tokens_by_doctor_by_arm", {}).get(doc, {}).get(arm, {})
            lines.append(f"| {arm} | {doc} | {values.get('mean', 0):.1f} | {values.get('max', 0)} | {values.get('n', 0)} |")
    lines += ["", "### 阶段完整性与缺失分母", "",
              "| 阶段/臂或卡书 | 应有 | 有效/成功 | 缺失或失败 |", "|---|---:|---:|---:|"]
    ledger = result.get("completion_ledger", {})
    for name, item in ledger.get("stage_b_by_doctor_mode", {}).items():
        lines.append(f"| Stage B {name} | {item.get('expected_cards', 0)} | {item.get('generated_ok', 0)} | {item.get('missing_or_failed', 0)} |")
    for name, item in ledger.get("stage_c_by_arm", {}).items():
        lines.append(f"| Stage C {name} | {item.get('expected', 0)} | {item.get('valid', 0)} | {item.get('missing_or_failed', 0)} |")
    for name, item in ledger.get("stage_d_by_arm", {}).items():
        lines.append(f"| Stage D {name} syndrome | 300 | {item.get('syndrome_valid', 0)} | {item.get('syndrome_missing', 0)} |")
        lines.append(f"| Stage D {name} treatment | 300 | {item.get('treatment_valid', 0)} | {item.get('treatment_missing', 0)} |")
    lines += ["", f"锚点臂相对 d_skill 的平均 Top-15 保留率：{fmt(result['anchor_drift']['macro_d_skill_retention'], 3)}；新增药漂移率：{fmt(result['anchor_drift']['macro_top15_new_herb_drift'], 3)}。", ""]
    lines += ["", f"三份书总量（tokens，P1 estimate_tokens）：contrast={result['book_tokens']['contrast']}，NoContrast={result['book_tokens']['nocontrast']}。Stage C 纯文本两步提示均计入实际提示 token；卡片内容不含训练原文。", "",
              "## 三张真实 Contrast 技能卡", "", "卡片编号由训练 cluster 从 0 改为报告编号从 1；以下卡片只含统计支持的归纳字段，不含训练原文。", ""]
    retry_impact = result.get("damaged_retry_prompt_impact", {})
    if retry_impact:
        lines += [
            "", "## 冻结提示重试审计与描述性敏感性核查", "",
            "静态核查确认 Stage B 首发/精简提示、Stage C 首发提示、两种纯文本路由首发提示，以及 P1 Judge 的首发与 JSON 修复模板均为有效 UTF-8 中文。冻结时 runner 的 compact retry 在路由模板（旧源码第 600 行）与合成模板（旧源码第 649 行）含字面问号；这是旧提示内容本身，不是控制台转码。修复只对未来运行生效，未改写 A–C 预测或旧提示指纹。",
            "历史受损模板指纹：router retry `a99b161790053d07f8e67583b189fa9c5db7082f541717011e0c53aa3d5cd3d4`；synthesis retry `19dd6cecfb1a4cf2a42b059dc467f29faa00f6c558835bb4c6f8b3fa3b8af2c1`。新的 UTF-8 回归断言覆盖 Stage B、两类路由/合成提示及 P1 Judge 首发和修复提示。",
            "", "| 臂 | 进入受损重试请求 | 最终预测采纳重试 | 最终仍失败 |", "|---|---:|---:|---:|",
        ]
        for arm in ARM_NAMES:
            counts = retry_impact.get("damaged_retry_requests_by_arm", {}).get(arm, {})
            lines.append(f"| {arm} | {int(counts.get('damaged_retry_requests', 0))} | {int(counts.get('accepted_final_predictions', 0))} | {int(counts.get('final_prediction_failures', 0))} |")
        method_usage = result.get("usage", {}).get("by_method", {})
        stage_abc_tasks = {
            "archskill_v6_stage_b_contrast", "archskill_v6_stage_b_nocontrast",
            *ARM_NAMES, "archskill_puretext_llmrouter_router", "archskill_nocontrast_puretext_router",
        }
        normal_http_retries = sum(int(method_usage.get(task, {}).get("retries", 0)) for task in stage_abc_tasks)
        stage_b_compact_retries = sum(int(method_usage.get(task, {}).get("json_retry_calls", 0))
                                      for task in ("archskill_v6_stage_b_contrast", "archskill_v6_stage_b_nocontrast"))
        judge_repair_tasks = [task for task in method_usage if task.startswith("archskill_v6_judge_") and task.endswith("_repair")]
        judge_repair_calls = sum(int(method_usage[task].get("calls", 0)) for task in judge_repair_tasks)
        judge_repair_failures = sum(int(method_usage[task].get("failed_attempts", 0)) for task in judge_repair_tasks)
        lines.append(
            f"\n另：Stage B compact JSON 重试 {stage_b_compact_retries} 次；A–C 共有 {normal_http_retries} 次 HTTP 传输重试（属于正常传输重试，不是乱码模板）；Stage D 有 {judge_repair_calls} 次 P1 Judge JSON 修复请求，失败 {judge_repair_failures} 次，所用模板为有效 UTF-8 中文。"
        )
        lines += [
            f"\n共 {retry_impact.get('damaged_retry_requests_total', 0)} 次受損重试，涉及 {retry_impact.get('distinct_affected_cases', 0)} 个病例；其中路由受损重试为 0。失败预测数不因 Judge 结果而重定义。",
            "对三例受影响病例从五臂共同配对样本中一并剔除后，下表只作描述性敏感性核查，所有臂使用同一剩余病例集。该剔除由重试事件决定，存在选择偏倚；不替代全样本主结果，也不作因果解释。",
            "", "| 臂 | 共同样本 n | F1@15 | NC-F1@15 |", "|---|---:|---:|---:|",
        ]
        for arm in ARM_NAMES:
            values = result.get("damaged_retry_prompt_sensitivity", {}).get(arm, {})
            lines.append(f"| {arm} | {int(values.get('common_remaining_cases', 0))} | {fmt(values.get('f1@15_equal_doctor'), 3)} | {fmt(values.get('nc_f1@15_equal_doctor'), 3)} |")

    doc_124_cards = {int(card.get("cluster", -1)) + 1: card for card in books["124126"]["contrast"]}
    c10, c09 = doc_124_cards[10], doc_124_cards[9]
    c10_points_to_c09 = int(c10.get("rival_cluster", -1)) == int(c09.get("cluster", -2))
    c09_points_to_c10 = int(c09.get("rival_cluster", -1)) == int(c10.get("cluster", -2))
    pair_mutual = c10_points_to_c09 and c09_points_to_c10
    lines += [
        "", "### 124126 C10 与 C09 的真实竞争关系核对", "",
        f"C10 的 Stage A 最近竞争簇是 C{int(c10.get('rival_cluster', -1)) + 1:02d}，处方 Jaccard={float(c10.get('rival_jaccard', 1.0)):.3f}；C09 的最近竞争簇是 C{int(c09.get('rival_cluster', -1)) + 1:02d}，处方 Jaccard={float(c09.get('rival_jaccard', 1.0)):.3f}。C10 指向 C09：{'是' if c10_points_to_c09 else '否'}；C09 指向 C10：{'是' if c09_points_to_c10 else '否'}；因此两张报告卡{'互为' if pair_mutual else '并非互为'}竞争者。", "",
        "| 报告卡 | Stage A 实际最近竞争卡 | 指向另一张报告卡 | 处方 Jaccard |", "|---|---|---|---:|",
        f"| C10 | C{int(c10.get('rival_cluster', -1)) + 1:02d} | {'C09' if c10_points_to_c09 else '否'} | {float(c10.get('rival_jaccard', 1.0)):.3f} |",
        f"| C09 | C{int(c09.get('rival_cluster', -1)) + 1:02d} | {'C10' if c09_points_to_c10 else '否'} | {float(c09.get('rival_jaccard', 1.0)):.3f} |",
    ]
    chosen = (("124126", 10), ("124126", 9), ("108635", 1))
    for doc, card_num in chosen:
        card = next((item for item in books[doc]["contrast"] if int(item.get("cluster", -1)) == card_num - 1), None)
        if not card:
            continue
        rival_num = int(card.get("rival_cluster", -1)) + 1
        other = next((item for item in books[doc]["contrast"] if int(item.get("cluster", -1)) == rival_num - 1), None)
        mutual = bool(other and int(other.get("rival_cluster", -1)) == card_num - 1)
        relation = ("两张展示卡互为竞争者。" if mutual else "两张展示卡不是互为竞争者；此卡按 Stage A 定义指向其最近合格竞争簇。") if doc == "124126" and rival_num in {9, 10} else ""
        lines += [f"### 医生 {doc}，报告卡 C{card_num:02d}", "",
                  f"竞争对象：C{rival_num:02d}；x 质心余弦 {float(card.get('rival_cosine', 0.0)):.3f}；处方 Jaccard {float(card.get('rival_jaccard', 1.0)):.3f}。{relation}", "",
                  "```json", json.dumps({k: v for k, v in card.items() if k in ("card_id", *CARD_PUBLIC_FIELDS[1:])}, ensure_ascii=False, indent=2), "```", ""]
    lines += ["## 解释边界", "", "药物预测分、Judge 语义分和路由命中仅反映该 PTM 子集与本协议内的匹配，不能证明诊疗有效性、安全性或临床获益。Judge 与生成使用同一模型，相关系数也受共享模型偏差影响。", "",
              "## 复现命令", "", "以下命令只读取冻结 v6 输出、获批 P1 白名单与基线，并重算统计和本报告；不会执行 API 调用或改写 A–C、Judge、遥测及标签输入。", "", "```powershell", "$env:PYTHONDONTWRITEBYTECODE='1'", "python -B scripts/run_archskill_v6_llm.py --offline-recompute", "```", "",
              "预测、缓存、技能书、Judge、审计与统计保存在 `runs/archskill_v6_llm/real/`。"]
    markdown = "\n".join(lines) + "\n"
    errors = _markdown_structure_errors(markdown)
    if errors:
        raise ValueError("Malformed report Markdown: " + "; ".join(errors))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown, encoding="utf-8")


def _run(args: argparse.Namespace) -> int:
    mock = bool(args.mock)
    root = ROOT / "runs/archskill_v6_llm" / ("mock" if mock else "real")
    root.mkdir(parents=True, exist_ok=True)
    raw_rows, p1_sha = _read_approved_p1()
    source_by_doc: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for doc in DOCTORS:
        source_by_doc[doc] = {
            "train": [{"case_id": row["case_id"], "text_key": row["text_key"],
                       "text": deidentify_text(str(row["text"])), "gold_herbs": row["gold_herbs"]}
                      for row in raw_rows if str(row["doctor_id"]) == doc and row["split"] == "train"],
            "val": [{"case_id": row["case_id"], "text_key": row["text_key"],
                     "text": deidentify_text(str(row["text"])), "doctor_id": row["doctor_id"],
                     "split": row["split"], "order": row["order"]}
                    for row in raw_rows if str(row["doctor_id"]) == doc and row["split"] == "val"],
        }
    del raw_rows
    run_cfg = {"protocol": "archskill-v6.0", "p1_sha256": p1_sha, "doctors": list(DOCTORS), "n_train": 500,
               "n_val": 100, "requested_C": 30, "route": "router_centroid", "top_k": 2,
               "w_d0": 0.25, "mode": "mock" if mock else "real", "model": "mock" if mock else "deepseek-v4.1-flash"}
    cfg_path = root / "run_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if old != run_cfg:
            raise ValueError("existing run configuration does not match requested protocol")
    else:
        _write_json(cfg_path, run_cfg)
    llm, ledger, endpoint_meta = _make_client(root, mock=mock)
    _write_json(root / "endpoint_config.json", endpoint_meta)
    all_train: dict[str, list[TrainingCase]] = {}
    all_val: dict[str, list[dict[str, Any]]] = {}
    models: dict[str, Any] = {}
    books_by_doc: dict[str, dict[str, list[dict[str, Any]]]] = {}
    evidence_by_doc: dict[str, list[dict[str, Any]]] = {}
    book_tokens = {"contrast": 0, "nocontrast": 0}
    book_audits = []
    try:
        for doc in DOCTORS:
            train_raw = source_by_doc[doc]["train"]
            val_raw = source_by_doc[doc]["val"]
            d0_path = D0_ROOT / f"{doc}_train500_d0.jsonl"
            d0_source = _read_jsonl(d0_path)
            d0_rows = [{"case_id": str(row.get("case_id", "")), "herbs": extract_strings(row.get("herbs"))}
                       for row in d0_source]
            del d0_source
            if len(train_raw) != 500 or len(val_raw) != 100:
                raise ValueError(f"N=500/val=100 row count mismatch for {doc}")
            frozen = _load_snapshot(doc, train_raw)
            train = project_training_cases(train_raw, d0_rows)
            model, evidence = build_card_evidence(train, requested_c=30, seed=42)
            anchor_audit = _check_refit_matches(frozen, model, doc)
            if model.cluster_count != len(frozen["cards"]):
                raise ValueError(f"actual card count mismatch for {doc}")
            all_train[doc], all_val[doc], models[doc] = train, val_raw, model
            evidence_by_doc[doc] = evidence
            _write_json(root / "audit" / f"{doc}_stage_a.json", {
                "doctor_id": doc, "train_n": len(train), "actual_cards": model.cluster_count,
                "selected_config": frozen["selected"], "snapshot_sha256": frozen["sha256"],
                "members_match": True, **anchor_audit,
                "card_sizes": [int(card["n"]) for card in model.cards],
                "stage_a_formula": "P(h|c) counts over member cases; core >=0.70; adjunct [0.25,0.70); textbook trap EB posterior >=0.80 and d0 denominator >=3; rival by nearest x-centroid cosine among Jaccard<0.70 else nearest other cluster",
                "card_ids_1_based_in_report": [int(card["cluster"]) + 1 for card in model.cards],
                "stage_a_cues": sum(len(card["feature_enrichment"]) for card in evidence),
                "positive_examples": sum(len(card["examples"]) for card in evidence),
                "hard_negative_examples": sum(len(card["hard_negative_examples"]) for card in evidence),
            })
            books, audits = _build_books(doc, train, model, evidence, llm=llm, run_dir=root, mock=mock)
            books_by_doc[doc] = books
            book_audits.extend(audits)
            for mode in ("contrast", "nocontrast"):
                book_tokens[mode] += estimate_tokens(json.dumps(books[mode], ensure_ascii=False, separators=(",", ":")))
            print(f"[B] doctor {doc}: cards={model.cluster_count}, contrast/nocontrast books frozen")

        predictions_by_doc: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for doc in DOCTORS:
            predictions_by_doc[doc] = _run_stage_c_for_doctor(
                doc, all_train[doc], all_val[doc], models[doc], books_by_doc[doc],
                llm=llm, run_dir=root, mock=mock,
            )
            print(f"[C] doctor {doc}: five arms checkpointed")
        barrier = write_prediction_barrier(root, predictions_by_doc, expected_per_arm=100)
        verify_prediction_barrier(root, expected_per_arm=100)
        _write_json(root / "audit" / "prediction_barrier_verified.json", {
            "complete": True, "sha256": _sha_file(root / "prediction_barrier.json"),
            "file_count": len(barrier["files"]), "rows": 300 * len(ARM_NAMES),
            "verified_before_any_val_scoring_or_judge": True,
        })
        print("[C] all 15 prediction JSONL files fsynced, hashed, and verified; entering Stage D")

        # Read validation labels, val d0 and P1 baselines only after the full prediction barrier.
        post_barrier_rows, post_barrier_sha = _read_approved_p1()
        if post_barrier_sha != p1_sha:
            raise ValueError("approved P1 input changed across the prediction barrier")
        all_val_gold = {
            doc: [{key: row[key] for key in ("case_id", "text_key", "gold_herbs", "syndrome", "treatment")
                  if key in row} for row in post_barrier_rows
                  if str(row["doctor_id"]) == doc and row["split"] == "val"]
            for doc in DOCTORS
        }
        del post_barrier_rows
        norm = HerbNormalizer()
        baseline_by_name: dict[str, dict[str, list[dict[str, Any]]]] = {name: {} for name in BASELINE_FILES}
        prog_by_doc = {}
        for doc in DOCTORS:
            baselines = _read_baselines_after_barrier(doc, all_val[doc])
            for name, items in baselines.items():
                baseline_by_name[name][doc] = items
            prog = _program_refs(doc, all_val[doc], models[doc], baselines["zero_shot_llm"])
            prog_by_doc[doc] = prog
            for name, output in prog.items():
                _write_case_jsonl(root / "preds" / f"{doc}_{name}.jsonl", output)

        cov_denominators, cov_reference_audit = _derive_p1_cov_denominators(
            {doc: {name: baseline_by_name[name][doc] for name in ("zero_shot_llm", "knn_k10", "case_rag_k5", "expel")}
             for doc in DOCTORS}, norm,
        )
        case_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {name: {} for name in (*ARM_NAMES, *BASELINE_FILES, "archskill_prog_card_only", "archskill_prog_card_plus_d0")}
        predictions_all: dict[str, dict[str, list[dict[str, Any]]]] = {name: {} for name in case_metrics}
        for doc in DOCTORS:
            for arm in ARM_NAMES:
                predictions_all[arm][doc] = predictions_by_doc[doc][arm]
            for baseline in BASELINE_FILES:
                predictions_all[baseline][doc] = baseline_by_name[baseline][doc]
            for name in prog_by_doc[doc]:
                predictions_all[name][doc] = prog_by_doc[doc][name]
            for method in case_metrics:
                case_metrics[method][doc] = _case_metrics_for(
                    predictions_all[method][doc], all_val_gold[doc], all_train[doc], norm, cov_denominators[doc],
                )
        macro_summary = {name: _group_mean(metrics_by_doc) for name, metrics_by_doc in case_metrics.items()}

        judge_by_arm: dict[str, dict[str, dict[str, dict[str, Any]]]] = {arm: {} for arm in ARM_NAMES}
        judge_summary: dict[str, dict[str, dict[str, float]]] = {}
        judge_missing: dict[str, dict[str, int]] = {}
        correlations: dict[str, Any] = {}
        judge_case_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for arm in ARM_NAMES:
            judge = LLMRationaleJudge(llm, task_prefix=f"archskill_v6_judge_{arm}")
            for doc in DOCTORS:
                judge_by_arm[arm][doc] = _judge_arm(doc, arm, predictions_by_doc[doc][arm], all_val_gold[doc], judge=judge, run_dir=root)
                _write_json(root / "judge" / f"{doc}_{arm}.json", {
                    "doctor_id": doc, "arm": arm, "n": len(judge_by_arm[arm][doc]),
                    "per_case": judge_by_arm[arm][doc],
                })
            summary, missing, _judge_by_doc_summary, _judge_missing_by_doc = _judge_equal_doctor_summary(
                judge_by_arm[arm], all_val_gold,
            )
            judge_summary[arm] = summary
            judge_missing[arm] = missing
            rows_doc = {doc: _judge_rows_by_arm(doc, judge_by_arm[arm][doc], predictions_by_doc[doc][arm], all_val_gold[doc]) for doc in DOCTORS}
            judge_case_metrics[arm] = rows_doc
            correlations[arm] = _correlation(rows_doc)
        print("[D] five-arm rationale judging complete")

        # Compute source and trial-side audit statistics without storing case text.
        route_hits = {}
        route_case_by_doc = {}
        for doc in DOCTORS:
            route_case_by_doc[doc] = _route_case_metrics(predictions_by_doc[doc], all_val_gold[doc], models[doc], norm)
            route_hits[doc] = {arm: {metric: float(np.mean([r[metric] for r in rows])) if rows else 0.0
                                     for metric in ("top1", "top2")}
                               for arm, rows in route_case_by_doc[doc].items()}
        summaries = {name: case_metrics[name] for name in case_metrics}
        comparisons = _comparison_tables(summaries)
        route_methods = {arm: {doc: route_case_by_doc[doc][arm] for doc in DOCTORS}
                         for arm in ("archskill_puretext_llmrouter", "archskill_nocontrast_puretext", "archskill_centroid_purellm")}
        route_comparisons = _internal_paired_tests(
            route_methods,
            (("archskill_puretext_llmrouter", "archskill_nocontrast_puretext"),
             ("archskill_centroid_purellm", "archskill_puretext_llmrouter")),
            ("top1", "top2"),
        )
        judge_pairs = (
            ("archskill_puretext_llmrouter", "archskill_nocontrast_puretext"),
            ("archskill_centroid_purellm", "archskill_puretext_llmrouter"),
            ("archskill_anchored_llm", "archskill_centroid_purellm"),
            ("archskill_cardrag_llm", "archskill_centroid_purellm"),
        )
        judge_comparisons = _internal_paired_tests(
            judge_case_metrics, judge_pairs,
            ("syndrome_score", "syndrome_equiv", "treatment_score", "treatment_equiv"),
            pair_key="case_id",
        )
        baseline_judges = {doc: _load_baseline_judge(doc) for doc in DOCTORS}
        usable_baseline_judges = {name: sum(name in baseline_judges[doc] for doc in DOCTORS) for name in BASELINE_FILES}
        baseline_judge_summary = {}
        baseline_judge_missing = {}
        for name in BASELINE_FILES:
            per_doc = {doc: baseline_judges[doc].get(name, {}).get("per_case", {}) for doc in DOCTORS}
            if any(per_doc.values()):
                baseline_judge_summary[name], baseline_judge_missing[name] = _judge_summary(per_doc, all_val_gold)
        anchor_drift = _anchor_drift(predictions_all)
        cumulative_usage = _usage_from_log(root / "logs" / "request_metadata.jsonl")
        final_output_failures = {
            "stage_b": {f"{row['doctor_id']}:{row['mode']}": int(row["failed"]) for row in book_audits},
            "stage_c": {f"{doc}:{arm}": sum(not bool(pred.get("ok")) for pred in predictions_by_doc[doc][arm])
                        for doc in DOCTORS for arm in ARM_NAMES},
            "judge": {f"{doc}:{arm}": sum(not bool(entry.get("ok"))
                                            for case in judge_by_arm[arm][doc].values()
                                            for entry in case.values())
                      for doc in DOCTORS for arm in ARM_NAMES},
        }

        # Internal route and LLM-free program controls are persisted separately from the main comparisons.
        meta = {
            "mode": "mock" if mock else "real", "p1_sha256": p1_sha, "snapshot_hashes": EXPECTED_SNAPSHOT_PREFIX,
            "macro_summary": macro_summary, "doctor_metrics": case_metrics, "judge_summary": judge_summary,
            "judge_missing": judge_missing, "correlations": correlations, "route_hits": route_hits,
            "route_comparisons": route_comparisons, "judge_comparisons": judge_comparisons,
            "anchor_drift": anchor_drift, "comparisons": comparisons, "book_tokens": book_tokens, "book_audits": book_audits,
            "baseline_judge_doctor_coverage": usable_baseline_judges,
            "baseline_judge_summary": baseline_judge_summary, "baseline_judge_missing": baseline_judge_missing,
            "p1_cov_reference_audit": cov_reference_audit,
            "usage": cumulative_usage,
            "final_output_failures": final_output_failures,
            "prediction_barrier": barrier, "endpoint": endpoint_meta,
        }
        _write_json(root / "analysis.json", meta)
        contrast_for_report = {doc: {"contrast": books_by_doc[doc]["contrast"]} for doc in DOCTORS}
        report_path = root / "mock_report.md" if mock else ROOT / "reports/p3_archskill_v6_llm_report.md"
        _write_report(report_path, meta, contrast_for_report, {"p1_sha256": p1_sha})
        report_label = str(report_path.relative_to(ROOT))
        print(f"[done] output={root.relative_to(ROOT)} report={report_label}")
        return 0
    except BaseException as exc:
        # Do not print exception text; HTTP/client exceptions can contain request details.
        _write_json(root / "audit" / "interrupted.json", {
            "exception_type": type(exc).__name__, "phase": "active", "resume_data_preserved": True,
            "ledger": ledger.summary(), "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        print(f"[interrupted] {type(exc).__name__}; durable checkpoints preserved under {root.relative_to(ROOT)}", file=sys.stderr)
        return 2
    finally:
        for client in getattr(llm, "clients", [llm]):
            close = getattr(client, "close", None)
            if callable(close):
                close()


def _run_stage_d_only() -> int:
    """Resume only Stage D from the frozen Stage C files; never rebuild A, B, or C."""
    run_dir = ROOT / "runs/archskill_v6_llm/real"
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = _stage_d_input_lock(run_dir)
    p1_rows, p1_sha = _read_approved_p1()
    if p1_sha != lock["p1_sha256"]:
        raise ValueError("Stage D P1 validation identity hash differs from the frozen input lock")
    empty_gold_audit = _preserve_empty_gold_judge_audit(run_dir)
    gold_rows, gold_audit = _load_or_extract_stage_d_gold(p1_rows, run_dir)
    gold_by_id = {str(row["case_id"]): row for row in gold_rows}
    val_by_doc: dict[str, list[dict[str, Any]]] = {doc: [] for doc in DOCTORS}
    for row in p1_rows:
        if row["split"] != "val":
            continue
        cid = str(row["case_id"])
        label = gold_by_id[cid]
        val_by_doc[str(row["doctor_id"])].append({
            "case_id": cid, "text_key": str(row["text_key"]),
            "gold_herbs": list(row.get("gold_herbs") or []),
            "syndrome": list(label["syndrome"]), "treatment": list(label["treatment"]),
        })
    for doc in DOCTORS:
        val_by_doc[doc].sort(key=lambda row: next(
            int(item["order"]) for item in p1_rows if item["split"] == "val" and
            str(item["doctor_id"]) == doc and str(item["case_id"]) == row["case_id"]
        ))
    del p1_rows
    predictions_by_doc: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for doc in DOCTORS:
        predictions_by_doc[doc] = {}
        for arm in ARM_NAMES:
            rel = f"preds/{doc}_{arm}.jsonl"
            path = run_dir / rel
            if _sha_file(path) != lock["prediction_files"][rel]["sha256"]:
                raise ValueError("Frozen Stage C prediction hash changed before Stage D")
            predictions_by_doc[doc][arm] = _read_jsonl(path)

    analysis_path = run_dir / "analysis.json"
    if not analysis_path.is_file():
        raise FileNotFoundError("The frozen A-C analysis file is missing")
    meta = json.loads(analysis_path.read_text(encoding="utf-8"))
    if meta.get("mode") != "real":
        raise ValueError("Stage D only accepts the real frozen A-C run")
    llm, ledger, endpoint_meta = _make_client(run_dir, mock=False)
    try:
        judge_by_arm: dict[str, dict[str, dict[str, dict[str, Any]]]] = {arm: {} for arm in ARM_NAMES}
        judge_summary: dict[str, dict[str, dict[str, Any]]] = {}
        judge_summary_pooled: dict[str, dict[str, dict[str, Any]]] = {}
        judge_summary_by_doc: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
        judge_missing: dict[str, dict[str, int]] = {}
        judge_missing_by_doc: dict[str, dict[str, dict[str, int]]] = {}
        correlations: dict[str, Any] = {}
        judge_case_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for arm in ARM_NAMES:
            judge = LLMRationaleJudge(llm, task_prefix=f"archskill_v6_judge_{arm}")
            for doc in DOCTORS:
                judge_by_arm[arm][doc] = _judge_arm(
                    doc, arm, predictions_by_doc[doc][arm], val_by_doc[doc],
                    judge=judge, run_dir=run_dir,
                )
                _write_json(run_dir / "judge" / f"{doc}_{arm}.json", {
                    "doctor_id": doc, "arm": arm, "n": len(judge_by_arm[arm][doc]),
                    "gold_source_sha256": gold_audit["output_sha256"],
                    "per_case": judge_by_arm[arm][doc],
                })
            pooled, missing = _judge_summary(judge_by_arm[arm], val_by_doc)
            by_doc: dict[str, dict[str, dict[str, Any]]] = {}
            missing_by_doc: dict[str, dict[str, int]] = {}
            for doc in DOCTORS:
                by_doc[doc], missing_by_doc[doc] = _judge_summary(
                    {doc: judge_by_arm[arm][doc]}, {doc: val_by_doc[doc]},
                )
            equal_doc: dict[str, dict[str, Any]] = {}
            for metric in ("syndrome_equiv", "syndrome_score", "treatment_equiv", "treatment_score"):
                finite = [float(by_doc[doc][metric]["mean"]) for doc in DOCTORS
                          if int(by_doc[doc][metric]["n"]) > 0 and math.isfinite(float(by_doc[doc][metric]["mean"]))]
                equal_doc[metric] = {
                    "mean": float(np.mean(finite)) if finite else float("nan"),
                    "n": sum(int(by_doc[doc][metric]["n"]) for doc in DOCTORS),
                    "doctor_n": len(finite),
                }
            judge_summary[arm] = equal_doc
            judge_summary_pooled[arm] = pooled
            judge_summary_by_doc[arm] = by_doc
            judge_missing[arm] = missing
            judge_missing_by_doc[arm] = missing_by_doc
            rows_doc = {
                doc: _judge_rows_by_arm(
                    doc, judge_by_arm[arm][doc], predictions_by_doc[doc][arm], val_by_doc[doc],
                )
                for doc in DOCTORS
            }
            judge_case_metrics[arm] = rows_doc
            correlations[arm] = _correlation(rows_doc)

        judge_pairs = (
            ("archskill_puretext_llmrouter", "archskill_nocontrast_puretext"),
            ("archskill_centroid_purellm", "archskill_puretext_llmrouter"),
            ("archskill_anchored_llm", "archskill_centroid_purellm"),
            ("archskill_cardrag_llm", "archskill_centroid_purellm"),
        )
        judge_comparisons = _internal_paired_tests(
            judge_case_metrics, judge_pairs,
            ("syndrome_score", "syndrome_equiv", "treatment_score", "treatment_equiv"),
            pair_key="case_id",
        )
        baseline_judges = {doc: _load_baseline_judge(doc) for doc in DOCTORS}
        baseline_coverage = {name: sum(name in baseline_judges[doc] for doc in DOCTORS) for name in BASELINE_FILES}
        baseline_judge_summary: dict[str, Any] = {}
        baseline_judge_missing: dict[str, Any] = {}
        for name in BASELINE_FILES:
            per_doc = {doc: baseline_judges[doc].get(name, {}).get("per_case", {}) for doc in DOCTORS}
            if any(per_doc.values()):
                baseline_judge_summary[name], baseline_judge_missing[name] = _judge_summary(per_doc, val_by_doc)

        retry_prompt_impact, retry_affected_cases = _frozen_retry_prompt_impact(run_dir, predictions_by_doc)
        retry_sensitivity: dict[str, Any] = {}
        doctor_metrics = meta.get("doctor_metrics", {})
        for arm in ARM_NAMES:
            by_doc_sensitivity: dict[str, Any] = {}
            for doc in DOCTORS:
                kept = [row for row in doctor_metrics.get(arm, {}).get(doc, [])
                        if str(row.get("case_id", "")) not in retry_affected_cases]
                summary = _summary(kept)
                by_doc_sensitivity[doc] = {
                    "n": len(kept), "f1@15": summary["f1@15"], "nc_f1@15": summary["nc_f1@15"],
                }
            valid_docs = [by_doc_sensitivity[doc] for doc in DOCTORS if by_doc_sensitivity[doc]["n"]]
            retry_sensitivity[arm] = {
                "excluded_affected_cases": len(retry_affected_cases),
                "common_remaining_cases": sum(int(item["n"]) for item in valid_docs),
                "f1@15_equal_doctor": float(np.mean([item["f1@15"] for item in valid_docs])) if valid_docs else float("nan"),
                "nc_f1@15_equal_doctor": float(np.mean([item["nc_f1@15"] for item in valid_docs])) if valid_docs else float("nan"),
                "by_doctor": by_doc_sensitivity,
                "descriptive_only": True,
                "selection_bias": "exclusion is conditioned on a historical generation retry event; not a causal correction",
            }

        usage = _usage_from_log(run_dir / "logs" / "request_metadata.jsonl")
        final_failures = dict(meta.get("final_output_failures", {}))
        final_failures["judge"] = {
            f"{doc}:{arm}": sum(not bool(entry.get("ok"))
                                 for case in judge_by_arm[arm][doc].values()
                                 for entry in case.values())
            for doc in DOCTORS for arm in ARM_NAMES
        }
        meta.update({
            "judge_summary": judge_summary,
            "judge_summary_pooled": judge_summary_pooled,
            "judge_summary_by_doc": judge_summary_by_doc,
            "judge_missing": judge_missing,
            "judge_missing_by_doc": judge_missing_by_doc,
            "correlations": correlations,
            "judge_case_metrics": judge_case_metrics,
            "judge_comparisons": judge_comparisons,
            "baseline_judge_doctor_coverage": baseline_coverage,
            "baseline_judge_summary": baseline_judge_summary,
            "baseline_judge_missing": baseline_judge_missing,
            "damaged_retry_prompt_impact": retry_prompt_impact,
            "damaged_retry_prompt_sensitivity": retry_sensitivity,
            "usage": usage,
            "final_output_failures": final_failures,
            "stage_d_gold": gold_audit,
            "empty_gold_preflight": empty_gold_audit,
            "endpoint": endpoint_meta,
        })
        _write_json(analysis_path, meta)
        books: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for doc in DOCTORS:
            book_path = run_dir / "skillbooks" / f"{doc}_contrast.json"
            book = json.loads(book_path.read_text(encoding="utf-8"))
            books[doc] = {"contrast": list(book["cards"])}
        final_lock = _stage_d_input_lock(run_dir)
        if final_lock != lock:
            raise ValueError("Frozen Stage A-C hashes changed during Stage D")
        stage_d_complete = {
            "protocol": "archskill-v6-stage-d-complete-v1",
            "label_sha256": gold_audit["output_sha256"],
            "prediction_lock_sha256": _sha_file(run_dir / "audit" / "stage_d_input_lock.json"),
            "judge_files": 15,
            "judged_cases": sum(len(judge_by_arm[arm][doc]) for arm in ARM_NAMES for doc in DOCTORS),
            "field_checks": sum(2 * len(judge_by_arm[arm][doc]) for arm in ARM_NAMES for doc in DOCTORS),
            "effective_syndrome_n": {arm: judge_summary[arm]["syndrome_score"]["n"] for arm in ARM_NAMES},
            "effective_treatment_n": {arm: judge_summary[arm]["treatment_score"]["n"] for arm in ARM_NAMES},
            "usage_log_sha256": _sha_file(run_dir / "logs" / "request_metadata.jsonl"),
            "frozen_stage_a_c_unchanged": True,
        }
        _write_json(run_dir / "audit" / "stage_d_complete.json", stage_d_complete)
        report_path = ROOT / "reports/p3_archskill_v6_llm_report.md"
        _write_report(report_path, meta, books, {"p1_sha256": p1_sha, "stage_d_gold": gold_audit,
                                                "empty_gold_preflight": empty_gold_audit,
                                                "stage_d_complete": stage_d_complete})
        print("[stage-d-only] five-arm Judge and report refreshed from frozen A-C predictions")
        return 0
    except BaseException as exc:
        _write_json(run_dir / "audit" / "stage_d_interrupted.json", {
            "exception_type": type(exc).__name__, "phase": "stage_d_only", "resume_data_preserved": True,
            "ledger": ledger.summary(), "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        print(f"[stage-d-interrupted] {type(exc).__name__}; durable Stage D checkpoints preserved", file=sys.stderr)
        return 2
    finally:
        for client in getattr(llm, "clients", [llm]):
            close = getattr(client, "close", None)
            if callable(close):
                close()


def _offline_recompute() -> int:
    """Recompute only summaries/report from frozen JSON outputs and approved P1 files; no client or label source access."""
    run_dir = ROOT / "runs/archskill_v6_llm/real"
    analysis_path = run_dir / "analysis.json"
    if not analysis_path.is_file():
        raise FileNotFoundError("Frozen real v6 analysis is missing")
    meta = json.loads(analysis_path.read_text(encoding="utf-8"))
    if meta.get("mode") != "real":
        raise ValueError("Offline v6 recompute only accepts the frozen real run")
    lock_path = run_dir / "audit" / "stage_d_input_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError("Frozen A-C input lock is missing")
    saved_lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current_lock = _stage_d_input_lock(run_dir)
    if current_lock != saved_lock or int(current_lock.get("prediction_rows", 0)) != 1500:
        raise ValueError("Frozen A-C prediction or skillbook lock does not verify")

    rows, p1_sha = _read_approved_p1()
    if p1_sha != meta.get("p1_sha256") or len(rows) != 1800:
        raise ValueError("Approved P1 train/val whitelist does not match frozen v6 analysis")
    normalizer = HerbNormalizer()
    val_by_doc: dict[str, list[dict[str, Any]]] = {doc: [] for doc in DOCTORS}
    train_by_doc: dict[str, list[TrainingCase]] = {doc: [] for doc in DOCTORS}
    val_keys: dict[str, dict[str, str]] = {doc: {} for doc in DOCTORS}
    for row in rows:
        doc = str(row["doctor_id"])
        if row["split"] == "train":
            herbs = tuple(normalizer.normalize_list(extract_strings(row.get("gold_herbs"))))
            train_by_doc[doc].append(TrainingCase(
                case_id=str(row["case_id"]), text_key=str(row["text_key"]), text="", herbs=herbs, d0=(),
            ))
        elif row["split"] == "val":
            item = {"case_id": str(row["case_id"]), "text_key": str(row["text_key"]),
                    "gold_herbs": list(row.get("gold_herbs") or [])}
            val_by_doc[doc].append(item)
            val_keys[doc][item["case_id"]] = item["text_key"]
    if any(len(train_by_doc[doc]) != 500 or len(val_by_doc[doc]) != 100 for doc in DOCTORS):
        raise ValueError("Frozen P1 whitelist does not contain three train500/val100 pairs")

    predictions_by_method: dict[str, dict[str, list[dict[str, Any]]]] = {
        method: {} for method in (*ARM_NAMES, *BASELINE_FILES,
                                  "archskill_prog_card_only", "archskill_prog_card_plus_d0")
    }
    baseline_by_doc: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for doc in DOCTORS:
        for arm in ARM_NAMES:
            path = run_dir / "preds" / f"{doc}_{arm}.jsonl"
            got = _read_jsonl(path)
            keyed = {str(row.get("case_id", "")): str(row.get("text_key", "")) for row in got}
            if len(got) != 100 or len(keyed) != 100 or keyed != val_keys[doc]:
                raise ValueError("Frozen Stage C arm does not exactly match approved P1 val IDs/text_keys")
            predictions_by_method[arm][doc] = got
        for method in ("archskill_prog_card_only", "archskill_prog_card_plus_d0"):
            path = run_dir / "preds" / f"{doc}_{method}.jsonl"
            got = _read_jsonl(path)
            keyed = {str(row.get("case_id", "")): str(row.get("text_key", "")) for row in got}
            if len(got) != 100 or len(keyed) != 100 or keyed != val_keys[doc]:
                raise ValueError("Frozen program-reference predictions do not exactly match approved val IDs/text_keys")
            predictions_by_method[method][doc] = got
        baseline = _read_baselines_after_barrier(doc, val_by_doc[doc])
        baseline_by_doc[doc] = baseline
        for method, got in baseline.items():
            predictions_by_method[method][doc] = got

    cov_denominators, cov_audit = _derive_p1_cov_denominators(
        {doc: {method: baseline_by_doc[doc][method]
               for method in ("zero_shot_llm", "knn_k10", "case_rag_k5", "expel")}
         for doc in DOCTORS}, normalizer,
    )
    case_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {method: {} for method in predictions_by_method}
    for method in predictions_by_method:
        for doc in DOCTORS:
            case_metrics[method][doc] = _case_metrics_for(
                predictions_by_method[method][doc], val_by_doc[doc], train_by_doc[doc],
                normalizer, cov_denominators[doc],
            )
    macro_summary = {method: _group_mean(per_doc) for method, per_doc in case_metrics.items()}
    # Keep the four audited baseline cells bit-for-bit equal to the published P1 CSV
    # after the exact integer-set/denominator check (avoids binary summation-order drift).
    for method in ("zero_shot_llm", "knn_k10", "case_rag_k5", "expel"):
        for doc in DOCTORS:
            value = float(cov_audit["by_doctor"][doc]["methods"][method]["p1_per_doctor_reference"])
            for row in case_metrics[method][doc]:
                row["cov@5"] = value
        macro_summary[method]["cov@5"] = float(
            cov_audit["p1_macro_reference_matches"][method]["p1_macro_reference"]
        )
    comparisons = _comparison_tables(case_metrics)

    judge_by_arm: dict[str, dict[str, dict[str, dict[str, Any]]]] = {arm: {} for arm in ARM_NAMES}
    judge_summary: dict[str, dict[str, dict[str, Any]]] = {}
    judge_summary_pooled: dict[str, dict[str, dict[str, Any]]] = {}
    judge_summary_by_doc: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    judge_missing: dict[str, dict[str, int]] = {}
    judge_missing_by_doc: dict[str, dict[str, dict[str, int]]] = {}
    judge_case_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {}
    correlations: dict[str, Any] = {}
    correlations_by_doc: dict[str, dict[str, Any]] = {}
    judge_names = tuple(ARM_NAMES)
    judge_hashes_before: dict[str, str] = {}
    for doc in DOCTORS:
        for arm in judge_names:
            rel = f"judge/{doc}_{arm}.json"
            path = run_dir / rel
            payload = json.loads(path.read_text(encoding="utf-8"))
            per_case = payload.get("per_case", {})
            expected_ids = {str(row["case_id"]) for row in val_by_doc[doc]}
            if len(per_case) != 100 or set(map(str, per_case)) != expected_ids:
                raise ValueError("Frozen Judge output does not exactly cover its doctor val100 IDs")
            judge_by_arm[arm][doc] = per_case
            judge_hashes_before[rel] = _sha_file(path)

    for arm in judge_names:
        pooled, _pooled_missing = _judge_summary(judge_by_arm[arm], val_by_doc)
        equal, missing, by_doc, missing_by_doc = _judge_equal_doctor_summary(judge_by_arm[arm], val_by_doc)
        judge_summary[arm] = equal
        judge_summary_pooled[arm] = pooled
        judge_summary_by_doc[arm] = by_doc
        judge_missing[arm] = missing
        judge_missing_by_doc[arm] = missing_by_doc
        rows_doc = {
            doc: _judge_rows_by_arm(
                doc, judge_by_arm[arm][doc], predictions_by_method[arm][doc], val_by_doc[doc],
            ) for doc in DOCTORS
        }
        judge_case_metrics[arm] = rows_doc
        correlations[arm] = _correlation(rows_doc)
        correlations_by_doc[arm] = {
            doc: _correlation({doc: rows_doc[doc]}) for doc in DOCTORS
        }

    judge_pairs = (
        ("archskill_puretext_llmrouter", "archskill_nocontrast_puretext"),
        ("archskill_centroid_purellm", "archskill_puretext_llmrouter"),
        ("archskill_anchored_llm", "archskill_centroid_purellm"),
        ("archskill_cardrag_llm", "archskill_centroid_purellm"),
    )
    judge_comparisons = _internal_paired_tests(
        judge_case_metrics, judge_pairs,
        ("syndrome_score", "syndrome_equiv", "treatment_score", "treatment_equiv"),
        pair_key="case_id",
    )
    baseline_judges = {doc: _load_baseline_judge(doc) for doc in DOCTORS}
    baseline_coverage = {name: sum(name in baseline_judges[doc] for doc in DOCTORS) for name in BASELINE_FILES}
    baseline_judge_summary: dict[str, Any] = {}
    baseline_judge_missing: dict[str, Any] = {}
    for name in BASELINE_FILES:
        per_doc = {doc: baseline_judges[doc].get(name, {}).get("per_case", {}) for doc in DOCTORS}
        if any(per_doc.values()):
            summary, missing, _by_doc, _missing_by_doc = _judge_equal_doctor_summary(per_doc, val_by_doc)
            baseline_judge_summary[name] = summary
            baseline_judge_missing[name] = missing

    route_hits_macro: dict[str, dict[str, float]] = {}
    frozen_route_hits = meta.get("route_hits", {})
    route_arms = ("archskill_puretext_llmrouter", "archskill_nocontrast_puretext", "archskill_centroid_purellm")
    for arm in route_arms:
        route_hits_macro[arm] = {
            metric: float(np.mean([frozen_route_hits[doc][arm][metric] for doc in DOCTORS]))
            for metric in ("top1", "top2")
        }

    books: dict[str, dict[str, list[dict[str, Any]]]] = {doc: {} for doc in DOCTORS}
    book_tokens_by_doctor: dict[str, dict[str, int]] = {doc: {} for doc in DOCTORS}
    for doc in DOCTORS:
        for mode in ("contrast", "nocontrast"):
            path = run_dir / "skillbooks" / f"{doc}_{mode}.json"
            item = json.loads(path.read_text(encoding="utf-8"))
            books[doc][mode] = list(item["cards"])
            book_tokens_by_doctor[doc][mode] = int(item.get("skillbook_tokens", 0))
    book_tokens = {mode: sum(book_tokens_by_doctor[doc][mode] for doc in DOCTORS)
                   for mode in ("contrast", "nocontrast")}

    prompt_by_doctor: dict[str, dict[str, dict[str, Any]]] = {doc: {} for doc in DOCTORS}
    prompt_values_by_arm: dict[str, list[int]] = {arm: [] for arm in ARM_NAMES}
    for doc in DOCTORS:
        for arm in ARM_NAMES:
            values = [int(row.get("route_prompt_tokens", 0) or 0) + int(row.get("prompt_tokens", 0) or 0)
                      for row in predictions_by_method[arm][doc]]
            prompt_values_by_arm[arm].extend(values)
            prompt_by_doctor[doc][arm] = {
                "mean": float(np.mean(values)) if values else 0.0,
                "max": int(max(values)) if values else 0,
                "n": len(values),
            }
    prompt_by_arm = {
        arm: {"mean": float(np.mean(values)) if values else 0.0,
              "max": int(max(values)) if values else 0, "n": len(values)}
        for arm, values in prompt_values_by_arm.items()
    }

    stage_b_ledger: dict[str, Any] = {}
    for doc in DOCTORS:
        for mode in ("contrast", "nocontrast"):
            path = run_dir / "skillbooks" / f"{doc}_{mode}.json"
            item = json.loads(path.read_text(encoding="utf-8"))
            generation = item.get("generation_audit", {})
            expected = int(item.get("card_count", len(item.get("cards", []))))
            generated = int(generation.get("ok", 0))
            stage_b_ledger[f"{doc}:{mode}"] = {
                "expected_cards": expected, "generated_ok": generated,
                "missing_or_failed": max(0, expected - generated),
            }
    stage_c_ledger: dict[str, Any] = {}
    for arm in ARM_NAMES:
        per_doc: dict[str, Any] = {}
        valid_total = 0
        for doc in DOCTORS:
            preds = predictions_by_method[arm][doc]
            valid = sum(bool(row.get("ok")) for row in preds)
            valid_total += valid
            per_doc[doc] = {"expected": 100, "valid": valid, "missing_or_failed": 100 - valid}
        stage_c_ledger[arm] = {"expected": 300, "valid": valid_total, "missing_or_failed": 300 - valid_total,
                               "by_doctor": per_doc}
    stage_d_ledger = {
        arm: {
            "expected_field_checks": 600,
            "syndrome_valid": int(judge_summary[arm]["syndrome_score"]["n"]),
            "syndrome_missing": 300 - int(judge_summary[arm]["syndrome_score"]["n"]),
            "treatment_valid": int(judge_summary[arm]["treatment_score"]["n"]),
            "treatment_missing": 300 - int(judge_summary[arm]["treatment_score"]["n"]),
            "valid_total": int(judge_summary[arm]["syndrome_score"]["n"])
                           + int(judge_summary[arm]["treatment_score"]["n"]),
            "missing_total": 600 - int(judge_summary[arm]["syndrome_score"]["n"])
                             - int(judge_summary[arm]["treatment_score"]["n"]),
        } for arm in ARM_NAMES
    }

    telemetry_path = run_dir / "logs" / "request_metadata.jsonl"
    telemetry_sha = _sha_file(telemetry_path)
    gold_sha = _sha_file(STAGE_D_GOLD_INPUT)
    if gold_sha != str(meta.get("stage_d_gold", {}).get("output_sha256", "")):
        raise ValueError("Isolated Stage D label hash differs from the frozen Stage D record")
    report_meta = {
        **meta,
        "macro_summary": macro_summary,
        "doctor_metrics": case_metrics,
        "comparisons": comparisons,
        "p1_cov_reference_audit": cov_audit,
        "judge_summary": judge_summary,
        "judge_summary_pooled": judge_summary_pooled,
        "judge_summary_by_doc": judge_summary_by_doc,
        "judge_missing": judge_missing,
        "judge_missing_by_doc": judge_missing_by_doc,
        "judge_case_metrics": judge_case_metrics,
        "judge_comparisons": judge_comparisons,
        "correlations": correlations,
        "baseline_judge_doctor_coverage": baseline_coverage,
        "baseline_judge_summary": baseline_judge_summary,
        "baseline_judge_missing": baseline_judge_missing,
        "per_doctor_correlations": correlations_by_doc,
        "route_hits_macro": route_hits_macro,
        "book_tokens": book_tokens,
        "book_tokens_by_doctor": book_tokens_by_doctor,
        "prompt_tokens_by_doctor_by_arm": prompt_by_doctor,
        "anchor_drift": {**meta.get("anchor_drift", {}), "prompt_tokens_by_arm": prompt_by_arm},
        "completion_ledger": {"stage_b_by_doctor_mode": stage_b_ledger,
                               "stage_c_by_arm": stage_c_ledger,
                               "stage_d_by_arm": stage_d_ledger},
        "metric_definitions": {
            **meta.get("metric_definitions", {}),
            "cov@5": "P1 set-level unique normalized herbs across successful Top-5 predictions / P1 per-doctor active_vocab_size; equal mean over doctors",
            "judge_validity": "equivalence and score use the same valid-field mask; empty_gold, empty_pred and failed Judge outputs are missing",
            "judge_pairing": "paired by common valid case_id within doctor; bootstrap doctor-stratified and macro mean equally weights doctors",
        },
        "offline_recompute": {
            "mode": "frozen_read_only_recompute",
            "api_calls": 0,
            "network": False,
            "credentials_read": False,
            "prediction_skillbook_judge_telemetry_label_inputs_modified": False,
            "p1_input_sha256": p1_sha,
            "p1_cov_macro_csv_sha256": _sha_file(REPORT_MACRO),
            "p1_cov_doctor_csv_sha256": _sha_file(REPORT_DOCTOR),
            "isolated_stage_d_label_sha256": gold_sha,
            "request_metadata_sha256_before_after": telemetry_sha,
            "judge_hashes_unchanged": True,
            "frozen_stage_a_c_lock_unchanged": current_lock == saved_lock,
        },
    }
    _write_json(analysis_path, report_meta)
    report_path = ROOT / "reports" / "p3_archskill_v6_llm_report.md"
    _write_report(report_path, report_meta,
                  {doc: {"contrast": books[doc]["contrast"]} for doc in DOCTORS},
                  {"p1_sha256": p1_sha, "stage_d_gold": report_meta.get("stage_d_gold", {}),
                   "empty_gold_preflight": report_meta.get("empty_gold_preflight", {}),
                   "stage_d_complete": json.loads((run_dir / "audit" / "stage_d_complete.json").read_text(encoding="utf-8"))})

    if _stage_d_input_lock(run_dir) != saved_lock:
        raise ValueError("Frozen Stage A-C hashes changed during offline recompute")
    if _sha_file(telemetry_path) != telemetry_sha or _sha_file(STAGE_D_GOLD_INPUT) != gold_sha:
        raise ValueError("Offline recompute changed request telemetry or the isolated Stage D label file")
    for rel, digest in judge_hashes_before.items():
        if _sha_file(run_dir / rel) != digest:
            raise ValueError("Offline recompute changed a frozen Judge file")
    print("[offline-recompute] corrected summaries and report from frozen data only; zero network calls")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the isolated ArchSkill v6 A-D experiment")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="run all A-D phases with the deterministic offline handler")
    mode.add_argument("--real", action="store_true", help="run the authorized real dual-endpoint experiment")
    mode.add_argument("--stage-d-only", action="store_true", help="run only Stage D against frozen verified real predictions")
    mode.add_argument("--offline-recompute", action="store_true", help="recompute v6 statistics/report from frozen outputs without clients")
    parser.add_argument("--resume", action="store_true", help="reuse durable checkpoints and endpoint-aware caches")
    args = parser.parse_args()
    if args.stage_d_only:
        return _run_stage_d_only()
    if args.offline_recompute:
        return _offline_recompute()
    if not args.mock and not args.real:
        args.real = True
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())

