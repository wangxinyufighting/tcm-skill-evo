from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import traceback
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
    extract_prose,
    extract_strings,
    filter_card_response,
    llm_json_with_retry,
    normalize_prediction,
    parse_router_selection,
    project_training_cases,
    project_validation_inputs,
    render_card_markdown,
    render_catalog_markdown,
    render_skillbook_markdown,
    run_mock_pipeline,
    verify_prediction_barrier,
    write_prediction_barrier,
)
from rskill.baselines import estimate_tokens


ROOT = Path(__file__).resolve().parents[1]
P1_INPUT = ROOT / "data/gancao_emr_rskill/p1_3doc_train_val.jsonl"
EXPECTED_P1_SHA = "3b8260bf24891b2fac38dede7867f4d6b6ac183dfe73d40ca1170440cca57129"
EXPECTED_GOLD_SHA = "3caaae794c601a32ecae4860f0b8f0790feb4b3105671dd6582c34da3abe3962"
STAGE_D_GOLD_INPUT = ROOT / "data/gancao_emr_rskill/p1_3doc_val_rationale_gold.jsonl"
DOCTORS = ("108635", "124126", "182")
EXPECTED_SNAPSHOT_PREFIX = {"108635": "cc247e9dd248c55f", "124126": "f7ebdf4ea70aff2b", "182": "335521b6bd491a12"}
PRED_ROOT = ROOT / "runs/p1_full/preds"
D0_ROOT = ROOT / "runs/p1_full/d0_drafts"
V5_ROOT = ROOT / "runs/archskill_v5_bound"
JUDGE_ROOT = ROOT / "runs/p1_full/judge"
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
                    sample = f"archskill_v6_1:{doc}:{arm}:{case_id}:{suffix}"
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


def _stage_d_input_lock(run_dir: Path, *, allow_relock: bool = False) -> dict[str, Any]:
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
            for suffix in ("json", "md"):
                rel = f"skillbooks/{doc}_{mode}.{suffix}"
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
            if not allow_relock:
                raise ValueError("Frozen Stage A-C hashes changed after the Stage D lock")
            prior_path = run_dir / "audit" / "stage_d_input_lock_prior.json"
            if not prior_path.exists():
                _write_json(prior_path, prior)
            prior_prediction_files = prior.get("prediction_files", {})
            current_prediction_files = lock.get("prediction_files", {})
            changed_prediction_files = sorted(
                rel for rel in set(prior_prediction_files) | set(current_prediction_files)
                if prior_prediction_files.get(rel) != current_prediction_files.get(rel)
            )
            _write_json(run_dir / "audit" / "stage_d_input_lock_revision.json", {
                "protocol": "archskill-v6.1-stage-d-input-lock-revision-v1",
                "previous_lock_sha256": hashlib.sha256(
                    json.dumps(prior, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "current_lock_sha256": hashlib.sha256(
                    json.dumps(lock, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "changed_prediction_files": changed_prediction_files,
                "analysis_was_finalized": False,
                "current_prediction_barrier_verified": True,
                "current_lock_precedes_new_stage_d_read": True,
            })
            _write_json(lock_path, lock)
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


def _load_or_extract_stage_d_gold(
    p1_rows: Sequence[Mapping[str, Any]],
    run_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read the exact approved Stage D file after the caller verified Stage C."""
    barrier = verify_prediction_barrier(run_dir, expected_per_arm=100)
    if not barrier.get("barrier_complete") or len(barrier.get("files", {})) != 15:
        raise ValueError("Stage D gold cannot be read before the complete 15-file prediction barrier")
    val_by_id = {str(row["case_id"]): str(row["doctor_id"]) for row in p1_rows if row["split"] == "val"}
    train_ids = {str(row["case_id"]) for row in p1_rows if row["split"] == "train"}
    gold_path = STAGE_D_GOLD_INPUT
    if not gold_path.is_file() or _sha_file(gold_path) != EXPECTED_GOLD_SHA:
        raise ValueError("approved Stage D gold file is missing or has a SHA-256 mismatch")
    rows = _read_jsonl(gold_path)
    per_doc = _validate_stage_d_gold_rows(rows, val_by_id, train_ids)
    audit = {
        "protocol": "archskill-v6.1-stage-d-rationale-gold-v1",
        "source_path": str(gold_path.relative_to(ROOT)),
        "source_sha256": EXPECTED_GOLD_SHA,
        "rows": len(rows),
        "rows_by_doctor": per_doc,
        "fields_per_row": ["case_id", "doctor_id", "syndrome", "treatment"],
        "validation_ids_exact": True,
        "train_intersection": 0,
        "prediction_barrier_verified_before_read": True,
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
        if task.startswith("archskill_v6_1_stage_b_"):
            m = re.search(r'"card_id"\s*:\s*"(C\d{2})"', content)
            card_id = m.group(1) if m else "C01"
            return {
                "card_id": card_id, "title": "咳嗽胸闷舌红证候", "routing_summary": "咳嗽遇冷加重，胸闷气短，夜间睡眠欠安，舌尖偏红，脉象偏弱，兼见痰量变化。",
                "indications": ["咳嗽遇冷加重", "胸闷气短", "夜间睡眠欠安"],
                "differential_boundaries": ["舌尖偏红且夜间睡眠不安时优先", "痰黄黏稠并口渴明显时转向他卡"],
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


def _run_mock_synthetic(out_dir: Path | None = None) -> dict[str, Any]:
    """Run the complete offline protocol from synthetic train and val rows only."""
    root = out_dir or ROOT / "runs/archskill_v6_1_llm/mock"
    root.mkdir(parents=True, exist_ok=True)
    raw: list[dict[str, Any]] = []
    d0: list[dict[str, Any]] = []
    patterns = (
        ("咳嗽气短，遇冷加重，舌淡苔白，脉细弱。", ["党参", "白术", "陈皮"]),
        ("咽痛口渴，痰黄黏稠，舌红苔黄，脉数。", ["黄芩", "桔梗", "连翘"]),
        ("胸闷痰多，纳差便溏，舌苔白腻，脉滑。", ["半夏", "茯苓", "厚朴"]),
    )
    for i in range(36):
        text, herbs = patterns[i % len(patterns)]
        cid = f"mock-train-{i:03d}"
        raw.append({"case_id": cid, "text_key": f"mock-train-key-{i:03d}", "text": text,
                    "gold_herbs": herbs, "disease": ["合成隐藏疾病"], "syndrome": ["合成隐藏证候"],
                    "treatment": ["合成隐藏治法"], "formula": ["合成隐藏方名"], "think": "合成隐藏推理"})
        d0.append({"case_id": cid, "herbs": [*herbs, "错误合成药"]})
    val = [
        {"case_id": "mock-val-001", "text_key": "mock-val-key-001", "text": "咳嗽遇冷加重，舌淡苔白。",
         "gold_herbs": ["党参", "白术"], "syndrome": ["合成肺脾气虚"], "treatment": ["合成益气健脾"]},
        {"case_id": "mock-val-002", "text_key": "mock-val-key-002", "text": "口渴咽痛，痰黄黏稠，舌红。",
         "gold_herbs": ["黄芩", "桔梗"], "syndrome": ["合成痰热"], "treatment": ["合成清热化痰"]},
        {"case_id": "mock-val-003", "text_key": "mock-val-key-003", "text": "胸闷痰多，纳差便溏，舌苔白腻。",
         "gold_herbs": ["半夏", "茯苓"], "syndrome": ["合成痰湿"], "treatment": ["合成燥湿化痰"]},
    ]
    llm, ledger, endpoint_meta = _make_client(root, mock=True)
    try:
        result = run_mock_pipeline(raw, d0, val, llm=llm, out_dir=root, requested_c=3)
        result.update({"mode": "mock", "endpoint": endpoint_meta, "ledger": ledger.summary(),
                       "training_rows": len(raw), "validation_rows": len(val),
                       "reads_real_dataset": False, "reads_real_gold": False, "network_calls": 0})
        _write_json(root / "mock_run_summary.json", result)
        lines = ["# ArchSkill v6.1 synthetic mock smoke run", "",
                 f"A–D 完成；合成验证病例 {len(val)}，五臂预测 {result['scored_cases']} 条。",
                 "未读取真实训练、验证或 rationale-gold 文件，未发送网络请求。", ""]
        (root / "mock_report.md").write_text("\n".join(lines), encoding="utf-8")
        return result
    finally:
        for client in getattr(llm, "clients", [llm]):
            close = getattr(client, "close", None)
            if callable(close):
                close()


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


def _request(llm: Any, task: str, sample_id: str, prompt: str, compact: str, max_tokens: int, *,
             retry_max_tokens: int | None = None, response_validator: Any | None = None) -> Any:
    return llm_json_with_retry(llm, prompt, task=task, sample_id=sample_id, max_tokens=max_tokens,
                               compact_prompt=compact, retry_max_tokens=retry_max_tokens,
                               response_validator=response_validator)


def _durable_cardbook(run_dir: Path, doc: str, mode: str, book: dict[str, Any]) -> None:
    path = run_dir / "skillbooks" / f"{doc}_{mode}.json"
    _write_json(path, book)
    markdown_path = run_dir / "skillbooks" / f"{doc}_{mode}.md"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    temp = markdown_path.with_name(markdown_path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(render_skillbook_markdown(book["cards"]))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, markdown_path)


def _card_schema_errors(card_id: str, payload: Any, card: Mapping[str, Any] | None = None) -> list[str]:
    if not isinstance(payload, Mapping):
        return ["response_not_object"]
    errors = []
    if str(payload.get("card_id", "")) != card_id:
        errors.append("card_id_mismatch")
    title = str(extract_prose(payload.get("title")) or "")
    if not 6 <= len(title) <= 20:
        errors.append("title_length")
    summary = str(extract_prose(payload.get("routing_summary")) or "")
    if not 35 <= len(summary) <= 70:
        errors.append("routing_summary_length")
    herb_names = set()
    if card is not None:
        herb_names = {str(item.get("herb", "")) for item in
                      [*card.get("core_backbone", []), *card.get("frequent_adjuncts", []), *card.get("textbook_traps", [])]
                      if isinstance(item, Mapping) and item.get("herb")}
    observable_text = "".join([summary, *[str(x) for x in (payload.get("differential_boundaries") or [])
                                                   if isinstance(x, str)]])
    if any(name and name in observable_text for name in herb_names):
        errors.append("observable_text_contains_herb")
    if re.search(r"(?:频率|出现率|药频|P\s*[=<>])", observable_text):
        errors.append("differential_uses_frequency")
    for key, minimum, maximum in (("indications", 3, 5), ("differential_boundaries", 2, 3),
                                  ("abduced_syndrome", 1, 3), ("abduced_treatment", 2, 4),
                                  ("conditional_modifications", 2, 4)):
        value = payload.get(key)
        if not isinstance(value, list) or not minimum <= len(value) <= maximum:
            errors.append(f"{key}_count")
    rationale = str(extract_prose(payload.get("formula_rationale")) or "")
    if len(rationale) > 220:
        errors.append("formula_rationale_length")
    roles = payload.get("core_herbs_with_roles")
    if not isinstance(roles, list) or any(not isinstance(item, Mapping) or
                                           not {"name", "role", "function"}.issubset(item) for item in roles):
        errors.append("core_herbs_with_roles_type")
    traps = payload.get("textbook_traps")
    if not isinstance(traps, list) or any(not isinstance(item, Mapping) or set(item) != {"herb", "reason"}
                                          or not isinstance(item.get("herb"), str)
                                          or not isinstance(item.get("reason"), str) or not item["reason"].strip()
                                          for item in traps):
        errors.append("textbook_traps_type")
    mods = payload.get("conditional_modifications")
    if isinstance(mods, list) and any(not isinstance(item, Mapping) or
                                      not {"trigger", "action", "herbs", "reason"}.issubset(item) or
                                      not isinstance(item.get("reason"), str) or not item["reason"].strip()
                                      for item in mods):
        errors.append("conditional_modifications_schema")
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
            compact = build_stage_b_prompt(card, contrast=contrast, compact=True)
            task = f"archskill_v6_1_stage_b_{mode}"
            sid = f"archskill_v6_1:{doc}:{mode}:{card_id}"
            prompt_hash = _prompt_hash({"prompt": prompt, "model": "deepseek-v4.1-flash", "mode": mode})
            checkpoint = partial_dir / f"{card_id}.json"
            saved = _load_checkpoint(checkpoint, prompt_hash)
            if saved is not None and bool(saved.get("card", {}).get("generation_ok")):
                frozen_card = dict(saved["card"])
                frozen_card["_markdown"] = render_card_markdown(frozen_card)
                return card_id, frozen_card
            response = _request(llm, task, sid, prompt, compact, 2048, retry_max_tokens=3072,
                                response_validator=lambda value: not _card_schema_errors(card_id, value, card))
            payload = getattr(response, "data", None)
            generated, counts = filter_card_response(card, payload if isinstance(payload, Mapping) else {}, contrast=contrast)
            schema_errors = _card_schema_errors(card_id, payload, card)
            source_texts = [str(item["text"]) for item in card.get("examples", [])]
            serialized = json.dumps({"filtered": generated, "raw": payload}, ensure_ascii=False)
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
                if isinstance(payload, Mapping):
                    generated["raw_model_response"] = dict(payload)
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
            generated["_markdown"] = render_card_markdown(generated)
            _write_json(checkpoint, {"prompt_hash": prompt_hash, "complete": bool(generated.get("generation_ok")),
                                     "attempt_finished": True, "card": generated})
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
                 "input_items": sum(int(c.get("filter_counts", {}).get("input_items", 0)) for c in ordered),
                 "filtered_items": sum(int(c.get("filter_counts", {}).get("filtered_items", 0)) for c in ordered),
                 "kept_items": sum(int(c.get("filter_counts", {}).get("kept_items", 0)) for c in ordered),
                 "conditional_input": sum(int(c.get("filter_counts", {}).get("conditional_input", 0)) for c in ordered),
                 "conditional_kept": sum(int(c.get("filter_counts", {}).get("conditional_kept", 0)) for c in ordered),
                 "conditional_reason_nonempty": sum(int(c.get("filter_counts", {}).get("conditional_reason_nonempty", 0)) for c in ordered)}
        audit["retention_rate"] = audit["kept_items"] / float(max(1, audit["input_items"]))
        audit["reason_nonempty_rate"] = audit["conditional_reason_nonempty"] / float(max(1, audit["conditional_kept"]))
        audits.append({"doctor_id": doc, "mode": mode, **audit})
        markdown = render_skillbook_markdown(ordered)
        directory = render_catalog_markdown(ordered)
        structured_json_tokens = estimate_tokens(json.dumps(ordered, ensure_ascii=False, separators=(",", ":")))
        per_card_tokens = {str(card["card_id"]): estimate_tokens(render_card_markdown(card)) for card in ordered}
        top2_tokens = [estimate_tokens(render_card_markdown(ordered[i]) + "\n\n" + render_card_markdown(ordered[j]))
                       for i in range(len(ordered)) for j in range(i + 1, len(ordered))]
        layout = {"skillbook_tokens": estimate_tokens(markdown), "structured_json_tokens": structured_json_tokens,
                  "markdown_to_json_token_ratio": estimate_tokens(markdown) / float(max(1, structured_json_tokens)),
                  "directory_tokens": estimate_tokens(directory),
                  "card_tokens": per_card_tokens, "card_mean_tokens": float(np.mean(list(per_card_tokens.values()))) if per_card_tokens else 0.0,
                  "card_min_tokens": min(per_card_tokens.values(), default=0), "card_max_tokens": max(per_card_tokens.values(), default=0),
                  "card_over_450": sum(value > 450 for value in per_card_tokens.values()),
                  "top2_pair_mean_tokens": float(np.mean(top2_tokens)) if top2_tokens else 0.0,
                  "top2_pair_min_tokens": min(top2_tokens, default=0), "top2_pair_max_tokens": max(top2_tokens, default=0),
                  "top2_pairs_over_1000": sum(value > 1000 for value in top2_tokens)}
        audit["layout"] = layout
        audits[-1]["layout"] = layout
        card_tokens = layout["skillbook_tokens"]
        _durable_cardbook(run_dir, doc, mode, {
            "protocol": "archskill-v6.1", "doctor_id": doc, "mode": mode,
            "selection": {"route": "router_centroid", "requested_C": 30, "top_k": 2, "w_d0": 0.25},
            "card_count": len(ordered), "skillbook_tokens": card_tokens, "cards": ordered,
            "generation_audit": audit, "layout_audit": layout,
        })
    return books, audits


def _audit_pre_stage_c_books(
    train_by_doc: Mapping[str, Sequence[TrainingCase]],
    books_by_doc: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    run_dir: Path,
) -> dict[str, Any]:
    """Check Markdown identity, observable-only routing, and training-text isolation before C."""
    by_book: dict[str, Any] = {}
    for doc in DOCTORS:
        source_texts = [case.text for case in train_by_doc[doc]]
        source_ids = [case.case_id for case in train_by_doc[doc]]
        vocab = {herb for case in train_by_doc[doc] for herb in case.herbs}
        for mode in ("contrast", "nocontrast"):
            cards = list(books_by_doc[doc][mode])
            markdown = render_skillbook_markdown(cards)
            catalog = render_catalog_markdown(cards)
            md_path = run_dir / "skillbooks" / f"{doc}_{mode}.md"
            json_path = run_dir / "skillbooks" / f"{doc}_{mode}.json"
            disk_markdown = md_path.read_text(encoding="utf-8")
            disk_json = json_path.read_text(encoding="utf-8")
            if disk_markdown != markdown:
                raise ValueError(f"Stage B Markdown differs from the view reserved for Stage C: {doc}/{mode}")
            if any(case_id in disk_markdown or case_id in disk_json for case_id in source_ids):
                raise ValueError(f"A training case ID leaked into the Stage B skillbook: {doc}/{mode}")
            if any(text and (text in disk_markdown or text in disk_json) for text in source_texts):
                raise ValueError(f"Raw training case text leaked into the Stage B skillbook: {doc}/{mode}")
            if _has_source_echo(disk_json, source_texts) or _has_source_echo(disk_markdown, source_texts):
                raise ValueError(f"Training text span leaked into the Stage B skillbook: {doc}/{mode}")
            if any(herb and herb in catalog for herb in vocab):
                raise ValueError(f"A herb name leaked into the observable-only Stage C directory: {doc}/{mode}")
            if mode == "nocontrast":
                forbidden = ("rival_card_id", "rival_cluster", "rival_cosine", "competitive_herb_differences",
                             "hard_negative_examples", "contrastive_feature_enrichment")
                if any(key in disk_json or key in disk_markdown for key in forbidden):
                    raise ValueError(f"Cross-cluster evidence leaked into NoContrast: {doc}")
            by_book[f"{doc}:{mode}"] = {
                "card_count": len(cards), "markdown_sha256": _sha_file(md_path),
                "json_sha256": _sha_file(json_path), "directory_tokens": estimate_tokens(catalog),
                "skillbook_tokens": estimate_tokens(markdown), "raw_case_text_leaks": 0,
                "training_case_id_leaks": 0, "observable_directory_herb_leaks": 0,
                "nocontrast_competitor_fields": 0 if mode == "nocontrast" else None,
                "stage_c_view_matches_export": True,
            }
    audit = {"protocol": "archskill-v6.1-pre-stage-c-skillbook-audit-v1", "before_stage_c": True,
             "training_only_review": True, "books": by_book,
             "leakage_checks_passed": True, "markdown_files_reused_by_stage_c": True}
    _write_json(run_dir / "audit" / "pre_stage_c_skillbook_audit.json", audit)
    return audit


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
        route_meta: dict[str, Any] = {"prompt_tokens": 0, "completion_tokens": 0,
                                      "prompt_estimated_tokens": 0, "cached": False, "endpoint_id": ""}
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
                route_attempt = 1
                if route_path.is_file():
                    try:
                        route_attempt = int(json.loads(route_path.read_text(encoding="utf-8")).get("attempt_count", 0)) + 1
                    except (OSError, ValueError, TypeError):
                        route_attempt = 1
                valid_card_ids = {str(c["card_id"]) for c in catalog}
                response = _request(
                    llm, f"{arm}_router", f"archskill_v6_1:{doc}:{arm}:{val.case_id}:route:run{route_attempt}", router_prompt,
                    build_router_retry_prompt(val.text, catalog), 512, retry_max_tokens=1536,
                    response_validator=lambda value: len(parse_router_selection(value, valid_card_ids)[0]) == 2,
                )
                selected, reason = parse_router_selection(
                    getattr(response, "data", None) if bool(getattr(response, "ok", False)) else None,
                    valid_card_ids
                )
                route_saved = {
                    "prompt_hash": router_hash, "complete": len(selected) == 2, "attempt_count": route_attempt,
                    "selected_ids": selected, "reason": reason,
                    "prompt_tokens": int((getattr(response, "usage", None) or {}).get("prompt_tokens", 0) or 0),
                    "completion_tokens": int((getattr(response, "usage", None) or {}).get("completion_tokens", 0) or 0),
                    "prompt_estimated_tokens": estimate_tokens(router_prompt),
                    "cached": bool(getattr(response, "cached", False)),
                    "endpoint_id": str(getattr(response, "endpoint_id", "mock" if mock else "")),
                }
                _write_json(route_path, route_saved)
            selected_ids = list(route_saved.get("selected_ids", []))
            route_reason = deidentify_text(str(route_saved.get("reason", "")))
            route_meta = {"prompt_tokens": int(route_saved.get("prompt_tokens", 0)),
                          "completion_tokens": int(route_saved.get("completion_tokens", 0)),
                          "prompt_estimated_tokens": int(route_saved.get("prompt_estimated_tokens", estimate_tokens(router_prompt))),
                          "cached": bool(route_saved.get("cached", False)),
                          "endpoint_id": str(route_saved.get("endpoint_id", ""))}
            if len(selected_ids) != 2:
                return {"case_id": val.case_id, "text_key": val.text_key, "herbs": [], "syndrome": [],
                        "treatment": [], "formula": "", "reasoning": "", "ok": False,
                        "error": "pure_text_router_failed", "selected_card_ids": [], "route_reason": route_reason,
                        "route_weights": [],
                        "route_prompt_tokens": route_meta["prompt_tokens"],
                        "route_prompt_estimated_tokens": route_meta["prompt_estimated_tokens"],
                        "prompt_estimated_tokens": route_meta["prompt_estimated_tokens"],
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
        synthesis_estimated_tokens = estimate_tokens(prompt)
        digest = _prompt_hash({"prompt": prompt, "model": "deepseek-v4.1-flash", "arm": arm,
                               "doctor": doc, "case_id": val.case_id})
        saved = _load_checkpoint(path, digest)
        if saved is not None:
            return saved["prediction"]
        attempt = 1
        if path.is_file():
            try:
                attempt = int(json.loads(path.read_text(encoding="utf-8")).get("attempt_count", 0)) + 1
            except (OSError, ValueError, TypeError):
                attempt = 1
        def valid_prediction(value: Any) -> bool:
            if not isinstance(value, Mapping) or not {"syndrome", "treatment", "formula", "herbs", "reasoning"}.issubset(value):
                return False
            if not isinstance(value.get("herbs"), list) or not 12 <= len(value["herbs"]) <= 18 or \
                    any(not isinstance(item, str) or not item.strip() for item in value["herbs"]):
                return False
            if not isinstance(value.get("syndrome"), (str, list)) or not isinstance(value.get("treatment"), (str, list)):
                return False
            if not isinstance(value.get("formula"), str) or not isinstance(value.get("reasoning"), str):
                return False
            return bool(normalize_prediction(value, normalizer)["ok"])
        response = _request(
            llm, arm, f"archskill_v6_1:{doc}:{arm}:{val.case_id}:synthesis:run{attempt}", prompt,
            build_stage_c_retry_prompt(arm, val.text, cards, route_order, route_weights,
                                       catalog=catalog, neighbors=neighbor_rows, d_skill=d_skill), 1024,
            retry_max_tokens=1536, response_validator=valid_prediction,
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
            "route_prompt_estimated_tokens": route_meta["prompt_estimated_tokens"],
            "synthesis_prompt_estimated_tokens": synthesis_estimated_tokens,
            "top2_card_estimated_tokens": estimate_tokens("\n\n".join(render_card_markdown(card_by_id[cid]) for cid in selected_ids)),
            "prompt_estimated_tokens": route_meta["prompt_estimated_tokens"] + synthesis_estimated_tokens,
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
        _write_json(path, {"prompt_hash": digest, "complete": bool(payload["ok"]),
                           "attempt_count": attempt, "prediction": prediction})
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


def _prompt_audit(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    actual = [int(row.get("prompt_tokens", 0) or 0) + int(row.get("route_prompt_tokens", 0) or 0) for row in rows]
    estimated = [int(row.get("prompt_estimated_tokens", 0) or 0) for row in rows]
    top2 = [int(row.get("top2_card_estimated_tokens", 0) or 0) for row in rows
            if int(row.get("top2_card_estimated_tokens", 0) or 0) > 0]
    return {"mean": float(np.mean(actual)) if actual else 0.0, "max": max(actual, default=0),
            "estimated_mean": float(np.mean(estimated)) if estimated else 0.0,
            "estimated_max": max(estimated, default=0),
            "selected_card_mean": float(np.mean(top2)) if top2 else 0.0,
            "selected_card_min": min(top2, default=0), "selected_card_max": max(top2, default=0),
            "selected_card_n": len(top2), "n": len(rows)}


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
        prediction_terms_by_field = {field: extract_strings(pred.get(field)) for field in ("syndrome", "treatment")}
        gold_hash = hashlib.sha256(
            json.dumps(gold_terms_by_field, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        prediction_hash = hashlib.sha256(
            json.dumps(prediction_terms_by_field, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (saved.get("text_key") == pred["text_key"] and saved.get("gold_sha256") == gold_hash
                    and saved.get("prediction_sha256") == prediction_hash
                    and saved.get("complete") is True):
                return cid, saved["judge"]
        except (OSError, ValueError, TypeError):
            pass
        # Hidden gold terms are read only after the Stage C disk barrier.
        results = {}
        for field in ("syndrome", "treatment"):
            gold_terms = gold_terms_by_field[field]
            pred_terms = prediction_terms_by_field[field]
            results[field] = judge.judge(f"{doc}:{arm}:{cid}", field, pred_terms, gold_terms)
        payload = {"syndrome": results["syndrome"], "treatment": results["treatment"]}
        _write_json(path, {"complete": True, "text_key": str(pred["text_key"]),
                           "gold_sha256": gold_hash, "prediction_sha256": prediction_hash,
                           "judge": payload})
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


def _train_cov_denominators(train_by_doc: Mapping[str, Sequence[TrainingCase]]) -> tuple[dict[str, int], dict[str, Any]]:
    """Use the requested active vocabulary: unique normalized train500 herb names."""
    denominator = {doc: len({herb for case in rows for herb in case.herbs})
                   for doc, rows in train_by_doc.items()}
    if set(denominator) != set(DOCTORS) or any(value <= 0 for value in denominator.values()):
        raise ValueError("train500 active-vocabulary denominator is incomplete")
    return denominator, {
        "definition": "unique normalized herbs occurring in that doctor's train500; Cov@5 is the unique union of all successful val100 Top-5 herbs divided by this size",
        "denominator_by_doctor": denominator,
        "source": "train500 gold herb projection only",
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
    estimated_prompt_costs: dict[str, list[int]] = {arm: [] for arm in ARM_NAMES}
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
                estimated_prompt_costs[arm].append(int(row.get("prompt_estimated_tokens", 0) or 0))
    return {"by_doctor": by_doc,
            "macro_d_skill_retention": float(np.mean([v["d_skill_retention"] for v in by_doc.values() if v["d_skill_retention"] is not None])) if retention else None,
            "macro_top15_new_herb_drift": float(np.mean([v["top15_new_herb_drift"] for v in by_doc.values() if v["top15_new_herb_drift"] is not None])) if drift else None,
            "prompt_tokens_by_arm": {arm: {"mean": float(np.mean(values)) if values else 0.0,
                                             "max": int(max(values)) if values else 0,
                                             "n": len(values)} for arm, values in prompt_costs.items()},
            "estimated_prompt_tokens_by_arm": {arm: {"mean": float(np.mean(values)) if values else 0.0,
                                                       "max": int(max(values)) if values else 0,
                                                       "n": len(values)} for arm, values in estimated_prompt_costs.items()}}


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
        try:
            number = float(value)
        except (TypeError, ValueError):
            return "NA"
        return "NA" if not math.isfinite(number) else f"{number:.{places}f}"

    macro = result["macro_summary"]
    best_f1 = max(ARM_NAMES, key=lambda arm: float(macro[arm]["f1@15"]))
    best_nc = max(ARM_NAMES, key=lambda arm: float(macro[arm]["nc_f1@15"]))
    best_baseline = max(BASELINE_FILES, key=lambda name: float(macro[name]["f1@15"]))
    stage_d = result.get("stage_d_gold", {})
    cov = result.get("p1_cov_reference_audit", {})
    lines = [
        "# ArchSkill v6.1 full-run report", "",
        "## Executive summary", "",
        f"The highest equal-doctor macro F1@15 is {fmt(macro[best_f1]['f1@15'])} for `{best_f1}`; the highest NC-F1@15 is {fmt(macro[best_nc]['nc_f1@15'])} for `{best_nc}`. The strongest P1 baseline by F1@15 is `{best_baseline}` ({fmt(macro[best_baseline]['f1@15'])}). These are descriptive results; simultaneous protocol and rendering changes do not identify a single causal fix.", "",
        "The report combines card extraction and Markdown audits, five-arm predictions, the post-barrier P1 rationale Judge, prototype routing checks, text_key-paired uncertainty estimates, Holm-adjusted comparisons, and endpoint telemetry.", "",
        "## Protocol and data boundary", "",
        f"Approved P1 train/validation input SHA-256: `{input_meta.get('p1_sha256', result.get('p1_sha256', ''))}`. Doctors 108635, 124126, and 182 each use train500 and fixed val100. Stage A uses training-only OOS evidence with C=30, per-doctor 30/29/30 cluster counts, centroid Top2 and w_d0=0.25. Stage B cards are generated independently for Contrast and NoContrast.", "",
        f"All 1,500 real prediction JSONL files were flushed and fsynced before the identity-set barrier. The barrier checked 15 files, 100 rows per doctor/arm, and identical case_id/text_key sets across arms. Stage D then read `{stage_d.get('source_path', '')}` (SHA-256 `{stage_d.get('source_sha256', '')}`), covering 300 validation identities and the doctor, syndrome, and treatment labels.", "",
        "Stage A/B use only approved train text, herbs, and d0. Pure-text arms route from x plus their own rendered directory and synthesize from x plus the two selected Markdown cards. Contrast uses competitor evidence; NoContrast uses only within-cluster evidence. Stage C receives Markdown card views, not verbose JSON or raw training cases.", "",
        "## Prediction metrics", "",
        "Metrics use fixed val100 per doctor. NC-F1 uses the train500 doctor vocabulary at 40%; the 30% and 50% columns are included as sensitivity checks. Cov@5 is the deduplicated union of all val Top5 herb names divided by that doctor's active normalized train500 vocabulary, then averaged equally across doctors.", "",
        f"Cov@5 denominator vocabulary sizes by doctor: `{json.dumps(cov.get('denominator_by_doctor', {}), ensure_ascii=False)}`.", "",
        "| Arm or baseline | P@5 | F1@15 | NC-F1@15 (40%) | Cov@5 | NC-F1@15 (30%) | NC-F1@15 (50%) |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in macro.items():
        lines.append(f"| {name} | {fmt(values['p@5'], 3)} | {fmt(values['f1@15'], 3)} | {fmt(values['nc_f1@15'], 3)} | {fmt(values['cov@5'], 3)} | {fmt(values['nc_f1@15_30'], 3)} | {fmt(values['nc_f1@15_50'], 3)} |")
    lines += ["", "### Per-doctor metrics", "", "| Arm or baseline | Doctor | P@5 | F1@15 | NC-F1@15 (40%) | Cov@5 | NC-F1@15 (30%) | NC-F1@15 (50%) |", "|---|---|---:|---:|---:|---:|---:|---:"]
    for name in macro:
        for doc in DOCTORS:
            values = _summary(result["doctor_metrics"][name][doc])
            lines.append(f"| {name} | {doc} | {fmt(values['p@5'], 3)} | {fmt(values['f1@15'], 3)} | {fmt(values['nc_f1@15'], 3)} | {fmt(values['cov@5'], 3)} | {fmt(values['nc_f1@15_30'], 3)} | {fmt(values['nc_f1@15_50'], 3)} |")

    lines += ["", "## Post-barrier rationale Judge", "", "Judge-equivalence rate and semantic score are reported separately for syndrome and treatment. The denominators are valid Judge responses; failed and missing responses are listed alongside them. Empty prediction/gold accounting is available in Stage D output metadata.", "",
              f"The label source is pinned by SHA-256 `{stage_d.get('source_sha256', '')}`.", "",
              "| Arm or baseline Judge | Syndrome equivalent | Syndrome score (valid/failed) | Treatment equivalent | Treatment score (valid/failed) |", "|---|---:|---:|---:|---:|"]
    judge_rows = [(arm, result.get("judge_summary", {}).get(arm, {}), result.get("judge_missing", {}).get(arm, {})) for arm in ARM_NAMES]
    judge_rows += [(name + " P1 Judge", value, result.get("baseline_judge_missing", {}).get(name, {}))
                   for name, value in result.get("baseline_judge_summary", {}).items()]
    for name, values, missing in judge_rows:
        if not values:
            continue
        sy, se = values.get("syndrome_equiv", {}), values.get("syndrome_score", {})
        te, ts = values.get("treatment_equiv", {}), values.get("treatment_score", {})
        lines.append(f"| {name} | {fmt(sy.get('mean'), 3)} | {fmt(se.get('mean'), 3)} ({int(se.get('n', 0))}/{int(missing.get('syndrome_failed', 0))}) | {fmt(te.get('mean'), 3)} | {fmt(ts.get('mean'), 3)} ({int(ts.get('n', 0))}/{int(missing.get('treatment_failed', 0))}) |")
    lines += ["", "### Approved P1 baseline Judge export coverage", "", "| Baseline | Doctors with an approved Judge export |", "|---|---:"]
    baseline_coverage = result.get("baseline_judge_doctor_coverage", {})
    for name in BASELINE_FILES:
        lines.append(f"| {name} | {int(baseline_coverage.get(name, 0))}/3 |")
    missing_baseline_judges = [name for name in BASELINE_FILES if int(baseline_coverage.get(name, 0)) < 3]
    if missing_baseline_judges:
        lines += ["", "No approved baseline Judge export was present for: " + ", ".join(missing_baseline_judges) + ". These rows are unavailable for rationale Judge comparisons; no extra baseline Judge calls were made."]
    lines += ["", "### Rationale Judge counts by arm and doctor", "", "| Arm | Doctor | Syndrome valid/failed | Treatment valid/failed |", "|---|---|---:|---:|"]
    for arm in ARM_NAMES:
        for doc in DOCTORS:
            values = result.get("judge_summary_by_doc", {}).get(arm, {}).get(doc, {})
            missing = result.get("judge_missing_by_doc", {}).get(arm, {}).get(doc, {})
            if values:
                lines.append(f"| {arm} | {doc} | {int(values['syndrome_score']['n'])}/{int(missing.get('syndrome_failed', 0))} | {int(values['treatment_score']['n'])}/{int(missing.get('treatment_failed', 0))} |")

    lines += ["", "### Per-case prediction F1 versus rationale Judge", "", "Pearson and Spearman correlations are descriptive associations and do not establish clinical validity.", "",
              "| Arm | Macro Pearson r | Macro Spearman rho | Valid/missing | Doctor | Pearson r | Spearman rho | Valid/missing |", "|---|---:|---:|---:|---|---:|---:|---:"]
    for arm in ARM_NAMES:
        corr = result.get("correlations", {}).get(arm, {})
        for doc in DOCTORS:
            dc = result.get("per_doctor_correlations", {}).get(arm, {}).get(doc, {})
            lines.append(f"| {arm} | {fmt(corr.get('pearson_r'), 3)} | {fmt(corr.get('spearman_rho'), 3)} | {int(corr.get('n', 0))}/{int(corr.get('missing', 0))} | {doc} | {fmt(dc.get('pearson_r'), 3)} | {fmt(dc.get('spearman_rho'), 3)} | {int(dc.get('n', 0))}/{int(dc.get('missing', 0))} |")

    lines += ["", "## Real-y prototype Top1/Top2 hit rates", "", "Prototype routing hits are diagnostic comparisons against train-derived y-IDF prototypes. Program baselines and LLM routing arms are shown separately.", "",
              "| Doctor | Arm | Top1 hit | Top2 hit |", "|---|---|---:|---:"]
    for doc in DOCTORS:
        for arm, values in result.get("route_hits", {}).get(doc, {}).items():
            lines.append(f"| {doc} | {arm} | {fmt(values.get('top1'), 3)} | {fmt(values.get('top2'), 3)} |")
    for arm, values in result.get("route_hits_macro", {}).items():
        lines.append(f"| Equal-doctor macro | {arm} | {fmt(values.get('top1'), 3)} | {fmt(values.get('top2'), 3)} |")
    lines += ["", "## Paired uncertainty and Holm correction", "", "Paired bootstrap resamples text_key within doctor (5,000 replicates, seed 42). The F1 and NC-F1 families each contain 33 unique comparisons: five arms versus six baselines, plus three internal contrasts. CardRAG appears once in each family.", "",
              "| Metric | Left | Right | Equal-doctor difference | 95% CI | p | Holm p | n |", "|---|---|---|---:|---|---:|---:|---:"]
    for metric, values in result.get("comparisons", {}).get("tests", {}).items():
        for row in values:
            lines.append(f"| {metric} | {row['left']} | {row['right']} | {fmt(row.get('diff_macro_equal_doctor'))} | [{fmt(row['ci95'][0])}, {fmt(row['ci95'][1])}] | {fmt(row.get('p_value'))} | {fmt(row.get('p_holm'))} | {row.get('n', 0)} |")
    lines.append("")
    lines += ["### Routing comparisons", "", "| Metric | Left | Right | Equal-doctor difference | 95% CI | p | Holm p | n |", "|---|---|---|---:|---|---:|---:|---:"]
    for metric, values in result.get("route_comparisons", {}).items():
        for row in values:
            lines.append(f"| {metric} | {row['left']} | {row['right']} | {fmt(row.get('diff_macro_equal_doctor'))} | [{fmt(row['ci95'][0])}, {fmt(row['ci95'][1])}] | {fmt(row.get('p_value'))} | {fmt(row.get('p_holm'))} | {row.get('n', 0)} |")

    lines += ["", "## Card filtering and Markdown compression", "", "All token counts below use the P1 estimate_tokens function and are distinct from actual API usage. The Markdown files listed here are the same views exported for the real run and supplied to Stage C.", "",
              "| Doctor | Mode | Valid/cards | Input items | Kept items | Retention | Conditional kept/input | Nonempty reason rate | Directory tokens | Whole-book tokens | JSON tokens | Markdown/JSON | Card mean/min/max/over-450 | Top2 mean/min/max/over-1000 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for item in result.get("book_audits", []):
        doc, mode = str(item["doctor_id"]), str(item["mode"])
        layout = item.get("layout", {})
        lines.append(f"| {doc} | {mode} | {item.get('ok', 0)}/{item.get('cards', 0)} | {item.get('input_items', 0)} | {item.get('kept_items', 0)} | {fmt(item.get('retention_rate'), 3)} | {item.get('conditional_kept', 0)}/{item.get('conditional_input', 0)} | {fmt(item.get('reason_nonempty_rate'), 3)} | {layout.get('directory_tokens', 0)} | {layout.get('skillbook_tokens', 0)} | {layout.get('structured_json_tokens', 0)} | {fmt(layout.get('markdown_to_json_token_ratio'), 3)} | {layout.get('card_mean_tokens', 0):.1f}/{layout.get('card_min_tokens', 0)}/{layout.get('card_max_tokens', 0)}/{layout.get('card_over_450', 0)} | {layout.get('top2_pair_mean_tokens', 0):.1f}/{layout.get('top2_pair_min_tokens', 0)}/{layout.get('top2_pair_max_tokens', 0)}/{layout.get('top2_pairs_over_1000', 0)} |")
    lines += ["", "The requested targets are 300-450 tokens per card, about 10-13K tokens per book, about 1,600-2,400 directory tokens, and about 800-1,000 tokens for Top2. Counts and over-limit totals above show the measured sizes; they do not include endpoint tokenizer usage.", "",
              "| Arm | Doctor | Selected-card tokens mean/min/max | Estimated full prompt mean/max | Actual usage prompt tokens mean/max | n |", "|---|---|---:|---:|---:|---:"]
    for doc in DOCTORS:
        for arm in ARM_NAMES:
            v = result.get("prompt_tokens_by_doctor_by_arm", {}).get(doc, {}).get(arm, {})
            lines.append(f"| {arm} | {doc} | {v.get('selected_card_mean', 0):.1f}/{v.get('selected_card_min', 0)}/{v.get('selected_card_max', 0)} | {v.get('estimated_mean', 0):.1f}/{v.get('estimated_max', 0)} | {v.get('mean', 0):.1f}/{v.get('max', 0)} | {v.get('n', 0)} |")

    lines += ["", "### Prompt tokens by arm (equal-doctor mean and maximum)", "",
              "| Arm | Estimated prompt tokens mean/max | Actual usage prompt tokens mean/max | n |", "|---|---:|---:|---:"]
    for arm in ARM_NAMES:
        by_doc = [result.get("prompt_tokens_by_doctor_by_arm", {}).get(doc, {}).get(arm, {}) for doc in DOCTORS]
        estimates = [float(v.get("estimated_mean", 0)) for v in by_doc]
        actual = [float(v.get("mean", 0)) for v in by_doc]
        estimate_max = max((int(v.get("estimated_max", 0)) for v in by_doc), default=0)
        actual_max = max((int(v.get("max", 0)) for v in by_doc), default=0)
        lines.append(f"| {arm} | {float(np.mean(estimates)) if estimates else 0:.1f}/{estimate_max} | {float(np.mean(actual)) if actual else 0:.1f}/{actual_max} | {sum(int(v.get('n', 0)) for v in by_doc)} |")

    lines += ["", "## Costs, endpoint telemetry, failures, and checkpoints", "", "Endpoint usage counts API calls, live calls, cache hits, transport retries, JSON retries, truncations, failed attempts, and reported token totals. No API keys, raw cases, request payloads, or cache identifiers are included. Neither endpoint returned a monetary billing amount, so currency cost cannot be reconstructed from this run; actual token and live-call counts are reported below.", "",
              "| Endpoint | Calls | Live | Cache hits | Retries | JSON retries | Truncated | Failed attempts | Prompt tokens | Completion tokens |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:"]
    for endpoint, data in result.get("usage", {}).get("by_endpoint", {}).items():
        lines.append(f"| {endpoint} | {data.get('calls', 0)} | {data.get('live_calls', 0)} | {data.get('cache_hits', 0)} | {data.get('retries', 0)} | {data.get('json_retry_calls', 0)} | {data.get('truncated_calls', 0)} | {data.get('failed_attempts', 0)} | {data.get('prompt_tokens', 0)} | {data.get('completion_tokens', 0)} |")
    lines += ["", "### Usage by method", "", "| Method | Calls | Live | Cache hits | Retries | JSON retries | Truncated | Failed attempts | Prompt tokens | Completion tokens |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:"]
    for task, data in sorted(result.get("usage", {}).get("by_method", {}).items()):
        lines.append(f"| {task} | {data.get('calls', 0)} | {data.get('live_calls', 0)} | {data.get('cache_hits', 0)} | {data.get('retries', 0)} | {data.get('json_retry_calls', 0)} | {data.get('truncated_calls', 0)} | {data.get('failed_attempts', 0)} | {data.get('prompt_tokens', 0)} | {data.get('completion_tokens', 0)} |")
    ledger = result.get("completion_ledger", {})
    lines += ["", "### Completion ledger", "", "| Phase / group | Expected | Complete | Missing or failed |", "|---|---:|---:|---:"]
    for name, item in ledger.get("stage_b_by_doctor_mode", {}).items():
        lines.append(f"| Stage B {name} | {item.get('expected_cards', 0)} | {item.get('generated_ok', 0)} | {item.get('missing_or_failed', 0)} |")
    for name, item in ledger.get("stage_c_by_arm", {}).items():
        lines.append(f"| Stage C {name} | {item.get('expected', 0)} | {item.get('valid', 0)} | {item.get('missing_or_failed', 0)} |")
    for name, item in ledger.get("stage_d_by_arm", {}).items():
        lines.append(f"| Stage D {name} syndrome | 300 | {item.get('syndrome_valid', 0)} | {item.get('syndrome_missing', 0)} |")
        lines.append(f"| Stage D {name} treatment | 300 | {item.get('treatment_valid', 0)} | {item.get('treatment_missing', 0)} |")
    lines += ["", "### Empty herbs and failed outputs", "", "Stage C failures are counted separately from Stage D Judge missing responses. An empty herb array can still have nonempty syndrome/treatment text for the rationale Judge.", "",
              "| Arm | Stage C failed predictions | Empty herb arrays | Syndrome Judge missing | Treatment Judge missing |", "|---|---:|---:|---:|---:"]
    stage_c_failures = result.get("final_output_failures", {}).get("stage_c", {})
    for arm in ARM_NAMES:
        d = ledger.get("stage_d_by_arm", {}).get(arm, {})
        failed_n = sum(int(stage_c_failures.get(f"{doc}:{arm}", 0)) for doc in DOCTORS)
        lines.append(f"| {arm} | {failed_n} | {d.get('empty_predictions', 0)} | {d.get('syndrome_missing', 0)} | {d.get('treatment_missing', 0)} |")
    stage_d_checked = sum(int(item.get("judge_fields_checked", 0)) for item in ledger.get("stage_d_by_arm", {}).values())
    lines += ["", f"Prediction barrier complete: {result.get('prediction_barrier', {}).get('barrier_complete', False)}; prediction files: {len(result.get('prediction_barrier', {}).get('files', {}))}; Judge fields checked: {stage_d_checked}.", "",
              "## Full de-identified Contrast cards", "", "These are verbatim rendered Markdown card views exported for the run. They contain no raw patient narrative.", ""]
    chosen = (("124126", "C10"), ("124126", "C09"), ("108635", "C01"))
    for doc, card_id in chosen:
        cards = books.get(doc, {}).get("contrast", [])
        card = next((item for item in cards if str(item.get("card_id")) == card_id), None)
        if card is not None:
            lines.append(render_card_markdown(card))
            lines.append("")

    lines += ["## Limitations and interpretation", "", "This is a three-doctor, fixed 100-case validation experiment. Correlation between herb F1 and rationale Judge scores is not evidence of clinical effectiveness. Several changes were introduced together, so score differences cannot be attributed to one repair. Judge availability and nonempty-response rates constrain the semantic-score denominators.", "",
              "## Reproduction", "", "Run the commands from the repository root. Real credentials are loaded at runtime only from the approved local key file; the runner does not print or persist them.", "", "```powershell", "$env:PYTHONDONTWRITEBYTECODE='1'", "python -B -m pytest -p no:cacheprovider -q tests/test_archskill_llm.py", "python -B scripts/run_archskill_v6_1_llm.py --mock", "python -B scripts/run_archskill_v6_1_llm.py --real", "python -B scripts/run_archskill_v6_1_llm.py --stage-d-only", "```", "",
              "Predictions, state, cache, logs, and Markdown exports are under `runs/archskill_v6_1_llm/real/`; this report is `reports/p3_archskill_v6_1_llm_report.md`."]
    markdown = "\n".join(lines) + "\n"
    errors = _markdown_structure_errors(markdown)
    if errors:
        raise ValueError("Malformed report Markdown: " + "; ".join(errors))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temp = report_path.with_name(report_path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, report_path)


def _run(args: argparse.Namespace) -> int:
    mock = bool(args.mock)
    if mock:
        _run_mock_synthetic()
        return 0
    root = ROOT / "runs/archskill_v6_1_llm" / ("mock" if mock else "real")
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
    run_cfg = {"protocol": "archskill-v6.1", "p1_sha256": p1_sha, "doctors": list(DOCTORS), "n_train": 500,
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
                book_tokens[mode] += estimate_tokens(render_skillbook_markdown(books[mode]))
            print(f"[B] doctor {doc}: cards={model.cluster_count}, contrast/nocontrast books frozen")

        pre_stage_c_audit = _audit_pre_stage_c_books(all_train, books_by_doc, root)
        predictions_by_doc: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for doc in DOCTORS:
            predictions_by_doc[doc] = _run_stage_c_for_doctor(
                doc, all_train[doc], all_val[doc], models[doc], books_by_doc[doc],
                llm=llm, run_dir=root, mock=mock,
            )
            print(f"[C] doctor {doc}: five arms checkpointed")
        barrier = write_prediction_barrier(root, predictions_by_doc, expected_per_arm=100, expected_doctors=DOCTORS)
        verify_prediction_barrier(root, expected_per_arm=100)
        stage_d_input_lock = _stage_d_input_lock(root, allow_relock=not (root / "analysis.json").is_file())
        _write_json(root / "audit" / "prediction_barrier_verified.json", {
            "complete": True, "sha256": _sha_file(root / "prediction_barrier.json"),
            "file_count": len(barrier["files"]), "rows": 300 * len(ARM_NAMES),
            "verified_before_any_val_scoring_or_judge": True,
        })
        print("[C] all 15 prediction JSONL files fsynced, hashed, and verified; entering Stage D")

        # The full barrier is durable before the dedicated rationale-gold file is opened.
        post_barrier_rows, post_barrier_sha = _read_approved_p1()
        if post_barrier_sha != p1_sha:
            raise ValueError("approved P1 input changed across the prediction barrier")
        stage_d_gold_rows, stage_d_gold_audit = _load_or_extract_stage_d_gold(post_barrier_rows, root)
        stage_d_gold_by_id = {str(row["case_id"]): row for row in stage_d_gold_rows}
        all_val_gold = {
            doc: [{"case_id": str(row["case_id"]), "text_key": str(row["text_key"]),
                   "gold_herbs": list(row.get("gold_herbs") or []),
                   "syndrome": list(stage_d_gold_by_id[str(row["case_id"])]["syndrome"]),
                   "treatment": list(stage_d_gold_by_id[str(row["case_id"])]["treatment"])}
                  for row in post_barrier_rows if str(row["doctor_id"]) == doc and row["split"] == "val"]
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

        cov_denominators, cov_reference_audit = _train_cov_denominators(all_train)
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
        judge_summary_by_doc: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        judge_missing: dict[str, dict[str, int]] = {}
        judge_missing_by_doc: dict[str, dict[str, dict[str, int]]] = {}
        correlations: dict[str, Any] = {}
        per_doctor_correlations: dict[str, dict[str, Any]] = {}
        judge_case_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for arm in ARM_NAMES:
            judge = LLMRationaleJudge(llm, task_prefix=f"archskill_v6_1_judge_{arm}")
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
            judge_summary_by_doc[arm] = _judge_by_doc_summary
            judge_missing[arm] = missing
            judge_missing_by_doc[arm] = _judge_missing_by_doc
            rows_doc = {doc: _judge_rows_by_arm(doc, judge_by_arm[arm][doc], predictions_by_doc[doc][arm], all_val_gold[doc]) for doc in DOCTORS}
            judge_case_metrics[arm] = rows_doc
            correlations[arm] = _correlation(rows_doc)
            per_doctor_correlations[arm] = {doc: _correlation({doc: rows_doc[doc]}) for doc in DOCTORS}
        print("[D] five-arm rationale judging complete")

        # Compute source and trial-side audit statistics without storing case text.
        route_hits = {}
        route_case_by_doc = {}
        for doc in DOCTORS:
            route_case_by_doc[doc] = _route_case_metrics(predictions_by_doc[doc], all_val_gold[doc], models[doc], norm)
            route_hits[doc] = {arm: {metric: float(np.mean([r[metric] for r in rows])) if rows else 0.0
                                     for metric in ("top1", "top2")}
                               for arm, rows in route_case_by_doc[doc].items()}
        route_hit_arms = tuple(route_case_by_doc[DOCTORS[0]])
        route_hits_macro = {
            arm: {metric: float(np.mean([route_hits[doc][arm][metric] for doc in DOCTORS]))
                  for metric in ("top1", "top2")}
            for arm in route_hit_arms
        }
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
        book_tokens_by_doctor = {
            doc: {str(item["mode"]): int(item.get("layout", {}).get("skillbook_tokens", 0))
                  for item in book_audits if str(item.get("doctor_id")) == doc}
            for doc in DOCTORS
        }
        prompt_tokens_by_doctor_by_arm = {
            doc: {arm: _prompt_audit(predictions_by_doc[doc][arm]) for arm in ARM_NAMES}
            for doc in DOCTORS
        }
        completion_ledger = {
            "stage_b_by_doctor_mode": {
                f"{row['doctor_id']}:{row['mode']}": {"expected_cards": int(row.get("cards", 0)),
                    "generated_ok": int(row.get("ok", 0)), "missing_or_failed": int(row.get("failed", 0))}
                for row in book_audits},
            "stage_c_by_arm": {arm: {"expected": sum(len(predictions_by_doc[doc][arm]) for doc in DOCTORS),
                "valid": sum(bool(pred.get("ok")) for doc in DOCTORS for pred in predictions_by_doc[doc][arm]),
                "missing_or_failed": sum(not bool(pred.get("ok")) for doc in DOCTORS for pred in predictions_by_doc[doc][arm])}
                for arm in ARM_NAMES},
            "stage_d_by_arm": {arm: {
                "judge_fields_checked": sum(len(judge_by_arm[arm][doc]) for doc in DOCTORS) * 2,
                "empty_predictions": sum(not bool(pred.get("herbs"))
                                          for doc in DOCTORS for pred in predictions_by_doc[doc][arm]),
                "syndrome_valid": sum(bool(case.get("syndrome", {}).get("ok")) and case.get("syndrome", {}).get("reason") not in {"empty_gold", "empty_pred"}
                                       for doc in DOCTORS for case in judge_by_arm[arm][doc].values()),
                "syndrome_missing": sum(not (bool(case.get("syndrome", {}).get("ok")) and case.get("syndrome", {}).get("reason") not in {"empty_gold", "empty_pred"})
                                         for doc in DOCTORS for case in judge_by_arm[arm][doc].values()),
                "treatment_valid": sum(bool(case.get("treatment", {}).get("ok")) and case.get("treatment", {}).get("reason") not in {"empty_gold", "empty_pred"}
                                       for doc in DOCTORS for case in judge_by_arm[arm][doc].values()),
                "treatment_missing": sum(not (bool(case.get("treatment", {}).get("ok")) and case.get("treatment", {}).get("reason") not in {"empty_gold", "empty_pred"})
                                         for doc in DOCTORS for case in judge_by_arm[arm][doc].values()),
            } for arm in ARM_NAMES},
        }

        # Internal route and LLM-free program controls are persisted separately from the main comparisons.
        meta = {
            "mode": "mock" if mock else "real", "p1_sha256": p1_sha, "snapshot_hashes": EXPECTED_SNAPSHOT_PREFIX,
            "macro_summary": macro_summary, "doctor_metrics": case_metrics, "judge_summary": judge_summary,
            "judge_summary_by_doc": judge_summary_by_doc, "judge_missing": judge_missing,
            "judge_missing_by_doc": judge_missing_by_doc, "correlations": correlations,
            "per_doctor_correlations": per_doctor_correlations, "route_hits": route_hits,
            "route_hits_macro": route_hits_macro,
            "route_comparisons": route_comparisons, "judge_comparisons": judge_comparisons,
            "anchor_drift": anchor_drift, "comparisons": comparisons, "book_tokens": book_tokens, "book_audits": book_audits,
            "baseline_judge_doctor_coverage": usable_baseline_judges,
            "baseline_judge_summary": baseline_judge_summary, "baseline_judge_missing": baseline_judge_missing,
            "p1_cov_reference_audit": cov_reference_audit,
            "usage": cumulative_usage,
            "book_tokens_by_doctor": book_tokens_by_doctor,
            "prompt_tokens_by_doctor_by_arm": prompt_tokens_by_doctor_by_arm,
            "completion_ledger": completion_ledger,
            "final_output_failures": final_output_failures,
            "prediction_barrier": barrier, "endpoint": endpoint_meta,
            "stage_d_gold": stage_d_gold_audit,
            "pre_stage_c_audit": pre_stage_c_audit,
        }
        _write_json(root / "analysis.json", meta)
        if _stage_d_input_lock(root) != stage_d_input_lock:
            raise ValueError("Frozen Stage A-C hashes changed during Stage D")
        contrast_for_report = {doc: books_by_doc[doc] for doc in DOCTORS}
        report_path = root / "mock_report.md" if mock else ROOT / "reports/p3_archskill_v6_1_llm_report.md"
        _write_report(report_path, meta, contrast_for_report, {"p1_sha256": p1_sha})
        report_label = str(report_path.relative_to(ROOT))
        print(f"[done] output={root.relative_to(ROOT)} report={report_label}")
        return 0
    except BaseException as exc:
        # Do not print exception text; HTTP/client exceptions can contain request details.
        trace = [
            {"file": Path(frame.filename).name, "line": int(frame.lineno), "function": frame.name}
            for frame in traceback.extract_tb(exc.__traceback__)
        ]
        _write_json(root / "audit" / "interrupted.json", {
            "exception_type": type(exc).__name__, "phase": "active", "resume_data_preserved": True,
            "traceback_frames": trace, "ledger": ledger.summary(),
            "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        print("[interrupted-frames] " + " -> ".join(
            f"{item['file']}:{item['line']}:{item['function']}" for item in trace
        ), file=sys.stderr)
        print(f"[interrupted] {type(exc).__name__}; durable checkpoints preserved under {root.relative_to(ROOT)}", file=sys.stderr)
        return 2
    finally:
        for client in getattr(llm, "clients", [llm]):
            close = getattr(client, "close", None)
            if callable(close):
                close()


def _run_stage_d_only() -> int:
    """Resume only Stage D from the frozen Stage C files; never rebuild A, B, or C."""
    run_dir = ROOT / "runs/archskill_v6_1_llm/real"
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
            judge = LLMRationaleJudge(llm, task_prefix=f"archskill_v6_1_judge_{arm}")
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
        report_path = ROOT / "reports/p3_archskill_v6_1_llm_report.md"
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the isolated ArchSkill v6 A-D experiment")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="run all A-D phases with the deterministic offline handler")
    mode.add_argument("--real", action="store_true", help="run the authorized real dual-endpoint experiment")
    mode.add_argument("--stage-d-only", action="store_true", help="run only Stage D against frozen verified real predictions")
    parser.add_argument("--resume", action="store_true", help="reuse durable checkpoints and endpoint-aware caches")
    args = parser.parse_args()
    if args.stage_d_only:
        return _run_stage_d_only()
    if not args.mock and not args.real:
        args.real = True
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())

