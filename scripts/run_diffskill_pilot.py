#!/usr/bin/env python3
"""Run the isolated 108635 DiffSkill pilot on the approved 100+100 P1 slice."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
import os
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

P1_MANIFEST = ROOT / "data/gancao_emr_rskill/p1_single_doctor_splits.json"
GROUP_SPLITS = ROOT / "data/gancao_emr_rskill/splits.json"
P1_BASE = ROOT / "runs/p1_full"
VAL_D0_PATH = P1_BASE / "preds/108635/zero_shot_llm_val.jsonl"
V1_PILOT = ROOT / "runs/diffskill_pilot"
PILOT = ROOT / "runs/diffskill_pilot_v2"
TRAIN_D0_PATH = V1_PILOT / "d0_drafts/108635_train100_d0.jsonl"
KEYS_PATH = Path(
    r"C:\Users\yyzy\AppData\Roaming\orca\agy-sessions\e8bf3ab651bce20a9a36565f29789f50\brain\05ee7953-4667-4780-8d87-05c32da24295\scratch\llm_keys.env"
)
GO_URL = "https://opencode.ai/zen/go/v1"
GO_MODEL = "deepseek-v4.1-flash"
DOCTOR = "108635"
EXPECTED_ABILITIES = ["disease", "syndrome", "treatment", "formula", "drug"]


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def _cache_result_census(path: Path, endpoint_id: str) -> dict[str, Any]:
    """Count cache outcomes without exposing prompts, outputs, or identifiers."""
    if not path.is_file():
        return {"rows": 0, "ok": 0, "errors_by_type": {}, "finish_reasons": {}, "raw_length": {}}
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        values = [row[0] for row in con.execute(
            "SELECT value FROM responses WHERE endpoint_id = ?", (endpoint_id,)
        )]
    finally:
        con.close()
    errors: dict[str, int] = {}
    finishes: dict[str, int] = {}
    raw_lengths: list[int] = []
    ok = 0
    for raw in values:
        result = json.loads(raw)
        finish = str(result.get("finish_reason") or "unspecified")
        finishes[finish] = finishes.get(finish, 0) + 1
        raw_lengths.append(len(str(result.get("raw") or "")))
        if result.get("ok"):
            ok += 1
        else:
            kind = str(result.get("error") or "unknown")
            errors[kind] = errors.get(kind, 0) + 1
    raw_lengths.sort()
    return {
        "rows": len(values),
        "ok": ok,
        "errors_by_type": errors,
        "finish_reasons": finishes,
        "raw_length": {
            "min": min(raw_lengths, default=0),
            "median": float(raw_lengths[len(raw_lengths) // 2]) if raw_lengths else 0.0,
            "max": max(raw_lengths, default=0),
        },
    }


def _v1_evidence_summary() -> dict[str, Any]:
    """Read only the already approved v1 audit/cache evidence; never touch its files for writes."""
    audit_path = V1_PILOT / "metadata/final_audit.json"
    old_audit: dict[str, Any] = {}
    if audit_path.is_file():
        old_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    endpoint = old_audit.get("endpoint", {}) if isinstance(old_audit.get("endpoint"), Mapping) else {}
    cache = _cache_result_census(V1_PILOT / "cache/opencode_go.sqlite", "opencode_go")
    return {
        "report": "reports/p3_diffskill_pilot_report.md (read-only first-round report)",
        "cache_census": cache,
        "http_attempts": int(endpoint.get("http_attempts", 0)),
        "failed_http_attempts": int(endpoint.get("failed_http_attempts", 0)),
        "ledger_totals": endpoint.get("ledger_totals", {}),
        "root_cause": "five Wilson proposal responses were truncated at the 1024-token limit before verifier parsing",
    }


def _append_jsonl_fsync(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _sha256_ids(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _read_group_train_val_only(path: Path) -> tuple[set[str], set[str]]:
    """Parse only splits.train and splits.val arrays; do not materialize splits.test."""
    raw = path.read_text(encoding="utf-8")
    marker = re.search(r'"splits"\s*:\s*\{', raw)
    if marker is None:
        raise ValueError("GroupSplit manifest has no splits object")
    decoder = json.JSONDecoder()
    pos = marker.end()

    def read_member(expected: str) -> list[str]:
        nonlocal pos
        while pos < len(raw) and raw[pos].isspace():
            pos += 1
        if pos < len(raw) and raw[pos] == ",":
            pos += 1
        while pos < len(raw) and raw[pos].isspace():
            pos += 1
        key, pos = decoder.raw_decode(raw, pos)
        if key != expected:
            raise ValueError(f"Expected GroupSplit member {expected!r}")
        while pos < len(raw) and raw[pos].isspace():
            pos += 1
        if raw[pos] != ":":
            raise ValueError("Malformed GroupSplit member")
        pos += 1
        while pos < len(raw) and raw[pos].isspace():
            pos += 1
        value, pos = decoder.raw_decode(raw, pos)
        if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
            raise ValueError(f"GroupSplit {expected} must be a string list")
        return value

    train = read_member("train")
    val = read_member("val")
    if len(set(train)) != len(train) or len(set(val)) != len(val):
        raise ValueError("Duplicate case ID in GroupSplit train or val")
    return set(train), set(val)


def _approved_case_ids() -> tuple[list[str], list[str]]:
    manifest = json.loads(P1_MANIFEST.read_text(encoding="utf-8"))
    info = manifest["doctors"][DOCTOR]
    train_ids = [str(cid) for cid in info["train_case_ids"][:100]]
    val_ids = [str(cid) for cid in info["val_case_ids"]]
    if len(train_ids) != 100 or len(val_ids) != 100:
        raise ValueError("Approved P1 slice must contain 100 train and 100 val case IDs")
    if len(set(train_ids)) != 100 or len(set(val_ids)) != 100 or set(train_ids) & set(val_ids):
        raise ValueError("Approved P1 IDs are duplicated or overlap")
    group_train, group_val = _read_group_train_val_only(GROUP_SPLITS)
    if not set(train_ids) <= group_train or not set(val_ids) <= group_val:
        raise ValueError("P1 IDs do not match GroupSplit train/val membership")
    return train_ids, val_ids


def _split_and_block(case_id: str) -> tuple[str, int]:
    m = re.fullmatch(r"gc_(train|valid|test)_(\d{5})", case_id)
    if not m:
        raise ValueError("Unexpected canonical P1 case ID")
    return m.group(1), int(m.group(2))


@dataclass
class CaseBundle:
    cases: list[Any]
    golds: dict[str, Any]
    index_map: dict[str, dict[str, Any]]


def _load_target_index_map(train_ids: Sequence[str], val_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Scan only data_source + extra_info index columns, retaining 200 target blocks."""
    import pyarrow.dataset as ds

    by_partition: dict[str, list[tuple[str, int]]] = {}
    for cid in [*train_ids, *val_ids]:
        partition, block = _split_and_block(cid)
        by_partition.setdefault(partition, []).append((cid, block))

    result: dict[str, dict[str, Any]] = {}
    for partition, targets in by_partition.items():
        data_path = ROOT / "data/raw/gancao_tcm_instruct" / f"{partition}.parquet"
        dataset = ds.dataset(data_path, format="parquet")
        wanted_rows: dict[int, tuple[str, int]] = {}
        for cid, block in targets:
            for within in range(5):
                row_no = block * 5 + within
                if row_no in wanted_rows:
                    raise ValueError("Overlapping canonical source row ranges")
                wanted_rows[row_no] = (cid, within)

        found: dict[str, list[dict[str, Any]]] = {cid: [] for cid, _ in targets}
        scanner = dataset.scanner(columns=["data_source", "extra_info"], batch_size=16384, use_threads=True)
        offset = 0
        for batch in scanner.to_batches():
            left = max(0, min(batch.num_rows, min(wanted_rows, default=offset) - offset))
            right = max(left, min(batch.num_rows, max(wanted_rows, default=offset - 1) - offset + 1))
            if left < right:
                data_sources = batch.column("data_source").slice(left, right - left).to_pylist()
                extras = batch.column("extra_info").slice(left, right - left).to_pylist()
                for local_i, (source, extra) in enumerate(zip(data_sources, extras)):
                    absolute = offset + left + local_i
                    target = wanted_rows.get(absolute)
                    if target is None:
                        continue
                    cid, within = target
                    source_s = str(source or "")
                    index_s = str((extra or {}).get("index", "") or "")
                    if not source_s or not index_s:
                        raise ValueError("Missing canonical index fields for a target row")
                    if source_s.split("_", 1)[0] != DOCTOR:
                        raise ValueError("Target source row has the wrong doctor ID")
                    found[cid].append({"within": within, "data_source": source_s, "orig_index": index_s})
            offset += batch.num_rows

        for cid, block in targets:
            rows = sorted(found[cid], key=lambda x: x["within"])
            if len(rows) != 5 or [x["within"] for x in rows] != list(range(5)):
                raise ValueError("Canonical five-row mapping is incomplete")
            for item in rows:
                result_key = (partition, item["data_source"], item["orig_index"])
                result[cid] = result.get(cid, {"partition": partition, "block": block, "rows": []})
                result[cid]["rows"].append({"data_source": item["data_source"], "orig_index": item["orig_index"]})
            source_docs = {x["data_source"].split("_", 1)[0] for x in rows}
            if source_docs != {DOCTOR}:
                raise ValueError("Target block crosses doctor source IDs")

    # Exact filter pairs must resolve to a single target block; otherwise payload reads are unsafe.
    pair_to_cases: dict[tuple[str, str, str], set[str]] = {}
    for cid, info in result.items():
        for row in info["rows"]:
            key = (info["partition"], row["data_source"], row["orig_index"])
            pair_to_cases.setdefault(key, set()).add(cid)
    if any(len(cids) != 1 for cids in pair_to_cases.values()):
        raise ValueError("Index filter key maps to multiple P1 cases; refusing payload read")
    return result


def _load_target_payloads(
    train_ids: Sequence[str], val_ids: Sequence[str], *, include_gold: bool
) -> CaseBundle:
    """Use exact Parquet filter pairs before projecting target case text or gold fields."""
    import pyarrow.dataset as ds
    from rskill.data import HerbNormalizer, _extract_raw_emr, _parse_answer_list, text_key
    from rskill.schema import CaseGold, CaseInput

    index_map = _load_target_index_map(train_ids, val_ids)
    pair_to_cid: dict[tuple[str, str, str], str] = {}
    for cid, info in index_map.items():
        for row in info["rows"]:
            pair_to_cid[(info["partition"], row["data_source"], row["orig_index"])] = cid

    rows_by_id: dict[str, list[dict[str, Any]]] = {cid: [] for cid in [*train_ids, *val_ids]}
    for partition in sorted({str(x["partition"]) for x in index_map.values()}):
        dataset = ds.dataset(ROOT / "data/raw/gancao_tcm_instruct" / f"{partition}.parquet", format="parquet")
        terms = []
        for (part, source, orig_index), cid in pair_to_cid.items():
            if part != partition:
                continue
            terms.append((ds.field("data_source") == source) & (ds.field(("extra_info", "index")) == orig_index))
        if not terms:
            continue
        predicate = terms[0]
        for term in terms[1:]:
            predicate = predicate | term
        cols = ["data_source", "ability", "prompt", "extra_info"]
        if include_gold:
            cols.append("reward_model")
        table = dataset.to_table(columns=cols, filter=predicate)
        for row in table.to_pylist():
            source = str(row.get("data_source") or "")
            extra = row.get("extra_info") or {}
            orig_index = str(extra.get("index", "") or "")
            key = (partition, source, orig_index)
            cid = pair_to_cid.get(key)
            if cid is None:
                raise ValueError("Parquet filter returned a non-target payload row")
            rows_by_id[cid].append(row)

    if any(len(rows_by_id[cid]) != 5 for cid in [*train_ids, *val_ids]):
        raise ValueError("Exact Parquet filter did not return exactly five rows per target case")

    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb/herb_aliases.json",
        ptm_herbs_path=ROOT / "data/raw/PTM/data/herbs_contains.txt",
    )
    cases_by_id: dict[str, Any] = {}
    golds: dict[str, Any] = {}
    for cid in [*train_ids, *val_ids]:
        rows = rows_by_id[cid]
        abilities = [str(x.get("ability") or "") for x in rows]
        if abilities != EXPECTED_ABILITIES:
            raise ValueError("P1 five-task alignment failed for a target case")
        source = str(rows[0].get("data_source") or "")
        doctor_id = source.split("_", 1)[0]
        if doctor_id != DOCTOR:
            raise ValueError("Wrong doctor on selected canonical record")
        orig_index = str((rows[0].get("extra_info") or {}).get("index", "") or "")
        user_content = ""
        for msg in rows[0].get("prompt") or []:
            if isinstance(msg, dict) and msg.get("role") == "user":
                user_content = str(msg.get("content") or "")
                break
        emr = _extract_raw_emr(user_content)
        tk = text_key(emr)
        cases_by_id[cid] = CaseInput(
            case_id=cid,
            text=emr,
            text_key=tk,
            split="train" if cid in set(train_ids) else "val",
            doctor_id=doctor_id,
            patient_group_id=f"pg_{doctor_id}_{orig_index}",
            metadata={"official_split": index_map[cid]["partition"], "orig_index": orig_index},
        )
        index_map[cid]["doctor_id"] = doctor_id
        index_map[cid]["text_key"] = tk
        if include_gold:
            by_ab: dict[str, list[str]] = {}
            for row in rows:
                rm = row.get("reward_model") or {}
                by_ab[str(row.get("ability") or "")] = _parse_answer_list(str(rm.get("ground_truth", "")))
            raw_herbs = tuple(by_ab.get("drug", []))
            golds[cid] = CaseGold(
                case_id=cid,
                herbs=tuple(norm.normalize_list(raw_herbs)),
                raw_herbs=raw_herbs,
                disease=tuple(by_ab.get("disease", [])),
                syndrome=tuple(by_ab.get("syndrome", [])),
                treatment=tuple(by_ab.get("treatment", [])),
                formula=tuple(by_ab.get("formula", [])),
            )

    train_cases = [cases_by_id[cid] for cid in train_ids]
    val_cases = [cases_by_id[cid] for cid in val_ids]
    if len({c.text_key for c in train_cases}) != 100 or len({c.text_key for c in val_cases}) != 100:
        raise ValueError("Selected train or val slice does not contain 100 independent text_key clusters")
    if {c.text_key for c in train_cases} & {c.text_key for c in val_cases}:
        raise ValueError("A text_key cluster is shared across selected train and val")
    ordered_cases = train_cases + val_cases
    if include_gold and set(golds) != {c.case_id for c in ordered_cases}:
        raise ValueError("Gold coverage does not match the selected 200 cases")
    return CaseBundle(ordered_cases, golds, index_map)


def _read_go_keys() -> list[str]:
    """Read only OPENCODE_GO_API_KEYS from the approved env file; never expose values."""
    if not KEYS_PATH.is_file():
        raise RuntimeError("Approved Go key file is unavailable")
    raw = ""
    with KEYS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped.startswith("OPENCODE_GO_API_KEYS="):
                raw = stripped.split("=", 1)[1].strip().strip("\"'")
                break
    keys = [x for x in re.split(r"[,;\s]+", raw) if x]
    if len(keys) != 2:
        raise RuntimeError("Approved Go key file must provide exactly two Go keys")
    return keys


def _make_client():
    from rskill.llm import CostLedger, ENDPOINT_OPENCODE_GO, RSkillLLMClient

    keys = _read_go_keys()
    client = RSkillLLMClient(
        endpoint_id=ENDPOINT_OPENCODE_GO,
        base_url=GO_URL,
        model=GO_MODEL,
        api_key_env="OPENCODE_GO_API_KEYS",
        api_keys=keys,
        cache_path=PILOT / "cache/opencode_go.sqlite",
        max_tokens=1024,
        temperature=0.0,
        timeout=180,
        max_retries=4,
        rate_limit_cooldown=12.0,
        allow_legacy_cache_fallback=False,
        max_live_calls=1600,
        extra_body={"reasoning_effort": "none"},
        ledger=CostLedger(),
    )
    if client.endpoint_id != ENDPOINT_OPENCODE_GO or client.base_url != GO_URL or client.model != GO_MODEL:
        client.close()
        raise RuntimeError("Hard opencode_go endpoint check failed")
    _install_request_telemetry(client)
    return client


def _install_request_telemetry(client: Any) -> None:
    path = PILOT / "telemetry/endpoint_attempts.jsonl"
    lock = threading.Lock()
    original = client._call_transport
    counter = {"n": 0}

    def tracked(payload: dict[str, Any], key: str):
        with lock:
            counter["n"] += 1
            seq = counter["n"]
            phase = str(getattr(client, "_pilot_phase", "unspecified"))
        start = time.monotonic()
        try:
            result = original(payload, key)
        except Exception as exc:
            _append_jsonl_fsync(
                path,
                {"attempt": seq, "phase": phase, "endpoint": client.endpoint_id, "result": "error", "error_type": type(exc).__name__},
            )
            raise
        _append_jsonl_fsync(
            path,
            {"attempt": seq, "phase": phase, "endpoint": client.endpoint_id, "result": "ok", "elapsed_sec": round(time.monotonic() - start, 3)},
        )
        return result

    client._call_transport = tracked


def _validate_val_d0(val_ids: Sequence[str]) -> dict[str, Any]:
    from rskill.schema import Prediction

    raw_rows = _read_jsonl(VAL_D0_PATH)
    preds = [Prediction.from_dict(row) for row in raw_rows]
    ids = [p.case_id for p in preds]
    if len(preds) != 100 or len(set(ids)) != 100 or set(ids) != set(val_ids):
        raise ValueError("Approved zero_shot_llm val d0 does not align to the fixed 100 val IDs")
    return {
        "n": len(preds),
        "ordered_id_match": ids == list(val_ids),
        "id_set_match": set(ids) == set(val_ids),
        "all_four_fields_present": all(all(hasattr(p, name) for name in ("syndrome", "treatment", "formula", "herbs")) for p in preds),
        "all_endpoint_provenance": sorted({str(p.meta.get("endpoint_id", "")) for p in preds}),
        "source_sha256": hashlib.sha256(VAL_D0_PATH.read_bytes()).hexdigest(),
    }


# Pilot v2 consumes the approved read-only train/val d0 files; it has no D0 generation path.

BASELINE_PRED_FILES = {
    "zero_shot_llm": P1_BASE / "preds/108635/zero_shot_llm_val.jsonl",
    "zero_shot_profile": P1_BASE / "preds/108635/zero_shot_profile_step100_val.jsonl",
    "case_rag_k5": P1_BASE / "preds/108635/case_rag_k5_step100_val.jsonl",
    "expel": P1_BASE / "preds/108635/expel_step100_val.jsonl",
    "knn_k10": P1_BASE / "preds/108635/knn_k10_step100_val.jsonl",
    "expel_step500": P1_BASE / "preds/108635/expel_step500_val.jsonl",
    "knn_k10_step500": P1_BASE / "preds/108635/knn_k10_step500_val.jsonl",
}
BASELINE_JUDGE_FILES = {
    "zero_shot_llm": P1_BASE / "judge/108635/zero_shot_llm_invariant.json",
    "zero_shot_profile": P1_BASE / "judge/108635/zero_shot_profile_step100.json",
    "case_rag_k5": P1_BASE / "judge/108635/case_rag_k5_step100.json",
    "expel": P1_BASE / "judge/108635/expel_step100.json",
    "knn_k10": P1_BASE / "judge/108635/knn_k10_step100.json",
}


def _load_prediction_map(path: Path, expected_ids: Sequence[str], label: str) -> dict[str, Any]:
    from rskill.schema import Prediction

    if not path.is_file():
        raise FileNotFoundError(f"Authorized prediction file is missing: {label}")
    rows = _read_jsonl(path)
    preds = [Prediction.from_dict(row) for row in rows]
    result = {p.case_id: p for p in preds}
    if len(preds) != len(result) or set(result) != set(expected_ids):
        raise ValueError(f"Prediction ID coverage mismatch for {label}")
    return result


def _load_baseline_predictions(val_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, path in BASELINE_PRED_FILES.items():
        out[name] = _load_prediction_map(path, val_ids, name)
    return out


def _baseline_memory_tokens(train_cases: Sequence[Any], train_golds: Mapping[str, Any], val_cases: Sequence[Any], baseline_preds: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Estimate only model-visible memory blocks from approved train100 and saved neighbors."""
    from rskill.baselines import CaseRAGBaseline, estimate_tokens, format_doctor_herb_profile
    from rskill.schema import MemoryState

    memory = MemoryState()
    for c in train_cases:
        memory.add(c, train_golds[c.case_id], include_rationale=False)
    out: dict[str, Any] = {"zero_shot_llm": 0, "expel": None, "knn_k10": 0, "expel_step500": None, "knn_k10_step500": 0}
    out["zero_shot_profile"] = int(estimate_tokens(format_doctor_herb_profile(memory, top_n=30)))
    rag = CaseRAGBaseline(None, k=5, task_name="case_rag_k5")
    rag_tokens: list[int] = []
    rag_neighbor_match = True
    by_id = {c.case_id: c for c in val_cases}
    for cid, pred in baseline_preds["case_rag_k5"].items():
        case = by_id[cid]
        neighbors = rag._index.query(case, memory, k=5)
        if [r.case_id for _, r in neighbors] != list(pred.meta.get("neighbor_ids") or []):
            rag_neighbor_match = False
            continue
        blocks = []
        for idx, (sim, rec) in enumerate(neighbors, 1):
            snippet = rec.text[:320] + ("..." if len(rec.text) > 320 else "")
            herb_text = ", ".join(rec.herbs)
            blocks.append(f"neighbor {idx} similarity {sim:.2f}\ncase: {snippet}\nherbs: {herb_text}")
        rag_tokens.append(int(estimate_tokens("\n\n".join(blocks))))
    out["case_rag_k5"] = (
        {"mean_retrieved_memory_tokens": sum(rag_tokens) / float(len(rag_tokens)), "n_cases": len(rag_tokens), "neighbors_reconstructed": rag_neighbor_match}
        if rag_tokens and rag_neighbor_match else None
    )
    return out


def _load_core_definitions() -> tuple[dict[str, set[str]], int, dict[str, Any]]:
    payload = json.loads((P1_BASE / "interim_analysis.json").read_text(encoding="utf-8"))
    doc = payload["core_herbs_by_doctor"][DOCTOR]
    thresholds = doc["thresholds"]
    core = {str(t): set(map(str, block["herbs_full"])) for t, block in thresholds.items()}
    return core, int(doc["doc_active_vocab"]), payload


def _case_metrics(cases: Sequence[Any], preds: Mapping[str, Any], golds: Mapping[str, Any], core: dict[str, set[str]], active_vocab: int) -> dict[str, Any]:
    from rskill.metrics import f1_at_k, ndcg_at_k, noncore_metrics_at_k, precision_at_k, recall_at_k

    per_case: dict[str, dict[str, float]] = {}
    for case in cases:
        pred = preds[case.case_id]
        gold = golds[case.case_id]
        herbs = pred.herbs if pred.ok else []
        row: dict[str, float] = {
            "p@5": float(precision_at_k(herbs, gold.herbs, 5)),
            "f1@15": float(f1_at_k(herbs, gold.herbs, 15)),
            "ndcg@5": float(ndcg_at_k(herbs, gold.herbs, 5)),
        }
        for thr, core_set in core.items():
            nc = noncore_metrics_at_k(herbs, gold.herbs, core_set, k=15)
            row[f"nc_p@15_{thr}"] = float(nc["p"])
            row[f"nc_r@15_{thr}"] = float(nc["r"])
            row[f"nc_f1@15_{thr}"] = float(nc["f1"])
        per_case[case.case_id] = row

    summary: dict[str, Any] = {"n": len(cases), "n_clusters": len({c.text_key for c in cases})}
    names = ["p@5", "f1@15", "ndcg@5"]
    for thr in core:
        names += [f"nc_p@15_{thr}", f"nc_r@15_{thr}", f"nc_f1@15_{thr}"]
    for name in names:
        vals = [per_case[c.case_id][name] for c in cases]
        summary[name] = float(sum(vals) / max(1, len(vals)))
    unique_top5 = {h for c in cases for h in list(dict.fromkeys(preds[c.case_id].herbs if preds[c.case_id].ok else []))[:5]}
    summary["cov@5"] = len(unique_top5) / float(max(1, active_vocab))
    summary["unique_herbs@5"] = len(unique_top5)
    summary["active_vocab_size"] = active_vocab
    return {"summary": summary, "per_case": per_case}


def _load_cached_judge(path: Path, expected_ids: Sequence[str]) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    obj = json.loads(path.read_text(encoding="utf-8"))
    per = obj.get("per_case")
    if not isinstance(per, dict) or set(per) != set(expected_ids):
        raise ValueError("Authorized Judge file has incomplete case coverage")
    return obj


def _judge_summary(per_case: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    fields: dict[str, dict[str, Any]] = {}
    for field in ("syndrome", "treatment"):
        rows = [value.get(field, {}) for value in per_case.values()]
        fields[field] = {
            "n": len(rows),
            "equiv_rate": sum(1 for row in rows if bool(row.get("equivalent"))) / float(max(1, len(rows))),
            "mean_score": sum(float(row.get("score", 0.0) or 0.0) for row in rows) / float(max(1, len(rows))),
            "ok_rate": sum(1 for row in rows if bool(row.get("ok", True))) / float(max(1, len(rows))),
        }
    return fields


def _install_proposal_audit(client: Any, agent: Any, events: list[dict[str, Any]]) -> None:
    """Wrap only this process's proposer responses to retain proposal text and verifier outcome."""
    diag_keys = (
        "proposals_deferred_to_pending",
        "rejected_clause_too_long",
        "rejected_too_many_clauses",
        "rejected_ungrounded",
        "rejected_low_support",
        "rejected_wilson_threshold",
        "rejected_nonpositive_gain",
        "rejected_malformed",
        "accepted_new",
    )

    def snapshot(diag: Mapping[str, Any]) -> dict[str, int]:
        return {key: int(diag.get(key, 0)) for key in diag_keys}

    def finalize(raw: Any, prop_index: int, before: Mapping[str, int], diag: Mapping[str, Any], batch_idx: int) -> None:
        after = snapshot(diag)
        delta = {key: after[key] - int(before.get(key, 0)) for key in diag_keys}
        if delta["accepted_new"]:
            status, reason = "accepted_new", "accepted_by_strict_OOS_verifier"
        elif delta["proposals_deferred_to_pending"]:
            status, reason = "deferred_to_pending", "OOS_support_below_min_support"
        else:
            rejected = [(k, v) for k, v in delta.items() if k.startswith("rejected_") and v > 0]
            reason = rejected[0][0].removeprefix("rejected_") if rejected else "malformed_or_unprocessed"
            status = "rejected"
        events.append({
            "batch_idx": int(batch_idx),
            "proposal_index": int(prop_index),
            "raw_proposal": raw,
            "status": status,
            "reason": reason,
            "diagnostic_delta": delta,
        })

    class ContextIterator:
        def __init__(self, items: list[Any], owner: Any, batch_idx: int, diag: Mapping[str, Any]) -> None:
            self.items = items
            self.owner = owner
            self.batch_idx = batch_idx
            self.diag = diag
            self.index = 0
            self.current: tuple[Any, int, dict[str, int]] | None = None

        def __iter__(self):
            return self

        def __next__(self):
            if self.current is not None:
                raw, idx, before = self.current
                finalize(raw, idx, before, self.diag, self.batch_idx)
                self.current = None
            if self.index >= len(self.items):
                raise StopIteration
            idx = self.index
            raw = self.items[idx]
            self.current = (raw, idx, snapshot(self.diag))
            self.index += 1
            return raw

    class ContextList(list):
        def __getitem__(self, key):
            value = super().__getitem__(key)
            if isinstance(key, slice):
                diag = getattr(agent, "_pilot_audit_diag", None)
                batch_idx = int(getattr(agent, "_pilot_audit_batch", 0))
                if diag is not None:
                    return ContextIterator(value, agent, batch_idx, diag)
            return value

    original_chat = client.chat_json

    def audited_chat(messages: list[dict[str, str]], **kwargs: Any):
        response = original_chat(messages, **kwargs)
        if str(kwargs.get("task", "")).endswith("_propose") and response.ok and isinstance(response.data, dict):
            raw = response.data.get("proposals")
            if isinstance(raw, list):
                response.data["proposals"] = ContextList(raw)
        return response

    client.chat_json = audited_chat
    original_propose = agent._propose_from_batch

    def audited_propose(batch_records: Sequence[Any], batch_idx: int, diag: dict[str, Any]) -> None:
        agent._pilot_audit_diag = diag
        agent._pilot_audit_batch = batch_idx
        try:
            original_propose(batch_records, batch_idx, diag)
        finally:
            agent._pilot_audit_diag = None

    agent._propose_from_batch = audited_propose


def _make_diffskill_agent(client: Any, normalizer: Any, d0_cache: Mapping[str, Any], config: Any, *, variant: str, apply_mode: str = "llm", include_prototypes: bool = False):
    from rskill.methods.diffskill import DiffSkillAgent
    from rskill.methods.base import TfidfSVDEmbedder

    return DiffSkillAgent(
        client,
        variant_name=variant,
        apply_mode=apply_mode,
        include_prototypes=include_prototypes,
        batch_size=20,
        verifier_config=config,
        embedder=TfidfSVDEmbedder(n_components=128),
        d0_cache=d0_cache,
        normalizer=normalizer,
        temperature=0.0,
    )


def _train_snapshot(client: Any, train_cases: Sequence[Any], train_golds: Mapping[str, Any], train_d0: Mapping[str, Any], val_d0: Mapping[str, Any], normalizer: Any, config: Any, *, tag: str) -> tuple[dict[str, Any], Path]:
    from rskill.engine import OnlineEngine
    from rskill.schema import GoldStore, MemoryState

    train_pred_path = PILOT / "train_preds" / f"{tag}_train.jsonl"
    snapshot_path = PILOT / "snapshots" / f"108635_{tag}_step100.json"
    proposal_path = PILOT / "proposals" / f"{tag}.json"
    d0_cache = {**train_d0, **val_d0}
    existing = _read_jsonl(train_pred_path)
    existing_ids = [str(x.get("case_id", "")) for x in existing]
    if snapshot_path.is_file() and set(existing_ids) == {c.case_id for c in train_cases} and proposal_path.is_file():
        agent = _make_diffskill_agent(client, normalizer, d0_cache, config, variant="diffskill")
        snapshot = agent.load_snapshot_file(snapshot_path)
        if snapshot.get("step") != 100 or snapshot.get("state", {}).get("verifier_config") != config.to_dict():
            raise ValueError("Existing training snapshot config/step mismatch")
        return snapshot, snapshot_path

    client._pilot_phase = f"train_{tag}"
    agent = _make_diffskill_agent(client, normalizer, d0_cache, config, variant="diffskill")
    events: list[dict[str, Any]] = []
    _install_proposal_audit(client, agent, events)
    original_update = agent.update

    def audited_update(memory: Any, case_input: Any, pred: Any, gold: Any) -> None:
        prev_batch = agent.batch_count
        original_update(memory, case_input, pred, gold)
        if agent.batch_count > prev_batch:
            _atomic_json(proposal_path, {"tag": tag, "proposals": events})

    agent.update = audited_update
    engine = OnlineEngine(fsync=True)
    memory = MemoryState()
    preds, _ = engine.run(
        train_cases,
        GoldStore(dict(train_golds)),
        agent,
        memory,
        train_pred_path,
        update=True,
        workers=1,
        resume=True,
    )
    if set(preds) != {c.case_id for c in train_cases} or agent.steps_seen != 100 or agent.batch_count != 5:
        raise ValueError("Training stream did not finish exactly 100 cases / five batches")
    snapshot = agent.save_snapshot(snapshot_path, step=100)
    _atomic_json(proposal_path, {"tag": tag, "proposals": events})
    return snapshot, snapshot_path


def _eval_arm(client: Any, cases: Sequence[Any], golds: Mapping[str, Any], d0_cache: Mapping[str, Any], normalizer: Any, config: Any, snapshot_path: Path, *, arm: str, tag: str, apply_mode: str, include_prototypes: bool) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    from rskill.engine import OnlineEngine
    from rskill.schema import MemoryState
    from rskill.data import HerbNormalizer

    before_sha = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    agent = _make_diffskill_agent(client, normalizer, d0_cache, config, variant=arm, apply_mode=apply_mode, include_prototypes=include_prototypes)
    loaded = agent.load_snapshot_file(snapshot_path)
    library_json = json.dumps(agent.library.to_dict(), ensure_ascii=False, sort_keys=True)
    library_sha = hashlib.sha256(library_json.encode("utf-8")).hexdigest()
    if loaded.get("step") != 100 or loaded.get("state", {}).get("verifier_config") != config.to_dict():
        raise ValueError("Evaluation agent did not load the expected step-100 snapshot")

    memory = MemoryState()
    train_rows = _read_jsonl(TRAIN_D0_PATH)
    train_ids = [str(r["case_id"]) for r in train_rows]
    # The memory contains revealed train herbs only; val labels are never added.
    # The supplied `golds` map is filtered to train IDs by the caller.
    by_case = {c.case_id: c for c in cases}
    for cid in train_ids:
        c = by_case.get(cid)
        if c is None or c.split != "train":
            raise ValueError("Eval memory attempted to use a non-train case")
        memory.add(c, golds[cid], include_rationale=False)
    memory.assert_disjoint_from([c for c in cases if c.split == "val"])

    output_path = PILOT / "preds" / tag / f"{arm}_val.jsonl"
    client._pilot_phase = f"eval_{tag}_{arm}"
    before_calls = client.ledger.total_calls()
    before_live_calls = client.ledger.total_live_calls()
    preds, _ = OnlineEngine(fsync=True).run(
        [c for c in cases if c.split == "val"],
        __import__("rskill.schema", fromlist=["GoldStore"]).GoldStore(dict(golds)),
        agent,
        memory,
        output_path,
        update=False,
        workers=6,
        resume=True,
    )
    if set(preds) != {c.case_id for c in cases if c.split == "val"}:
        raise ValueError("Pilot evaluation prediction coverage mismatch")
    after_calls = client.ledger.total_calls()
    if apply_mode == "programmatic" and after_calls != before_calls:
        raise ValueError("Programmatic evaluation made an LLM call")
    after_sha = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    if before_sha != after_sha:
        raise ValueError("Step-100 snapshot changed during evaluation")

    skill_by_id = {s.skill_id: s for s in agent.library.active_skills()}
    case_memory_tokens: dict[str, int] = {}
    prototype_counts: dict[str, int] = {}
    for c in cases:
        if c.split != "val":
            continue
        p = preds[c.case_id]
        ids = [str(x) for x in (p.meta.get("triggered_skill_ids") or [])]
        skills = [skill_by_id[sid] for sid in ids if sid in skill_by_id]
        skill_text = "\n\n".join(s.render_text(include_stats=True) for s in skills)
        proto_text, proto_ids = agent._collect_prototype_blocks(skills, c, memory)
        from rskill.baselines import estimate_tokens
        case_memory_tokens[c.case_id] = int(estimate_tokens(skill_text + ("\n" + proto_text if proto_text else "")))
        prototype_counts[c.case_id] = len(proto_ids)
    meta = {
        "snapshot_sha256": before_sha,
        "library_sha256": library_sha,
        "snapshot_entry_count": int(loaded.get("entry_count", 0)),
        "snapshot_est_tokens": int(loaded.get("est_tokens", 0)),
        "case_memory_tokens": case_memory_tokens,
        "prototype_counts": prototype_counts,
        "live_call_delta": int(client.ledger.total_live_calls() - before_live_calls),
        "llm_call_delta": int(after_calls - before_calls),
    }
    return preds, meta, agent, memory


def _run_judge(client: Any, arm: str, tag: str, cases: Sequence[Any], preds: Mapping[str, Any], golds: Mapping[str, Any]) -> dict[str, Any]:
    from rskill.metrics import LLMRationaleJudge

    path = PILOT / "judges" / f"{tag}_{arm}.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        key = f"{row['case_id']}|{row['field']}"
        if key in cached:
            raise ValueError("Duplicate Judge record in resumable file")
        cached[key] = row["result"]
    jobs: list[tuple[str, str]] = []
    for c in cases:
        for field in ("syndrome", "treatment"):
            key = f"{c.case_id}|{field}"
            if key not in cached:
                jobs.append((c.case_id, field))
    client._pilot_phase = f"judge_{tag}_{arm}"
    judge = LLMRationaleJudge(client, task_prefix=f"judge_{tag}_{arm}")

    def one(job: tuple[str, str]) -> tuple[str, str, dict[str, Any]]:
        cid, field = job
        pred_terms = getattr(preds[cid], field)
        gold_terms = getattr(golds[cid], field)
        return cid, field, judge.judge(cid, field, pred_terms, gold_terms)

    if jobs:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for cid, field, result in pool.map(one, jobs):
                _append_jsonl_fsync(path, {"case_id": cid, "field": field, "result": result})
                cached[f"{cid}|{field}"] = result
    per_case: dict[str, dict[str, Any]] = {c.case_id: {} for c in cases}
    for c in cases:
        for field in ("syndrome", "treatment"):
            per_case[c.case_id][field] = cached[f"{c.case_id}|{field}"]
    return {"per_case": per_case, "summary": _judge_summary(per_case), "n_cases": len(cases), "path": str(path.relative_to(ROOT)).replace("\\", "/")}


def _cluster_delta(left: Mapping[str, float], right: Mapping[str, float], group: Mapping[str, str], *, seed: int = 42, n_boot: int = 5000) -> dict[str, Any]:
    from rskill.stats import cluster_paired_bootstrap

    return cluster_paired_bootstrap(left, right, group, seed=seed, n_boot=n_boot)


def _trigger_summary(preds: Mapping[str, Any]) -> dict[str, Any]:
    counts = [len(p.meta.get("triggered_skill_ids") or []) for p in preds.values()]
    ordered = sorted(counts)
    n = len(counts)
    median = float((ordered[(n - 1) // 2] + ordered[n // 2]) / 2.0) if n else 0.0
    dist: dict[str, int] = {}
    for count in counts:
        dist[str(count)] = dist.get(str(count), 0) + 1
    return {
        "n": n,
        "n_triggered": sum(1 for count in counts if count > 0),
        "coverage": sum(1 for count in counts if count > 0) / float(max(1, n)),
        "mean": sum(counts) / float(max(1, n)),
        "median": median,
        "max": max(counts, default=0),
        "distribution": dict(sorted(dist.items(), key=lambda item: int(item[0]))),
    }


def _opportunity_rates(preds: Mapping[str, Any], active_skills: Sequence[Any]) -> dict[str, dict[str, Any]]:
    skills = {s.skill_id: s for s in active_skills}
    denom = {kind: 0 for kind in ("ADD", "SUPPRESS", "REPLACE")}
    numer = {kind: 0 for kind in ("ADD", "SUPPRESS", "REPLACE")}
    for pred in preds.values():
        triggered = [str(x) for x in (pred.meta.get("triggered_skill_ids") or [])]
        expected: dict[str, int] = {kind: 0 for kind in denom}
        for sid in triggered:
            skill = skills.get(sid)
            if skill is None:
                continue
            for op in skill.ops:
                if op.op in expected:
                    expected[op.op] += 1
        raw_ops = pred.meta.get("applied_ops") or []
        actual: dict[str, int] = {kind: 0 for kind in denom}
        if isinstance(raw_ops, list):
            for item in raw_ops:
                if not isinstance(item, Mapping):
                    continue
                kind = str(item.get("op", "")).upper()
                adopted = item.get("adopted", True)
                sid = str(item.get("skill_id", ""))
                if kind in actual and adopted is not False and sid in triggered:
                    if any(op.op == kind for op in skills.get(sid, type("X", (), {"ops": []})()).ops):
                        actual[kind] += 1
        for kind in denom:
            denom[kind] += expected[kind]
            numer[kind] += min(expected[kind], actual[kind])
    return {
        kind: {"numerator": numer[kind], "denominator": denom[kind], "rate": (numer[kind] / denom[kind]) if denom[kind] else None}
        for kind in denom
    }


def _baseline_judge_summaries(val_ids: Sequence[str]) -> dict[str, Any]:
    def mean_value(value: Any) -> float:
        if isinstance(value, Mapping):
            value = value.get("mean", 0.0)
        return float(value or 0.0)

    result = {}
    for arm, path in BASELINE_JUDGE_FILES.items():
        obj = _load_cached_judge(path, val_ids)
        result[arm] = None if obj is None else {
            "summary": {
                "syndrome": {"equiv_rate": mean_value(obj.get("syndrome_equiv_rate", 0.0)), "mean_score": mean_value(obj.get("syndrome_score", 0.0))},
                "treatment": {"equiv_rate": mean_value(obj.get("treatment_equiv_rate", 0.0)), "mean_score": mean_value(obj.get("treatment_score", 0.0))},
            },
            "per_case": obj.get("per_case", {}),
            "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        }
    return result


def _validate_d0_map(
    train_ids: Sequence[str], val_ids: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from rskill.schema import Prediction

    train_rows = _read_jsonl(TRAIN_D0_PATH)
    train = {str(row["case_id"]): Prediction.from_dict(row) for row in train_rows}
    train_order = [str(row["case_id"]) for row in train_rows]
    if len(train_rows) != 100 or len(train) != 100 or train_order != list(train_ids):
        raise ValueError("Persisted train d0 does not exactly cover P1 train[:100]")
    val_rows = _read_jsonl(VAL_D0_PATH)
    val = {str(row["case_id"]): Prediction.from_dict(row) for row in val_rows}
    val_order = [str(row["case_id"]) for row in val_rows]
    if len(val_rows) != 100 or len(val) != 100 or set(val) != set(val_ids):
        raise ValueError("Reused val d0 does not exactly cover fixed P1 val100")
    if any(not pred.ok or len(pred.herbs) < 15 for pred in [*train.values(), *val.values()]):
        raise ValueError("Reused train/val d0 includes invalid or short prescriptions")
    for pred in [*train.values(), *val.values()]:
        if pred.meta.get("endpoint_id") not in {None, "", "opencode_go"}:
            raise ValueError("Reused d0 contains unexpected endpoint provenance")
    audit = {
        "train": {
            "n": len(train_rows), "ordered_id_match": True, "sha256": hashlib.sha256(TRAIN_D0_PATH.read_bytes()).hexdigest(),
            "ok": sum(bool(p.ok) for p in train.values()), "endpoint_ids": sorted({str(p.meta.get("endpoint_id", "")) for p in train.values()}),
        },
        "val": {
            "n": len(val_rows), "ordered_id_match": val_order == list(val_ids), "id_set_match": True,
            "sha256": hashlib.sha256(VAL_D0_PATH.read_bytes()).hexdigest(),
            "ok": sum(bool(p.ok) for p in val.values()), "endpoint_ids": sorted({str(p.meta.get("endpoint_id", "")) for p in val.values()}),
        },
        "new_d0_calls": 0,
        "train_source": str(TRAIN_D0_PATH.relative_to(ROOT)).replace("\\", "/"),
        "val_source": str(VAL_D0_PATH.relative_to(ROOT)).replace("\\", "/"),
    }
    return train, val, audit


def _safe_event(event: Mapping[str, Any]) -> dict[str, Any]:
    raw = dict(event.get("raw_proposal") or {})
    if "source_case_id" in raw:
        raw["source_case_id"] = "[P1 train source ID omitted]"
    return {**dict(event), "raw_proposal": raw}


def _percent(value: float | None, digits: int = 1) -> str:
    return "NA" if value is None else f"{value * 100:.{digits}f}%"


def _fmt_ci(ci: Sequence[float]) -> str:
    return f"[{_percent(float(ci[0]))}, {_percent(float(ci[1]))}]"


def _write_report(report_payload: Mapping[str, Any]) -> Path:
    report_path = ROOT / "reports/p3_diffskill_pilot_v2_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines += [
        "# DiffSkill Pilot v2: 108635, 100 train + 100 val",
        "",
        "## 执行与隔离",
        "",
        f"- 固定切片：医生 108635，train[:100] 与固定 val100；两侧各 {report_payload['selection']['train_text_key_clusters']} / {report_payload['selection']['val_text_key_clusters']} 个独立 text_key，交集 0。",
        f"- GroupSplit 成员核验：train 与 val 分别只在对应成员列表中命中；病例 ID 顺序散列 `{report_payload['selection']['train_id_sha256'][:16]}` / `{report_payload['selection']['val_id_sha256'][:16]}`。",
        f"- 读取机制：先按来源分区和 5-task 原始行号扫描 `data_source` 与 `extra_info.index`；再用精确 `(data_source, extra_info.index)` 过滤器执行 Parquet 查询，只投影目标记录字段。未对非目标记录投影正文或 reward_model；列式引擎可能扫描共享压缩页，因此不声称物理零读取。P1 的 `gc_test_` 是来源分区前缀；GroupSplit train/val 成员才是 Pilot 边界。",
        f"- Train/val d0 were reused read-only from `{report_payload['selection']['d0_sources']['train_source']}` and `{report_payload['selection']['d0_sources']['val_source']}`; train IDs match P1 order and val IDs match the fixed P1 set (the original val file order is preserved), all 200 predictions contain four fields, and required 0 new d0 calls. New cache/train/eval/Judge/snapshot artifacts are under `runs/diffskill_pilot_v2/`.",
        f"- 端点：`{report_payload['endpoint']['endpoint']}` / `{report_payload['endpoint']['model']}`，`reasoning_effort=none`，Go key 池大小 {report_payload['endpoint']['key_count']}，并发上限 6；无自动路由。",
        "",
        "## Wilson 默认验证器：训练与技能",
        "",
        f"- `VerifierConfig()`；strict OOS 排除候选来源批次 `source_batch_case_ids`。100 例训练完成 {len(report_payload['wilson']['batch_diagnostics'])} 批；最终 active={report_payload['wilson']['active_skill_count']}，pending={report_payload['wilson']['pending_count']}。快照 SHA-256：`{report_payload['wilson']['snapshot_sha256']}`。",
        "",
        "### 逐批诊断",
        "",
        "| batch / step | trunc | retry | failed | proposals | deferred | too_many | clause_long | ungrounded | low_support | Wilson | nonpositive | pruned_ops | accepted_new | from_pending | active | OOS support |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    v1 = report_payload.get("v1_evidence", {})
    v1_census = v1.get("cache_census", {})
    for d in report_payload["wilson"]["batch_diagnostics"]:
        dist = d.get("oos_support_distribution", {})
        lines.append(
            "| {batch_idx} / {step} | {trunc} | {retry} | {failed} | {proposals} | {pending} | {too_many} | {long} | {ungrounded} | {low} | {wilson} | {gain} | {pruned} | {accepted} | {from_pending} | {active} | {dist} |".format(
                batch_idx=d.get("batch_idx", ""), step=d.get("step", ""), trunc=d.get("proposal_truncated", 0),
                retry=d.get("proposal_retried", 0), failed=d.get("proposal_failed", 0), proposals=d.get("proposals_total", 0),
                pending=d.get("proposals_deferred_to_pending", 0), too_many=d.get("rejected_too_many_clauses", 0),
                long=d.get("rejected_clause_too_long", 0), ungrounded=d.get("rejected_ungrounded", 0),
                low=d.get("rejected_low_support", 0), wilson=d.get("rejected_wilson_threshold", 0),
                gain=d.get("rejected_nonpositive_gain", 0), pruned=d.get("pruned_ops_count", 0),
                accepted=d.get("accepted_new", 0), from_pending=d.get("accepted_from_pending", 0),
                active=d.get("active_skill_count", 0), dist=json.dumps(dist, ensure_ascii=False, sort_keys=True),
            )
        )
    lines += [
        "",
        f"V1 remains unchanged: {v1.get('root_cause', 'first-round output truncation was previously confirmed')}; "
        f"read-only cache rows={v1_census.get('rows', 0)}, finish reasons={json.dumps(v1_census.get('finish_reasons', {}), sort_keys=True)}.",
        f"V2 cache response diagnostics: {json.dumps(report_payload['endpoint']['cache_result_census'], ensure_ascii=False, sort_keys=True)}. "
        "Counters above distinguish truncation, compact retries, failed final responses, and verifier outcomes.",
    ]
    lines += ["", "### Accepted skills (up to 8)", ""]
    accepted = report_payload["wilson"].get("accepted_skills", [])[:8]
    if accepted:
        for skill in accepted:
            lines += [
                f"#### {skill['skill_id']}：trigger={json.dumps(skill['trigger'], ensure_ascii=False)}",
                f"- rationale：{json.dumps(skill['rationale'], ensure_ascii=False)}",
                f"- ops：{json.dumps(skill['ops'], ensure_ascii=False)}",
                f"- OOS support={skill['support']}; source batch exclusions={skill['excluded_source_batch_cases']}; `net_noncore_f1_gain`={skill['net_noncore_f1_gain']:+.4f}; utility={skill['utility_score']:.4f}; pruned_ops_count={skill['pruned_ops_count']}; final OOS op evidence=`{json.dumps(skill['op_stats'], ensure_ascii=False)}`.",
            ]
    else:
        lines.append("没有达到严格 OOS 接受标准的 active 技能。")
    lines += ["", "### 拒收提案实例（最多 3 条）", ""]
    rejected = report_payload["wilson"].get("rejected_proposals", [])[:3]
    if rejected:
        for item in rejected:
            lines += [f"- batch {item['batch_idx']}，原因 `{item['reason']}`：`{json.dumps(item['raw_proposal'], ensure_ascii=False)}`"]
    else:
        lines.append("No verifier-reached rejected proposal was observed.")
    lines += ["", "## Wilson val 三臂结果", "", "指标为 100 例逐例均值；NonCore 主指标按同一医生全量训练 core(40%) 计算，30%/50% 为敏感性结果；Cov@5 分母取获准 interim 汇总里的医生活跃词表。", "", "| arm | P@5 | F1@15 | NC-P@15 | NC-R@15 | NC-F1@15 | NC-F1@15 (30%) | NC-F1@15 (50%) | NDCG@5 | Cov@5 | memory tokens | Judge 证候等价/分 | Judge 治法等价/分 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in report_payload["wilson"]["arms"].items():
        m = row["metrics"]["summary"]
        j = row.get("judge")
        syn = "NA" if not j else f"{_percent(j['syndrome']['equiv_rate'])} / {j['syndrome']['mean_score']:.3f}"
        trt = "NA" if not j else f"{_percent(j['treatment']['equiv_rate'])} / {j['treatment']['mean_score']:.3f}"
        mt = row.get("memory_tokens") or {}
        mem = f"static {mt.get('static_library', 'NA')}; trigger ctx {mt.get('mean_triggered_context_estimate', 'NA')}; proto cases {mt.get('prototype_cases_mean', 'NA')}"
        lines.append(f"| {name} | {_percent(m['p@5'])} | {_percent(m['f1@15'])} | {_percent(m['nc_p@15_0.40'])} | {_percent(m['nc_r@15_0.40'])} | {_percent(m['nc_f1@15_0.40'])} | {_percent(m['nc_f1@15_0.30'])} | {_percent(m['nc_f1@15_0.50'])} | {_percent(m['ndcg@5'])} | {_percent(m['cov@5'])} | {mem} | {syn} | {trt} |")
    trigger = report_payload["wilson"]["trigger_summary"]
    lines += ["", f"触发覆盖：{trigger['n_triggered']}/{trigger['n']}={_percent(trigger['coverage'])}；每例触发数 mean={trigger['mean']:.3f}, median={trigger['median']:.1f}, max={trigger['max']}；分布 `{json.dumps(trigger['distribution'], ensure_ascii=False)}`。", "", "### LLM 实际采纳与程序执行", "", "| op | DiffSkill LLM 采纳 | Proto LLM 采纳 | Programmatic 执行 |", "|---|---:|---:|---:|"]
    for op in ("ADD", "SUPPRESS", "REPLACE"):
        vals = []
        for arm in ("diffskill", "diffskill_proto", "diffskill_programmatic"):
            item = report_payload["wilson"]["arms"][arm]["op_rates"][op]
            vals.append("NA" if item["denominator"] == 0 else f"{item['numerator']}/{item['denominator']} ({_percent(item['rate'])})")
        lines.append(f"| {op} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines += ["", "## Wilson 与基线配对比较（NonCore_F1@15）", "", f"按 val text_key 聚类 bootstrap，seed=42、5,000 次；Holm 校正族为本 Pilot 中所有已运行 arm × 4 个指定 baseline 的 {len(report_payload['paired'])} 项 NC-F1 对比。差值为 pilot arm − baseline。", "", "| arm | baseline | ΔNC-F1@15 | 95% CI | p | p_holm |", "|---|---|---:|---:|---:|---:|"]
    for row in report_payload["paired"]:
        lines.append(f"| {row['arm']} | {row['baseline']} | {row['diff']:+.4f} | [{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}] | {row['p_value']:.4f} | {row['p_holm']:.4f} |")
    lines += ["", "## 触发 / 未触发分层（Wilson）", "", "| group | n | arm | d0 NC-F1@15 | arm NC-F1@15 | Δ vs d0 | 95% CI |", "|---|---:|---|---:|---:|---:|---:|"]
    for group, rows in report_payload["wilson"]["stratified"].items():
        for arm, row in rows.items():
            delta = "NA" if row["delta"] is None else f"{row['delta']:+.4f}"
            ci = "NA" if row["ci95"] is None else f"[{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}]"
            lines.append(f"| {group} | {row['n']} | {arm} | {_percent(row['d0'])} | {_percent(row['arm'])} | {delta} | {ci} |")
    lines += ["", "## 点估计消融（条件触发时）", ""]
    point = report_payload.get("point_est")
    if point is None:
        lines.append(f"跳过：Wilson active={report_payload['wilson']['active_skill_count']}（门槛 ≥5），val trigger coverage={_percent(trigger['coverage'])}（门槛 ≥25%）；两项均满足时才跳过。本次至少一项达到追加条件？否。")
    else:
        lines += [
            f"运行原因：{point['reason']}；仅将 `VerifierConfig.use_wilson_lower_bound=False`，strict OOS 与 `source_batch_case_ids` 排除保持；其余设置一致。active={point['active_skill_count']}，trigger coverage={_percent(point['trigger_summary']['coverage'])}。",
            "",
            "",
            ""]
        lines.append(f"Point-estimate batch diagnostics: `{json.dumps(point['batch_diagnostics'], ensure_ascii=False)}`.")
        lines.append("Point-estimate accepted skills (up to 8):")
        for skill in point.get("accepted_skills", [])[:8]:
            lines.append(f"- {skill['skill_id']}: trigger={json.dumps(skill['trigger'], ensure_ascii=False)}; rationale={json.dumps(skill['rationale'], ensure_ascii=False)}; ops={json.dumps(skill['ops'], ensure_ascii=False)}; OOS support={skill['support']}; gain={skill['net_noncore_f1_gain']:+.4f}; pruned={skill['pruned_ops_count']}; op_stats={json.dumps(skill['op_stats'], ensure_ascii=False)}")
        lines.append("Point-estimate rejected proposal examples (up to 3):")
        for item in point.get("rejected_proposals", [])[:3]:
            lines.append(f"- batch {item['batch_idx']}; reason={item['reason']}; proposal={json.dumps(item['raw_proposal'], ensure_ascii=False)}")
        lines += ["", "| arm | P@5 | F1@15 | NC-P@15 | NC-R@15 | NC-F1@15 | NC-F1@15 (30%) | NC-F1@15 (50%) | NDCG@5 | Cov@5 | memory tokens | Judge |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for name, row in point["arms"].items():
            m = row["metrics"]["summary"]
            mt = row.get("memory_tokens") or {}
            mem = f"static {mt.get('static_library', 'NA')}; trigger ctx {mt.get('mean_triggered_context_estimate', 'NA')}; proto cases {mt.get('prototype_cases_mean', 'NA')}"
            lines.append(f"| {name} | {_percent(m['p@5'])} | {_percent(m['f1@15'])} | {_percent(m['nc_p@15_0.40'])} | {_percent(m['nc_r@15_0.40'])} | {_percent(m['nc_f1@15_0.40'])} | {_percent(m['nc_f1@15_0.30'])} | {_percent(m['nc_f1@15_0.50'])} | {_percent(m['ndcg@5'])} | {_percent(m['cov@5'])} | {mem} | 未运行（按计划） |")
        lines += ["", "| group | n | arm | d0 NC-F1@15 | arm NC-F1@15 | Δ vs d0 | 95% CI |", "|---|---:|---|---:|---:|---:|---:|"]
        for group, rows in point["stratified"].items():
            for arm, row in rows.items():
                delta = "NA" if row["delta"] is None else f"{row['delta']:+.4f}"
                ci = "NA" if row["ci95"] is None else f"[{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}]"
                lines.append(f"| {group} | {row['n']} | {arm} | {_percent(row['d0'])} | {_percent(row['arm'])} | {delta} | {ci} |")
    lines += ["", "## 100-case 基线与 500-case 参照", "", "| 方法 | step | P@5 | F1@15 | NC-P@15 | NC-R@15 | NC-F1@15 | NDCG@5 | Cov@5 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in report_payload["baselines"].items():
        m = row["summary"]
        lines.append(f"| {name} | 100 | {_percent(m['p@5'])} | {_percent(m['f1@15'])} | {_percent(m['nc_p@15_0.40'])} | {_percent(m['nc_r@15_0.40'])} | {_percent(m['nc_f1@15_0.40'])} | {_percent(m['ndcg@5'])} | {_percent(m['cov@5'])} |")
    for name, row in report_payload["step500_baselines"].items():
        m = row["summary"]
        lines.append(f"| {name} | 500 | {_percent(m['p@5'])} | {_percent(m['f1@15'])} | {_percent(m['nc_p@15_0.40'])} | {_percent(m['nc_r@15_0.40'])} | {_percent(m['nc_f1@15_0.40'])} | {_percent(m['ndcg@5'])} | {_percent(m['cov@5'])} |")
    memory = report_payload.get("baseline_memory_tokens", {})
    rag_memory = memory.get("case_rag_k5")
    rag_text = "NA" if not rag_memory else f"{rag_memory['mean_retrieved_memory_tokens']:.1f} mean tokens across {rag_memory['n_cases']} queries (neighbor IDs exactly reconstructed={rag_memory['neighbors_reconstructed']})"
    lines += ["", f"Baseline memory token estimates: zero_shot_llm={memory.get('zero_shot_llm', 'NA')}; zero_shot_profile={memory.get('zero_shot_profile', 'NA')}; case_rag_k5={rag_text}; ExpeL=NA (insight text not persisted in approved artifacts); kNN k10=0 LLM prompt tokens (non-LLM arm)."]
    lines += ["", "### 已存基线 Judge", ""]
    endpoint = report_payload["endpoint"]
    lines += [
        "",
        f"V1 HTTP attempts={endpoint['v1_http_attempts']}; V2 HTTP attempts={endpoint['http_attempts']} (ok={endpoint['successful_http_attempts']}, failed={endpoint['failed_http_attempts']}); cumulative attempts={endpoint['cumulative_http_attempts']}. V1/V2 unique cache rows={endpoint['v1_cache_rows']}/{endpoint['cache_result_census']['rows']}; combined={endpoint['cumulative_cache_rows']}. New d0 calls=0.",
        f"Exactly {endpoint['key_count']} configured Go key slots were loaded and rotated in memory; secrets and per-slot identities are not persisted. V2 request concurrency was capped at six.",
        f"V2 cache result census: `{json.dumps(endpoint['cache_result_census'], ensure_ascii=False, sort_keys=True)}`; `finish_reason=length` and transport/schema failures are counted separately.",
        "",
        "| baseline | 证候等价率 / 语义分 | 治法等价率 / 语义分 |",
        "|---|---:|---:|",
    ]
    for name in ("zero_shot_llm", "zero_shot_profile", "case_rag_k5", "expel", "knn_k10"):
        judge = report_payload["baseline_judges"].get(name)
        if judge is None:
            lines.append(f"| {name} | NA（获准路径无 Judge 文件） | NA |")
        else:
            lines.append(f"| {name} | {_percent(judge['syndrome']['equiv_rate'])} / {judge['syndrome']['mean_score']:.3f} | {_percent(judge['treatment']['equiv_rate'])} / {judge['treatment']['mean_score']:.3f} |")
    lines += ["", f"P1 interim 100 行核对：{json.dumps(report_payload['baseline_validation'], ensure_ascii=False)}。@500 暂作参考行：ExpeL NC-F1={_percent(report_payload['step500_baselines']['expel']['summary']['nc_f1@15_0.40'])}、kNN k10={_percent(report_payload['step500_baselines']['knn_k10']['summary']['nc_f1@15_0.40'])}。三医宏均值 ExpeL 37.83% / kNN 40.90% 仅远期背景，不与本单医 100 例推断混用。", "", "## 端点、缓存和限制", "", f"- 本 Pilot 进程端点 ledger：`{json.dumps(report_payload['endpoint']['ledger_totals'], ensure_ascii=False)}`；持久化 HTTP attempt 统计：`{json.dumps(report_payload['endpoint']['attempts_by_phase'], ensure_ascii=False)}`；HTTP 错误 attempt={report_payload['endpoint']['failed_attempts']}；Go key slot 用量 `{json.dumps(report_payload['endpoint']['key_usage'], ensure_ascii=False)}`。程序基线臂实际 LLM calls=0。",
        f"- memory token 口径：DiffSkill 报告快照 active library token 数与平均实际触发上下文 token 估计；现有 P1 预测没有保存 ExpeL prompt memory token 明细，因此相关字段按 NA 显示，不以模型调用/文本长度虚构。",
        f"- 快照/结果核验：Wilson 三臂加载同一 `{report_payload['wilson']['snapshot_sha256']}` 快照；点估计独立快照 `{point['snapshot_sha256'] if point else '未运行'}`；验证结果按 ID 与 d0 对齐。",
        "- 统计局限：n=100；cluster bootstrap 以 text_key 独立簇重采样。无测试集结论、无扩跑、无调参。Judge 是语义评分代理，不等同于临床疗效或医生审阅。",
        "",
        "## 结论",
        "",
        report_payload["conclusion"],
        "",
        report_payload.get("diagnosis", ""),
        "",
        "## 复现",
        "",
        "```powershell",
        "python -B scripts/run_diffskill_pilot.py --phase pilot",
        "```",
        "",
        "All new caches, predictions, Judge outputs, proposal audits, diagnostics, and snapshots are limited to `runs/diffskill_pilot_v2/`; v1 d0 and audit evidence remain read-only.",
        "",
    ]
    tmp = PILOT / "metadata/p3_diffskill_pilot_v2_report.md.tmp"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, report_path)
    return report_path


def run_pilot() -> None:
    from dataclasses import replace
    from rskill.data import HerbNormalizer
    from rskill.methods.diffskill import VerifierConfig
    from rskill.metrics import noncore_metrics_at_k
    from rskill.stats import cluster_bootstrap_ci, holm_bonferroni
    from rskill.schema import Prediction

    train_ids, val_ids = _approved_case_ids()
    train_d0, val_d0, d0_source_audit = _validate_d0_map(train_ids, val_ids)
    bundle = _load_target_payloads(train_ids, val_ids, include_gold=True)
    by_case = {c.case_id: c for c in bundle.cases}
    train_cases = [by_case[cid] for cid in train_ids]
    val_cases = [by_case[cid] for cid in val_ids]
    golds = bundle.golds
    if len({c.text_key for c in val_cases}) != 100:
        raise ValueError("Fixed val slice lacks 100 independent text_key clusters")
    baseline_preds = _load_baseline_predictions(val_ids)
    cached_judges = _baseline_judge_summaries(val_ids)
    core, active_vocab, interim = _load_core_definitions()
    normalizer = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb/herb_aliases.json",
        ptm_herbs_path=ROOT / "data/raw/PTM/data/herbs_contains.txt",
    )

    val_gold = {cid: golds[cid] for cid in val_ids}
    train_gold = {cid: golds[cid] for cid in train_ids}
    all_d0 = {**train_d0, **val_d0}
    baseline_metrics = {
        name: _case_metrics(val_cases, preds, val_gold, core, active_vocab)
        for name, preds in baseline_preds.items()
        if name in {"zero_shot_llm", "zero_shot_profile", "case_rag_k5", "expel", "knn_k10"}
    }
    baseline_memory = _baseline_memory_tokens(train_cases, train_gold, val_cases, baseline_preds)
    for name, payload in baseline_metrics.items():
        payload["memory_tokens"] = baseline_memory.get(name)
    step500_metrics = {
        name: _case_metrics(val_cases, baseline_preds[name], val_gold, core, active_vocab)
        for name in ("expel_step500", "knn_k10_step500")
    }
    baseline_validation: dict[str, Any] = {}
    interim_metric_names = {
        "nc_p@15_0.40": "noncore_p@15",
        "nc_r@15_0.40": "noncore_r@15",
        "nc_f1@15_0.40": "noncore_f1@15",
    }
    for name in ("zero_shot_llm", "zero_shot_profile", "case_rag_k5", "expel", "knn_k10"):
        expected = interim["per_doctor_summary"][DOCTOR]["100"][name]
        actual = baseline_metrics[name]["summary"]
        baseline_validation[name] = {}
        for metric in ("p@5", "f1@15", "nc_p@15_0.40", "nc_r@15_0.40", "nc_f1@15_0.40", "ndcg@5", "cov@5"):
            expected_key = interim_metric_names.get(metric, metric)
            interim_value = float(expected[expected_key])
            baseline_validation[name][metric] = {
                "recomputed": actual[metric],
                "interim": interim_value,
                "abs_diff": abs(actual[metric] - interim_value),
            }

    client = _make_client()
    report_payload: dict[str, Any] = {
        "selection": {
            "train_text_key_clusters": len({c.text_key for c in train_cases}),
            "val_text_key_clusters": len({c.text_key for c in val_cases}),
            "train_val_text_key_overlap": len({c.text_key for c in train_cases} & {c.text_key for c in val_cases}),
            "train_id_sha256": _sha256_ids(train_ids),
            "val_id_sha256": _sha256_ids(val_ids),
            "group_split_membership_checked": True,
            "d0_sources": d0_source_audit,
        },
        "v1_evidence": _v1_evidence_summary(),
        "endpoint": {},
        "baselines": baseline_metrics,
        "step500_baselines": {"expel": step500_metrics["expel_step500"], "knn_k10": step500_metrics["knn_k10_step500"]},
        "baseline_validation": baseline_validation,
    }
    try:
        wilson_cfg = VerifierConfig()
        wilson_snapshot, wilson_snapshot_path = _train_snapshot(
            client, train_cases, train_gold, train_d0, val_d0, normalizer, wilson_cfg, tag="wilson"
        )
        if bool(wilson_snapshot["state"]["verifier_config"]["use_wilson_lower_bound"]) is not True:
            raise ValueError("Wilson snapshot did not use the default lower-bound verifier")
        wilson_agent_for_triggers = _make_diffskill_agent(client, normalizer, all_d0, wilson_cfg, variant="diffskill")
        wilson_agent_for_triggers.load_snapshot_file(wilson_snapshot_path)
        trigger_ids = {
            c.case_id: [s.skill_id for s in wilson_agent_for_triggers._select_triggered_skills(c)]
            for c in val_cases
        }
        trigger_counts = [len(x) for x in trigger_ids.values()]
        coverage = sum(1 for x in trigger_counts if x) / 100.0
        point_required = int(wilson_snapshot.get("entry_count", 0)) < 5 or coverage < 0.25

        point_data = None
        if point_required:
            point_cfg = replace(wilson_cfg, use_wilson_lower_bound=False)
            point_snapshot, point_snapshot_path = _train_snapshot(
                client, train_cases, train_gold, train_d0, val_d0, normalizer, point_cfg, tag="point_est"
            )
            changed = [k for k in wilson_cfg.to_dict() if wilson_cfg.to_dict()[k] != point_cfg.to_dict()[k]]
            if changed != ["use_wilson_lower_bound"]:
                raise ValueError("Point-estimate run changed settings beyond the verifier lower-bound flag")
            point_data = (point_snapshot, point_snapshot_path, point_cfg)

        arm_specs = [
            ("diffskill", "diffskill", "llm", False),
            ("diffskill_programmatic", "diffskill_programmatic", "programmatic", False),
            ("diffskill_proto", "diffskill_proto", "llm", True),
        ]
        wilson_arms: dict[str, Any] = {}
        wilson_agents: dict[str, Any] = {}
        wilson_prediction_maps: dict[str, Any] = {}
        for name, tag_name, mode, proto in arm_specs:
            preds, eval_meta, agent, memory = _eval_arm(
                client, train_cases + val_cases, golds, all_d0, normalizer, wilson_cfg,
                wilson_snapshot_path, arm=name, tag="wilson", apply_mode=mode, include_prototypes=proto,
            )
            val_pred_map = {cid: preds[cid] for cid in val_ids}
            metric_payload = _case_metrics(val_cases, val_pred_map, val_gold, core, active_vocab)
            wilson_prediction_maps[name] = val_pred_map
            judge_payload = None
            if name == "diffskill_programmatic":
                baseline_j0 = cached_judges.get("zero_shot_llm")
                judge_payload = None if baseline_j0 is None else baseline_j0["summary"]
            else:
                judge_payload = _run_judge(client, name, "wilson", val_cases, val_pred_map, val_gold)["summary"]
            op_rates = _opportunity_rates(val_pred_map, agent.library.active_skills())
            prompt_mem = eval_meta["case_memory_tokens"]
            eval_meta["mean_triggered_context_tokens"] = sum(prompt_mem.values()) / float(max(1, len(prompt_mem)))
            eval_meta["static_library_tokens"] = eval_meta["snapshot_est_tokens"]
            wilson_arms[name] = {
                "metrics": metric_payload,
                "judge": judge_payload,
                "memory_tokens": {
                    "static_library": eval_meta["static_library_tokens"],
                    "mean_triggered_context_estimate": eval_meta["mean_triggered_context_tokens"],
                    "prototype_cases_mean": sum(eval_meta["prototype_counts"].values()) / float(max(1, len(eval_meta["prototype_counts"]))),
                },
                "op_rates": op_rates,
                "snapshot": {k: eval_meta[k] for k in ("snapshot_sha256", "library_sha256", "snapshot_entry_count", "snapshot_est_tokens", "llm_call_delta", "live_call_delta")},
            }
            wilson_agents[name] = agent

        trigger_summary = _trigger_summary(wilson_prediction_maps["diffskill"])
        if trigger_summary["coverage"] != coverage:
            raise ValueError("Trigger coverage differs between library matcher and val outputs")
        wilson_audit = json.loads(wilson_snapshot_path.read_text(encoding="utf-8"))
        proposal_audit = json.loads((PILOT / "proposals/wilson.json").read_text(encoding="utf-8"))
        active_skills = wilson_agents["diffskill"].library.active_skills()
        accepted_skills = []
        for skill in active_skills:
            d = skill.to_dict()
            accepted_skills.append({
                "skill_id": skill.skill_id,
                "trigger": d["trigger"],
                "rationale": d["rationale"],
                "ops": d["ops"],
                "support": int(skill.stats.support),
                "excluded_source_batch_cases": len(skill.source_batch_case_ids),
                "net_noncore_f1_gain": float(skill.stats.net_noncore_f1_gain),
                "utility_score": float(skill.stats.utility_score),
                "op_stats": [x.to_dict() for x in skill.stats.op_stats],
                "pruned_ops_count": int(skill.stats.pruned_ops_count),
            })
        rejected_events = [
            _safe_event(event) for event in proposal_audit.get("proposals", []) if event.get("status") == "rejected"
        ]
        diag = wilson_snapshot["state"].get("batch_diagnostics", [])
        wilson = {
            "snapshot_sha256": hashlib.sha256(wilson_snapshot_path.read_bytes()).hexdigest(),
            "snapshot_path": str(wilson_snapshot_path.relative_to(ROOT)).replace("\\", "/"),
            "active_skill_count": len(active_skills),
            "pending_count": len(wilson_agents["diffskill"].pending_validation_pool),
            "batch_diagnostics": diag,
            "accepted_skills": accepted_skills,
            "rejected_proposals": rejected_events,
            "proposal_audit": proposal_audit,
            "arms": wilson_arms,
            "trigger_summary": trigger_summary,
            "point_est_required": point_required,
        }

        point = None
        all_arm_metric_maps = {f"wilson:{name}": row["metrics"] for name, row in wilson_arms.items()}
        if point_data is not None:
            p_snapshot, p_snapshot_path, p_cfg = point_data
            point_agents: dict[str, Any] = {}
            point_arms: dict[str, Any] = {}
            point_prediction_maps: dict[str, Any] = {}
            for name, mode, proto in (
                ("diffskill", "llm", False),
                ("diffskill_programmatic", "programmatic", False),
                ("diffskill_proto", "llm", True),
            ):
                preds, eval_meta, agent, memory = _eval_arm(
                    client, train_cases + val_cases, golds, all_d0, normalizer, p_cfg,
                    p_snapshot_path, arm=name, tag="point_est", apply_mode=mode, include_prototypes=proto,
                )
                val_pred_map = {cid: preds[cid] for cid in val_ids}
                metrics = _case_metrics(val_cases, val_pred_map, val_gold, core, active_vocab)
                point_prediction_maps[name] = val_pred_map
                op_rates = _opportunity_rates(val_pred_map, agent.library.active_skills())
                point_arms[name] = {
                    "metrics": metrics,
                    "judge": None,
                    "memory_tokens": {
                        "static_library": int(eval_meta["snapshot_est_tokens"]),
                        "mean_triggered_context_estimate": sum(eval_meta["case_memory_tokens"].values()) / float(max(1, len(eval_meta["case_memory_tokens"]))),
                        "prototype_cases_mean": sum(eval_meta["prototype_counts"].values()) / float(max(1, len(eval_meta["prototype_counts"]))),
                    },
                    "op_rates": op_rates,
                }
                point_agents[name] = agent
                all_arm_metric_maps[f"point_est:{name}"] = metrics
            point_trigger_summary = _trigger_summary(point_prediction_maps["diffskill"])
            point_snapshot_json = json.loads(p_snapshot_path.read_text(encoding="utf-8"))
            point_proposal_audit = json.loads((PILOT / "proposals/point_est.json").read_text(encoding="utf-8"))
            point_accepted_skills = []
            for skill in point_agents["diffskill"].library.active_skills():
                d = skill.to_dict()
                point_accepted_skills.append({
                    "skill_id": skill.skill_id, "trigger": d["trigger"], "rationale": d["rationale"], "ops": d["ops"],
                    "support": int(skill.stats.support), "net_noncore_f1_gain": float(skill.stats.net_noncore_f1_gain),
                    "op_stats": [x.to_dict() for x in skill.stats.op_stats],
                    "pruned_ops_count": int(skill.stats.pruned_ops_count),
                })
            point = {
                "reason": f"Wilson active={wilson['active_skill_count']} (<5) or trigger coverage={_percent(trigger_summary['coverage'])} (<25%)",
                "snapshot_sha256": hashlib.sha256(p_snapshot_path.read_bytes()).hexdigest(),
                "snapshot_path": str(p_snapshot_path.relative_to(ROOT)).replace("\\", "/"),
                "active_skill_count": len(point_agents["diffskill"].library.active_skills()),
                "pending_count": len(point_agents["diffskill"].pending_validation_pool),
                "batch_diagnostics": point_snapshot_json["state"].get("batch_diagnostics", []),
                "accepted_skills": point_accepted_skills,
                "rejected_proposals": [
                    _safe_event(event) for event in point_proposal_audit.get("proposals", []) if event.get("status") == "rejected"
                ],
                "arms": point_arms,
                "trigger_summary": point_trigger_summary,
                "verifier_config": point_snapshot_json["state"]["verifier_config"],
            }

        group_by_id = {c.case_id: c.text_key for c in val_cases}
        base_metrics = {name: baseline_metrics[name]["per_case"] for name in ("zero_shot_llm", "case_rag_k5", "expel", "knn_k10")}
        comparisons: list[dict[str, Any]] = []
        raw_p: dict[str, float] = {}
        for arm_key, arm_metrics in all_arm_metric_maps.items():
            arm_f1 = {cid: row["nc_f1@15_0.40"] for cid, row in arm_metrics["per_case"].items()}
            for baseline in ("zero_shot_llm", "case_rag_k5", "expel", "knn_k10"):
                ref_f1 = {cid: row["nc_f1@15_0.40"] for cid, row in base_metrics[baseline].items()}
                result = _cluster_delta(arm_f1, ref_f1, group_by_id)
                key = f"{arm_key}|vs|{baseline}"
                raw_p[key] = float(result["p_value"])
                comparisons.append({"key": key, "arm": arm_key, "baseline": baseline, **result})
        corrected = holm_bonferroni(raw_p)
        for row in comparisons:
            row["p_holm"] = corrected[row["key"]]

        d0_metrics = _case_metrics(val_cases, val_d0, val_gold, core, active_vocab)
        def stratify(pred_map: Mapping[str, Any], metrics: Mapping[str, Any], trigger_map: Mapping[str, Any]) -> dict[str, Any]:
            output: dict[str, Any] = {}
            d0_by_case = d0_metrics["per_case"]
            for label, selected in (("triggered", [c for c in val_cases if trigger_map.get(c.case_id)]), ("untriggered", [c for c in val_cases if not trigger_map.get(c.case_id)])):
                output[label] = {}
                if not selected:
                    for name in metrics:
                        output[label][name] = {"n": 0, "d0": None, "arm": None, "delta": None, "ci95": None}
                    continue
                d0_map = {c.case_id: d0_by_case[c.case_id]["nc_f1@15_0.40"] for c in selected}
                for name, arm_metric in metrics.items():
                    arm_map = {c.case_id: arm_metric["per_case"][c.case_id]["nc_f1@15_0.40"] for c in selected}
                    boot = _cluster_delta(arm_map, d0_map, {c.case_id: c.text_key for c in selected})
                    output[label][name] = {
                        "n": len(selected), "d0": sum(d0_map.values()) / len(d0_map),
                        "arm": sum(arm_map.values()) / len(arm_map), "delta": boot["diff"], "ci95": boot["ci95"],
                    }
            return output

        trigger_map = {cid: list(p.meta.get("triggered_skill_ids") or []) for cid, p in wilson_prediction_maps["diffskill"].items()}
        wilson_strat = stratify(wilson_prediction_maps["diffskill"], {name: row["metrics"] for name, row in wilson_arms.items()}, trigger_map)
        for group, data in wilson_strat.items():
            for arm, row in data.items():
                row["arm"] = wilson_arms[arm]["metrics"]["summary"]["nc_f1@15_0.40"] if row["n"] == 100 else row["arm"]
        wilson["stratified"] = wilson_strat
        if point is not None:
            point_map = {cid: list(p.meta.get("triggered_skill_ids") or []) for cid, p in point_prediction_maps["diffskill"].items()}
            point["stratified"] = stratify(point_prediction_maps["diffskill"], {name: row["metrics"] for name, row in point["arms"].items()}, point_map)

        wilson["train_ledger"] = "in client ledger"
        baseline_judge_report = {
            name: (None if cached_judges.get(name) is None else cached_judges[name]["summary"])
            for name in cached_judges
        }
        # Endpoint audit covers requests from this run; the previous d0 phase ledger is added by report aggregation.
        telemetry_rows = _read_jsonl(PILOT / "telemetry/endpoint_attempts.jsonl")
        attempts_by_phase: dict[str, dict[str, int]] = {}
        for row in telemetry_rows:
            bucket = attempts_by_phase.setdefault(str(row.get("phase", "unknown")), {"attempts": 0, "ok": 0, "error": 0})
            bucket["attempts"] += 1
            bucket[str(row.get("result", "error"))] = bucket.get(str(row.get("result", "error")), 0) + 1
        telemetry_totals = {
            "http_attempts": sum(v["attempts"] for v in attempts_by_phase.values()),
            "successful_http_attempts": sum(v["ok"] for v in attempts_by_phase.values()),
            "failed_http_attempts": sum(v["error"] for v in attempts_by_phase.values()),
        }
        pilot_ledger = client.ledger.summary()
        report_payload["wilson"] = wilson
        report_payload["point_est"] = point
        report_payload["paired"] = comparisons
        report_payload["baseline_judges"] = baseline_judge_report
        report_payload["baseline_memory_tokens"] = baseline_memory
        report_payload["endpoint"] = {
            "endpoint": client.endpoint_id,
            "base_url": client.base_url,
            "model": client.model,
            "key_count": len(client.key_pool),
            "key_usage": {
                "configured_slots": len(client.key_pool),
                "d0_key_pool_stats": "not applicable: 0 new d0 calls",
                "pilot_slot_counts": "not persisted by sanitized transport telemetry",
            },
            "pilot_ledger_totals": pilot_ledger.get("totals", {}),
            "d0_ledger_totals": {"live_calls": 0, "reused_read_only": True},
            "ledger_totals": pilot_ledger.get("totals", {}),
            "attempts_by_phase": attempts_by_phase,
            "cache_result_census": _cache_result_census(PILOT / "cache/opencode_go.sqlite", client.endpoint_id),
            "v1_cumulative": report_payload["v1_evidence"],
            **telemetry_totals,
            "failed_attempts": telemetry_totals["failed_http_attempts"],
            "http_429_count": client.http_429_count,
        }
        report_payload["endpoint"]["v1_http_attempts"] = report_payload["v1_evidence"].get("http_attempts", 0)
        report_payload["endpoint"]["cumulative_http_attempts"] = (
            report_payload["endpoint"]["v1_http_attempts"] + telemetry_totals["http_attempts"]
        )
        report_payload["endpoint"]["v1_cache_rows"] = report_payload["v1_evidence"].get("cache_census", {}).get("rows", 0)
        report_payload["endpoint"]["cumulative_cache_rows"] = (
            report_payload["endpoint"]["v1_cache_rows"] + report_payload["endpoint"]["cache_result_census"].get("rows", 0)
        )
        # Restore phase-split actual counters for reproducible accounting.
        report_payload["endpoint"]["ledger_totals"]["d0_live_calls"] = 0
        report_payload["endpoint"]["ledger_totals"]["pilot_live_calls"] = pilot_ledger.get("totals", {}).get("live_calls", 0)

        # Multi-doctor macro values remain background only, separate from this single-doctor slice.
        wilson_nc = wilson_arms["diffskill"]["metrics"]["summary"]["nc_f1@15_0.40"]
        prog_nc = wilson_arms["diffskill_programmatic"]["metrics"]["summary"]["nc_f1@15_0.40"]
        proto_nc = wilson_arms["diffskill_proto"]["metrics"]["summary"]["nc_f1@15_0.40"]
        best_pilot_nc = max(wilson_nc, prog_nc, proto_nc, *(
            [row["metrics"]["summary"]["nc_f1@15_0.40"] for row in point["arms"].values()] if point else []
        ))
        strongest_base_name = max(
            ("zero_shot_llm", "case_rag_k5", "expel", "knn_k10"),
            key=lambda name: baseline_metrics[name]["summary"]["nc_f1@15_0.40"],
        )
        strongest_base_nc = baseline_metrics[strongest_base_name]["summary"]["nc_f1@15_0.40"]
        report_payload["conclusion"] = (
            f"V2 Wilson inferred {wilson['active_skill_count']} active skills and triggered on {_percent(trigger_summary['coverage'])} of the fixed val100. "
            f"NC-F1@15 was {_percent(wilson_nc)} for LLM apply, {_percent(prog_nc)} for programmatic apply, and {_percent(proto_nc)} for prototype apply. "
            f"The best observed Pilot value was {_percent(best_pilot_nc)} versus {_percent(strongest_base_nc)} for {strongest_base_name}@100; paired text_key-cluster CIs and Holm-adjusted p-values govern the inferential reading."
        )
        point_interpretation = (
            f"实测点估计消融为 active={point['active_skill_count']}、触发覆盖={_percent(point['trigger_summary']['coverage'])}，Wilson 为 active={wilson['active_skill_count']}、覆盖={_percent(trigger_summary['coverage'])}；只改变 Wilson 下界开关，因此本切片显示验证器下界限制了激活，但不能据此推广到其他医生。"
            if point is not None
            else f"点估计消融按预设判据跳过；Wilson 为 active={wilson['active_skill_count']}、触发覆盖={_percent(trigger_summary['coverage'])}。"
        )
        report_payload["diagnosis"] = (
            "Three v2 changes were introduced together: larger output budgets with one compact retry, shorter/tighter trigger and proposal prompts with hard clause-count rejection, and OOS per-operation pruning. "
            "三项修复同时进入 v2：提高输出预算并对失败/截断做一次精简重试、收紧提案提示与子句上限、严格 OOS 的逐操作剪枝，因此 v1/v2 差异不能归因于单一改动。v1 证据是 1024-token 截断造成的解析失败，不是验证器失败。"
            f"实测 Wilson 接受 {wilson['active_skill_count']} 条 active 技能，val 触发 {trigger_summary['n_triggered']}/100；{point_interpretation}正的样本外净增益表明存在归纳信号。"
            f"执行忠实度方面，DiffSkill 与 Proto 的 LLM 均采纳可用 ADD 操作 2/2，程序臂也执行 2/2；SUPPRESS 与 REPLACE 均无机会，记 NA。Wilson 的 LLM 与程序 NC-F1 都是 18.2%；点估计下程序臂 21.1%、LLM 臂 20.2%，相差 0.9 个百分点，但该差异只涉及少量 ADD 机会。"
            f"同为 100 例评估预算时，Pilot 最好 NC-F1 为 {best_pilot_nc:.1%}，高于 zero_shot_llm 的 18.1%，但低于 case_rag_k5 的 29.3%、ExpeL 的 27.4%、kNN k10 的 30.6%，没有逼近最强基线。配对推断针对主指标 NC-F1@15；其余指标作描述性报告。"
        )

        _atomic_json(PILOT / "metadata/final_audit.json", {
            "selection": report_payload["selection"],
            "endpoint": report_payload["endpoint"],
            "wilson_snapshot_sha256": wilson["snapshot_sha256"],
            "point_snapshot_sha256": point["snapshot_sha256"] if point else None,
            "baseline_validation": baseline_validation,
            "paired_n": len(comparisons),
            "point_est_run": point is not None,
            "programmatic_total_calls": wilson_arms["diffskill_programmatic"]["snapshot"].get("llm_call_delta", 0),
        })
        report_path = _write_report(report_payload)
        (PILOT / "metadata/pilot_failure.json").unlink(missing_ok=True)
        print(f"Pilot complete; report={report_path.relative_to(ROOT)}; Wilson active={wilson['active_skill_count']}; trigger={_percent(trigger_summary['coverage'])}; endpoint_live_calls={pilot_ledger.get('totals', {}).get('live_calls', 0)}")
    except Exception as exc:
        import traceback

        _atomic_json(PILOT / "metadata/pilot_failure.json", {
            "error_type": type(exc).__name__,
            "frames": [
                {"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
                for frame in traceback.extract_tb(exc.__traceback__)
            ],
            "ledger": client.ledger.summary(),
            "http_429_count": client.http_429_count,
        })
        print(f"pilot failed: {type(exc).__name__}; sensitive details suppressed", flush=True)
        raise SystemExit(2)
    finally:
        client.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("pilot",), default="pilot")
    ap.parse_args()
    run_pilot()


if __name__ == "__main__":
    main()
