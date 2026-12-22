"""Process-local S1 offline gate and atomic files. No model or tokenizer imports."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/scaling_s1_zero_api"
GC = ROOT / "data/gancao_emr_rskill"
WORK = GC / "scaling_train_val_only.jsonl"
GOLD = GC / "scaling_val_rationale_gold.jsonl"
PTM = OUT / "ptm_train_val_only.jsonl"
UNIQUE = OUT / "ptm_unique_train_val.jsonl"
ORDER = OUT / "p1_order.json"
DOCS = ("108635", "124126", "182")
AUDIT = {"network_calls": 0, "api_calls": 0, "blocked_network_attempts": 0, "denied_events": {},
         "scope": "S1 process since guard activation: CPython socket/DNS audit denied before I/O; "
                  "no API client, tokenizer, model downloads or shell launch paths in experiment. "
                  "Not an OS packet trace or a machine-wide count."}


def require(ok, message="S1 invariant violated"):
    if not ok:
        raise ValueError(message)


def offline(mode):
    require(mode in {"prepare", "experiment", "unique", "test"})
    sys.dont_write_bytecode = True
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "ARROW_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

    def gate(event, args):
        if event.startswith("socket.") or event in ("urllib.Request", "http.client.connect"):
            AUDIT["blocked_network_attempts"] += 1
            counts = AUDIT["denied_events"]
            counts[event] = counts.get(event, 0) + 1
            raise PermissionError("S1: offline")
        if event == "open" and isinstance(args[0], (str, bytes, Path)):
            p = os.fsdecode(args[0]).lower().replace("\\", "/")
            if (p.endswith((".env", ".key", ".pem")) or p.startswith("//") or
                    (mode != "prepare" and any(part in "/" + p for part in (
                        "/data/raw/", "/data/processed/", "/splits.json", "/p1_3doc_", "/p1_single_doctor_")))):
                raise PermissionError("S1: source access denied")
    sys.addaudithook(gate)
    OUT.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(ROOT / "src/rskill/methods"))
    sys.path.insert(0, str(ROOT / "src"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def atomic(path, parts):
    temp = path.with_name(path.name + ".s1-part")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(parts)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def save(path, payload):
    atomic(path, [json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2), "\n"])


def save_rows(path, records):
    atomic(path, (json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                  for r in records))
