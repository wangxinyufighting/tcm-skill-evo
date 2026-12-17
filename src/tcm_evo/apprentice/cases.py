"""Local PTM projections and strictly pre-reveal commitments."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from ..data.dataset import clean_text, text_key
from ..io import digest, read_json, save_json

FILE = Path("data/processed/cases.jsonl")
ROOT = Path("runs/apprentice")
DOCS = Path("docs/apprentice")
WIDTH = 16
BLOCKS = 4


@dataclass(frozen=True)
class Observation:
    cid: str
    split: str
    text: str

    @property
    def key(self):
        return text_key(self.text)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


def project(row):
    return Observation(row["cid"], row["split"], clean_text(row["desc"]))


def cohort(path=FILE):
    pool = defaultdict(list)
    with path.open(encoding="utf8") as f:
        for line in f:
            obs = project(json.loads(line))
            if obs.split in ("train", "val"):
                pool[obs.split].append(obs)
    seen = {o.key for o in pool["train"]}
    parts = {}
    for split in ("train", "val"):
        eligible = {}
        for row in sorted(pool[split], key=lambda r: digest(["case-study-17", r.cid])):
            if (10 <= len(row.text) <= 65 and any(w in row.text for w in "咳嗽喘")
                    and any(w in row.text for w in "痰涎") and (split == "train" or row.key not in seen)):
                eligible.setdefault(row.key, row)
        parts[split] = list(eligible.values())
    train = parts["train"][:WIDTH*BLOCKS]
    if len(train) != WIDTH*BLOCKS or not parts["val"]:
        raise ValueError("insufficient distinct cases")
    isolate(train, parts["val"])
    return [train[i:i+WIDTH] for i in range(0, len(train), WIDTH)], parts["val"]


def isolate(past, future):
    if any(row.split != "train" for row in past):
        raise ValueError("only revealed training observations")
    rows = [*past, *future]
    if len({row.cid for row in rows}) != len(rows) or len({row.key for row in rows}) != len(rows):
        raise ValueError("case or normalized description overlap")


def freeze(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError("conflicting artifact: "+path.name)
    else:
        save_json(path, data)


def seal(folder, rows, policy, predictions):
    if not rows or len({r.split for r in rows}) != 1:
        raise ValueError("mixed or empty batch")
    isolate([], rows)
    if not predictions or any(len(v) != len(rows) for v in predictions.values()):
        raise ValueError("missing forecasts")
    doc = {"plan": [r.to_dict() for r in rows], "policy": digest(policy), "predictions": predictions}
    freeze(folder / "sealed.json", doc)
    return digest(doc)


def reveal(folder, rows, receipt, path=FILE):
    sealed = read_json(folder / "sealed.json")
    if digest(sealed) != receipt or sealed["plan"] != [r.to_dict() for r in rows]:
        raise ValueError("unsealed reference")
    pending = {r.cid: r for r in rows}
    targets = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            record = json.loads(line)
            cid = record["cid"]
            if cid in pending:
                if project(record) != pending.pop(cid):
                    raise ValueError("case changed")
                targets[cid] = list(dict.fromkeys(record["herbs"]))
    if pending or any(not y for y in targets.values()):
        raise ValueError("missing reference")
    return [targets[r.cid] for r in rows], sealed["predictions"]


def append_history(history, rows, targets):
    isolate([Observation.from_dict(p["case"]) for p in history]+rows, [])
    for r, y in zip(rows, targets, strict=True):
        history.append({"case": r.to_dict(), "herbs": y})
