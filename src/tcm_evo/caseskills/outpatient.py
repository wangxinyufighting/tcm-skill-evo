"""Patient-disjoint benchmark adapter. No patient text or identifier is part of an agent packet."""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..io import digest, read_json, save_json
from .reading_stream import array_hash

REV = "67bbf081d9ebe69f58594fccc0ac55d2af7d8803"
HOME = "https://huggingface.co/datasets/johnson/TCM-Andrology-EMR"
RAW = Path("runs/upstream/andrology")
ROOT = Path("runs/exp/outpatient")
DOCS = Path("docs/case_skills/outpatient")
FILES = {
    "B1_全局常量方.jsonl": "2015a5b4e8fb29e17eef5c925169672043d0e664ce25da61ca8c0d9d5f7088b8",
    "B2_西医诊断检索.jsonl": "be932edb8c2cc82bce78608aced4b7d656cb3bd95ada7bf335cc79ce74c67a84",
    "B3_性别年龄检索.jsonl": "7f55eba18ac9419bd42f82b5be7002473fee9c7dec8265f76a84dd1f20d2f772",
    "B4_西医诊断+性别年龄.jsonl": "402b1d69907bd58b2ee30c194f85cdbe33404074c7d54d65d535869f319086dc",
    "herb_vocab.json": "f3249ef16102ce8934ab3194e1386ddd87735fdb1eb1dcfdf742a5e11e45591e",
    "LICENSE-DATA": "f7e2ae2d122d3d23f30ba5922dc3d9e9c412e12d8ecd19f4506feaf5d70a33ca",
    "R0_端到端规则.jsonl": "66b9cd8aad391fe5064ae35460d3cff5b9ca2d017a830b306be27e06952b6ac7",
    "README.md": "3104943ae73b6eaddbb75fc77b381707a049bac5ea815305f4aceabca311196f",
    "ref_test.jsonl": "004a2ef3ec3b1dccac438572e2a3c6ddca9253f4011eb25f61d321ace90c3f5f",
    "ref_train.jsonl": "e6bdfb86df9a061e759885d2aed707a5a831acd7e7da375f96d40cd882c6d7b0",
    "ref_val.jsonl": "35272091ce26689e4ed51bae4523d2cdaada88daa7c8681f4177b808e75ee281"
}
SIZES = {"train": (21484, 7968), "val": (2675, 996), "test": (2764, 997)}


def freeze(file, values):
    if file.exists():
        if read_json(file) != values:
            raise ValueError(f"changed record {file.name}")
    else:
        save_json(file, values)


def readfile(name, root=RAW):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError("unexpected external file")
    return data.decode("utf8")


def download(root=RAW):
    """Download pinned files once. No password or API key needed."""
    import tempfile
    from urllib.parse import quote

    root.mkdir(parents=True, exist_ok=True)
    for key, expected in FILES.items():
        path = root / key
        if not path.exists():
            prefix = "data/preds/" if key.startswith(("R0", "B")) else ""
            if key.startswith(("ref_", "herb_")):
                prefix = "data/"
            with urllib.request.urlopen(f"{HOME}/resolve/{REV}/{prefix}{quote(key)}", timeout=120) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("incomplete download or changed version")
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
                tmp.write(data)
            os.replace(tmp.name, path)
        readfile(key, root)


@dataclass(frozen=True)
class Visit:
    cid: int
    patient: str
    split: str
    cc: str
    hpi: str
    diagnoses: tuple[str, ...]

    @classmethod
    def project(cls, record, split):
        # Exclude TCM diagnoses, visit history, dates and demographic metadata.
        return cls(record["rid"], record["pid"], split, record["cc"], record["hpi"],
                   tuple(sorted(set(record["wm_dx"]))))


def load(split):
    """One-way projection of the source JSONL. No label is exposed by Visit."""
    if split not in SIZES:
        raise ValueError("unknown split")
    return [Visit.project(json.loads(line), split) for line in readfile(f"ref_{split}.jsonl").splitlines()]


def vocabulary():
    words = sorted(json.loads(readfile("herb_vocab.json"))["vocab"])
    if len(words) != len(set(words)) or len(words) != 462:
        raise ValueError("unexpected external vocabulary")
    return tuple(words)


def patient_check(history, query):
    if any(c.split != "train" for c in history):
        raise ValueError("only revealed train history")
    if {c.patient for c in history} & {c.patient for c in query}:
        raise ValueError("patient overlap")
    if len({c.cid for c in [*history, *query]}) != len(history)+len(query):
        raise ValueError("visit overlap")


def audit():
    parts = {s: load(s) for s in SIZES}
    ids, patients = set(), set()
    sizes = {}
    for split, rows in parts.items():
        owners = {r.patient for r in rows}
        visits = {r.cid for r in rows}
        if (patients & owners or ids & visits or (len(visits), len(owners)) != SIZES[split]
                or len(visits) != len(rows) or not all(r.patient for r in rows)):
            raise ValueError("invalid patient assignment")
        sizes[split] = [len(rows), len(owners)]
        ids.update(visits)
        patients.update(owners)
    return {"n": sizes, "vocabulary": len(vocabulary()), "revision": REV, "files": digest(FILES)}


def schedule(rows, warm=12000, windows=8):
    patient_check(rows, [])
    records = defaultdict(list)
    for row in rows:
        records[row.patient].append(row)
    groups = sorted(records, key=lambda x: hashlib.sha256(("outpatient-1234/"+x).encode()).digest())
    prefix = []
    trials = [[] for _ in range(windows)]
    for owner in groups:
        block = prefix if len(prefix) < warm else min(trials, key=len)
        block.extend(records[owner])
    if not prefix or not all(trials):
        raise ValueError("too few patients")
    return prefix, trials


def plan(rows):
    return digest([(c.cid, c.patient, c.split, c.cc, c.hpi, c.diagnoses) for c in rows])


def submit(folder, rows, rankings, policy):
    """Atomic blind submission. The receipt includes every indexed row and candidate order."""
    if not rankings or not rows or len({c.split for c in rows}) != 1:
        raise ValueError("empty or mixed submission")
    patient_check([], rows)
    for rank in rankings.values():
        if (rank.shape != (len(rows), 20) or rank.dtype.kind not in "iu" or rank.min() < 0
                or rank.max() >= 462 or (np.diff(np.sort(rank), axis=1) == 0).any()):
            raise ValueError("invalid ranking")
    receipt = {"plan": plan(rows), "size": len(rows), "policy": digest(policy),
               "matrices": {k: array_hash(v) for k, v in rankings.items()}}
    file = folder / "predictions.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as saved:
            if receipt["matrices"] != {k: array_hash(v) for k, v in saved.items()}:
                raise ValueError("conflicting predictions")
    else:
        import tempfile

        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            np.savez_compressed(tmp, **rankings)
        os.replace(tmp.name, file)
    freeze(folder / "receipt.json", receipt)
    return digest(receipt)


def opened(folder, rows, stamp):
    meta = read_json(folder / "receipt.json")
    if (digest(meta) != stamp or meta["plan"] != plan(rows) or not meta["matrices"]
            or meta["size"] != len(rows) or len({r.split for r in rows}) != 1):
        raise ValueError("missing blind commitment")
    with np.load(folder / "predictions.npz", allow_pickle=False) as stored:
        ranks = dict(stored)
    if meta["matrices"] != {k: array_hash(v) for k, v in ranks.items()}:
        raise ValueError("changed predictions")
    return ranks


def reveal(folder, rows, stamp):
    ranks = opened(folder, rows, stamp)
    split = rows[0].split
    ids = {r.cid: i for i, r in enumerate(rows)}
    lookup = {name: j for j, name in enumerate(vocabulary())}
    y = np.zeros((len(rows), len(lookup)), bool)
    for line in readfile(f"ref_{split}.jsonl").splitlines():
        row = json.loads(line)
        if row["rid"] in ids:
            i = ids.pop(row["rid"])
            if Visit.project(row, split) != rows[i]:
                raise ValueError("source row changed")
            y[i, [lookup[h] for h in row["rx"]]] = True
    if ids or not y.any(1).all():
        raise ValueError("missing reference")
    return y, ranks


def warm_up(root=ROOT):
    prefix, trials = schedule(load("train"))
    folder = root / "cold"
    order = sorted(range(462), key=lambda i: digest(["constant", i]))[:20]
    rankings = {"constant": np.tile(np.array(order, np.int16), (len(prefix), 1))}
    stamp = submit(folder, prefix, rankings, {"order": order})
    y, _ = reveal(folder, prefix, stamp)
    return prefix, trials, y, stamp


def aggregate(rows, y):
    return {"n": len(rows), "patients": len({r.patient for r in rows}),
            "cc_unique": len({r.cc for r in rows}), "hpi_unique": len({r.hpi for r in rows}),
            "dx_unique": len({r.diagnoses for r in rows}), "labels": int(y.any(0).sum()),
            "cardinality_quantiles": np.quantile(y.sum(1), [.1, .25, .5, .75, .9]).tolist(),
            "hpi_quantiles": np.quantile([len(r.hpi) for r in rows], [.1, .25, .5, .75, .9]).tolist(),
            "top20_share": float(np.sort(y.sum(0))[-20:].sum()/y.sum())}
