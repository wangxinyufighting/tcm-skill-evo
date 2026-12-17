"""Transfer ONLY the frozen PTM routing decision to a fresh, full-vocabulary reader."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import _bootstrap  # noqa: F401
import numpy as np
from outpatient_history import DOCS, ROOT, hashes, history, m, o, store_arrays
from scipy.sparse import csr_matrix

from tcm_evo.caseskills import moments
from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.io import digest, directory_lock, read_json

PARENT = DOCS.parent / "portability/lock.json"


def rank(prefix, y, rows):
    o.patient_check(prefix, rows)
    route = read_json(PARENT)["programs"]["agent"]
    if route["default"] != "cross_1" or route["exceptions"] != {"weak": "long3_1"}:
        raise ValueError("different source rule")

    def wrap(c):
        return SimpleNamespace(text=c.cc+"。"+c.hpi)

    views = [moments.factors(list(map(wrap, prefix)), list(map(wrap, rows)), kind) for kind in ("near", "long")]
    out = {"ptm_route": [], "ptm_cross": [], "ptm_long": []}
    p = y.mean(0).astype(np.float32)
    target = csr_matrix(y.T, dtype=np.float32)
    for i in range(0, len(rows), 128):
        a, b = [(q[i:i+128] @ x.T).toarray() for x, q in views]
        cross = a*b*((a+b)*.5)
        cube = b*b*b
        weak = cube.sum(axis=1, keepdims=True) < .02
        default = m.top(m.vote(cross, target, p, prior=.05))
        alternative = m.top(m.vote(cube, target, p, prior=.05))
        out["ptm_route"].append(np.where(weak, alternative, default))
        out["ptm_long"].append(alternative)
        out["ptm_cross"].append(default)
    return {k: np.vstack(v) for k, v in out.items()}


def source():
    return {p.name: digest(p.read_text(encoding="utf8")) for p in
            (Path(__file__), PARENT, Path(moments.__file__), Path(moments.readings.__file__),
             Path(moments.motifs.__file__))}


def build():
    prefix, y, _, _ = history()
    rows = o.load("val")+o.load("test")
    values = rank(prefix, y, rows)
    record = {"training": o.plan(prefix), "feedback": array_hash(y), "queries": o.plan(rows), "code": source(),
              "rankings": hashes(values)}
    o.freeze(ROOT / "transfer/meta.json", record)
    store_arrays(ROOT / "transfer/ptm.npz", values)
    print(digest(record))


def saved():
    rows = o.load("val")
    with np.load(ROOT / "transfer/ptm.npz", allow_pickle=False) as f:
        result = dict(f)
    meta = read_json(ROOT / "transfer/meta.json")
    train = read_json(DOCS / "evidence.json")["final"]
    if (hashes(result) != meta["rankings"] or meta["queries"] != o.plan(rows+o.load("test"))
            or meta["training"] != train["rows"] or meta["feedback"] != train["labels"] or meta["code"] != source()):
        raise ValueError("changed transfer")
    return meta, {"val": {k: v[:len(rows)] for k, v in result.items()},
                  "test": {k: v[len(rows):] for k, v in result.items()}}


if __name__ == "__main__":
    with directory_lock(ROOT / "transfer"):
        build()
