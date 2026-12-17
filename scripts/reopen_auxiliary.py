"""Project only revealed auxiliary cases onto the whole vocabulary before shortlisting."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bridge_inputs import DOCS as PARENT
from bridge_inputs import EXP, Record, freeze, isolate, texts, training
from scipy.sparse import csr_matrix

from tcm_evo.caseskills import moments, readings
from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.io import digest, directory_lock, read_json

ROOT = EXP / "reopen"
DOCS = PARENT.parent / "reopen"
BOOK = ROOT / "history"
SMOOTH = {3: .05, 4: .005}
MODES = ("near", "long")


def joint(past, queries, view, batch=128):
    isolate(past, queries)
    if not past or not queries or view not in MODES or batch < 1:
        raise ValueError("missing or unsupported reading")
    names = past[0].vocabulary
    if any(c.vocabulary != names for c in [*past, *queries]):
        raise ValueError("different label space")
    x, z = moments.factors(past, queries, view)
    targets = csr_matrix(encoded(past, {h: i for i, h in enumerate(names)}).T)
    prior = np.asarray(targets.sum(1)).ravel() / len(past)
    out = {view+str(k): np.empty((len(queries), len(names)), np.float32) for k in SMOOTH}
    for j in range(0, len(queries), batch):
        sl = slice(j, j+batch)
        similarity = (z[sl] @ x.T).toarray()
        weight = similarity*similarity
        for k, strength in SMOOTH.items():
            weight *= similarity
            mass = weight.sum(1, keepdims=True)
            out[view+str(k)][sl] = ((targets @ weight.T).T - mass*prior)/(mass+strength)
    return out


def store_arrays(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez(stream, **data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def hashes(data):
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("non-finite evidence")
    return {k: array_hash(v) for k, v in data.items()}


def prepare():
    past = training()
    names, universe = past[0].vocabulary, texts()
    rows = [Record("text_"+str(j), "blind", (), "", names, t) for j, t in enumerate(universe)]
    old = read_json(PARENT / "lock.json")["auxiliary"]
    if (digest(universe) != old["queries"] or digest(names) != old["vocab"]
            or digest([(r.cid, r.key, r.herbs) for r in past]) != old["training"]):
        raise ValueError("different revealed history")
    config = {"auxiliary": digest(old), "queries": digest(plan(rows)),
              "code": {p.name: digest(p.read_text(encoding="utf8")) for p in
                       [Path(__file__), Path(moments.__file__), Path(readings.__file__)]}}
    with directory_lock(BOOK):
        freeze(BOOK / "inputs.json", config)
        for mode in MODES:
            meta, file = BOOK / (mode+".json"), BOOK / (mode+".npz")
            if not meta.exists():
                print("project", mode, len(rows), len(past), flush=True)
                bank = joint(past, rows, mode)
                store_arrays(file, bank)
                freeze(meta, {"inputs": digest(config), "values": hashes(bank)})
                del bank
            with np.load(file, allow_pickle=False) as reader:
                if read_json(meta) != {"inputs": digest(config), "values": hashes(dict(reader))}:
                    raise ValueError("corrupt readings")
            print("verified", mode, digest(read_json(meta)), flush=True)


if __name__ == "__main__":
    prepare()
