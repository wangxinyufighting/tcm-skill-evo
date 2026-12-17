"""Prepare blinded outpatient evidence from the public patient-separated files, with no LLM calls."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from reopen_auxiliary import hashes, store_arrays

from tcm_evo.caseskills import outpatient as o
from tcm_evo.caseskills import outpatient_memory as m
from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.io import digest, directory_lock, read_json

ROOT = o.ROOT
DOCS = o.DOCS


def bank(history, y, query, tag):
    o.patient_check(history, query)
    folder = ROOT / "memory" / tag
    meta = {"history": o.plan(history), "labels": array_hash(y), "queries": o.plan(query),
            "code": {p.name: digest(p.read_text(encoding="utf8")) for p in
                     (Path(o.__file__), Path(m.__file__), Path(__file__))}}
    with directory_lock(folder):
        record, path = folder / "source.json", folder / "reads.npz"
        if not record.exists():
            features = m.read(history, y, query)
            store_arrays(path, features)
            o.freeze(record, {**meta, "data": hashes(features)})
        with np.load(path, allow_pickle=False) as f:
            features = dict(f)
        if read_json(record) != {**meta, "data": hashes(features)}:
            raise ValueError("changed aggregate evidence")
        return features, digest(read_json(record))


def panel(rankings, y):
    return {k: [int(np.take_along_axis(y, v[:, :cut], 1).sum()) for cut in (5, 10, 20)]
            for k, v in rankings.items()}


def pilot():
    prefix, trials, y, stamp = o.warm_up()
    report = {"cold": stamp, "history": o.aggregate(prefix, y), "windows": [], "audit": o.audit()}
    for i, rows in enumerate(trials[:2]):
        signals, source = bank(prefix, y, rows, str(i))
        probe = {k: m.top(signals[k]) for k in m.READERS}
        folder = ROOT / "discovery" / str(i)
        receipt = o.submit(folder, rows, probe, {"bank": source})
        outcome, sealed = o.reveal(folder, rows, receipt)
        if hashes(probe) != hashes(sealed):
            raise ValueError("changed predictions")
        hits = panel(sealed, outcome)
        report["windows"].append({"n": len(rows), "receipt": receipt, "source": source, "hits": hits,
                                  "feedback": array_hash(outcome)})
        prefix = [*prefix, *rows]
        y = np.vstack((y, outcome))
        print(i, hits, flush=True)
    o.freeze(DOCS / "pilot.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "audit", "pilot"))
    a = parser.parse_args()
    if a.action == "download":
        o.download()
    if a.action == "pilot":
        pilot()
    else:
        print(o.audit())
