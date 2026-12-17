"""Prospectively check whether partners explain residual misses on one training stream."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from pilot_middle import DOCS, ROOT, freeze, hashes, restore, store_arrays

from tcm_evo.caseskills import encounters
from tcm_evo.caseskills.reading_stream import array_hash, schedule
from tcm_evo.caseskills.renewal import results
from tcm_evo.caseskills.transfer import encoded, plan, verify_split
from tcm_evo.io import digest, directory_lock, read_json


def pilot(rows, bank, proof, folder):
    verify_split(rows, [])
    memory = encounters.Encounters(rows[0].vocabulary)
    ids = {v: i for i, v in enumerate(memory.vocab)}
    data = {"source": proof, "code": {f.name: digest(f.read_text(encoding="utf8"))
                                    for f in (Path(__file__), Path(encounters.__file__))}, "history": []}
    for i, pos in enumerate(schedule(rows, 8)):
        group = [rows[j] for j in pos]
        before = bank["new"][pos]
        ranks = {"keep": before}
        for depth in (10, 20):
            for penalty in (10, 100):
                lookup = memory.read(group, before, depth=depth, shrink=penalty)
                for k, signal in lookup.items():
                    for scale in (-1., .25, 1., 3.):
                        label = f"{k}/{depth}/{penalty}/{scale}"
                        ranks[label] = encounters.reorder(before, bank["confidence"][pos], signal*scale,
                                                          np.zeros(len(pos), bool))
        path = folder / str(i)
        meta = {"plan": digest(plan(group)), "policies": hashes(ranks), "parent": proof}
        if not (path / "receipt.json").exists():
            store_arrays(path / "predictions.npz", ranks)
        freeze(path / "receipt.json", meta)
        with np.load(path / "predictions.npz", allow_pickle=False) as saved:
            submitted = dict(saved)
        if hashes(submitted) != meta["policies"] or read_json(path / "receipt.json") != meta:
            raise ValueError("different exercises")
        y = encoded(group, ids).astype(bool)
        record = {"n": len(group), "receipt": digest(meta), "outcomes": array_hash(y), "items": results(submitted, y)}
        data["history"].append(record)
        memory.add(group, submitted["keep"], y)
    return data


if __name__ == "__main__":
    root = ROOT / "encounters"
    with directory_lock(root):
        report = pilot(*restore("42", "practice"), root)
        freeze(DOCS / "pairs.json", report)
        scores = {k: sum(r["items"][k][2] for r in report["history"]) for k in report["history"][0]["items"]}
        print(sorted(scores.items(), key=lambda z: -z[1])[:6])
        print(sorted(scores.items(), key=lambda z: z[1])[:6])
