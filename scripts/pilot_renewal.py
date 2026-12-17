"""Within training fold 42, do rank-relative mistakes recur in later windows?"""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from renewal_inputs import DOCS, ROOT, freeze, hashes, practice, store_arrays

from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.io import digest


def tally(matrix, y, m, center):
    hits = np.take_along_axis(y, matrix, 1)
    error = hits - hits.mean(axis=0)
    error -= center*error.mean(axis=1, keepdims=True)
    return np.bincount(matrix.ravel(), minlength=m), np.bincount(matrix.ravel(), error.ravel(), minlength=m)


def main():
    rows, bank, proof = practice("42")
    vocab = {w: i for i, w in enumerate(rows[0].vocabulary)}
    original, records, revealed, gold = bank["new"], [], [], []
    if (original < 0).any() or (bank["old"] < 0).any():
        raise ValueError("unexpected invalid case")
    windows = schedule(rows, 8)
    for i, pos in enumerate(windows):
        query = [rows[j] for j in pos]
        ranks = {"keep": original[pos]}
        if revealed:
            y = np.vstack(gold)
            for k, hist in bank.items():
                for center in (0, 1):
                    count, total = tally(hist[revealed], y, len(vocab), center)
                    for s in (30, 100, 300):
                        for w in (.25, .5, 1.):
                            key = f"{k}_{center}_{s}_{w}"
                            score = w*(total/(count+s))[original[pos]]-.15*np.log(np.arange(1, 21))
                            order = np.argsort(-score, axis=1, kind="stable")
                            ranks[key] = np.take_along_axis(original[pos], order, axis=1)
        folder = ROOT / "pilot" / str(i)
        meta = {"plan": plan(query), "arrays": hashes(ranks)}
        store_arrays(folder / "ranks.npz", ranks)
        freeze(folder / "proof.json", meta)
        if digest([(r.cid, r.herbs) for r in query]) != proof["source"]["targets"][i]:
            raise ValueError("changed references")
        y = encoded(query, vocab)
        counts = {k: int(np.take_along_axis(y, v[:, :5], 1).sum()) for k, v in ranks.items()}
        records.append({"proof": digest(meta), "hits": counts})
        revealed.extend(pos)
        gold.append(y)
    halves = {}
    for k, b in bank.items():
        p = sum(len(w) for w in windows[:4])
        v, y = b[revealed], np.vstack(gold)
        signals = []
        for sl in [slice(p), slice(p, None)]:
            count, total = tally(v[sl], y[sl], len(vocab), 0)
            signals.append(total/(count+100))
        halves[k] = float(np.corrcoef(*signals)[0, 1])
    report = {"n": len(rows), "history": records, "training": digest(proof), "correlation": halves,
              "code": digest(Path(__file__).read_text(encoding="utf8"))}
    freeze(DOCS / "pilot.json", report)
    print(halves)
    for k in records[-1]["hits"]:
        print(k, sum(x["hits"][k]-x["hits"]["keep"] for x in records[1:]))


if __name__ == "__main__":
    main()
