"""Training-only sensitivity of label error correction to the confidence representation."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from renewal_inputs import DOCS, ROOT, freeze, hashes, practice, store_arrays
from renewal_margin import recover

from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.io import digest


def main():
    rows, bank, proof = practice("42")
    score = recover("42", rows, "practice")
    vocab = {w: i for i, w in enumerate(rows[0].vocabulary)}
    original, records, revealed, gold = bank["new"], [], [], []
    for i, pos in enumerate(schedule(rows, 8)):
        query = [rows[j] for j in pos]
        ranks = {"keep": original[pos]}
        if revealed:
            y = np.vstack(gold)
            hist = original[revealed]
            hits = np.take_along_axis(y, hist, 1)
            bins = np.clip(np.floor(10*score[revealed]).astype(int), 0, 30)
            mean = np.bincount(bins.ravel(), hits.ravel()) / np.maximum(1, np.bincount(bins.ravel()))
            idx = hist.ravel()
            count = np.bincount(idx, minlength=len(vocab))
            for k, target in (("rank", hits.mean(0)), ("score", mean[bins])):
                for center in (0, 1):
                    error = hits-target
                    error -= center*error.mean(axis=1, keepdims=True)
                    total = np.bincount(idx, error.ravel(), minlength=len(vocab))
                    for s in (30, 100, 300):
                        for w in (.5, 1., 2., 3.):
                            key = f"{k}_{center}_{s}_{w}"
                            value = w*(total/(count+s))[original[pos]]+score[pos]
                            order = np.argsort(-value, axis=1, kind="stable")
                            ranks[key] = np.take_along_axis(original[pos], order, axis=1)
        folder = ROOT / "pilot_score" / str(i)
        meta = {"plan": plan(query), "arrays": hashes(ranks)}
        store_arrays(folder / "ranks.npz", ranks)
        freeze(folder / "proof.json", meta)
        if digest([(r.cid, r.herbs) for r in query]) != proof["source"]["targets"][i]:
            raise ValueError("changed labels")
        y = encoded(query, vocab)
        counts = {k: int(np.take_along_axis(y, v[:, :5], 1).sum()) for k, v in ranks.items()}
        records.append({"proof": digest(meta), "hits": counts})
        revealed.extend(pos)
        gold.append(y)
    report = {"n": len(rows), "history": records, "training": digest(proof),
              "code": digest(Path(__file__).read_text(encoding="utf8"))}
    freeze(DOCS / "margin.json", report)
    for k in records[-1]["hits"]:
        print(k, sum(x["hits"][k]-x["hits"]["keep"] for x in records[1:]))


if __name__ == "__main__":
    main()
