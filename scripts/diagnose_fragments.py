"""Recount exploratory operations using only practices previously committed and revealed."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
from fragment_inputs import BEFORE, DOCS, PREV, STUDIES, freeze, load

from tcm_evo.caseskills import phrase
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import encoded
from tcm_evo.io import digest, read_json

STRENGTH = (-1., -.5, -.25, -.1, .1, .25, .5, 1.)


def study(key):
    _, rows, b = load(key, "practice")
    earlier = read_json(PREV / key / "shown/state.json")
    if digest(earlier) != read_json(BEFORE / "lock.json")["studies"][key]["shown"]["state"]:
        raise ValueError("unverified parent")
    for pos, old in zip(schedule(rows, 8), earlier["history"], strict=True):
        if digest([(rows[j].cid, rows[j].herbs) for j in pos]) != old["targets"]:
            raise ValueError("practice targets changed")
    vocab = {h: j for j, h in enumerate(rows[0].vocabulary)}
    y = np.take_along_axis(encoded(rows, vocab), b["id"], 1)
    y[b["invalid"]] = 0.
    terms, _ = phrase.signals(b)

    def counts(scores):
        rank = np.argsort(-scores, axis=1, kind="stable")[:, :5]
        selected = np.take_along_axis(y, rank, 1)
        return np.array([selected.sum(), (selected*~np.take_along_axis(b["head"], rank, 1)).sum()], dtype=int)

    total = counts(b["uniform"])
    direct = counts(b["start"])
    if (total[0] != sum(h["totals"]["equal_prior"][0] for h in earlier["history"])
            or direct[0] != sum(h["totals"][h["active"]][0] for h in earlier["history"])):
        raise ValueError("inconsistent hits")
    matrix = {name: [(counts(b["uniform"]+a*v)-total).tolist() for a in STRENGTH]
              for name, v in {**terms, "bg": b["bg"]}.items()}
    pilot = phrase.rank(b, phrase.PILOT)
    _, reference = phrase.reveal(rows, {"pilot": pilot}, b)
    return {"n": len(rows), "base": total.tolist(), "parent": direct.tolist(),
            "pilot_gain": (reference["pilot"].sum(0)-total).tolist(), "gains": matrix}


def main():
    out = {"strength": list(STRENGTH), "studies": {}}
    for key in STUDIES:
        row = study(key)
        out["studies"][key] = row
        print(key, row["gains"]["shared"][0], row["gains"]["unique"][0], row["pilot_gain"], flush=True)
    freeze(DOCS / "practice.json", out)


if __name__ == "__main__":
    main()
