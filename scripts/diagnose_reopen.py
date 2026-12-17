"""Recount shortlist coverage and a training-only hand-designed program on prior practice cases."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
from lock_reopen import DOCS, ROOT, STUDIES, freeze, policy, reopen
from reopen_inputs import build

from tcm_evo.caseskills.local_learning import reveal
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.io import digest, read_json


def diagnostics(study, spec):
    rows, bank = build(study, "practice")
    log = read_json(ROOT / study / "shown/state.json")
    if digest(log) != spec["shown"]["state"]:
        raise ValueError("changed learning")
    for i, positions in enumerate(schedule(rows, 8)):
        if digest([(rows[j].cid, rows[j].herbs) for j in positions]) != log["history"][i]["targets"]:
            raise ValueError("changed practice labels")
    proposals = {"base": reopen.BASE, "pilot": reopen.PILOT, "closed_pilot": dict(reopen.PILOT, cost=None),
                 "open": reopen.PROBES["open"]}
    ranks = {k: reopen.rank(bank, v) for k, v in proposals.items()}
    _, hits = reveal(rows, ranks)
    totals = {k: v.sum(0).tolist() for k, v in hits.items()}
    if totals["base"] != np.sum([h["totals"]["base"] for h in log["history"]], 0).tolist():
        raise ValueError("incorrect starting forecast")
    old, extra, targets = 0, 0, 0
    for row, ids in zip(rows, bank["id"], strict=True):
        labels = set(row.herbs)
        targets += len(labels)
        old += sum(row.vocabulary[j] in labels for j in ids[:reopen.WIDTH])
        extra += sum(row.vocabulary[j] in labels for j in ids[reopen.WIDTH:])
    return {"n": len(rows), "targets": targets, "old": old, "extra": extra, "hits": totals}


def main():
    lock = policy()
    result = {s: diagnostics(s, lock["studies"][s]) for s in STUDIES}
    freeze(DOCS / "practice.json", result)
    for study in ("42", "fresh", "sdpr"):
        print(study, result[study])


if __name__ == "__main__":
    main()
