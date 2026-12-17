"""Reproduce the exploratory training contrast between free replacement and reordering."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
from learn_within import (
    DOCS,
    PARENT,
    PRIOR,
    STUDIES,
    build,
    cases,
    freeze,
    reopen,
    within,
)

from tcm_evo.caseskills.local_learning import reveal
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.slot_edits import sort_ids
from tcm_evo.io import digest, read_json


def diagnose(study):
    past = cases(study, "practice")[0]
    rows, bank = build(study, "practice")
    state = read_json(PRIOR / study / "shown/state.json")
    if digest(state) != read_json(PARENT / "lock.json")["studies"][study]["shown"]["state"]:
        raise ValueError("changed precursor")
    for i, pos in enumerate(schedule(rows, 8)):
        if digest([(rows[j].cid, rows[j].herbs) for j in pos]) != state["history"][i]["targets"]:
            raise ValueError("changed history")
    vote = within.associations(past, rows)
    value = reopen.scores(bank, reopen.PROBES["prior"])
    p, q, ids = bank["prior"], bank["freq"], bank["id"]
    delta = value-(p+.3*q+.75*(p+q)*.5)
    anchors = np.argsort(-value, axis=1, kind="stable")[:, :20]
    sources = np.take_along_axis(ids, anchors, 1)
    influence = np.empty_like(value)
    for start in range(0, len(rows), 256):
        sl = slice(start, start+256)
        edges = vote[sources[sl, :, None], ids[sl, None, :]]
        source_rate = np.take_along_axis(p[sl], anchors[sl], 1)
        scale = np.sqrt(source_rate[:, :, None]/(p[sl, None, :]+.01))
        weights = np.take_along_axis(delta[sl], anchors[sl], 1)
        influence[sl] = ((edges*scale)*weights[:, :, None]).sum(1)
    changed = value+within.PILOT["gain"]*influence
    limited = sort_ids({"id": sources}, np.take_along_axis(changed, anchors, 1))
    forecasts = {"base": sources, "free": sort_ids(bank, changed), "limited": limited}
    for v in forecasts.values():
        v[bank["invalid"]] = -1
    _, hits = reveal(rows, forecasts)
    if not np.array_equal(hits["limited"][:, 1], hits["base"][:, 1]):
        raise ValueError("unexpected label replacement")
    return {"n": len(rows), **{k: v.sum(0).tolist() for k, v in hits.items()}}


if __name__ == "__main__":
    result = {}
    for name in STUDIES:
        result[name] = diagnose(name)
        print(name, result[name], flush=True)
    freeze(DOCS / "practice.json", result)
