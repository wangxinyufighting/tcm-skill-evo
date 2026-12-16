"""Retrospective diagnosis restricted to previously revealed practice windows."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
from composition_cases import DOCS, old
from hba_cases import freeze

from tcm_evo.caseskills import slot_edits as ed
from tcm_evo.caseskills.reading_stream import array_hash, schedule
from tcm_evo.io import digest, read_json


def pilot(study):
    path = old.ROOT / study
    rows = old.source(study, "practice")[1]
    state = read_json(path / "shown/state.json")
    groups = schedule(rows, 8)
    with np.load(path / "practice/signals.npz", allow_pickle=False) as tmp:
        bank = dict(tmp)
    if state["config"]["bank"] != {k: array_hash(v) for k, v in bank.items()}:
        raise ValueError("different practice material")
    for i, ids in enumerate(groups):
        past = state["history"][i]
        if digest(read_json(path / "shown/rollouts" / f"{i:02d}.json")) != past["submission"]:
            raise ValueError("missing original commitment")
        if digest([(rows[j].cid, rows[j].herbs) for j in ids]) != past["targets"]:
            raise ValueError("changed practice cases")
    score = bank["score"]
    views = [ed.shift(bank, ed.single(v)) for v in ed.UNIT]
    e, f, link, dist, seam, letter = views
    scores = {"base": score, "link": score+link, "combo": score+link+e+f, "half": score+(link+e+f)/2,
              "all": score+link+e+f+dist+seam+letter, "allhalf": score+(link+e+f+dist+seam+letter)/2,
              "noform": score+link+e+dist+seam, "landd": score+link+dist, "el": score+e+link,
              "ldse": score+.6*(link+dist+seam+e)}
    strengths = {f"{k}@{s:g}": score+v*s for k, v in zip(ed.UNIT, views, strict=True) for s in (.5, 1., 1.5)}
    scores.update(strengths)
    ranks = {k: ed.sort_ids(bank, v) for k, v in scores.items()}
    for arr in ranks.values():
        arr[bank["invalid"]] = -1
    _, hits = ed.reveal(rows, ranks)
    net = {k: np.stack([(values[ids]-hits["base"][ids]).sum(0) for ids in groups]) for k, values in hits.items()}
    result = {"rows": [len(ids) for ids in groups]}
    for key, options in (("unit", [k+"@1" for k in ed.UNIT]), ("strength", strengths), ("composite", scores)):
        choice = max(options, key=lambda k: net[k][:4].sum(0) @ [16, 1])
        result[key] = {"name": choice, "selection": net[choice][:4].sum(0).tolist(),
                       "later": net[choice][4:].sum(0).tolist()}
    return result


if __name__ == "__main__":
    freeze(DOCS / "pilot.json", {k: pilot(k) for k in old.ALL})
