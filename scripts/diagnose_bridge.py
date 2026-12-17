"""Reproduce the exploratory auxiliary-evidence check on *previously revealed* practice cases only."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bridge_inputs import DOCS, attach
from hba_cases import freeze
from learn_bridge import OLDER, PARENT
from moment_cases import build
from repeat_inputs import scores

from tcm_evo.caseskills import moment_rules
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.io import digest, read_json


def explore(study, parent_run=OLDER):
    cases, bank = build(study, "practice")
    folder = parent_run / study / "read/shown"
    state = read_json(folder / "state.json")
    if (digest(state) != read_json(PARENT / "lock.json")["studies"][study]["read"]["shown"]["state"]
            or any(c.split != "train" for c in cases)):
        raise ValueError("unverified practice data")
    for i, ids in enumerate(schedule(cases, 8)):
        old = state["history"][i]
        trial = read_json(folder / "rollouts" / f"{i:02d}.json")
        if digest(trial) != old["submission"] or trial["plan"] != plan([cases[j] for j in ids]):
            raise ValueError("different practice commitment")
        if digest([(cases[j].cid, cases[j].herbs) for j in ids]) != old["targets"]:
            raise ValueError("different practice labels")

    vocab = dict(zip(cases[0].vocabulary, range(len(cases[0].vocabulary)), strict=True))
    truth = np.take_along_axis(encoded(cases, vocab), bank["id"], axis=1)
    parent = scores(bank, moment_rules.PROBES["cross_1"])
    source = attach(cases, bank["id"])
    shift = (source["span"] + source["gap"] + source["half"]) / 3
    context = shift + .2*source["background"]
    mass = bank["long3_mass"].reshape(-1, 1)
    q = np.quantile(mass, [.25, .5, .75])

    def hits(value):
        # Match the exploratory diagnostic, including its NumPy tie order.
        rec = np.take_along_axis(truth, np.argsort(-value, axis=1), axis=1)
        return np.column_stack([rec[:, :k].sum(axis=1, dtype=np.int64) for k in (5, 20)])

    start = hits(parent)
    edits = {"mean_x2": 2*shift, "context_x1.5": 1.5*context, "pilot": 1.5*(context/np.sqrt(1+10*mass))}
    delta = {name: hits(parent+v)-start for name, v in edits.items()}

    def subset(mask):
        return {"n": int(mask.sum()), "parent_hits": start[mask].sum(0).tolist(),
                "net": {name: v[mask].sum(0).tolist() for name, v in delta.items()}}

    quartile = np.digitize(mass.ravel(), q, right=True)
    band = np.digitize(mass.ravel(), [.02, .2])
    return {"state": digest(state), "all": subset(band >= 0), "cuts": q.tolist(),
            "quartiles": [subset(quartile == i) for i in range(4)], "bands": [subset(band == i) for i in range(3)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", type=Path, default=OLDER, help="Verified procedure rollouts and states")
    args = parser.parse_args()
    data = {study: explore(study, args.parent_run) for study in ("42", "fresh", "sdpr")}
    freeze(DOCS / "pilot.json", data)
    for key, entry in data.items():
        print(key, entry["all"], [group["net"]["context_x1.5"][0] for group in entry["quartiles"]])
