"""Reconstruct the last continuous support scale before discrete positional edits."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
from register_inputs import ROOT as ANCHOR
from register_inputs import hashes, sources

from tcm_evo.caseskills import coverage, phrase
from tcm_evo.caseskills.local_learning import partial
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json


def score(env, rule, shared):
    if shared:
        vals, mask = phrase.signals(env)
        main = env["uniform"].copy()
        for tool, when, amount in rule["steps"]:
            main += (phrase.SCALES[tool]*amount)*vals[tool]*mask[when]
        rank = phrase.rank(env, rule)
    else:
        d, j, b = env["direct"], env["joint"], env["bg"]
        a, c, z = rule["w"]
        active = {"all": np.ones_like(d, bool), "agree": (d > 0) & (j > 0),
                  "positive": (d > 0) | (j > 0)}[rule["when"]]
        extra = np.where(active, a*d+c*j+z*b, 0.)
        w = env["where"]
        main = env["score"]+np.where(w < 0, 0., np.take_along_axis(extra, w, axis=1))
        if rule["cost"] is not None:
            r, s = np.nonzero(w >= 0)
            active[r, w[r, s]] = False
            outside = np.where(active, env["basic"]+extra-rule["cost"], -1e6)
            main = np.hstack((main, outside))
        rank = coverage.rank(env, rule)
    ids = env["id"] if main.shape == env["id"].shape else np.hstack((env["id"], env["new"]))
    order = np.argsort(-main, axis=1, kind="stable")[:, :20]
    good = ~(env["repeat"] | env["invalid"])
    if not np.array_equal(np.take_along_axis(ids, order, axis=1)[good], rank[good]):
        raise ValueError("different scale implementation")
    return np.take_along_axis(main, order, axis=1), rank, good


def recover(study, rows, part):
    shared = study == "sdpr"
    root, docs = sources(study)
    base = root / study
    spec = read_json(docs / "lock.json")["studies"][study]
    record = spec["shown"]
    name = "evidence" if shared else "bank"
    path = base / part
    info = read_json(path / (name+".json"))
    source = read_json(ANCHOR / study / part / "start.json")
    if part == "practice":
        active = read_json(base / "shown/state.json")
        if digest(active) != record["state"]:
            raise ValueError("different history")
        batches = [(ids, h["active"]) for ids, h in zip(schedule(rows, 8), active["history"], strict=True)]
        expected = spec["input" if shared else "practice"]
    elif part == "test" and not any(r.target for r in rows):
        expected = read_json(docs / "submitted.json")["studies"][study]["inputs"]
        batches = [(list(range(len(rows))), record["decisions"][-1]["selected"])]
    else:
        raise ValueError("invalid split")
    with np.load(path / (name+".npz"), allow_pickle=False) as file:
        bank = dict(file)
    if digest(info) != expected or hashes(bank) != info["values" if shared else "hashes"]:
        raise ValueError("changed score bank")
    with np.load(ANCHOR / study / part / "support.npz", allow_pickle=False) as file:
        start = {k: file[k] for k in ("base", "repeat")}
    if source["queries"] != digest(plan(rows)) or hashes(start) != source["arrays"]:
        raise ValueError("changed start")
    result = np.empty((len(rows), 20))
    for ids, key in batches:
        values, ranks, valid = score(partial(bank, ids), record["rules"][key], shared)
        if not np.array_equal(ranks[valid], start["base"][ids][valid]):
            raise ValueError("different underlying ranking")
        result[ids] = values
    if not np.isfinite(result).all() or np.any(np.diff(result, axis=1) > 0):
        raise ValueError("invalid margins")
    return result
