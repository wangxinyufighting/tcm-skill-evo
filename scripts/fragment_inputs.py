"""Attach new phrase evidence to the signed previous candidate lists without lifting the test seal."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bridge_inputs import training
from learn_within import DOCS as BEFORE
from learn_within import ROOT as PREV
from learn_within import STUDIES, cases, freeze, hashes, inputs, store_arrays

from tcm_evo.caseskills import fragments, within
from tcm_evo.caseskills.local_learning import partial
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import encoded, plan, verify_split
from tcm_evo.io import digest, directory_lock, read_json

ROOT = PREV.parent / "fragments"
DOCS = BEFORE.parent / "fragments"


def dispatch(study, rows, part):
    card = read_json(BEFORE / "lock.json")["studies"][study]["shown"]
    if part == "test":
        return [(list(range(len(rows))), card["rules"][card["decisions"][-1]["selected"]])]
    previous = read_json(PREV / study / "shown/state.json")
    if digest(previous) != card["state"]:
        raise ValueError("unexpected parent history")
    return [(pos, card["rules"][h["active"]]) for pos, h in zip(schedule(rows, 8), previous["history"], strict=True)]


def attach(past, rows, env, extra, rules):
    verify_split(past, rows)
    scores = np.empty_like(env["even"])
    used = np.zeros(len(rows), int)
    for pos, rule in rules:
        e = partial(env, pos)
        s = e[rule["start"]]+rule["bg"]*e["bg"]+rule["gain"]*e[rule["signal"]]
        actual = within.slot_edits.sort_ids(e, s)
        actual[e["invalid"]] = -1
        if not np.array_equal(actual, within.rank(e, rule)):
            raise ValueError("different parent")
        scores[pos] = s
        np.add.at(used, pos, 1)
    if np.any(used != 1):
        raise ValueError("invalid dispatch")
    ids = {h: j for j, h in enumerate(rows[0].vocabulary)}
    counts = encoded(past, ids).sum(0)
    head = [ids[name] for name, _ in Counter(h for r in past for h in r.herbs).most_common(20)]
    return {"id": env["id"], "invalid": env["invalid"], "repeat": env["repeat"], "start": scores,
            "uniform": env["even"]+.75*env["bg"], "bg": env["bg"],
            "rate": counts[env["id"]]/len(past), "head": np.isin(env["id"], head), **extra}


def load(study, part, auxiliary=None):
    if part not in ("practice", "test"):
        raise ValueError("unknown partition")
    past, rows, _, _ = cases(study, part)
    verify_split(past, rows)
    rules = dispatch(study, rows, part)
    parent = read_json(PREV / study / part / "bank.json")
    stamp = (read_json(BEFORE / "lock.json")["studies"][study]["inputs"] if part == "practice" else
             read_json(BEFORE / "submitted.json")["studies"][study]["inputs"])
    if digest(parent) != stamp or (part == "practice" and any(c.split != "train" for c in rows)):
        raise ValueError("unverified parent")
    if part == "test" and any(c.target or c.split != "test" for c in rows):
        raise ValueError("unsealed query")
    reference = read_json(BEFORE.parent / "bridge/lock.json")["auxiliary"]
    config = {"training": digest([(r.cid, r.key, r.herbs) for r in past]), "rows": digest(plan(rows)),
              "parent": stamp, "dispatch": digest(rules), "auxiliary": reference["training"],
              "code": {p.name: digest(p.read_text(encoding="utf8")) for p in [Path(__file__), Path(fragments.__file__)]}}
    folder = ROOT / study / part
    with directory_lock(folder):
        meta, data = folder / "evidence.json", folder / "evidence.npz"
        if not meta.exists():
            if auxiliary is None:
                auxiliary = training()
            if digest([(c.cid, c.key, c.herbs) for c in auxiliary]) != reference["training"]:
                raise ValueError("different auxiliary training")
            history, queries, env = inputs(study, part)
            if plan(history) != plan(past) or plan(queries) != plan(rows):
                raise ValueError("incompatible histories")
            extra = fragments.measure(past, auxiliary, rows, env["id"])
            bank = attach(past, rows, env, extra, rules)
            store_arrays(data, bank)
            freeze(meta, {"config": config, "values": hashes(bank)})
        else:
            with np.load(data, allow_pickle=False) as record:
                bank = dict(record)
            if read_json(meta) != {"config": config, "values": hashes(bank)}:
                raise ValueError("changed evidence")
    return past, rows, bank


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("practice", "test"))
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    args = p.parse_args()
    aux = training()
    for s in args.studies:
        _, query, bank = load(s, args.part, aux)
        print(s, args.part, len(query), digest(hashes(bank)), flush=True)
