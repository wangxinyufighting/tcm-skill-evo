"""Align the old and upgraded agents by the signed version active before each reveal."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from disagreement_inputs import DOCS as PRIOR
from disagreement_inputs import EARLY, EXP, PARENT, STUDIES, freeze, hashes
from disagreement_inputs import ROOT as NEW
from register_inputs import cases
from reopen_auxiliary import store_arrays

from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, directory_lock, read_json

ROOT = EXP / "renewal"
DOCS = PRIOR.parent / "renewal"


def provenance(study):
    simple = study in ("fresh", "grouped")
    family = "compositions" if simple else "scoped"
    folder = EXP / family / study / ("curves" if simple else "shown")
    earlier = read_json(EARLY.parent / family / "lock.json")["studies"][study]
    return folder, earlier["curves"]["state"] if simple else earlier["states"][0]


def historical(study, rows):
    earlier, signed = provenance(study)
    stores = [earlier, EXP / "register" / study / "shown", NEW / study / "shown"]
    states = [read_json(p / "state.json") for p in stores]
    refs = [signed, *[read_json(source / "lock.json")["studies"][study]["shown"]["state"]
                      for source in (PARENT, PRIOR)]]
    if [digest(x) for x in states] != refs:
        raise ValueError("changed program versions")
    old, new = (np.empty((len(rows), 20), np.int16) for _ in range(2))
    targets = []
    for i, pos in enumerate(schedule(rows, 8)):
        plan_i = plan([rows[j] for j in pos])
        logs = [s["history"][i] for s in states]
        raw = [(p / f"rollouts/{i:02d}.json").read_text(encoding="utf8") for p in stores]
        (a, b, c) = docs = [json.loads(r) for r in raw]
        legacy = "rollout" in logs[0]
        if (any(v["plan"] != plan_i for v in docs) or digest(a) != logs[0]["rollout" if legacy else "submission"]
                or any(digest(r) != record["submission"] for r, record in zip(raw[1:], logs[1:], strict=True))
                or not logs[0]["reveal" if legacy else "targets"] == logs[1]["targets"] == logs[2]["labels"]
                or b["rankings"]["front/keep"] != c["rankings"]["keep"]):
            raise ValueError("unmatched exercise")
        old[pos] = a["rankings"]["current" if legacy else a["active"]]
        new[pos] = c["rankings"][c["active"]]
        new[np.asarray(pos), 18:] = np.asarray(b["rankings"]["deployed"])[:, 18:]
        targets.append(logs[2]["labels"])
    return {"old": old, "new": new}, {"states": refs, "targets": targets}


def practice(study):
    past, rows, _, _ = cases(study, "practice")
    verify_split([*past, *rows], [])
    if {text_key(r.text) for r in rows} & {text_key(c.text) for c in past}:
        raise ValueError("repeated text in training")
    folder = ROOT / study / "practice"
    file = folder / "ranks.npz"
    meta = {"plan": digest(plan(rows)), "vocabulary": digest(rows[0].vocabulary),
            "code": digest(Path(__file__).read_text(encoding="utf8"))}
    with directory_lock(folder):
        info = folder / "proof.json"
        if not info.exists():
            ranks, history = historical(study, rows)
            store_arrays(file, ranks)
            freeze(info, {"source": history, "hashes": hashes(ranks), "meta": meta})
        proof = read_json(info)
        with np.load(file, allow_pickle=False) as saved:
            ranks = dict(saved)
        if proof["hashes"] != hashes(ranks) or proof["meta"] != meta:
            raise ValueError("different training population")
    return rows, ranks, proof


def test_inputs(study):
    past, rows, _, _ = cases(study, "test")
    verify_split(past, rows)
    if any(r.target or r.split != "test" for r in rows):
        raise ValueError("not blind")
    spec = read_json(PRIOR / "submitted.json")["studies"][study]
    with np.load(NEW / study / "test/ranks.npz", allow_pickle=False) as data:
        bank = dict(data)
    if hashes(bank) != spec["arrays"] or spec["plan"] != digest(plan(rows)):
        raise ValueError("unverified anchor")
    known = {text_key(c.text) for c in past}
    return past, rows, bank["agent"], np.array([text_key(c.text) in known for c in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", choices=STUDIES, nargs="+", default=STUDIES)
    args = parser.parse_args()
    for name in args.studies:
        group, _, info = practice(name)
        print(name, len(group), digest(info), flush=True)
