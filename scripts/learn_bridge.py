"""Recreate each prior pre-reveal score and challenge it with new case-written transfer rules."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bridge_inputs import DOCS, ROOT, attach
from hba_cases import freeze
from learn_procedure import DOCS as PARENT
from learn_procedure import ROOT as OLDER
from learn_procedure import STUDIES, build, domains, mem, restore
from repeat_inputs import scores

from tcm_evo.caseskills import bridge, repeat_rules, slot_edits
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.local_learning import partial
from tcm_evo.caseskills.reading_stream import array_hash, schedule
from tcm_evo.caseskills.replay import Replay
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json


def repeat_score(bank, card):
    value = bank["current"].copy()
    for band, mask in repeat_rules.bands(bank).items():
        a, b, u, p = card[band]
        if (a, b, u, p) == (1., 0., 0., 0.):
            continue
        initial = bank["start"][mask]
        value[mask] = (initial+a*(bank["current"][mask]-initial)+b*(bank["masked"][mask]-initial)
                       + u*bank["unique"][mask]+p*bank["prior"][mask])
    return value


def inherited(bank, domain, program):
    api = mem.DOMAINS[domain]
    names = {program["default"], *program["exceptions"].values()}
    score_fn = scores if domain == "read" else repeat_score
    scores_by_name = {k: score_fn(bank, mem.menu(domain)[k]) for k in sorted(names)}
    value = mem.execute(scores_by_name, api.bands(bank), program)
    outputs = {k: api.rank(bank, mem.menu(domain)[k]) for k in names}
    top = slot_edits.sort_ids(bank, value)
    top[bank["invalid"]] = -1
    if not np.array_equal(top, mem.execute(outputs, api.bands(bank), program)):
        raise ValueError("changed incumbent")
    return value


def active(spec, step):
    # Decisions made after windows 3, 5 and 7 cannot affect these same windows.
    if step < 3:
        return "base"
    return spec["decisions"][(step-3)//2]["selected"]


def make(study, domain, part):
    rows, x = (build if domain == "read" else restore)(study, part)
    old = read_json(PARENT / "lock.json")["studies"][study][domain]["shown"]
    if part == "practice":
        record = read_json(OLDER / study / domain / "shown/state.json")
        windows = schedule(rows, 8 if domain == "read" else 6)
        if (digest(record) != old["state"] or len(windows) != len(record["history"]) or
                digest(plan(rows)) != record["config"]["source"] or digest(windows) != record["config"]["windows"] or
                record["config"]["bank"] != {k: array_hash(v) for k, v in x.items()}):
            raise ValueError("changed source exercise")
        score = np.empty_like(x["score" if domain == "read" else "current"])
        for i, ids in enumerate(windows):
            name = active(old, i)
            if name != record["history"][i]["active"]:
                raise ValueError("hindsight change")
            score[ids] = inherited(partial(x, ids), domain, old["programs"][name])
    else:
        if part != "test" or any(c.target for c in rows):
            raise ValueError("expected sealed test inputs")
        score = inherited(x, domain, old["programs"][old["decisions"][-1]["selected"]])
    bank = {k: x[k] for k in ("id", "invalid", "prior")}
    bank.update(attach(rows, x["id"]))
    bank.update(score=score, support=x["long3_mass" if domain == "read" else "distinct"],
                size=np.asarray([len(c.text) for c in rows], np.int32))
    return rows, bank


def materialize(study, domain, part, rows, bank):
    meta = {"rows": digest(plan(rows)), "hashes": {k: array_hash(v) for k, v in bank.items()},
            "parent": digest(read_json(PARENT / "lock.json")), "auxiliary": digest(read_json(ROOT / "auxiliary.json"))}
    freeze(ROOT / study / domain / (part+".json"), meta)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    p.add_argument("--replay", type=Path)
    p.add_argument("--answers", type=Path, default=DOCS / "answers.json")
    a = p.parse_args()
    target = a.replay or ROOT
    if a.replay and target.exists() and any(target.iterdir()):
        p.error("replay requires an empty directory")
    client = Replay(a.answers) if a.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        for study in a.studies:
            for domain in domains(study):
                rows, bank = make(study, domain, "practice")
                materialize(study, domain, "practice", rows, bank)
                for channel in bridge.CHANNELS:
                    out = target / study / domain / channel
                    state = bridge.run(rows, bank, out, client, domain=domain, channel=channel)
                    print(study, domain, channel, digest(state), [len(x) for x in state["proposals"]],
                          [x["selected"] for x in state["decisions"]], flush=True)
            print(client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
