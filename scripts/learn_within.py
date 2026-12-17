"""Learn and replay within-list procedures from the exact earlier per-window incumbents."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from lock_reopen import DOCS as PARENT
from lock_reopen import ROOT as PRIOR
from reopen_inputs import STUDIES, build, cases, freeze, hashes, store_arrays

from tcm_evo.caseskills import reopen, within
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.replay import Replay
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, directory_lock, read_json

ROOT = PRIOR.parent / "within"
DOCS = PARENT.parent / "within"


def dispatch(study, rows, part):
    entry = read_json(PARENT / "lock.json")["studies"][study]["shown"]
    if part == "test":
        return [(list(range(len(rows))), entry["rules"][entry["decisions"][-1]["selected"]])]
    source = read_json(PRIOR / study / "shown/state.json")
    if digest(source) != entry["state"]:
        raise ValueError("changed parent history")
    return [(pos, entry["rules"][h["active"]]) for pos, h in zip(schedule(rows, 8), source["history"], strict=True)]


def inputs(study, part):
    past, rows, _, _ = cases(study, part)
    rules = dispatch(study, rows, part)
    old = read_json(PRIOR / study / part / "bank.json")
    signed = (read_json(PARENT / "lock.json")["studies"][study]["practice"] if part == "practice" else
              read_json(PARENT / "submitted.json")["studies"][study]["inputs"])
    if (digest(old) != signed or digest(plan(rows)) != old["config"]["plan"]
            or digest([(c.cid, c.key, c.herbs) for c in past]) != old["config"]["prefix"]
            or (part == "test" and any(c.target for c in rows))):
        raise ValueError("different inputs")
    config = {"parent": signed, "rules": digest(rules),
              "code": digest(Path(within.__file__).read_text(encoding="utf8"))}
    folder = ROOT / study / part
    with directory_lock(folder):
        meta, data = folder / "bank.json", folder / "bank.npz"
        if meta.exists():
            with np.load(data, allow_pickle=False) as saved:
                env = dict(saved)
            if read_json(meta) != {"config": config, "values": hashes(env)}:
                raise ValueError("changed evidence")
        else:
            queries, bank = build(study, part)
            if plan(queries) != plan(rows):
                raise ValueError("misalignment")
            env = within.build(past, rows, bank, rules)
            store_arrays(data, env)
            freeze(meta, {"config": config, "values": hashes(env)})
    return past, rows, env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    p.add_argument("--prepare", choices=["practice", "test"])
    a = p.parse_args()
    if a.prepare:
        for study in a.studies:
            print(study, len(inputs(study, a.prepare)[1]), flush=True)
        return
    root = a.replay or ROOT
    if a.replay and root.exists() and any(root.iterdir()):
        p.error("empty replay path required")
    client = Replay(DOCS / "answers.json") if a.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        for study in a.studies:
            _, rows, env = inputs(study, "practice")
            for mode in reopen.MODES:
                st = within.run(rows, env, root / study / mode, client, mode)
                print(study, mode, [len(v) for v in st["offers"]], [d["selected"] for d in st["decisions"]],
                      client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
