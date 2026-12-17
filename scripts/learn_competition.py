"""Learn candidate-competition policies separately inside each training split."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from pilot_middle import DOCS, ROOT, SEEDS, bands, cases, restore

from tcm_evo.caseskills import competition as c
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.competition_stream import run
from tcm_evo.caseskills.replay import Replay
from tcm_evo.caseskills.transfer import encoded, plan, verify_split

STUDIES = (*SEEDS, "sdpr")


def source(study, part):
    past, blind, _, _ = cases(study, part)
    rows, prior, _ = restore(study, part)
    verify_split(past, rows)
    if (plan(blind) != plan(rows) or (part == "test" and any(r.target or r.split != "test" for r in rows))
            or any(c.vocabulary != rows[0].vocabulary for c in past)):
        raise ValueError("different plans")
    bank = {"new": prior["new"], "confidence": prior["confidence"],
            "repeat": prior.get("repeat", np.zeros(len(rows), bool))}
    y = encoded(past, {h: i for i, h in enumerate(rows[0].vocabulary)})
    groups = bands(y)
    return rows, bank, np.where(groups["first20"], 0, np.where(groups["next80"], 1, 2)).astype(np.int8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    folder = args.replay or ROOT / "trials"
    if args.replay and folder.exists() and any(folder.iterdir()):
        p.error("use an empty replay directory")
    client = Replay(DOCS / "answers.json") if args.replay else magpie(folder / "learning.sqlite", workers=1)
    try:
        for study in args.studies:
            inputs = source(study, "practice")
            for mode in c.MODES:
                state, _ = run(*inputs, folder / study / mode, client, mode)
                print(study, mode, [len(b) for b in state["offers"]], [v["selected"] for v in state["choices"]],
                      client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
