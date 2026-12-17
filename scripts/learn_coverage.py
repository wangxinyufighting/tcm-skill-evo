"""Induce or deterministically replay how to admit evidence from recovered columns."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from coverage_inputs import DIRECTORY, REPORTS, TASKS, attach

from tcm_evo.caseskills import coverage
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.replay import Replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    root = args.replay or DIRECTORY
    if args.replay and root.exists() and any(root.iterdir()):
        p.error("use an empty replay directory")
    client = Replay(REPORTS / "answers.json") if args.replay else magpie(root / "learning.sqlite", workers=1)
    try:
        for s in TASKS:
            rows, bank = attach(s, "practice")
            for mode in ("shown", "hidden"):
                state = coverage.run(rows, bank, root / s / mode, client, mode)
                print(s, mode, [len(z) for z in state["offers"]], [x["selected"] for x in state["decisions"]],
                      client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
