"""Learn an exception for previously seen indications from replayed training references."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from repeat_cases import ACTIVE, DOCS, ROOT
from repeat_inputs import restore

from tcm_evo.caseskills import repeat_rules as cp
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", nargs="+", choices=ACTIVE, default=ACTIVE)
    p.add_argument("--replay", type=Path)
    p.add_argument("--answers", type=Path, default=DOCS / "answers.json")
    args = p.parse_args()
    target = args.replay or ROOT
    if args.replay and target.exists() and any(target.iterdir()):
        p.error("replay requires an empty directory")
    client = Replay(args.answers) if args.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        for study in args.studies:
            rows, bank = restore(study, "practice")
            for mode in cp.MODES:
                state = cp.run(rows, bank, target / study / mode, client, mode=mode)
                print(study, mode, digest(state), [len(batch) for batch in state["proposals"]],
                      [d["selected"] for d in state["decisions"]], flush=True)
            print(client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
