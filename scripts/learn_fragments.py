"""Run or replay the autonomous phrase attribution study."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from fragment_inputs import DOCS, ROOT, STUDIES, load

from tcm_evo.caseskills import phrase
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.replay import Replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    args = p.parse_args()
    root = args.replay or ROOT
    if args.replay and root.exists() and any(root.iterdir()):
        p.error("empty replay directory required")
    client = Replay(DOCS / "answers.json") if args.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        for study in args.studies:
            _, rows, bank = load(study, "practice")
            for mode in phrase.MODES:
                state = phrase.run(rows, bank, root / study / mode, client, mode)
                print(study, mode, [len(v) for v in state["offers"]], [d["selected"] for d in state["decisions"]],
                      client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
