"""Induce error correction and retention rules with a frozen free agent."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from renewal_inputs import DOCS, ROOT, STUDIES
from renewal_scale import restore

from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.renewal import MODES
from tcm_evo.caseskills.renewal_stream import run
from tcm_evo.caseskills.replay import Replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    folder = args.replay or ROOT
    if args.replay and folder.exists() and any(folder.iterdir()):
        p.error("use an empty replay directory")
    client = Replay(DOCS / "answers.json") if args.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        for s in args.studies:
            rows, bank, _ = restore(s, "practice")
            for mode in MODES:
                state = run(rows, bank, folder / s / mode, client, mode)
                print(s, mode, [len(b) for b in state["offers"]], [v["selected"] for v in state["choices"]],
                      client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
