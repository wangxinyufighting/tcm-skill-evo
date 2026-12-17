"""Learn with the free model or verify the same 48 prompts offline."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from disagreement_inputs import DOCS, ROOT, STUDIES, load

from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.disagreement import MODES
from tcm_evo.caseskills.disagreement_stream import run
from tcm_evo.caseskills.replay import Replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    path = args.replay or ROOT
    if args.replay and path.exists() and any(path.iterdir()):
        parser.error("use a clean directory")
    client = Replay(DOCS / "answers.json") if args.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        for s in STUDIES:
            _, rows, bank, _ = load(s, practice=True)
            for mode in MODES:
                state = run(rows, bank, path / s / mode, client, mode)
                print(s, mode, [len(v) for v in state["offers"]], [c["selected"] for c in state["choices"]],
                      client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
