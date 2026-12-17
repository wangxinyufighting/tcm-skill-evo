"""Write and replay a sequence of case-induced joint reading programs using frozen DeepSeek."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from reopen_auxiliary import DOCS, ROOT
from reopen_inputs import STUDIES, build

from tcm_evo.caseskills import reopen
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    p.add_argument("--answers", type=Path, default=DOCS / "answers.json")
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    a = p.parse_args()
    out = a.replay or ROOT
    if a.replay and out.exists() and any(out.iterdir()):
        p.error("replay requires an empty directory")
    client = Replay(a.answers) if a.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        for s in a.studies:
            rows, bank = build(s, "practice")
            for mode in reopen.MODES:
                state = reopen.run(rows, bank, out / s / mode, client, mode=mode)
                print(s, mode, digest(state), [len(t) for t in state["offers"]],
                      [t["selected"] for t in state["decisions"]], client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
