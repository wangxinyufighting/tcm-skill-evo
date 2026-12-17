"""Run the frozen Magpie agent or replay the exact training prompts offline."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from register_evidence import build
from register_inputs import DOCS, ROOT, STUDIES, histories

from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.dispute_stream import MODES, stream
from tcm_evo.caseskills.replay import Replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    args = p.parse_args()
    out = args.replay or ROOT
    if args.replay and out.exists() and any(out.iterdir()):
        p.error("use an empty directory")
    client = Replay(DOCS / "answers.json") if args.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        auxiliary = histories()
        for study in args.studies:
            rows, evidence = build(study, "practice", auxiliary)
            for mode in MODES:
                state = stream(rows, evidence, out / study / mode, client, mode)
                print(study, mode, [sum(map(len, item.values())) for item in state["offers"]],
                      state["decisions"][-1]["selected"], client.usage_snapshot(), flush=True)
            del evidence, rows
    finally:
        client.close()


if __name__ == "__main__":
    main()
