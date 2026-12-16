"""Relearn identical operations while withholding either the worked examples or the outcome tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from learn_procedure import STUDIES, build, domains, restore

from tcm_evo.caseskills import feedback_channels as fc
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest

ROOT = Path("runs/exp/feedback")
DOCS = Path("docs/case_skills/feedback")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    p.add_argument("--replay", type=Path)
    p.add_argument("--answers", type=Path, default=DOCS / "answers.json")
    args = p.parse_args()
    target = args.replay or ROOT
    if args.replay and target.exists() and any(target.iterdir()):
        p.error("replay requires an empty directory")
    client = Replay(args.answers) if args.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        for study in args.studies:
            for domain in domains(study):
                rows, bank = (restore if domain == "repeat" else build)(study, "practice")
                for arm in fc.ARMS:
                    out = target / study / domain / arm
                    state = fc.run(rows, bank, out, client, domain=domain, arm=arm)
                    print(study, domain, arm, digest(state), [len(c) for c in state["proposals"]],
                          [d["selected"] for d in state["decisions"]], flush=True)
            print(client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
