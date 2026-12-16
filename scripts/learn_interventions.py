"""Exact conditional feedback. Match the already executed curriculum and serialize replay answers."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from bench_motifs import check
from motif_cases import ALL, DOCS, ROOT, build

from tcm_evo.caseskills import interventions
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest, read_json

OUT = ROOT.parent / "interventions"
REPORT = DOCS.parent / "interventions"


def compare(study, state):
    old = read_json(ROOT / study / "shown/state.json")
    previous = read_json(DOCS / "lock.json")["studies"][study]
    if (digest(old) != previous["states"][0] or dict(old["config"], contrast=state["config"]["contrast"])
            != state["config"]):
        raise ValueError("different cases, evidence or algorithms")
    for a, b in zip(old["history"], state["history"], strict=True):
        if (a["targets"], a["n"]) != (b["targets"], b["n"]):
            raise ValueError("unmatched trials")
    first = read_json(ROOT / study / "shown/feedback/00.json")["packet"]
    if interventions.evidence(first) != state["history"][0]["comparison"]["accounting"]:
        raise ValueError("first diagnostic changed")
    return {"state": digest(state), "decisions": check(state, False), "history": state["history"],
            "proposal": next(iter(state["proposals"][0].values()), None)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", nargs="+", choices=ALL, default=ALL)
    p.add_argument("--docs", type=Path, default=REPORT)
    p.add_argument("--replay", type=Path)
    a = p.parse_args()
    if a.replay and a.replay.exists() and any(a.replay.iterdir()):
        p.error("need an empty replay destination")
    client = Replay(a.docs / "answers.json") if a.replay else magpie(OUT / "learning.sqlite", workers=1)
    try:
        for study in a.studies:
            rows, bank = build(study, "practice")
            state = interventions.run(rows, bank, (a.replay or OUT) / study, client)
            checked = compare(study, state)
            if a.replay and checked != read_json(a.docs / "lock.json")["studies"][study]:
                raise ValueError("replay drift")
            print(study, digest(state), [d["selected"] for d in state["decisions"]], flush=True)
        print(client.usage_snapshot(), flush=True)
    finally:
        if not a.replay:
            client.close()


if __name__ == "__main__":
    main()
