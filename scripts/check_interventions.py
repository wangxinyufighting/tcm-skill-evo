"""Verify the shared first window and summarize training-only effects of the feedback change."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from check_motifs import install_record
from hba_cases import freeze
from learn_interventions import ALL, OUT, REPORT, compare
from motif_cases import DOCS

from tcm_evo.caseskills import interventions, slot_edits
from tcm_evo.io import digest, read_json


def first_window(control, treated, history):
    same, changed = [], []
    for root, h in zip((control, treated), history, strict=True):
        data = read_json(root / "rollouts/00.json")
        packet = read_json(root / "feedback/00.json")
        if digest(data) != h["submission"] or digest(packet) != h["feedback"]:
            raise ValueError("replaced initial evidence")
        groups = packet["packet"].pop(interventions.FIELD)
        overall = {k: {depth: cells["all"] for depth, cells in v.items()} for k, v in groups.items()}
        changed.append(interventions.evidence({interventions.FIELD: groups}))
        ranks = data.pop("rankings")
        other = {f"{k}/{role}" for k in slot_edits.UNIT for role in interventions.ROLES}
        if (root == treated and not other <= ranks.keys()) or (root == control and other.intersection(ranks)):
            raise ValueError("unexpected extra forecasts")
        common = {k: v for k, v in ranks.items() if k not in other}
        same.append(digest([data, common, packet["packet"], overall]))
    if same[0] != same[1]:
        raise ValueError("different inputs to the first reflection")
    if dict(zip(("accounting", "execution"), changed, strict=True)) != history[1]["comparison"]:
        raise ValueError("incorrect feedback comparison")
    return same[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, required=True, help="previous offline replay")
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--docs", type=Path, default=REPORT)
    p.add_argument("--restore", action="store_true")
    a = p.parse_args()
    before, after = [read_json(k / "lock.json")["studies"] for k in (DOCS, a.docs)]
    common = {}
    for study in ALL:
        old, new = a.control / study / "shown", a.replay / study
        states = [read_json(r / "state.json") for r in (old, new)]
        if digest(states[0]) != before[study]["states"][0] or compare(study, states[1]) != after[study]:
            raise ValueError("changed replay")
        common[study] = first_window(old, new, [r["history"][0] for r in states])
        if a.restore:
            install_record(new / "state.json", OUT / study / "state.json")
    impact = {}
    for role in interventions.ROLES:
        pairs = [entry["history"][0]["comparison"] for entry in after.values()]
        points = [(p["accounting"][v]["5"][role], p["execution"][v]["5"][role])
                  for p in pairs for v in slot_edits.UNIT]
        impact[role] = {"n": len(points), "positive": sum(x > 0 for x, _ in points),
                        "false_positive": sum(x > 0 >= y for x, y in points),
                        "opposite": sum(x*y < 0 for x, y in points)}
    rules = {}
    for key, programs in (("accounting", [v["shown"] for v in before.values()]),
                          ("execution", [v["decisions"] for v in after.values()])):
        rules[key] = {}
        for part in slot_edits.PARTS:
            cards = [d["rules"][part] for trajectory in programs for d in trajectory if part in d["rules"]]
            rules[key][part] = {"n": len(cards), "mean": sum(c[part] for c in cards)/len(cards) if cards else None,
                                "equal_unit": sum(c[part] == slot_edits.UNIT[c["view"]] for c in cards)}
    freeze(a.docs / "audit.json", {"first_window": common, "initial_top5": impact, "admissions": rules})
    print(len(common), "paired replays verified")


if __name__ == "__main__":
    main()
