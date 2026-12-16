"""Compare exact retention of a leading probe across numerical and reference-based lessons."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from bench_procedure import (
    DOCS,
    GENERAL,
    PREVIOUS,
    REPEATED,
    REPORT,
    ROOT,
    STUDIES,
    domains,
    mem,
    policy,
)
from check_motifs import install_record
from hba_cases import freeze

from tcm_evo.io import digest, read_json


def constant(card, name, domain, named):
    bands = mem.DOMAINS[domain].BANDS
    if named:
        return all(card["exceptions"].get(k, card["default"]) == name for k in bands)
    target = mem.menu(domain)[name]
    return all(card[k] == target[k] for k in bands)


def retention(state, domain, named):
    menu = mem.menu(domain)
    history = state["history"]
    result = []
    for j, proposed in enumerate(state["proposals"]):
        def utility(name, end=2*j+1):
            return sum(16*h["effects"][name][0][0]+h["effects"][name][0][1] for h in history[:end])

        best = max(menu, key=utility)
        item = {"leader": best, "utility": utility(best), "valid": len(proposed),
                "retained": any(constant(v, best, domain, named) for v in proposed.values())}
        if named:
            item["default"] = any(v["default"] == best for v in proposed.values())
        result.append(item)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--docs", type=Path, default=DOCS)
    p.add_argument("--restore", action="store_true")
    a = p.parse_args()
    lock = read_json(a.docs / "lock.json")
    if lock != policy(a.replay):
        raise ValueError("replay mismatch")
    summary = {"lock": digest(lock), "studies": {}, "totals": {}}
    for study in STUDIES:
        summary["studies"][study] = {}
        for name in domains(study):
            src, folder = (REPORT, GENERAL) if name == "read" else (PREVIOUS, REPEATED)
            old = read_json(folder / study / "shown/state.json")
            if digest(old) != read_json(src / "lock.json")["studies"][study]["shown"]["state"]:
                raise ValueError("changed parent trajectory")
            logs = {"numeric": retention(old, name, False)}
            for mode in mem.MODES:
                path = a.replay / study / name / mode
                state = read_json(path / "state.json")
                for i, h in enumerate(state["history"]):
                    before = old["history"][i]
                    if (h["targets"] != before["targets"] or h["support"] != before["support"] or
                            any(h["totals"][k] != before["totals"][k] for k in mem.menu(name))):
                        raise ValueError("unequal practice, cases or probes")
                    if digest(read_json(path / "rollouts" / f"{i:02d}.json")) != h["submission"]:
                        raise ValueError("changed rollout")
                    if "feedback" in h and digest(read_json(path / "feedback" / f"{i:02d}.json")) != h["feedback"]:
                        raise ValueError("changed feedback")
                logs[mode] = retention(state, name, True)
                if a.restore:
                    install_record(path / "state.json", ROOT / study / name / mode / "state.json")
            summary["studies"][study][name] = logs
            for mode, events in logs.items():
                total = summary["totals"].setdefault(name+"_"+mode, Counter())
                total.update(rounds=len(events), valid=sum(v["valid"] for v in events),
                             exact=sum(v["retained"] for v in events))
    freeze(a.docs / "audit.json", summary)
    print(summary["totals"])


if __name__ == "__main__":
    main()
