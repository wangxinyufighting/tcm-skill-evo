"""Audit recorded trajectories and effect reversals after admission."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from bench_repeat import ACTIVE, DOCS, ROOT, policy, rules
from check_motifs import install_record
from hba_cases import freeze

from tcm_evo.io import digest, read_json


def progression(state):
    history = state["history"]

    def compared(windows, key, ref):
        n = sum(h["n"] for h in windows)
        net = sum(h["totals"][key][0]-h["totals"][ref][0] for h in windows)
        return {"n": n, "net": net, "pp": 100*net/(5*n)}

    stages = []
    for i, decision in enumerate(state["decisions"]):
        trial = history[2*i+1:2*i+3]
        later = history[2*i+3:2*i+4]
        key, ref = decision["selected"], decision["incumbent"]
        candidates = state["proposals"][i]
        stages.append({"selected": key, "changed": key != ref, "trial": compared(trial, key, ref),
                       "later": compared(later, key, ref),
                       "offers": {k: compared(trial, k, "base") for k in candidates}})
    return {"stages": stages, "last": compared(history[-1:], stages[-1]["selected"], "base")}


def aggregate(records):
    output = []
    for i in range(2):
        changes = [s["stages"][i] for s in records]
        accepted = [s for s in changes if s["changed"]]
        offers = [sum(e["pp"] for e in s["offers"].values())/len(s["offers"]) for s in changes if s["offers"]]
        summary = {"admitted": len(accepted), "valid": sum(len(s["offers"]) for s in changes),
                   "mean_offer_pp": sum(offers)/len(offers) if offers else None,
                   "later_positive": sum(s["later"]["net"] > 0 for s in accepted),
                   "later_negative": sum(s["later"]["net"] < 0 for s in accepted)}
        for k in ("trial", "later"):
            summary[k+"_pp"] = sum(s[k]["pp"] for s in changes)/len(changes)
        output.append(summary)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--docs", type=Path, default=DOCS)
    p.add_argument("--restore", action="store_true")
    a = p.parse_args()
    lock = read_json(a.docs / "lock.json")
    if policy(a.replay) != lock:
        raise ValueError("changed training")
    report = {"lock": digest(lock), "studies": {}, "averages": {}}
    for study in ACTIVE:
        data = {}
        for mode in rules.MODES:
            file = a.replay / study / mode / "state.json"
            state = read_json(file)
            for i, h in enumerate(state["history"]):
                payload = read_json(file.parent / "rollouts" / f"{i:02d}.json")
                if digest(payload) != h["submission"]:
                    raise ValueError("modified ranking")
                if "feedback" in h:
                    packet = read_json(file.parent / "feedback" / f"{i:02d}.json")
                    if digest(packet) != h["feedback"]:
                        raise ValueError("changed feedback")
            data[mode] = progression(state)
            if a.restore:
                install_record(file, ROOT / study / mode / "state.json")
        report["studies"][study] = data
    for mode in rules.MODES:
        report["averages"][mode] = aggregate([x[mode] for x in report["studies"].values()])
    freeze(a.docs / "audit.json", report)
    print("verified", digest(lock), flush=True)


if __name__ == "__main__":
    main()
