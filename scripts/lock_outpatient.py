"""Reconstruct practice trajectories, seal programs and ablations. No held-out outcomes."""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from outpatient_history import DOCS, ROOT, o

from tcm_evo.caseskills import outpatient_rules as rules
from tcm_evo.caseskills import outpatient_stream as stream
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.io import digest, read_json


def export():
    data = {}
    with sqlite3.connect((ROOT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for k, raw in db.execute("SELECT key,value FROM responses"):
            row = json.loads(raw)
            ans = row["data"]
            if row["ok"] and (set(ans) != {"skills"} or not isinstance(ans["skills"], list)
                              or any(not isinstance(v, dict) or set(v) != {"base", "steps", "why"}
                                     for v in ans["skills"]) or len(json.dumps(ans)) > 24000):
                raise ValueError("unexpected response")
            data[k] = ans if row["ok"] else None
    o.freeze(DOCS / "answers.json", data)


def key(r):
    return r.cc, r.hpi, r.diagnoses


def mention(r, items):
    return any(len(h) > 1 and (h in r.cc or h in r.hpi) for h in items)


def discovery():
    prefix, _, y, cold = o.warm_up()
    if cold != read_json(DOCS / "pilot.json")["cold"]:
        raise ValueError("different training prefix")
    vocab = o.vocabulary()
    clusters = defaultdict(list)
    for i, r in enumerate(prefix):
        clusters[key(r)].append(i)
    sizes, totals = np.zeros(2, int), np.zeros(2)
    others = 0
    for ids in clusters.values():
        if len(ids) < 2:
            continue
        group = np.array([prefix[i].patient for i in ids])
        different = group[:, None] != group
        others += int(different.any(1).sum())
        v = y[ids].astype(float)
        overlap = 2*(v @ v.T)/(v.sum(1)[:, None]+v.sum(1))
        for i, mask in enumerate((~different, different)):
            select = np.triu(mask, k=1)
            sizes[i] += select.sum()
            totals[i] += overlap[select].sum()
    return {"pairs_within_between": sizes.tolist(), "F1_within_between": (totals/sizes).tolist(),
            "cross_patient_rows": others, "mentions": sum(mention(r, vocab) for r in prefix)}


def inspect(folder, mode, evidence):
    state = read_json(folder / mode / "state.json")
    hist, offers = state["history"], state["offers"]
    if len(offers) != 4 or len(hist) != 8 or state["signature"]["mode"] != mode:
        raise ValueError("unfinished stream")
    trail = [rules.approve(hist[:2*t], stream.candidates(offers[:t])) for t in range(1, 5)]
    if trail != state["choices"]:
        raise ValueError("changed promotion")
    deployed = []
    for i, (row, proof) in enumerate(zip(hist, evidence["windows"], strict=True)):
        active = trail[i//2-1]["selected"] if i >= 2 else "context"
        if (row["n"] != proof["n"] or row["answers"] != proof["feedback"] or row["evidence"] != proof["signals"]
                or row["active"] != active or set(row["results"]) != set(rules.probes() | stream.candidates(
                    offers[:1+i//2]))):
            raise ValueError("wrong exercise")
        for name, (p5, _, p20) in proof["hits"].items():
            ref = proof["hits"]["context"]
            if (p5-ref[0], p20-ref[2]) != (row["results"][name]["net"], row["results"][name]["wide"]):
                raise ValueError("unmatched reference")
        deployed.append(row["results"][active]["net"])
    return state, {"digest": digest(state), "proposals": offers, "trail": trail, "deployed": deployed,
                   "receipts": [row["receipt"] for row in hist]}


def plans(shown, hidden):
    if shown["offers"][0] != hidden["offers"][0]:
        raise ValueError("unmatched first proposals")
    full = shown["history"]
    proposals = shown["offers"]
    probes = rules.probes()
    variants = stream.candidates(proposals) | probes
    online = rules.approve(full, probes)
    grid = max(probes, key=lambda k: online["trials"][k]["net"])
    initial = rules.approve(full, proposals[0])
    paired = [{k: group[k] for k in list(group)[:min(len(group), len(other))]}
              for group, other in zip(proposals, hidden["offers"], strict=True)]
    equal = rules.approve(full, stream.candidates(paired))
    main = variants[shown["choices"][-1]["selected"]]
    if main["base"] != "history" or main["steps"] != [["balanced", .4, "short"]]:
        raise ValueError("ablation design only applies to the sealed agent")
    programs = {"agent": main, "static": variants["g0_1"], "initial_pool": variants[initial["selected"]],
                "matched": variants[equal["selected"]], "grid": variants[grid],
                "online": variants[online["selected"]],
                "hidden": (stream.candidates(hidden["offers"]) | probes)[hidden["choices"][-1]["selected"]],
                "unconditional": rules.card("history", ["balanced", .4, "all"]),
                "no_balance": rules.card("history", ["focused", .4, "short"]),
                "reverse": rules.card("history", ["balanced", .4, "long"])}
    for i, item in enumerate(shown["choices"], 1):
        programs[f"round{i}"] = variants[item["selected"]]
    # No error term was retained. History alone removes the one accepted step.
    return {"programs": programs, "initial": initial["selected"], "equal": equal["selected"],
            "grid": grid, "online": online["selected"], "probes": online["trials"]}


def lock(folder):
    evidence = read_json(DOCS / "evidence.json")
    shown, a = inspect(folder, "shown", evidence)
    hidden, b = inspect(folder, "hidden", evidence)
    return {"model": MODEL, "messages": digest(read_json(DOCS / "answers.json")),
            "discovery": discovery(), "evidence": digest(evidence), "shown": a, "hidden": b,
            "policy": plans(shown, hidden), "primary": "agent vs hidden, per-visit P@5 on test",
            "bootstrap": {"cluster": "patient", "seed": 42, "samples": 10000},
            "secondary": "other contrasts, 10/15/20, patient macro, subsets, validation cohort"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.export:
        export()
    result = lock(ROOT / "trials")
    if args.check and lock(args.check) != result:
        raise ValueError("changed replay trajectory")
    o.freeze(DOCS / "lock.json", result)
    print(result["discovery"], {k: v for k, v in result["policy"].items() if isinstance(v, str)})
