"""Describe next-window learning and reuse the existing SDPR robustness subsets without reselection."""
from __future__ import annotations

from collections import Counter

import _bootstrap  # noqa: F401
import numpy as np
from bench_reopen import (
    DOCS,
    PARENT,
    ROOT,
    STUDIES,
    cases,
    collect,
    freeze,
    policy,
    reopen,
)
from eval_reopen import KEYS, labels, paired, plan, row_scores
from subset_bridge import subsets

from tcm_evo.io import digest, read_json


def trace_proposals(state, grid):
    """Trace when the eventual fixed comparator was *available*, using exact parameter equality."""
    history = state["history"]
    record = []
    for i, offers in enumerate(state["offers"]):
        prefix = history[:2*i+1]

        def objective(key, windows=prefix):
            return sum(16*h["totals"][key][0]+h["totals"][key][1] for h in windows)

        def identical(key, batch=offers):
            ref = reopen.PROBES[key]
            return [k for k, v in batch.items() if v["w"] == ref["w"] and v["cost"] == ref["cost"]]

        leader = max(reopen.PROBES, key=objective)
        record.append({"leader": leader, "offered_leader": identical(leader), "offered_grid": identical(grid),
                       "grid_position": 1+sum(objective(k) > objective(grid) for k in reopen.PROBES)})
    return record


def progress(study, mode, spec):
    state = read_json(ROOT / study / mode / "state.json")
    if digest(state) != spec[mode]["state"]:
        raise ValueError("different trajectory")
    history = state["history"]
    active = [h["active"] for h in history]
    first = active[3]

    def difference(h, ref):
        return np.subtract(h["totals"][h["active"]], h["totals"][ref]).tolist()

    windows = []
    for i, h in enumerate(history):
        windows.append({"n": h["n"], "active": active[i], "base": difference(h, "base"),
                        "first": difference(h, first if i >= 3 else "base")})
    return windows


def robust(lock, report, submitted):
    past, blind, _, _ = cases("sdpr", "test")
    ranks, signed, _ = collect("sdpr", past, blind, lock)
    if signed != submitted["studies"]["sdpr"]:
        raise ValueError("changed forecasts")
    ref = read_json(PARENT / "subsets.json")
    masks = subsets(past, blind)
    rows = labels("sdpr")
    if plan(rows) != plan(blind) or digest([(c.cid, c.herbs) for c in rows]) != report["sdpr"]["targets"]:
        raise ValueError("changed targets")
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    full = {k: row_scores(rows, v, head)[:, [0, 2, -1]] for k, v in ranks.items()}
    records = {}
    for k, mask in masks.items():
        ids = [r.group for r, m in zip(rows, mask, strict=True) if m]
        subset = digest([r.cid for r, m in zip(rows, mask, strict=True) if m])
        if ref["sets"][k] != {"members": subset, "n": len(ids)}:
            raise ValueError("different members")
        scores = {key: x[mask] for key, x in full.items()}
        records[k] = {**ref["sets"][k], "groups": len(set(ids)),
                      "means": {arm: dict(zip(KEYS, x.mean(0).tolist(), strict=True)) for arm, x in scores.items()},
                      "deltas": paired(ids, scores, "agent", KEYS, lock["bootstrap"])}
    return records


def main():
    lock, submitted, report = (read_json(DOCS / f"{k}.json") for k in ("lock", "submitted", "scores"))
    if lock != policy() or submitted["lock"] != digest(lock) or report["submitted"] != digest(submitted):
        raise ValueError("unverified source")
    growth = {s: {m: progress(s, m, lock["studies"][s]) for m in ("shown", "hidden")} for s in STUDIES}
    offers = {s: {m: trace_proposals(read_json(ROOT / s / m / "state.json"), lock["studies"][s]["grid"])
                  for m in ("shown", "hidden")} for s in STUDIES}
    freeze(DOCS / "offers.json", {"lock": digest(lock), "trace": offers})
    freeze(DOCS / "followup.json", {"report": digest(report), "history": growth,
                                    "subsets": robust(lock, report, submitted)})


if __name__ == "__main__":
    main()
