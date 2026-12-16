"""Count promotion gains again on the first window that had no say in that promotion."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from hba_cases import freeze
from order_bridge import DOCS, FOLDS, ORDERS, PAPER, ROOT, RUN, bridge

from tcm_evo.io import digest, read_json


def assess(folder, entry):
    state = read_json(folder / "state.json")
    if digest(state) != entry["state"]:
        raise ValueError("changed practice record")
    history = state["history"]

    def compare(item, new, old):
        return [a-b for a, b in zip(item["totals"][new], item["totals"][old], strict=True)]

    changes = []
    for i, decision in enumerate(state["decisions"]):
        old, new = decision["incumbent"], decision["selected"]
        future = 3+2*i
        if history[future]["active"] != new:
            raise ValueError("changed timing")
        if old == new:
            continue
        selected = decision["trials"][new]
        for j, record in enumerate(history[future-2:future]):
            if compare(record, new, old) != [selected["front"][j], selected["tail"][j]]:
                raise ValueError("different selection reward")
        changes.append({"round": i+1, "decision_n": sum(h["n"] for h in history[future-2:future]),
                        "decision": [sum(selected[k]) for k in ("front", "tail")],
                        "next_n": history[future]["n"], "next": compare(history[future], new, old)})
    last = history[-1]
    start = state["decisions"][0]["selected"]
    uniform = bridge.best(bridge.table(history[:-1], bridge.ACTIONS))
    return {"state": digest(state), "changes": changes, "n": last["n"],
            "versus_first": compare(last, last["active"], start), "versus_keep": compare(last, last["active"], "keep"),
            "versus_past_grid": compare(last, last["active"], uniform)}


def summarize(records):
    promotions = [x for r in records for x in r["changes"]]
    result = {"n_changes": len(promotions), "n_wins": sum(x["next"][0] > 0 for x in promotions),
              "n_ties": sum(x["next"][0] == 0 for x in promotions), "last_n": sum(r["n"] for r in records)}
    for key in ("decision", "next"):
        result[key+"_n"] = sum(x[key+"_n"] for x in promotions)
        result[key] = [sum(x[key][i] for x in promotions) for i in (0, 1)]
    for key in ("versus_first", "versus_keep", "versus_past_grid"):
        result[key] = [sum(r[key][i] for r in records) for i in (0, 1)]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--order-run", type=Path, default=RUN, help="Verified original or replayed order runs")
    args = p.parse_args()
    first = read_json(DOCS / "lock.json")
    other = read_json(PAPER / "lock.json")
    if (digest(first) != other["source"] or digest(first) != read_json(DOCS / "audit.json")["lock"]
            or digest(other) != read_json(PAPER / "audit.json")["lock"]):
        raise ValueError("unsigned training reports")
    records = []
    for study in FOLDS:
        for domain in ("read", "repeat"):
            for channel in bridge.CHANNELS:
                for name in ("initial", *ORDERS):
                    path = ROOT if name == "initial" else args.order_run / name
                    source = (first["studies"][study][domain] if name == "initial"
                              else other["studies"][study][domain][name])
                    record = assess(path / study / domain / channel, source[channel])
                    records.append(dict(record, study=study, domain=domain, channel=channel, order=name))
    summary = {}
    for channel in bridge.CHANNELS:
        for domain in ("read", "repeat"):
            section = [r for r in records if r["channel"] == channel and r["domain"] == domain]
            summary[channel+"_"+domain] = summarize(section)
            print(channel, domain, summarize(section))
    freeze(PAPER / "growth.json", {"lock": digest(other), "records": records, "summary": summary})


if __name__ == "__main__":
    main()
