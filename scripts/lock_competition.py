"""Freeze ranking programs and equal-budget controls before evaluation."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import learn_competition
import pilot_middle
from learn_competition import DOCS, ROOT, STUDIES, c
from pilot_middle import freeze
from renewal_inputs import PRIOR

from tcm_evo.caseskills import competition_stream, encounters
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.io import digest, read_json


def export():
    data = {}
    with sqlite3.connect((ROOT / "trials/learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for k, raw in db.execute("SELECT key,value FROM responses"):
            row = json.loads(raw)
            ans = row["data"]
            if row["ok"] and (set(ans) != {"skills"} or not isinstance(ans["skills"], list)
                              or any(not isinstance(v, dict) or set(v) != {"steps", "why"}
                                     for v in ans["skills"]) or len(json.dumps(ans)) > 24000):
                raise ValueError("unexpected agent response")
            data[k] = ans if row["ok"] else None
    freeze(DOCS / "answers.json", data)


def trace(history, offers):
    return [c.choose(history[:2*i+2], c.offers(offers[:i])) for i in range(1, 4)]


def study(folder, name):
    states = {k: read_json(folder / name / k / "state.json") for k in c.MODES}
    result = {}
    for mode, state in states.items():
        history, offers, choices = (state[k] for k in ("history", "offers", "choices"))
        if (len(history) != 8 or len(offers) != 3 or trace(history, offers) != choices
                or state["signature"]["mode"] != mode):
            raise ValueError("unfinished or inconsistent study")
        matched = [dict(list(b.items())[:min(len(s["offers"][i]) for s in states.values())])
                   for i, b in enumerate(offers)]
        active = []
        for i, h in enumerate(history):
            if h["active"] != ("keep" if i < 4 else choices[i//2-2]["selected"]):
                raise ValueError("wrong active rule")
            active.append(h["stats"][h["active"]][2])
        result[mode] = {"state": digest(state), "offers": offers, "track": choices, "active": active,
                        "budget": [len(b) for b in matched], "matched": trace(history, matched)[-1]["selected"]}
    a, b = (states[k] for k in c.MODES)
    for i, (x, y) in enumerate(zip(a["history"], b["history"], strict=True)):
        if x["targets"] != y["targets"] or any(x["stats"][k] != y["stats"][k] for k in c.fixed()):
            raise ValueError("different controls")
    fixed = c.choose(a["history"], c.fixed())
    grid = max(c.fixed(), key=lambda k: sum(fixed["trials"][k]["windows"]))
    result.update({"fixed": fixed, "grid": grid, "plan": a["signature"]["plan"]})
    return result


def lock(folder):
    sources = [Path(__file__), *(Path(mod.__file__) for mod in
               (encounters, c, competition_stream, learn_competition, pilot_middle))]
    return {"code": {p.name: digest(p.read_text(encoding="utf8")) for p in sources}, "model": MODEL,
            "answers": digest(read_json(DOCS / "answers.json")), "pilot": digest(read_json(DOCS / "pairs.json")),
            "training": {s: digest(read_json(DOCS / (s+".json"))) for s in pilot_middle.SEEDS},
            "parent": digest(read_json(PRIOR / "submitted.json")), "bootstrap": 10000,
            "primary": "PTM mean row P@5. Both hidden and prior must be beaten. Reused splits.",
            "studies": {s: study(folder, s) for s in STUDIES}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        export()
    record = lock(ROOT / "trials")
    if args.check and lock(args.check) != record:
        raise ValueError("changed historical learning")
    freeze(DOCS / "lock.json", record)
    for s, v in record["studies"].items():
        print(s, *(v[m]["track"][-1]["selected"] for m in c.MODES), v["grid"])
