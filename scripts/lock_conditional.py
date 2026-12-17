"""Seal feedback trajectories and replay the exact paired and unpaired admission choices."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import conditional_inputs
import learn_conditional
from conditional_inputs import DOCS, ROOT, STUDIES, freeze
from renewal_inputs import DOCS as PARENT
from renewal_inputs import ROOT as PRIOR

from tcm_evo.caseskills import conditional, differential_stream
from tcm_evo.caseskills import differential as d
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.io import digest, read_json


def export():
    data = {}
    with sqlite3.connect((ROOT / "trials/learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for k, raw in db.execute("SELECT key,value FROM responses"):
            row = json.loads(raw)
            ans = row["data"]
            if row["ok"] and (set(ans) != {"skills"} or not isinstance(ans["skills"], list)
                              or any(not isinstance(v, dict) or set(v) != {"steps", "why"} for v in ans["skills"])
                              or len(json.dumps(ans)) > 24000):
                raise ValueError("unexpected response")
            data[k] = ans if row["ok"] else None
    freeze(DOCS / "answers.json", data)


def replay(history, offers, *, paired=True):
    track, active = [], "keep"
    for i, batch in enumerate(offers, 2):
        step = d.decide(history[:2*i], batch, active, paired=paired)
        track.append(step)
        active = step["selected"]
    return track


def controls(history):
    def summary(k, n):
        rows = [v["stats"][k] for v in history[:n]]
        return [sum(r[2] for r in rows), round(sum(r[3] for r in rows), 8)]

    totals = {k: summary(k, 8) for k in d.probes()}
    grid = max(totals, key=lambda k: totals[k][0])
    paired = max((k for k in totals if k == "keep" or totals[k][1] > 0), key=lambda k: totals[k][0])
    offers = [sorted(d.probes(), key=lambda k: -summary(k, n)[0])[:4] for n in (2, 4, 6)]
    return {"probes": totals, "grid": grid, "paired_grid": paired, "online": replay(history, offers)}


def audit(study, root):
    folder = ROOT / study
    paths = {k: root / study / k for k in d.MODES}
    states = {k: read_json(p / "state.json") for k, p in paths.items()}
    evidence = read_json(folder / "practice/source.json")
    expected = read_json(PRIOR / study / "practice/proof.json")["source"]["targets"]
    record = {"source": digest(evidence)}
    limits = [min(len(s["offers"][i]) for s in states.values()) for i in range(3)]
    for mode, state in states.items():
        history, offers = state["history"], state["offers"]
        if (len(history) != 8 or len(offers) != 3 or replay(history, offers) != state["choices"]
                or evidence["hashes"] != state["signature"]["arrays"] or state["signature"]["plan"] != evidence["plan"]
                or state != read_json(ROOT / "trials" / study / mode / "state.json")):
            raise ValueError("unverified run")
        for i, row in enumerate(history):
            raw = (paths[mode] / f"rollouts/{i:02d}.json").read_text(encoding="utf8")
            if digest(raw) != row["submission"] or row["targets"] != expected[i] or any(
                    row["stats"][k] != states["shown"]["history"][i]["stats"][k] for k in d.probes()):
                raise ValueError("changed targets or probes")
            if i in (1, 3, 5):
                result = read_json(paths[mode] / f"feedback/{i:02d}.json")
                if (digest(result) != row["response"] or ("成对病例" in result["packet"]) != (mode == "shown")):
                    raise ValueError("changed proposal settings")
        trim = [list(batch)[:limit] for batch, limit in zip(offers, limits, strict=True)]
        record[mode] = {"state": digest(state), "choices": state["choices"], "offers": offers,
                        "matched": replay(history, trim), "deployed": [r["stats"][r["active"]] for r in history],
                        "n": sum(row["n"] for row in history), "total_only": replay(history, offers, paired=False)}
    record.update(controls(states["shown"]["history"]))
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", action="store_true")
    p.add_argument("--replay", type=Path)
    opt = p.parse_args()
    if opt.export:
        export()
        return
    if not opt.replay:
        p.error("supply an independent replay")
    studies = {s: audit(s, opt.replay) for s in STUDIES}
    pilot = read_json(DOCS / "pilot.json")
    for k, (total, _) in studies["42"]["probes"].items():
        if total != sum(z["hits"][k]-z["hits"]["keep"] for z in pilot["history"]):
            raise ValueError("unreproducible training pilot")
    files = [Path(m.__file__) for m in (conditional, conditional_inputs, learn_conditional, differential_stream, d)]
    lock = {"model": MODEL, "code": {p.name: digest(p.read_text(encoding="utf8")) for p in files+[Path(__file__)]},
            "studies": studies, "pilot": digest(pilot), "answers": digest(read_json(DOCS / "answers.json")),
            "parent": digest(read_json(PARENT / "submitted.json"))}
    freeze(DOCS / "lock.json", lock)
    print(digest(lock))


if __name__ == "__main__":
    main()
