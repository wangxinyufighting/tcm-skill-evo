"""Audit decisions and freeze controls including offer-matched and prospective probe selection."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import learn_register
import register_evidence
import register_inputs
from register_inputs import DOCS, ROOT, STUDIES, freeze, sources

from tcm_evo.caseskills import dispute_stream as stream
from tcm_evo.caseskills import disputes as d
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.io import digest, read_json


def export():
    result = {}
    with sqlite3.connect((ROOT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for key, content in db.execute("SELECT key,value FROM responses"):
            row = json.loads(content)
            data = row["data"]
            # Keep malformed envelope siblings for exact replay. The live parser only consumed skills.
            if row["ok"] and (not set(data) <= {"skills", "general", "rare"}
                              or not isinstance(data["skills"], list)
                              or any(v != {} and (not isinstance(v, list)
                                     or any(not isinstance(t, dict) or set(t) != {"lane", "steps", "why"} for t in v))
                                     for k, v in data.items() if k != "skills")
                              or any(not isinstance(t, dict) or set(t) != {"why", "steps", "lane"}
                                     for t in data["skills"])
                              or len(json.dumps(data)) > 40000):
                raise ValueError("unexpected model answer")
            result[key] = data if row["ok"] else None
    freeze(DOCS / "answers.json", result)


def selector(history, lane, horizon):
    totals = {k: sum(h["scores"][lane][k][3] for h in history[:horizon]) for k in d.probes(lane)}
    return sorted(totals, key=lambda k: -totals[k])


def decisions(history, offers):
    trace = []
    current = stream.START
    for stage, batch in enumerate(offers):
        pair = [dict(h, active=current) for h in history[1+2*stage:3+2*stage]]
        change = stream.choose(pair, batch, current)
        trace.append(change)
        current = change["selected"]
    return trace


def summary(state, parent, bank):
    history = state["history"]
    if (len(history) != 8 or state["stamp"]["arrays"] != bank["hashes"] or len(state["offers"]) != 3
            or state["decisions"] != decisions(history, state["offers"])):
        raise ValueError("incorrect decisions")
    current = stream.START
    successions = []
    deployed = []
    for i, (record, h) in enumerate(zip(history, parent["history"], strict=True)):
        if (record["targets"] != h["targets"] or record["n"] != h["n"] or current != record["active"]):
            raise ValueError("unmatched exercises")
        deployed.append({k: record["scores"][k][v][3] for k, v in current.items()})
        if i in (2, 4, 6):
            winner = state["decisions"][i//2-1]["selected"]
            for k in d.LANES:
                if winner[k] != current[k]:
                    observed = history[i+1]["scores"][k]
                    successions.append({"window": i+1, "lane": k, "old": current[k], "new": winner[k],
                                        "next": observed[winner[k]][3]-observed[current[k]][3]})
            current = winner
    return {"state": digest(state), "offers": state["offers"], "decisions": state["decisions"],
            "deployed": deployed, "changes": successions}


def check(study, path):
    before, _ = sources(study)
    prior = read_json(before / study / "shown/state.json")
    entry = read_json(ROOT / study / "practice/start.json")
    bank = read_json(ROOT / study / "practice/support.json")
    if entry["parent"] != digest(prior) or bank["config"]["start"] != digest(entry):
        raise ValueError("wrong parent")
    states = {m: read_json(path / study / m / "state.json") for m in stream.MODES}
    result = {k: summary(state, prior, bank) for k, state in states.items()}
    history = states["shown"]["history"]
    for i, h in enumerate(history):
        hidden = states["hidden"]["history"][i]
        if any(h["scores"][k][name] != hidden["scores"][k][name] for k in d.LANES for name in d.probes(k)):
            raise ValueError("unmatched probes")
    probes = {lane: {k: [h["scores"][lane][k][3] for h in history] for k in d.probes(lane)} for lane in d.LANES}
    grid = {k: selector(history, k, 8)[0] for k in d.LANES}
    static = [{k: selector(history, k, i)[:3] for k in d.LANES} for i in (1, 3, 5)]
    limits = [{k: min(len(v["offers"][i][k]) for v in states.values()) for k in d.LANES} for i in range(3)]
    for m, state in states.items():
        trimmed = [{k: list(batch[k])[:limits[i][k]] for k in d.LANES} for i, batch in enumerate(state["offers"])]
        result[m]["matched"] = decisions(state["history"], trimmed)
    return {**result, "probes": probes, "grid": grid, "online": decisions(history, static), "limits": limits,
            "practice": digest(bank), "n": sum(h["n"] for h in history)}


def policy(path):
    files = [Path(m.__file__) for m in (register_evidence, register_inputs, learn_register, stream, d)]+[Path(__file__)]
    return {"model": MODEL, "code": {p.name: digest(p.read_text(encoding="utf8")) for p in files},
            "answers": digest(read_json(DOCS / "answers.json")),
            "studies": {s: check(s, path) for s in STUDIES}, "bootstrap": 10000}


def audit(path):
    counts = {"prompts": 0, "windows": 0, "rows": 0, "lists": 0}
    for study in STUDIES:
        before, _ = sources(study)
        for mode in stream.MODES:
            root = path / study / mode
            state = read_json(root / "state.json")
            for i, h in enumerate(state["history"]):
                raw = (root / f"rollouts/{i:02d}.json").read_text(encoding="utf8")
                trial = json.loads(raw)
                parent = read_json(before / study / "shown" / f"rollouts/{i:02d}.json")
                if (digest(raw) != h["submission"] or trial["plan"] != parent["plan"]
                        or any(trial["rankings"][k+"/keep"] != parent["rankings"][parent["active"]]
                               for k in d.LANES)):
                    raise ValueError("different rankings")
                if "response" in h:
                    if digest(read_json(root / f"feedback/{i:02d}.json")) != h["response"]:
                        raise ValueError("different response")
                    counts["prompts"] += 1
                counts["windows"] += 1
                counts["rows"] += h["n"]
                counts["lists"] += h["n"]*len(trial["rankings"])
        print(study, counts, flush=True)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    if not args.replay:
        export()
    spec = policy(args.replay or ROOT)
    freeze(DOCS / "lock.json", spec)
    if args.replay:
        freeze(DOCS / "audit.json", {"lock": digest(spec), **audit(args.replay)})
    print(digest(spec), flush=True)


if __name__ == "__main__":
    main()
