"""Reproduce version transitions and sign learned policies, ledgers and controls."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import learn_renewal
import renewal_inputs
import renewal_margin
import renewal_scale
from renewal_inputs import DOCS, PRIOR, ROOT, STUDIES, freeze

from tcm_evo.caseskills import renewal as r
from tcm_evo.caseskills import renewal_stream as stream
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.io import digest, read_json


def export():
    data = {}
    with sqlite3.connect((ROOT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for k, raw in db.execute("SELECT key,value FROM responses"):
            row = json.loads(raw)
            ans = row["data"]
            if row["ok"] and (set(ans) != {"skills"} or not isinstance(ans["skills"], list)
                              or any(not isinstance(v, dict) or set(v) != {"steps", "why"} for v in ans["skills"])
                              or len(json.dumps(ans)) > 24000):
                raise ValueError("unexpected response")
            data[k] = ans if row["ok"] else None
    freeze(DOCS / "answers.json", data)


def replay(history, offers, mode, *, retire=True):
    choices = []
    for j, batch in enumerate(offers, 1):
        current = stream.active_at(mode, choices, 2*j)
        version = "old" if j == 1 else "new"
        results = [h[version] for h in history[2*j:2*j+2]]
        decision = r.decide(results, batch, current)
        if not retire and decision["selected"] == "keep":
            decision["selected"] = current
        choices.append(decision)
    return choices


def audit(study, root, totals):
    paths = {m: root / study / m for m in r.MODES}
    states = {k: read_json(path / "state.json") for k, path in paths.items()}
    proof = read_json(ROOT / study / "practice/proof.json")
    anchor = read_json(ROOT / study / "practice/anchor.json")
    limits = [min(len(s["offers"][i]) for s in states.values()) for i in range(3)]
    memories = {digest(read_json(p / "memory.json")) for p in paths.values()}
    if len(memories) != 1 or states["restart"]["offers"][0] != states["shown"]["offers"][0]:
        raise ValueError("different access to evidence")
    card = {"evidence": digest(anchor), "limits": limits, "memory": memories.pop()}
    for mode, state in states.items():
        history, offers, choices = (state[k] for k in ("history", "offers", "choices"))
        if (len(history) != 8 or len(choices) != 3 or choices != replay(history, offers, mode)
                or anchor["hashes"] != state["signature"]["arrays"]
                or [h["targets"] for h in history] != proof["source"]["targets"]):
            raise ValueError("noncausal proposal")
        deployed = []
        for i, h in enumerate(history):
            version = "old" if i < 4 else "new"
            raw = (paths[mode] / f"rollouts/{i:02d}.json").read_text(encoding="utf8")
            if (digest(raw) != h["submission"] or h["active"] != stream.active_at(mode, choices, i)
                    or stream.book(offers, i).keys() != h[version].keys()):
                raise ValueError("changed deployment or pre-reveal records")
            deployed.append(h[version][h["active"]])
            if i in (1, 3, 5):
                msg = read_json(paths[mode] / f"feedback/{i:02d}.json")
                if (digest(msg) != h["response"] or ("当前试验" in msg["packet"]) != (mode != "hidden")
                        or ("旧版同例净增" in msg["packet"]) != (mode == "shown" and i > 1)):
                    raise ValueError("different prompt or feedback condition")
                totals["prompts"] += 1
            totals["windows"] += 1
            for field in ("n", "trials", "saved"):
                totals[field] += h[field]
        trimmed = [list(v)[:n] for v, n in zip(offers, limits, strict=True)]
        card[mode] = {"state": digest(state), "choices": choices, "deployed": deployed,
                      "offers": offers, "matched": replay(history, trimmed, mode)}
        probes = {v: {k: [h[v][k][2] for h in history] for k in r.probes()} for v in stream.VERSIONS}
        if mode == "shown":
            card["probes"] = probes
        elif probes != card["probes"]:
            raise ValueError("different controls")
    history = states["shown"]["history"]
    cards = card["shown"]
    cards["retain"] = replay(history, cards["offers"], "shown", retire=False)
    new = card["probes"]["new"]
    card["grid"] = max(new, key=lambda k: sum(new[k]))
    offers = []
    for i, key in enumerate(("old", "new", "new"), 1):
        metrics = card["probes"][key]
        offers.append(sorted(metrics, key=lambda k: -sum(metrics[k][:i*2]))[:4])
    card["online"] = replay(history, offers, "shown")
    # Test the procedure selected for the old reader on the first two new deployment windows.
    first = cards["choices"][0]["selected"]
    card["shift"] = {v: [h[v][first] for h in history[4:]] for v in stream.VERSIONS}
    return card


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    if not args.replay:
        export()
    totals = dict.fromkeys(("windows", "prompts", "n", "trials", "saved"), 0)
    data = {}
    for s in STUDIES:
        data[s] = audit(s, args.replay or ROOT, totals)
        print(s, totals, flush=True)
    files = [Path(x.__file__) for x in (renewal_inputs, renewal_scale, renewal_margin, r, stream, learn_renewal)]
    lock = {"answers": digest(read_json(DOCS / "answers.json")), "model": MODEL, "studies": data,
            "code": {p.name: digest(p.read_text(encoding="utf8")) for p in files+[Path(__file__)]},
            "pilot": [digest(read_json(DOCS / (key+".json"))) for key in ("pilot", "margin")],
            "bootstrap": 10000, "parent": digest(read_json(PRIOR / "submitted.json"))}
    freeze(DOCS / "lock.json", lock)
    if args.replay:
        freeze(DOCS / "audit.json", {**totals, "lock": digest(lock)})


if __name__ == "__main__":
    main()
