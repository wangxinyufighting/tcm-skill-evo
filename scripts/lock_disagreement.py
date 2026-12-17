"""Replay learning, match the numbers of proposals and verify each positive promotion."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import disagreement_inputs
import learn_disagreement
import numpy as np
from disagreement_inputs import BEFORE, DOCS, PARENT, ROOT, STUDIES, freeze, load

from tcm_evo.caseskills import disagreement as d
from tcm_evo.caseskills import disagreement_stream as stream
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import plan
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


def replay_trials(offers, audit):
    current = "keep"
    choices = []
    for i, batch in enumerate(offers):
        pair = [{"active": current, "baseline": d.compare(ranks, hits, "keep"),
                 "relative": d.compare(ranks, hits, current)} for ranks, hits in audit[1+2*i:3+2*i]]
        decision = d.choose(pair, batch, current)
        choices.append(decision)
        current = decision["selected"]
    return choices


def leaders(probes, n):
    return sorted(probes, key=lambda k: -sum(z[3] for z in probes[k][:n]))


def check(study, path, counts):
    _, rows, bank, proof = load(study, practice=True)
    parent = read_json(BEFORE / study / "shown/state.json")
    spec = read_json(PARENT / "lock.json")["studies"][study]["shown"]
    if digest(parent) != spec["state"]:
        raise ValueError("changed previous trial")
    states = {k: read_json(path / study / k / "state.json") for k in d.MODES}
    limits = [min(len(v["offers"][i]) for v in states.values()) for i in range(3)]
    entry = {"limits": limits, "evidence": proof}
    for mode, state in states.items():
        trials = []
        for i, (h, pos) in enumerate(zip(state["history"], schedule(rows, 8), strict=True)):
            root = path / study / mode
            raw = (root / f"rollouts/{i:02d}.json").read_text(encoding="utf8")
            payload = json.loads(raw)
            ranks = {k: np.asarray(v, np.int16) for k, v in payload["rankings"].items()}
            group = [rows[j] for j in pos]
            if (digest(raw) != h["submission"] or payload["plan"] != plan(group)
                    or not np.array_equal(ranks["keep"], bank["base"][pos])
                    or any(not np.array_equal(np.sort(v), np.sort(ranks["keep"])) for v in ranks.values())):
                raise ValueError("uncommitted exercise")
            labels, hits = d.score(group, ranks)
            if (digest(labels) != h["labels"] or h["labels"] != parent["history"][i]["targets"]
                    or d.compare(ranks, hits, "keep") != h["baseline"]
                    or d.compare(ranks, hits, h["active"]) != h["relative"]):
                raise ValueError("different scores")
            if i in (0, 2, 4):
                if digest(read_json(root / f"feedback/{i:02d}.json")) != h["answer"]:
                    raise ValueError("changed answer")
                counts["prompts"] += 1
            counts["windows"] += 1
            counts["rows"] += len(pos)
            counts["lists"] += len(pos)*len(ranks)
            trials.append((ranks, hits))
        if replay_trials(state["offers"], trials) != state["choices"]:
            raise ValueError("different promotions")
        trimmed = [list(b)[:n] for b, n in zip(state["offers"], limits, strict=True)]
        env = state["history"]
        entry[mode] = {"state": digest(state), "offers": state["offers"], "choices": state["choices"],
                       "matched": replay_trials(trimmed, trials),
                       "deployed": [h["baseline"][h["active"]] for h in env]}
        probes = {k: [h["baseline"][k] for h in env] for k in d.probes()}
        if mode == "shown":
            entry.update(probes=probes, grid=leaders(probes, 8)[0],
                         online=replay_trials([leaders(probes, j)[:4] for j in (1, 3, 5)], trials))
        elif entry["probes"] != probes:
            raise ValueError("different tools")
    return entry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    if not args.replay:
        export()
    counts = {"prompts": 0, "windows": 0, "rows": 0, "lists": 0}
    policies = {}
    for s in STUDIES:
        policies[s] = check(s, args.replay or ROOT, counts)
        print(s, counts, flush=True)
    files = [Path(x.__file__) for x in (d, stream, disagreement_inputs, learn_disagreement)]+[Path(__file__)]
    lock = {"model": MODEL, "code": {p.name: digest(p.read_text(encoding="utf8")) for p in files},
            "parent": digest(read_json(PARENT / "submitted.json")), "answers": digest(read_json(DOCS / "answers.json")),
            "studies": policies, "bootstrap": 10000}
    freeze(DOCS / "lock.json", lock)
    if args.replay:
        freeze(DOCS / "audit.json", {"lock": digest(lock), **counts})


if __name__ == "__main__":
    main()
