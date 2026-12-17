"""Lock the training outcomes and check every activity against a replay without network access."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import coverage_inputs
import learn_coverage
import project_fragment_vocab
import recover_fragment_vocab
from coverage_inputs import DIRECTORY, DOCS, REPORTS, ROOT, TASKS, freeze

from tcm_evo.caseskills import coverage
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.io import digest, read_json


def export():
    with sqlite3.connect((DIRECTORY / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        answers = {}
        for k, raw in db.execute("SELECT key,value FROM responses"):
            response = json.loads(raw)
            data = response["data"]
            if response["ok"] and (set(data) != {"skills"} or not isinstance(data["skills"], list)
                                   or any(set(v) != set(coverage.PROBES["base"]) for v in data["skills"])
                                   or len(json.dumps(data)) > 12000):
                raise ValueError("unexpected generated output")
            answers[k] = data if response["ok"] else None
    freeze(REPORTS / "answers.json", answers)


def inspect(study, mode, path, cfg):
    state = read_json(path / study / mode / "state.json")
    course, history, offers = (state[k] for k in ("config", "history", "offers"))
    signed = read_json(DOCS / "lock.json")["studies"][study]["shown"]
    parent = read_json(ROOT / study / "shown/state.json")
    if (course["evidence"] != cfg["hashes"] or len(history) != 8 or course["mode"] != mode
            or course["code"] != digest(Path(coverage.__file__).read_text(encoding="utf8"))
            or digest(parent) != signed["state"] or len(offers) != 3):
        raise ValueError("unexpected course")
    decisions, rules, current, changes = [], {"base": coverage.PROBES["base"]}, "base", []
    for i, (record, old) in enumerate(zip(history, parent["history"], strict=True)):
        if (record["active"] != current or record["n"] != old["n"] or record["targets"] != old["targets"]
                or record["totals"]["base"][0] != old["totals"][old["active"]][0]):
            raise ValueError("different study")
        if i in (2, 4, 6):
            chosen = coverage.choose(history[i-1:i+1], offers[i//2-1], current)
            decisions.append(chosen)
            new = chosen["selected"]
            if new != current:
                after = history[i+1]["totals"]
                changes.append({"stage": i//2, "old": current, "new": new,
                                "next": [x-y for x, y in zip(after[new], after[current], strict=True)]})
            current = new
        if i in (0, 2, 4):
            rules.update(offers[i//2])
    if state["decisions"] != decisions:
        raise ValueError("different selection")
    probes = {k: [sum(h["totals"][k][i]-h["totals"]["base"][i] for h in history) for i in (0, 1)]
              for k in coverage.PROBES}
    return {"state": digest(state), "rules": rules, "decisions": decisions, "changes": changes}, probes


def policy(path=DIRECTORY):
    entries = {}
    for s in TASKS:
        cfg = read_json(DIRECTORY / s / "practice/bank.json")
        shown, v = inspect(s, "shown", path, cfg)
        hidden, q = inspect(s, "hidden", path, cfg)
        if v != q:
            raise ValueError("different probes")
        entries[s] = {"shown": shown, "hidden": hidden, "grid": max(v, key=v.get), "probes": v,
                      "practice": digest(cfg)}
    files = [Path(x.__file__) for x in (coverage, learn_coverage, coverage_inputs, project_fragment_vocab,
                                         recover_fragment_vocab)]+[Path(__file__)]
    return {"model": MODEL, "studies": entries, "matrix": digest(read_json(REPORTS / "matrix.json")),
            "parent": digest(read_json(DOCS / "submitted.json")), "answers": digest(read_json(REPORTS / "answers.json")),
            "code": {p.name: digest(p.read_text(encoding="utf8")) for p in files}}


def audit(path):
    info = {"windows": 0, "cases": 0, "replies": 0}
    for s in TASKS:
        for mode in ("shown", "hidden"):
            state = read_json(path / s / mode / "state.json")
            for i, record in enumerate(state["history"]):
                trial = read_json(path / s / mode / f"rollouts/{i:02d}.json")
                old = read_json(ROOT / s / "shown" / f"rollouts/{i:02d}.json")
                if (digest(trial) != record["submission"] or trial["plan"] != old["plan"]
                        or trial["rankings"]["base"] != old["rankings"][old["active"]]):
                    raise ValueError("changed baseline")
                if "response" in record:
                    if digest(read_json(path / s / mode / f"feedback/{i:02d}.json")) != record["response"]:
                        raise ValueError("different prompt or response")
                    info["replies"] += 1
                info["windows"] += 1
                info["cases"] += record["n"]
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    if not args.replay:
        export()
    lock = policy(args.replay or DIRECTORY)
    freeze(REPORTS / "lock.json", lock)
    if args.replay:
        if (DIRECTORY / TASKS[0] / "shown/state.json").exists() and policy() != lock:
            raise ValueError("different online run")
        report = {"lock": digest(lock), **audit(args.replay)}
        freeze(REPORTS / "audit.json", report)
        print(report)


if __name__ == "__main__":
    main()
