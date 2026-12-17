"""Freeze learned programs, then verify every forecast and prompt by replaying the case stream."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import learn_reopen
import reopen_auxiliary
import reopen_inputs
from check_motifs import install_record
from reopen_auxiliary import DOCS, PARENT, ROOT, freeze
from reopen_inputs import PRIOR, STUDIES

from tcm_evo.caseskills import compositions, local_learning, reopen
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.io import digest, read_json


def export():
    with sqlite3.connect((ROOT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        outputs = {}
        for key, raw in db.execute("SELECT key,value FROM responses"):
            reply = json.loads(raw)
            data = reply["data"]
            if reply["ok"] and (set(data) != {"skills"} or not isinstance(data["skills"], list)
                                or any(set(row) != {"w", "cost", "why"} or
                                       len(json.dumps(row)) > 4000 for row in data["skills"])):
                raise ValueError("unexpected model response")
            outputs[key] = data if reply["ok"] else None
    freeze(DOCS / "answers.json", outputs)


def check(path, before, study, mode, metadata):
    dest = path / study / mode
    state = read_json(dest / "state.json")
    cfg, log, offers = (state[k] for k in ("config", "history", "offers"))
    if (len(log) != 8 or len(offers) != 3 or cfg["code"] != digest(Path(reopen.__file__).read_text(encoding="utf8"))
            or cfg["channel"] != mode or cfg["windows"] != before["config"]["windows"]
            or cfg["vocab"] != metadata["config"]["columns"] or cfg["plan"] != metadata["config"]["plan"]
            or cfg["evidence"] != metadata["values"]):
        raise ValueError("incomplete course or inconsistent inputs")
    selected, decisions = "base", []
    rules = {"base": reopen.BASE}
    for i, (h, prior) in enumerate(zip(log, before["history"], strict=True)):
        if (h["active"] != selected or h["n"] != prior["n"] or h["targets"] != prior["targets"]
                or h["totals"]["base"] != prior["totals"]["context3"]):
            raise ValueError("different practice input or incumbent")
        expected = set(reopen.PROBES) | set(rules)
        names = expected | {"closed_"+k for k in expected}
        if i in (0, 2, 4):
            names.update(dict(reopen.perturb(rules[selected])))
        if set(h["totals"]) != names:
            raise ValueError("missing shadow trials")
        if i in (2, 4, 6):
            choice = compositions.choose(log[i-1:i+1], offers[i//2-1], selected)
            decisions.append(choice)
            selected = choice["selected"]
        if i in (0, 2, 4):
            rules.update(offers[i//2])
    if state["decisions"] != decisions:
        raise ValueError("incorrect promotion")
    return {"state": digest(state), "rules": rules, "decisions": decisions,
            "offer": next(iter(offers[0]), "base")}, log


def inspect(path, study, parent):
    before = read_json(PRIOR / study / "read/shown/state.json")
    spec = parent["studies"][study]["read"]
    meta = read_json(ROOT / study / "practice/bank.json")
    if digest(before) != spec["shown"]["state"] or meta["config"]["parent"] != spec["inputs"]:
        raise ValueError("changed predecessor")
    shown, a = check(path, before, study, "shown", meta)
    hidden, b = check(path, before, study, "hidden", meta)
    if any(x["totals"][k] != y["totals"][k] for x, y in zip(a, b, strict=True) for k in reopen.PROBES):
        raise ValueError("different probes")
    values = {k: sum(16*h["totals"][k][0]+h["totals"][k][1] for h in a) for k in reopen.PROBES}
    return {"shown": shown, "hidden": hidden, "practice": digest(meta), "grid": max(values, key=values.get)}


def policy(path=ROOT):
    parent = read_json(PARENT / "lock.json")
    signed = read_json(PARENT / "submitted.json")
    if digest(parent) != signed["lock"] or MODEL != parent["model"]:
        raise ValueError("invalid predecessor")
    files = [Path(m.__file__) for m in (learn_reopen, reopen_inputs, reopen_auxiliary, reopen, compositions,
                                        local_learning)]
    files.append(Path(__file__))
    return {"parent": digest(signed), "model": MODEL, "bootstrap": 10000,
            "code": {p.name: digest(p.read_text(encoding="utf8")) for p in files},
            "primary": "Mean HBA row P@5. Require positive paired lower limits against base, hidden, grid and pilot.",
            "mechanism": "P@5 and P@20 against closed, same learned program restricted to original 48 labels.",
            "studies": {s: inspect(path, s, parent) for s in STUDIES}}


def audit(path, prior, restore):
    counts = {"windows": 0, "rows": 0, "prompts": 0, "same_base": 0}
    for study in STUDIES:
        incumbent = read_json(PRIOR / study / "read/shown/state.json")
        for mode in reopen.MODES:
            dest = Path(study) / mode
            source = path / dest
            history = read_json(source / "state.json")["history"]
            for i, h in enumerate(history):
                file = f"rollouts/{i:02d}.json"
                raw = read_json(source / file)
                old = read_json(prior / study / "read/shown" / file)
                if (digest(old) != incumbent["history"][i]["submission"] or digest(raw) != h["submission"]
                        or raw["plan"] != old["plan"] or raw["rankings"]["base"] != old["rankings"]["context3"]
                        or len(raw["plan"]) != h["n"]):
                    raise ValueError("changed base ranking")
                if i in (0, 2, 4):
                    if digest(read_json(source / f"feedback/{i:02d}.json")) != h["response"]:
                        raise ValueError("changed agent feedback")
                    counts["prompts"] += 1
                counts["windows"] += 1
                counts["rows"] += h["n"]
                counts["same_base"] += len(raw["rankings"]["base"])
            if restore:
                install_record(source / "state.json", ROOT / dest / "state.json")
        print(study, counts, flush=True)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    p.add_argument("--parent-run", type=Path, default=PRIOR)
    p.add_argument("--restore", action="store_true")
    a = p.parse_args()
    if a.restore and not a.replay:
        p.error("restore requires --replay")
    lock = policy(a.replay or ROOT)
    if a.replay:
        if lock != read_json(DOCS / "lock.json"):
            raise ValueError("changed learning or code")
        freeze(DOCS / "audit.json", {"lock": digest(lock), **audit(a.replay, a.parent_run, a.restore)})
    else:
        export()
        freeze(DOCS / "lock.json", lock)
    print("verified", digest(lock))


if __name__ == "__main__":
    main()
