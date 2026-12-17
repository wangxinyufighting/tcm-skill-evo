"""Recompute skill admissions and compare all original rankings with the active parent at that time."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import learn_within
from check_motifs import install_record
from learn_within import DOCS, PARENT, PRIOR, ROOT, STUDIES, freeze, reopen, within

from tcm_evo.caseskills import compositions
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.io import digest, read_json


def export():
    with sqlite3.connect((ROOT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        outputs = {}
        for key, raw in db.execute("SELECT key,value FROM responses"):
            reply = json.loads(raw)
            data = reply["data"]
            if reply["ok"] and (set(data) != {"skills"} or not isinstance(data["skills"], list)
                                or any(set(row) != set(within.PILOT) or
                                       len(json.dumps(row)) > 4000 for row in data["skills"])):
                raise ValueError("unexpected model response")
            outputs[key] = data if reply["ok"] else None
    freeze(DOCS / "answers.json", outputs)


def check(path, study, mode, before, meta):
    folder = path / study / mode
    state = read_json(folder / "state.json")
    cfg, log, offers = (state[k] for k in ("config", "history", "offers"))
    if (cfg["mode"] != mode or cfg["plan"] != before["config"]["plan"] or cfg["evidence"] != meta["values"]
            or cfg["code"] != meta["config"]["code"] or cfg["windows"] != before["config"]["windows"]
            or len(log) != 8 or len(offers) != 3):
        raise ValueError("changed conditions")
    rules, selected, decisions = {"parent": within.card()}, "parent", []
    exposure = []
    for i, (h, p) in enumerate(zip(log, before["history"], strict=True)):
        totals = h["totals"]
        if (h["active"] != selected or h["targets"] != p["targets"] or h["n"] != p["n"]
                or totals["parent"] != p["totals"][p["active"]] or len({v[1] for v in totals.values()}) != 1
                or set(totals) != set(within.PROBES) | set(rules)):
            raise ValueError("inconsistent practice window")
        exposure.append([h["n"], totals[selected][0]-totals["parent"][0]])
        if i in (2, 4, 6):
            item = compositions.choose(log[i-1:i+1], offers[i//2-1], selected)
            decisions.append(item)
            selected = item["selected"]
        if i in (0, 2, 4):
            rules.update(offers[i//2])
    if decisions != state["decisions"]:
        raise ValueError("changed promotion")
    return {"state": digest(state), "rules": rules, "decisions": decisions, "windows": exposure,
            "offer": next(iter(offers[0]), "parent")}, log


def inspect(path, study, spec):
    before = read_json(PRIOR / study / "shown/state.json")
    meta = read_json(ROOT / study / "practice/bank.json")
    if (digest(before) != spec["shown"]["state"] or meta["config"]["parent"] != spec["practice"]
            or meta["config"]["code"] != digest(Path(within.__file__).read_text(encoding="utf8"))):
        raise ValueError("changed predecessor")
    shown, a = check(path, study, "shown", before, meta)
    hidden, b = check(path, study, "hidden", before, meta)
    if any(x["totals"][k] != y["totals"][k] for x, y in zip(a, b, strict=True) for k in within.PROBES):
        raise ValueError("mismatched shadow trials")
    values = {k: sum(h["totals"][k][0]-h["totals"]["parent"][0] for h in a) for k in within.PROBES}
    return {"shown": shown, "hidden": hidden, "inputs": digest(meta), "probes": values,
            "grid": max(values, key=values.get)}


def policy(path=ROOT):
    parent, signed = (read_json(PARENT / f"{name}.json") for name in ("lock", "submitted"))
    if digest(parent) != signed["lock"] or parent["model"] != MODEL:
        raise ValueError("invalid parent")
    files = [Path(m.__file__) for m in (reopen, within, compositions, learn_within)]+[Path(__file__)]
    return {"parent": digest(signed), "model": MODEL, "bootstrap": 10000,
            "code": {p.name: digest(p.read_text(encoding="utf8")) for p in files},
            "primary": "HBA row P@5 against parent, earlier grid, hidden proposals, new grid and manual pilot",
            "mechanism": "within the same twenty, agent vs identical final program with gain zero",
            "studies": {s: inspect(path, s, parent["studies"][s]) for s in STUDIES}}


def audit(path, prior, restore):
    counts = {"windows": 0, "rows": 0, "prompts": 0, "matched": 0}
    for study in STUDIES:
        before = read_json(PRIOR / study / "shown/state.json")
        for mode in reopen.MODES:
            dest = Path(study) / mode
            history = read_json(path / dest / "state.json")["history"]
            for i, h in enumerate(history):
                name = f"rollouts/{i:02d}.json"
                old = read_json(prior / study / "shown" / name)
                raw = read_json(path / dest / name)
                base = raw["rankings"]["parent"]
                if (digest(old) != before["history"][i]["submission"] or digest(raw) != h["submission"]
                        or raw["plan"] != old["plan"] or base != old["rankings"][old["active"]]):
                    raise ValueError("different starting predictions")
                sets = [sorted(v) for v in base]
                if any([sorted(v) for v in batch] != sets for batch in raw["rankings"].values()):
                    raise ValueError("changed labels")
                if "response" in h:
                    if digest(read_json(path / dest / f"feedback/{i:02d}.json")) != h["response"]:
                        raise ValueError("changed response")
                    counts["prompts"] += 1
                counts["windows"] += 1
                counts["rows"] += len(base)
                counts["matched"] += len(sets)*len(raw["rankings"])
            if restore:
                install_record(path / dest / "state.json", ROOT / dest / "state.json")
        print(study, counts, flush=True)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    p.add_argument("--parent-run", type=Path, default=PRIOR)
    p.add_argument("--restore", action="store_true")
    args = p.parse_args()
    lock = policy(args.replay or ROOT)
    if args.replay:
        if lock != read_json(DOCS / "lock.json"):
            raise ValueError("different replay")
        freeze(DOCS / "audit.json", {"lock": digest(lock), **audit(args.replay, args.parent_run, args.restore)})
    else:
        export()
        freeze(DOCS / "lock.json", lock)
    print(digest(lock))


if __name__ == "__main__":
    main()
