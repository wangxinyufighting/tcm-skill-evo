"""Freeze learned transfer rules, independent fixed controls and exact training replay."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import bridge_inputs
import learn_bridge as learner
from check_motifs import install_record
from hba_cases import freeze
from learn_bridge import DOCS, OLDER, PARENT, ROOT, STUDIES, bridge, domains

from tcm_evo.caseskills import compositions, procedure_memory, readings, slot_edits
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.io import digest, read_json


def export(root, docs):
    with sqlite3.connect((root / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        outputs = {}
        for key, raw in db.execute("SELECT key,value FROM responses"):
            reply = json.loads(raw)
            data = reply["data"]
            if reply["ok"] and (set(data) != {"skills"} or not isinstance(data["skills"], list)
                                or any(set(row) != {"default", "exceptions", "why"} or
                                       len(json.dumps(row)) > 4000 for row in data["skills"])):
                raise ValueError("unexpected model response")
            outputs[key] = data if reply["ok"] else None
    freeze(docs / "answers.json", outputs)


def check(state, domain, channel, before):
    config, history, offers = (state[k] for k in ("config", "history", "proposals"))
    n = 8 if domain == "read" else 6
    if (config["domain"] != domain or config["channel"] != channel or len(history) != n or len(offers) != n//2-1
            or config["algorithm"] != digest(Path(bridge.__file__).read_text(encoding="utf8"))
            or config["windows"] != before["config"]["windows"] or config["inputs"] != before["config"]["source"]):
        raise ValueError("incomplete or incompatible transfer stream")
    rules = {"keep": bridge.base()}
    selected, decisions = "keep", []
    for i, (trial, old) in enumerate(zip(history, before["history"], strict=True)):
        if (trial["active"] != selected or trial["targets"] != old["targets"] or
                trial["totals"]["keep"] != old["totals"][old["active"]] or
                set(trial["totals"]) != set(bridge.ACTIONS) | set(rules)):
            raise ValueError("inconsistent incumbent or actions")
        for a in bridge.AXES:
            if sum(trial["support"][a+"_"+level] for level in bridge.LEVELS) != trial["n"]:
                raise ValueError("invalid partition")
        for k, v in trial["effects"].items():
            for j in (0, 1):
                if any(sum(x[j] for x in v[start:start+3]) != v[0][j] for start in (1, 4, 7)):
                    raise ValueError("inconsistent subgroup effects")
                if v[0][j] != trial["totals"][k][j]-trial["totals"]["keep"][j]:
                    raise ValueError("inconsistent marginal outcome")
        if i and i % 2 == 0:
            decision = compositions.choose(history[i-1:i+1], offers[i//2-1], selected)
            decisions.append(decision)
            selected = decision["selected"]
        if i < n-2 and i % 2 == 0:
            rules.update(offers[i//2])
    if decisions != state["decisions"]:
        raise ValueError("admission mismatch")
    return {"state": digest(state), "decisions": decisions, "rules": rules, "offer": next(iter(offers[0]), "keep")}


def inspect(path, study, domain, parent):
    folder = path / study / domain
    before = read_json(OLDER / study / domain / "shown/state.json")
    if digest(before) != parent["studies"][study][domain]["shown"]["state"]:
        raise ValueError("different parent state")
    configs = {k: read_json(folder / k / "state.json") for k in bridge.CHANNELS}
    states = {k: check(st, domain, k, before) for k, st in configs.items()}
    shown, hidden = (configs[k] for k in bridge.CHANNELS)
    metadata = read_json(ROOT / study / domain / "practice.json")
    if (dict(hidden["config"], channel="shown") != shown["config"] or
            shown["config"]["features"] != metadata["hashes"] or shown["config"]["inputs"] != metadata["rows"] or
            metadata["parent"] != digest(parent) or metadata["auxiliary"] != digest(read_json(ROOT / "auxiliary.json"))):
        raise ValueError("misaligned treatment arms")
    for one, two in zip(shown["history"], hidden["history"], strict=True):
        if any(one["effects"][k] != two["effects"][k] for k in bridge.ACTIONS):
            raise ValueError("different operation feedback")
    totals = bridge.table(shown["history"], bridge.ACTIONS)
    return {**states, "inputs": digest(metadata), "grid": bridge.base(bridge.best(totals)),
            "partition": bridge.partition(totals)}


def policy(path=ROOT):
    parent = read_json(PARENT / "lock.json")
    if digest(parent) != read_json(PARENT / "submitted.json")["lock"] or MODEL != parent["model"]:
        raise ValueError("invalid parent")
    files = [Path(m.__file__) for m in (learner, bridge_inputs, bridge, compositions, procedure_memory, readings,
                                        slot_edits)]
    files.extend(Path(__file__).with_name(k+".py") for k in ("lock_bridge", "bench_bridge", "eval_bridge",
                                                            "bridge_controls", "compare_case_skills", "eval_scoped",
                                                            "sdpr_controls", "repeat_inputs", "scoped_policy"))
    return {"parent": digest(parent), "auxiliary": read_json(ROOT / "auxiliary.json"), "model": MODEL,
            "bootstrap": 10000, "code": {p.name: digest(p.read_text(encoding="utf8")) for p in files},
            "primary": "five HBA-Net row P@5 vs parent, old grid, expanded uniform grid and hidden",
            "studies": {s: {d: inspect(path, s, d, parent) for d in domains(s)} for s in STUDIES}}


def audit(path, prior, restore):
    counts = {"windows": 0, "rows": 0, "same_incumbent": 0, "prompts": 0}
    for study in STUDIES:
        for domain in domains(study):
            for channel in bridge.CHANNELS:
                dest = Path(study) / domain / channel
                log = read_json(path / dest / "state.json")
                for i, h in enumerate(log["history"]):
                    raw = read_json(path / dest / "rollouts" / f"{i:02d}.json")
                    old = read_json(prior / study / domain / "shown/rollouts" / f"{i:02d}.json")
                    if (digest(raw) != h["submission"] or raw["plan"] != old["plan"]
                            or raw["rankings"]["keep"] != old["rankings"][old["active"]]):
                        raise ValueError("different initial rankings")
                    if "feedback" in h:
                        if digest(read_json(path / dest / "feedback" / f"{i:02d}.json")) != h["feedback"]:
                            raise ValueError("changed prompt")
                        counts["prompts"] += 1
                    counts["windows"] += 1
                    counts["rows"] += len(raw["plan"])
                    counts["same_incumbent"] += len(raw["rankings"]["keep"])
                if restore:
                    install_record(path / dest / "state.json", ROOT / dest / "state.json")
            print(study, domain, counts, flush=True)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=DOCS)
    p.add_argument("--replay", type=Path)
    p.add_argument("--parent-run", type=Path, default=OLDER)
    p.add_argument("--restore", action="store_true")
    a = p.parse_args()
    if a.restore and not a.replay:
        p.error("restore requires --replay")
    lock = policy(a.replay or ROOT)
    if a.replay:
        if lock != read_json(a.docs / "lock.json"):
            raise ValueError("different replay")
        freeze(a.docs / "audit.json", {"lock": digest(lock), **audit(a.replay, a.parent_run, a.restore)})
    else:
        export(ROOT, a.docs)
        freeze(a.docs / "lock.json", lock)
    print("verified", digest(lock))


if __name__ == "__main__":
    main()
