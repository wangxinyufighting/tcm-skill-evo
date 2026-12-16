"""Freeze three learning trajectories, their controls and the blind evaluation predictions."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_motifs import CONTROLS
from compare_case_skills import match
from composition_cases import ALL, DOCS, EXP, PRIMARY, ROOT, build, old, source
from hba_cases import freeze
from learn_interventions import OUT, REPORT
from scoped_policy import files, ids_to_names, transfer_scale

from tcm_evo.caseskills import compositions as cp
from tcm_evo.caseskills import consensus, local_actions, motifs, readings, slot_edits
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json


def export(path):
    replies = {}
    with sqlite3.connect((ROOT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for key, raw in db.execute("SELECT key,value FROM responses"):
            response = json.loads(raw)
            item = response["data"]
            if response["ok"] and (set(item) != {"skills"} or not isinstance(item["skills"], list) or
                                    any(set(c) != {"why", "prior", "weights", "conflict"} or len(json.dumps(c)) > 4000
                                        for c in item["skills"])):
                raise ValueError("unrecognized response fields")
            replies[key] = item if response["ok"] else None
    freeze(path, replies)


def verify(state, mode):
    history = state["history"]
    if (len(history) != 8 or len(state["proposals"]) != 3 or state["config"]["mode"] != mode or
            state["config"]["algorithm"] != digest(Path(cp.__file__).read_text(encoding="utf8"))):
        raise ValueError("incomplete learning or changed protocol")
    decisions, active = [], "base"
    programs = {"base": cp.PROBES["base"]}
    for i, h in enumerate(history):
        if h["active"] != active or set(h["totals"]) != set(cp.PROBES) | set(programs):
            raise ValueError("retroactive or missing program")
        if i in slot_edits.ADOPT:
            choice = cp.choose(history[i-1:i+1], state["proposals"][i//2-1], active)
            active = choice["selected"]
            decisions.append(choice)
        if i in slot_edits.ASK:
            programs.update(state["proposals"][i//2])
    if state["decisions"] != decisions:
        raise ValueError("incorrect selection")
    return {"state": digest(state), "decisions": decisions, "programs": programs,
            "first_offer": next(iter(state["proposals"][0]), "base"),
            "untouched": history[-1]["totals"], "n": history[-1]["n"]}


def selection(path):
    states = {m: read_json(path / m / "state.json") for m in cp.MODES}
    primary = states["curves"]
    result = {m: verify(s, m) for m, s in states.items()}
    for mode, state in states.items():
        if dict(state["config"], mode="curves") != primary["config"]:
            raise ValueError("unequal conditions")
        for a, b in zip(state["history"], primary["history"], strict=True):
            if (a["targets"] != b["targets"] or a["n"] != b["n"] or
                    any(a["totals"][k] != b["totals"][k] for k in cp.PROBES)):
                raise ValueError(f"unequal exposures in {mode}")
    totals = {k: np.sum([h["totals"][k] for h in primary["history"]], axis=0).tolist() for k in cp.PROBES}
    result["totals"] = totals
    for name, options in (("best_fixed", cp.FIXED), ("grid", cp.PROBES)):
        result[name] = max(options, key=lambda k: 16*totals[k][0]+totals[k][1])
    return result


def policy(path=ROOT):
    sources = [Path(m.__file__) for m in (cp, slot_edits, motifs, readings, consensus, local_actions)]
    sources.extend(Path(__file__).with_name(k+".py") for k in (
        "learn_compositions", "composition_cases", "bench_compositions", "eval_compositions",
        "eval_scoped", "compare_case_skills", "eval_motifs", "audit_scoped", "scoped_policy"))
    result = {"primary": "fresh / per-row P@5 / agent vs best_fixed and hidden, both required",
              "secondary": "agent vs first, unit, grid, text controls and prior partitions",
              "code": {f.name: digest(f.read_text(encoding="utf8")) for f in sources},
              "model": MODEL, "bootstrap": 10000, "generator": digest(cp.PROMPT),
              "previous": digest(read_json(REPORT / "submitted.json")),
              "dataset": read_json(ROOT / PRIMARY / "data.json"), "studies": {}}
    for study in ALL:
        output = selection(path / study)
        folder = (ROOT if study == PRIMARY else old.ROOT) / study
        output["inputs"] = {part: digest(read_json(folder / part / "signals.json")) for part in ("practice", "test")}
        if study == "sdpr":
            output["joint"] = read_json(old.DOCS / "lock.json")["studies"]["sdpr"]["joint"]
        result["studies"][study] = output
    return result


def arms(item):
    names = {}
    for mode in cp.MODES:
        entry = item[mode]
        stages = [entry["programs"][d["selected"]] for d in entry["decisions"]]
        if mode == "curves":
            names.update(first=stages[0], second=stages[1], agent=stages[2],
                         no_conflict=dict(stages[2], conflict=1.), no_prior=dict(stages[2], prior=0.),
                         first_offer=entry["programs"][entry["first_offer"]])
        else:
            names[mode] = stages[-1]
    for name in ("best_fixed", "grid"):
        names[name] = cp.PROBES[item[name]]
    for name in ("base", "together", "half"):
        names[name] = cp.PROBES[name]
    return names


def predict(study, lock):
    rows, bank = build(study, "test")
    folder = ROOT / study / "test"
    item = lock["studies"][study]
    if any(c.target for c in rows):
        raise ValueError("unexpected targets")
    sha = digest(lock)
    invalid = bank["invalid"]

    def commit(arm, values):
        pred = ids_to_names(rows, values, invalid)
        publish(folder / arm, rows, pred, score=False, policy=sha, arm=arm, study=study)

    for name, card in arms(item).items():
        matrix = cp.rank(bank, card)
        commit(name, matrix)
        if study == "sdpr" and name == "agent":
            past, _, draft, cache = source(study, "test")
            signals = readings.hydrate(readings.compile_books(cache, past, [], rows), slice(None))
            env = local_actions.environment(past, rows, signals, draft)
            score = transfer_scale(env, np.where(invalid[:, None], bank["id"][:, :20], matrix))
            info = readings.associations(past, rows, score)
            commit("agent_joint", consensus.order(score, info, item["joint"], invalid))
    freeze(folder / "pool.json", {"plan": digest(plan(rows)), "pool": digest(bank["id"].tolist())})
    print("saved", study, len(rows), flush=True)


def collect(study, rows, lock):
    folder = ROOT / study / "test"
    inputs = (ROOT if study == PRIMARY else old.ROOT) / study / "test"
    with np.load(inputs / "signals.npz", allow_pickle=False) as bank:
        pool = bank["id"]
    pool_id = digest(pool.tolist())
    if read_json(folder / "pool.json") != {"plan": digest(plan(rows)), "pool": pool_id}:
        raise ValueError("different cases")
    names = list(arms(lock["studies"][study]))
    if study == "sdpr":
        names.append("agent_joint")
    sha = digest(lock)
    ranks = {}
    for arm in names:
        path = folder / arm / "predictions.json"
        if read_json(path)["metadata"] != {"study": study, "arm": arm, "policy": sha}:
            raise ValueError("changed submission")
        ranks[arm] = match(path, rows)
    if study == PRIMARY:
        for k in CONTROLS:
            ranks[k] = match(folder / "controls" / k / "predictions.json", rows)
    else:
        prev = read_json(REPORT / "submitted.json")["studies"][study]
        if pool_id != prev["pool"] or digest(ranks["base"]) != prev["rankings"]["base"]:
            raise ValueError("changed comparison point")
        other = {"agent": OUT / study / "test/agent", "hidden": inputs / "hidden",
                 "best_fixed": inputs / "best_fixed"}
        if study == "sdpr":
            other["agent_joint"] = OUT / study / "test/agent_joint"
        paths = {k: v / "predictions.json" for k, v in other.items()}
        if study == "grouped":
            paths.update({k: inputs / "controls" / k / "predictions.json" for k in CONTROLS})
        else:
            refs = files(EXP, study, "test")[1]
            keys = ("DeepSeek", "RAG", "MLkNN", "SMGCN42", "SDPR", "LR") if study == "sdpr" else CONTROLS
            paths.update({k: refs[k] for k in keys})
        for k, path in paths.items():
            actual = match(path, rows)
            if digest(actual) != prev["rankings"][k]:
                raise ValueError("changed control")
            ranks[("old_"+k) if k in other else k] = actual
    return ranks, {"pool": pool_id, "rankings": {k: digest(v) for k, v in ranks.items()}}, pool



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("lock", "audit", "predict", "commit"))
    p.add_argument("--docs", type=Path, default=DOCS)
    p.add_argument("--replay", type=Path)
    p.add_argument("--studies", nargs="+", choices=ALL, default=ALL)
    a = p.parse_args()
    if a.replay and a.job != "audit":
        p.error("use audit for replay")
    lock = policy(a.replay or ROOT)
    if a.job == "lock":
        export(a.docs / "answers.json")
        freeze(a.docs / "lock.json", lock)
    if read_json(a.docs / "lock.json") != lock:
        raise ValueError("changed policy")
    print("verified", digest(lock), flush=True)
    if a.job == "predict":
        for study in a.studies:
            predict(study, lock)
    if a.job == "commit":
        entries = {}
        for study in ALL:
            rows = source(study, "test")[1]
            _, entries[study], _ = collect(study, rows, lock)
            print(study, len(entries[study]["rankings"]), flush=True)
        freeze(a.docs / "submitted.json", {"lock": digest(lock), "studies": entries})


if __name__ == "__main__":
    main()
