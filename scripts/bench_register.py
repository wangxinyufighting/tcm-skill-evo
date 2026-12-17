"""Commit each arm on the native, isolated and linked test cohorts before scoring."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_bridge import controls
from compare_case_skills import match
from register_evidence import build
from register_inputs import (
    DOCS,
    OLD,
    ROOT,
    STUDIES,
    TEXT,
    cases,
    freeze,
    hashes,
    histories,
    sources,
)
from reopen_auxiliary import store_arrays
from reopen_inputs import OLD as PROGRAM
from scoped_policy import ids_to_names, transfer_scale

from tcm_evo.caseskills import consensus, local_actions, readings
from tcm_evo.caseskills import dispute_stream as stream
from tcm_evo.caseskills import disputes as d
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, directory_lock, read_json

JOINT = ("agent", "base", "grid", "hidden", "online", "pilot")


def programs(entry):
    def select(names, mode="shown"):
        rules = stream.options(entry[mode]["offers"])
        return {lane: rules[lane][name] for lane, name in names.items()}

    def learned(mode, i=-1, field="decisions"):
        return select(entry[mode][field][i]["selected"], mode)

    base = select(stream.START)
    agent = learned("shown")
    no_cues = {k: d.policy(*[step for step in v["steps"] if not step[3]]) for k, v in agent.items()}
    unrestricted = {k: d.policy(*[[a, b, c, []] for a, b, c, _ in v["steps"]]) for k, v in agent.items()}
    return {"base": base, "agent": agent, "first": learned("shown", 0), "hidden": learned("hidden"),
            "grid": select(entry["grid"]), "online": select(entry["online"][-1]["selected"]),
            "matched": learned("shown", field="matched"), "hidden_matched": learned("hidden", field="matched"),
            "pilot": d.PILOT, "remove_cued": no_cues, "remove_conditions": unrestricted,
            **{"only_"+k: {**base, k: agent[k]} for k in d.LANES}}


def references(study, rows):
    baseline = controls(study, rows)
    keys = ["LR_plus", "kNN50_plus"]
    if study == "sdpr":
        keys.extend(["RAG", "RAG_plus", "SDPR", "SMGCN42", "DeepSeek", "LR", "MLkNN", "MLkNN_plus"])
    known = read_json(OLD / "submitted.json")["studies"][study]["rankings"]
    refs = {k: baseline[k] for k in keys}
    if any(digest(pred) != known[k] for k, pred in refs.items()):
        raise ValueError("different external control")
    for alias, arm in (("phrase", "agent"), ("phrase_grid", "grid")):
        pred = match(TEXT / study / "test" / arm / "predictions.json", rows)
        if digest(pred) != known[arm]:
            raise ValueError("changed previous claim")
        refs[alias] = pred
    if study != "sdpr":
        directory, docs = sources(study)
        old = read_json(docs / "submitted.json")["studies"][study]["rankings"]
        for k in ("full", "grid"):
            pred = match(directory / study / "test" / k / "predictions.json", rows)
            if digest(pred) != old[k]:
                raise ValueError("changed vocabulary coverage")
            refs["coverage_"+k] = pred
    return refs


def make_joint(study, rows, matrices, invalid):
    past, test, draft, folder = cases(study, "test")
    if plan(rows) != plan(test) or any(c.target for c in test):
        raise ValueError("different inputs")
    rule = read_json(PROGRAM / "lock.json")["studies"][study]["joint"]
    signals = readings.hydrate(readings.compile_books(folder, past, [], rows), slice(None))
    context = local_actions.environment(past, rows, signals, draft)
    for k in JOINT:
        rank = matrices[k].copy()
        rank[invalid] = np.arange(20)
        scores = transfer_scale(context, rank)
        cues = readings.associations(past, rows, scores)
        lists = consensus.order(scores, cues, rule, invalid)
        matrices[k+"_joint"] = np.asarray([row or [-1] * 20 for row in lists], dtype=np.int16)


def collect(study, rows, locked):
    root = ROOT / study / "test"
    if any(r.target or r.split != "test" for r in rows):
        raise ValueError("unblinded forecast")
    with np.load(root / "submitted.npz", allow_pickle=False) as file:
        mats = dict(file)
    rules = programs(locked["studies"][study])
    expected = set(rules) | ({k+"_joint" for k in JOINT} if study == "sdpr" else set())
    if set(mats) != expected:
        raise ValueError("missing predictions")
    invalid = (mats["base"] == -1).all(1)
    ranks = {k: ids_to_names(rows, matrix, invalid) for k, matrix in mats.items()}
    _, docs = sources(study)
    anchor = read_json(docs / "submitted.json")["studies"][study]
    if digest(ranks["base"]) != anchor["rankings"]["agent"]:
        raise ValueError("wrong comparator")
    if study == "sdpr" and digest(ranks["base_joint"]) != anchor["rankings"]["agent_joint"]:
        raise ValueError("different consensus mapping")
    ranks.update(references(study, rows))
    result = {"n": len(rows), "plan": digest(plan(rows)), "inputs": digest(read_json(root / "support.json")),
              "arrays": hashes(mats), "rules": digest(rules), "rankings": {k: digest(v) for k, v in ranks.items()}}
    return ranks, result


def predict(study, lock, auxiliary):
    rows, bank = build(study, "test", auxiliary)
    block = d.prepare(rows, bank)
    matrices = {}
    for arm, rules in programs(lock["studies"][study]).items():
        changes = {k: block.recipe(k, v) for k, v in rules.items()}
        rank = block.combine(changes)
        if (np.any(rank[~block.valid] != bank["base"][~block.valid])
                or np.any(np.diff(np.sort(rank[block.valid], axis=1), axis=1) == 0)):
            raise ValueError("invalid activation")
        matrices[arm] = rank
    if study == "sdpr":
        make_joint(study, rows, matrices, (bank["base"] == -1).all(1))
    root = ROOT / study / "test"
    with directory_lock(root):
        path = root / "submitted.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as file:
                if hashes(dict(file)) != hashes(matrices):
                    raise ValueError("changed archived rankings")
        else:
            store_arrays(path, matrices)
        _, result = collect(study, rows, lock)
        freeze(root / "submission.json", {"lock": digest(lock), "plan": plan(rows), "proof": result})
    return result


def main():
    locked = read_json(DOCS / "lock.json")
    if (read_json(DOCS / "audit.json")["lock"] != digest(locked) or set(locked["studies"]) != set(STUDIES)
            or any(locked["code"][Path(m.__file__).name] != digest(Path(m.__file__).read_text(encoding="utf8"))
                   for m in (d, stream))):
        raise ValueError("replay or code mismatch")
    data = {}
    auxiliary = histories()
    for study in STUDIES:
        data[study] = predict(study, locked, auxiliary)
        print(study, data[study]["n"], len(data[study]["rankings"]), flush=True)
    freeze(DOCS / "submitted.json", {"lock": digest(locked), "studies": data,
                                    "code": digest(Path(__file__).read_text(encoding="utf8"))})


if __name__ == "__main__":
    main()
