"""Freeze within-set reordering forecasts and inherit the already submitted comparison rankings."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import bench_reopen as previous
import numpy as np
from compare_case_skills import match
from learn_within import (
    DOCS,
    PARENT,
    PRIOR,
    ROOT,
    STUDIES,
    cases,
    freeze,
    inputs,
    within,
)
from lock_within import policy
from scoped_policy import ids_to_names, transfer_scale

from tcm_evo.caseskills import consensus, local_actions, readings
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.io import digest, read_json

PRIMARY = ("parent", "old_grid", "hidden", "grid", "pilot")
JOINT = ("agent", "hidden", "grid", "pilot", "first", "zero")


def programs(entry):
    shown, hidden = entry["shown"], entry["hidden"]

    def selected(arm, i=-1):
        return arm["rules"][arm["decisions"][i]["selected"]]

    agent = selected(shown)
    return {"agent": agent, "first": selected(shown, 0), "offer": shown["rules"][shown["offer"]],
            "hidden": selected(hidden), "grid": within.PROBES[entry["grid"]], "pilot": within.PILOT,
            "zero": dict(agent, gain=0.), "reverse": dict(agent, gain=-agent["gain"]),
            "no_bg": dict(agent, bg=0.), "equal_prior": within.PROBES["equal_prior"]}


def controls(study, past, rows):
    lock = read_json(PARENT / "lock.json")
    signed = read_json(PARENT / "submitted.json")
    refs, evidence, repeat = previous.collect(study, past, rows, lock)
    if signed["studies"][study] != evidence:
        raise ValueError("changed control")
    result = {"parent": refs["agent"], "old_grid": refs["grid"], "prior_pilot": refs["pilot"],
              "LR_plus": refs["LR_plus"], "kNN50_plus": refs["kNN50_plus"]}
    if study == "sdpr":
        result.update(parent_joint=refs["agent_joint"], old_grid_joint=refs["grid_joint"])
        for k in ("SDPR", "SMGCN42", "MLkNN", "DeepSeek", "RAG", "RAG_plus", "LR", "MLkNN_plus"):
            result[k] = refs[k]
    return result, repeat


def predict(study, lock):
    past, rows, env = inputs(study, "test")
    prev = match(PRIOR / study / "test/agent/predictions.json", rows)
    if digest(prev) != read_json(PARENT / "submitted.json")["studies"][study]["rankings"]["agent"]:
        raise ValueError("parent changed")
    base = within.rank(env, within.card())
    invalid, repeated = env["invalid"], env["repeat"]
    idx = {h: i for i, h in enumerate(rows[0].vocabulary)}
    for i in np.flatnonzero(repeated & ~invalid):
        base[i] = [idx[h] for h in prev[rows[i].key]]
    if ids_to_names(rows, base, invalid) != prev:
        raise ValueError("different top twenty")
    ranks = {k: np.where(repeated[:, None], base, within.rank(env, v))
             for k, v in programs(lock["studies"][study]).items()}
    if study == "sdpr":
        _, _, draft, folder = cases(study, "test")
        joint = read_json(previous.OLD / "lock.json")["studies"][study]["joint"]
        signals = readings.hydrate(readings.compile_books(folder, past, [], rows), slice(None))
        context = local_actions.environment(past, rows, signals, draft)
        for k in JOINT:
            scores = transfer_scale(context, np.where(invalid[:, None], env["id"], ranks[k]))
            cues = readings.associations(past, rows, scores)
            ranks[k+"_joint"] = consensus.order(scores, cues, joint, invalid)
    for name, rank in ranks.items():
        pred = ids_to_names(rows, rank, invalid)
        publish(ROOT / study / "test" / name, rows, pred, score=False, policy=digest(lock), arm=name, study=study)
    return past, rows


def collect(study, past, rows, lock):
    out, repeated = controls(study, past, rows)
    folder = ROOT / study / "test"
    progs = programs(lock["studies"][study])
    for name in list(progs)+([k+"_joint" for k in JOINT] if study == "sdpr" else []):
        file = folder / name / "predictions.json"
        if read_json(file)["metadata"] != {"policy": digest(lock), "arm": name, "study": study}:
            raise ValueError("wrong ranking")
        pred = match(file, rows)
        if name in progs:
            for i, c in enumerate(rows):
                old, new = out["parent"][c.key], pred[c.key]
                if sorted(new) != sorted(old) or (repeated[i] and new != old):
                    raise ValueError("unauthorized edit")
        out[name] = pred
    record = {"inputs": digest(read_json(folder / "bank.json")), "n": len(rows), "repeated": int(repeated.sum()),
              "same_twenty": len(progs)*len(rows), "rankings": {k: digest(v) for k, v in out.items()}}
    return out, record, repeated


def main():
    lock = read_json(DOCS / "lock.json")
    if lock != policy() or read_json(DOCS / "audit.json")["lock"] != digest(lock):
        raise ValueError("incomplete replay")
    signatures = {}
    for s in STUDIES:
        past, rows = predict(s, lock)
        _, signatures[s], _ = collect(s, past, rows, lock)
        print(s, len(rows), len(signatures[s]["rankings"]), flush=True)
    freeze(DOCS / "submitted.json", {"lock": digest(lock), "code": digest(Path(__file__).read_text(encoding="utf8")),
                                    "studies": signatures})


if __name__ == "__main__":
    main()
