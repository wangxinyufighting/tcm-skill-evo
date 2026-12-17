"""Commit agent, controls and mechanism tests before opening any test references."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import bench_within as previous
import numpy as np
from compare_case_skills import match
from fragment_inputs import BEFORE, DOCS, PREV, ROOT, STUDIES, cases, freeze, load
from lock_fragments import policy
from reopen_inputs import OLD
from scoped_policy import ids_to_names, transfer_scale

from tcm_evo.caseskills import consensus, local_actions, phrase, readings
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.io import digest, read_json

PRIMARY = ("base", "parent", "old_grid", "hidden", "grid", "pilot")
JOINT = ("agent", "grid", "hidden", "pilot", "base", "first")


def programs(entry):
    shown, hidden = entry["shown"], entry["hidden"]

    def selected(arm, i=-1):
        return arm["rules"][arm["decisions"][i]["selected"]]

    agent = selected(shown)
    steps = agent["steps"]

    def omit(*keys):
        return phrase.skill(*(step for step in steps if step[0] not in keys))

    return {"base": phrase.BASE, "agent": agent, "hidden": selected(hidden), "first": selected(shown, 0),
            "grid": phrase.PROBES[entry["grid"]], "pilot": phrase.PILOT, "offer": shown["rules"][shown["offer"]],
            "no_shared": omit("shared", "repeat_support"), "no_unique": omit("unique", "remaining"),
            "no_contrary": omit("contrary"), "no_brief": omit("brief"),
            "unconditional": phrase.skill(*[(k, "all", w) for k, _, w in steps]),
            "reverse": phrase.skill(*[(k, gate, -w) for k, gate, w in steps]),
            "shared": phrase.PROBES["shared-"], "all_phrases": phrase.PROBES["phrase-"],
            "unique": phrase.PROBES["unique-"], "repeat": phrase.PROBES["repeat_support-"]}


def controls(study, past, rows):
    prior, repeated = previous.controls(study, past, rows)
    signed = read_json(BEFORE / "submitted.json")["studies"][study]["rankings"]
    result = {k: v for k, v in prior.items() if k in ("LR_plus", "kNN50_plus", "SDPR", "SMGCN42", "MLkNN",
                                                       "DeepSeek", "RAG", "RAG_plus", "LR", "MLkNN_plus")}
    if any(digest(v) != signed[k] for k, v in result.items()):
        raise ValueError("changed comparison forecast")
    inherit = {"parent": "agent", "old_grid": "grid", "previous_hidden": "hidden"}
    if study == "sdpr":
        inherit.update(parent_joint="agent_joint", old_grid_joint="grid_joint")
    for k, ref in inherit.items():
        pred = match(PREV / study / "test" / ref / "predictions.json", rows)
        if digest(pred) != signed[ref]:
            raise ValueError("changed precursor")
        result[k] = pred
    return result, repeated


def predict(study, lock):
    past, rows, env = load(study, "test")
    prev = match(PREV / study / "test/equal_prior/predictions.json", rows)
    if digest(prev) != read_json(BEFORE / "submitted.json")["studies"][study]["rankings"]["equal_prior"]:
        raise ValueError("changed starting rank")
    base = phrase.rank(env, phrase.BASE)
    invalid, repeated = env["invalid"], env["repeat"]
    idx = {h: i for i, h in enumerate(rows[0].vocabulary)}
    for i in np.flatnonzero(repeated & ~invalid):
        base[i] = [idx[h] for h in prev[rows[i].key]]
    if ids_to_names(rows, base, invalid) != prev:
        raise ValueError("different starting predictions")
    prepared = phrase.signals(env)
    ranks = {k: np.where(repeated[:, None], base, phrase.rank(env, v, prepared))
             for k, v in programs(lock["studies"][study]).items()}
    if study == "sdpr":
        _, _, draft, folder = cases(study, "test")
        joint = read_json(OLD / "lock.json")["studies"][study]["joint"]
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
    if digest(out["base"]) != read_json(BEFORE / "submitted.json")["studies"][study]["rankings"]["equal_prior"]:
        raise ValueError("different baseline")
    record = {"inputs": digest(read_json(folder / "evidence.json")), "n": len(rows), "repeated": int(repeated.sum()),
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
