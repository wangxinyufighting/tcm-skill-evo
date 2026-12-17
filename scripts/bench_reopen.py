"""Submit blind rank lists, inheriting the same earlier dispatch for seen texts in every new variant."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_bridge import controls
from compare_case_skills import match
from lock_reopen import DOCS, PARENT, PRIOR, ROOT, STUDIES, freeze, policy, reopen
from reopen_inputs import OLD, build, cases
from scoped_policy import ids_to_names, transfer_scale

from tcm_evo.caseskills import consensus, local_actions, readings
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

JOINT = ("agent", "grid", "hidden", "pilot", "base", "closed")
PRIMARY = ("base", "hidden", "grid", "pilot")


def programs(spec):
    shown, hidden = spec["shown"], spec["hidden"]

    def chosen(row, index=-1):
        return row["rules"][row["decisions"][index]["selected"]]

    agent = chosen(shown)

    def omit(*indices):
        return dict(agent, w=[0. if j in indices else v for j, v in enumerate(agent["w"])])

    return {"agent": agent, "base": reopen.BASE, "hidden": chosen(hidden), "grid": reopen.PROBES[spec["grid"]],
            "pilot": reopen.PILOT, "both": reopen.PROBES["both"], "open": reopen.PROBES["open"],
            "first": chosen(shown, 0), "offer": shown["rules"][shown["offer"]], "closed": dict(agent, cost=None),
            "no_main": omit(0, 1), "no_aux": omit(2, 3), "no_calib": omit(5, 6, 7),
            "no_discount": omit(6), "no_bg": omit(5)}


def prior(study, rows, arm):
    rank = match(PRIOR / study / "test" / arm / "predictions.json", rows)
    if digest(rank) != read_json(PARENT / "submitted.json")["studies"][study]["rankings"][arm]:
        raise ValueError("changed predecessor")
    return rank


def masks(past, rows):
    seen = {text_key(c.text) for c in past}
    return np.asarray([text_key(r.text) in seen for r in rows])


def anchors(study, rows, bank):
    rank = prior(study, rows, "all_context")
    base = reopen.rank(bank, reopen.BASE)
    idx = {h: i for i, h in enumerate(rows[0].vocabulary)}
    for i in np.flatnonzero(bank["repeat"] & ~bank["invalid"]):
        base[i] = [idx[h] for h in rank[rows[i].key]]
    if ids_to_names(rows, base, bank["invalid"]) != rank:
        raise ValueError("did not reproduce previous anchor")
    return base


def predict(study, lock):
    past, blind, draft, cache = cases(study, "test")
    rows, bank = build(study, "test")
    if (plan(blind) != plan(rows) or any(r.target for r in rows)
            or not np.array_equal(masks(past, rows), bank["repeat"])):
        raise ValueError("invalid blind input or dispatch")
    base = anchors(study, rows, bank)
    progs = programs(lock["studies"][study])
    output = {k: np.where(bank["repeat"][:, None], base, reopen.rank(bank, p)) for k, p in progs.items()}
    invalid = bank["invalid"]
    if study == "sdpr":
        joint = read_json(OLD / "lock.json")["studies"][study]["joint"]
        signals = readings.hydrate(readings.compile_books(cache, past, [], rows), slice(None))
        env = local_actions.environment(past, rows, signals, draft)
        for k in JOINT:
            raw = np.where(invalid[:, None], bank["id"][:, :20], output[k])
            values = transfer_scale(env, raw)
            cues = readings.associations(past, rows, values)
            output[k+"_joint"] = consensus.order(values, cues, joint, invalid)
    folder = ROOT / study / "test"
    for k, rank in output.items():
        pred = ids_to_names(rows, rank, invalid)
        publish(folder / k, rows, pred, score=False, policy=digest(lock), arm=k, study=study)
    print("submitted", study, len(rows), int(bank["repeat"].sum()), flush=True)
    return past, rows


def collect(study, past, rows, lock):
    if any(r.target for r in rows):
        raise ValueError("labels before commit")
    signed = read_json(PARENT / "submitted.json")["studies"][study]["rankings"]
    out = {k: v for k, v in controls(study, rows).items() if not k.startswith("previous_")}
    if any(digest(rank) != signed[k] for k, rank in out.items()):
        raise ValueError("changed control")
    for arm in ("agent", "grid"):
        out["bridge_"+arm] = prior(study, rows, arm)
    folder = ROOT / study / "test"
    repeat = masks(past, rows)
    progs = programs(lock["studies"][study])
    arms = list(progs) + ([k+"_joint" for k in JOINT] if study == "sdpr" else [])
    for k in arms:
        path = folder / k / "predictions.json"
        if read_json(path)["metadata"] != {"policy": digest(lock), "arm": k, "study": study}:
            raise ValueError("invalid forecast")
        out[k] = match(path, rows)
    if digest(out["base"]) != signed["all_context"]:
        raise ValueError("changed baseline")
    for i in np.flatnonzero(repeat):
        key = rows[i].key
        if any(out[k][key] != out["base"][key] for k in progs):
            raise ValueError("modified recurring input")
    record = {"plan": digest(plan(rows)), "repeat": np.flatnonzero(repeat).tolist(),
              "inputs": digest(read_json(folder / "bank.json")), "rankings": {k: digest(v) for k, v in out.items()}}
    return out, record, repeat


def main():
    lock = read_json(DOCS / "lock.json")
    audit = read_json(DOCS / "audit.json")
    if lock != policy() or audit["lock"] != digest(lock) or audit["rows"] != audit["same_base"]:
        raise ValueError("inconsistent replay")
    signatures = {}
    for study in STUDIES:
        past, rows = predict(study, lock)
        _, signatures[study], _ = collect(study, past, rows, lock)
    freeze(DOCS / "submitted.json", {"lock": digest(lock), "code": digest(Path(__file__).read_text(encoding="utf8")),
                                    "studies": signatures})


if __name__ == "__main__":
    main()
