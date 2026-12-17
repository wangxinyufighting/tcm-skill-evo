"""Apply the train-only disagreement skills without changing the parent's top twenty."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_register import programs
from disagreement_inputs import (
    BEFORE,
    DOCS,
    PARENT,
    ROOT,
    TASKS,
    VALID,
    freeze,
    hashes,
    load,
)
from reopen_auxiliary import store_arrays
from reopen_inputs import OLD
from scoped_policy import ids_to_names, transfer_scale

from tcm_evo.caseskills import consensus, local_actions, readings
from tcm_evo.caseskills import disagreement as d
from tcm_evo.caseskills.disputes import prepare
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, directory_lock, read_json

CONTROLS = ("hold", "prior", "prior_agree", "grid", "grid_agree", "online", "hidden")
JOINT = ("prior", "grid", "agent")


def policies(entry):
    p = d.probes()

    def select(mode, field="choices"):
        block = entry[mode]
        rules = {**p, **{k: v for item in block["offers"] for k, v in item.items()}}
        return rules[block[field][-1]["selected"]]

    agree = max([k for k in p if k == "keep" or k.endswith("_agree")],
                key=lambda k: sum(x[3] for x in entry["probes"][k]))
    return {"agent": select("shown"), "hidden": select("hidden"), "hold": p["keep"],
            "grid": p[entry["grid"]], "grid_agree": p[agree], "online": p[entry["online"][-1]["selected"]],
            "matched": select("shown", "matched"), "hidden_matched": select("hidden", "matched"),
            "strict": p["strict0.4"], "strict_agree": p["strict0.4_agree"], "pilot": p["joint0.3_agree"]}


def require_agreement(old, new, evidence):
    ii = np.arange(len(old))
    ok = np.logical_and.reduce([evidence[k][ii, new[:, 4]] >= evidence[k][ii, old[:, 4]] for k in ("p2", "p4", "p8")])
    return np.where(ok[:, None], new, old)


def joint(past, rows, ranks):
    from register_inputs import cases

    _, test, draft, folder = cases("sdpr", "test")
    if plan(rows) != plan(test) or any(c.target for c in test):
        raise ValueError("changed comparison rows")
    rule = read_json(OLD / "lock.json")["studies"]["sdpr"]["joint"]
    signals = readings.hydrate(readings.compile_books(folder, past, [], rows), slice(None))
    env = local_actions.environment(past, rows, signals, draft)
    for k in JOINT:
        rank = ranks[k].copy()
        invalid = (rank == -1).all(axis=1)
        rank[invalid] = np.arange(20)
        values = transfer_scale(env, rank)
        clues = readings.associations(past, rows, values)
        ordered = consensus.order(values, clues, rule, invalid)
        ranks[k+"_joint"] = np.array([v or [-1]*20 for v in ordered], np.int16)


def compute(study, past, rows, bank, lock):
    if any(c.target for c in rows):
        raise ValueError("unsealed data")
    seed = study.split("_")[0]
    previous = programs(read_json(PARENT / "lock.json")["studies"][seed])["agent"]
    model = policies(lock["studies"][seed])
    block = prepare(rows, bank)
    previous_rank = block.combine({k: block.recipe(k, v) for k, v in previous.items()})
    if study in VALID:
        previous_rank[:, 13:] = bank["base"][:, 13:]
    else:
        with np.load(BEFORE / study / "test/submitted.npz", allow_pickle=False) as file:
            if not np.array_equal(previous_rank, file["agent"]):
                raise ValueError("different prior")
    env = d.features(rows, bank)
    ranks = {k: d.apply(env, v) for k, v in model.items()}
    for rank in ranks.values():
        rank[:, 13:] = previous_rank[:, 13:]
    ranks["prior"] = previous_rank
    for k in ("prior", "agent"):
        ranks[k+"_agree"] = require_agreement(ranks["hold"], ranks[k], bank)
    if any(not np.array_equal(np.sort(a), np.sort(previous_rank)) or not np.array_equal(a[:, :4], previous_rank[:, :4])
           or not np.array_equal(a[~block.valid], bank["base"][~block.valid]) for a in ranks.values()):
        raise ValueError("unintended changes")
    if study == "sdpr":
        joint(past, rows, ranks)
    return ranks


def collect(study, rows, proof, lock):
    root = ROOT / study / "test"
    if any(c.target for c in rows):
        raise ValueError("expected sealed cases")
    with np.load(root / "ranks.npz", allow_pickle=False) as saved:
        raw = dict(saved)
    skills = policies(lock["studies"][study.split("_")[0]])
    if set(raw) != set(skills) | {"prior", "prior_agree", "agent_agree"} | (
            {k+"_joint" for k in JOINT} if study == "sdpr" else set()):
        raise ValueError("incomplete submission")
    invalid = (raw["hold"] == -1).all(axis=1)
    ranks = {k: ids_to_names(rows, v, invalid) for k, v in raw.items()}
    sig = {k: digest(v) for k, v in ranks.items()}
    if study not in VALID:
        anchor = read_json(PARENT / "submitted.json")["studies"][study]["rankings"]
        if sig["prior"] != anchor["agent"] or (study == "sdpr" and sig["prior_joint"] != anchor["agent_joint"]):
            raise ValueError("uncommitted comparator")
    return ranks, {"n": len(rows), "plan": digest(plan(rows)), "support": proof, "policies": digest(skills),
                   "arrays": hashes(raw), "rankings": sig}


def main():
    lock = read_json(DOCS / "lock.json")
    if (lock["parent"] != digest(read_json(PARENT / "submitted.json"))
            or read_json(DOCS / "audit.json")["lock"] != digest(lock)
            or lock["code"]["disagreement.py"] != digest(Path(d.__file__).read_text(encoding="utf8"))):
        raise ValueError("missing replay")
    results = {}
    for s in TASKS:
        past, rows, bank, proof = load(s)
        ranks = compute(s, past, rows, bank, lock)
        folder = ROOT / s / "test"
        with directory_lock(folder):
            dest = folder / "ranks.npz"
            if not dest.exists():
                store_arrays(dest, ranks)
            _, info = collect(s, rows, proof, lock)
            if hashes(ranks) != info["arrays"]:
                raise ValueError("changed rankings")
            freeze(folder / "submission.json", {"lock": digest(lock), "plan": plan(rows), "info": info})
        results[s] = info
        print(s, len(rows), len(info["rankings"]), flush=True)
    freeze(DOCS / "submitted.json", {"studies": results, "lock": digest(lock),
                                    "code": digest(Path(__file__).read_text(encoding="utf8"))})


if __name__ == "__main__":
    main()
