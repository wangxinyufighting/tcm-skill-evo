"""Submit the differential reading skills and their matched controls before scoring."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_disagreement import JOINT, joint
from conditional_inputs import DOCS, ROOT, STUDIES, freeze, hashes, source, store_arrays
from renewal_inputs import DOCS as PARENT
from renewal_inputs import PRIOR, test_inputs
from renewal_inputs import ROOT as PREV
from scoped_policy import ids_to_names

from tcm_evo.caseskills import differential as d
from tcm_evo.caseskills.renewal import validate
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, directory_lock, read_json

CONTROLS = ("prior", "hidden", "total_only", "grid", "online", "no_local", "pilot", "renewal", "old_online")


def methods(card):
    probes = d.probes()

    def chosen(mode="shown", index=-1, trace="choices"):
        decisions = card[mode][trace]
        key = decisions[index]["selected"]
        return {**probes, **{k: v for b in card[mode]["offers"] for k, v in b.items()}}[key]

    agent = chosen()
    plain = d.rule(*[(k, v, "all") for k, v, _ in agent["steps"]])
    return {"agent": agent, "prior": probes["keep"], "grid": probes[card["grid"]], "pilot": probes[d.PILOT],
            "online": probes[card["online"][-1]["selected"]], "hidden": chosen("hidden"), "no_local": agent,
            "matched": chosen(trace="matched"), "hidden_matched": chosen("hidden", trace="matched"),
            "total_only": chosen(trace="total_only"), "first": chosen(index=0), "second": chosen(index=1),
            "unconditional": plain, "paired_grid": probes[card["paired_grid"]]}


def prior(study, ranks, rows):
    meta = read_json(PARENT / "submitted.json")["studies"][study]
    with np.load(PREV / study / "test/final.npz", allow_pickle=False) as saved:
        data = dict(saved)
    if hashes(data) != meta["arrays"] or meta["plan"] != digest(plan(rows)) or not np.array_equal(
            data["prior"], ranks["prior"]):
        raise ValueError("different prior")
    ranks.update(renewal=data["agent"], old_online=data["online"])


def collect(study, rows, lock):
    if any(row.target or row.split != "test" for row in rows):
        raise ValueError("unblinded input")
    folder = ROOT / study / "test"
    with np.load(folder / "final.npz", allow_pickle=False) as saved:
        data = dict(saved)
    rules = methods(lock["studies"][study])
    extra = {k+"_joint" for k in JOINT} if study == "sdpr" else set()
    if set(data) != set(rules) | extra | {"renewal", "old_online"}:
        raise ValueError("missing submissions")
    invalid = (data["prior"] == -1).all(axis=1)
    ranks = {k: ids_to_names(rows, v, invalid) for k, v in data.items()}
    record = read_json(PRIOR / "submitted.json")["studies"][study]
    if (digest(plan(rows)) != record["plan"] or digest(ranks["prior"]) != record["rankings"]["agent"]
            or (study == "sdpr" and digest(ranks["prior_joint"]) != record["rankings"]["agent_joint"])):
        raise ValueError("different control")
    return ranks, {"plan": digest(plan(rows)), "n": len(rows), "rankings": {k: digest(v) for k, v in ranks.items()},
                   "rules": digest(rules), "inputs": digest(read_json(folder / "source.json")), "arrays": hashes(data)}


def main():
    lock = read_json(DOCS / "lock.json")
    if (lock["parent"] != digest(read_json(PARENT / "submitted.json")) or set(lock["studies"]) != set(STUDIES)
            or lock["answers"] != digest(read_json(DOCS / "answers.json"))
            or lock["code"]["differential.py"] != digest(Path(d.__file__).read_text(encoding="utf8"))):
        raise ValueError("unverified policy")
    records = {}
    for s in STUDIES:
        card = lock["studies"][s]
        rows, bank, _ = source(s, "test")
        validate(rows, bank)
        data = {k: d.execute(bank, program, ablate=k == "no_local") for k, program in methods(card).items()}
        prior(s, data, rows)
        if s == "sdpr":
            past, _, _, _ = test_inputs(s)
            joint(past, rows, data)
        root = ROOT / s / "test"
        with directory_lock(root):
            file = root / "final.npz"
            if not file.exists():
                store_arrays(file, data)
            _, record = collect(s, rows, lock)
            if record["arrays"] != hashes(data):
                raise ValueError("changed submission")
            freeze(root / "submission.json", {"lock": digest(lock), "plan": plan(rows), "receipt": record})
        records[s] = record
        print(s, len(rows), len(record["rankings"]), flush=True)
    freeze(DOCS / "submitted.json", {"lock": digest(lock), "studies": records,
                                    "code": digest(Path(__file__).read_text(encoding="utf8"))})


if __name__ == "__main__":
    main()
