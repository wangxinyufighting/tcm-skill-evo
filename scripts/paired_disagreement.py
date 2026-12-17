"""Post hoc, hold the test cases and edit program fixed and vary only the initial ranking."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_disagreement import compute
from compare_case_skills import match
from disagreement_inputs import (
    BASE,
    DOCS,
    EARLY,
    EXP,
    ROOT,
    SEEDS,
    freeze,
    hashes,
    hba,
    load,
)
from eval_scoped import paired
from reopen_auxiliary import store_arrays
from scoped_policy import ids_to_names

from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

ARMS = ("hold", "agent", "prior", "prior_agree", "grid", "hidden", "strict", "strict_agree", "online")
FOLDER = ROOT / "paired"


def matrices(seed, lock, new, early):
    past, blind, bank, proof = load(seed)
    signed = new["studies"][seed]
    if proof != signed["support"] or digest(plan(blind)) != signed["plan"] or any(r.target for r in blind):
        raise ValueError("mismatched population")
    with np.load(ROOT / seed / "test/ranks.npz", allow_pickle=False) as file:
        current = dict(file)
    if signed["arrays"] != hashes(current):
        raise ValueError("different current reader")
    previous = match(EXP / "scoped" / seed / "test/agent/predictions.json", blind)
    if digest(previous) != early[seed+"_test"]["rankings"]["agent"]:
        raise ValueError("uncommitted early reader")
    idx = {h: i for i, h in enumerate(blind[0].vocabulary)}
    anchor = np.array([[idx[h] for h in previous[r.key]] for r in blind], np.int16)
    folder = FOLDER / seed
    file = folder / "ranks.npz"
    if not file.exists():
        # As in the validation transfer, leave positions 19 and 20 of the early reader unchanged.
        ranks = compute(seed+"_valid", past, blind, {**bank, "base": anchor}, lock)
        store_arrays(file, {k: ranks[k] for k in ARMS})
    with np.load(file, allow_pickle=False) as f:
        shifted = dict(f)
    if (set(shifted) != set(ARMS) or not np.array_equal(shifted["hold"], anchor)
            or any(not np.array_equal(np.sort(x), np.sort(anchor)) for x in shifted.values())):
        raise ValueError("wrong early candidate set")
    invalid = np.zeros(len(blind), bool)
    ranks = {k: digest(ids_to_names(blind, v, invalid)) for k, v in shifted.items()}
    receipt = {"rankings": ranks, "plan": plan(blind), "old": hashes(shifted), "current": signed["arrays"],
               "input": proof, "policy": digest(lock)}
    freeze(folder / "receipt.json", receipt)
    return digest(receipt), blind, shifted, current


def tally(rows, old, current):
    y = encoded(rows, {h: i for i, h in enumerate(rows[0].vocabulary)})
    results = {}
    scores = {}
    for key in ARMS:
        values = []
        for matrix in (old, current):
            hits = np.take_along_axis(y, matrix[key][:, :5], axis=1).sum(1).astype(np.int32)
            values.append(hits)
        scores[key] = np.column_stack(values)
    for k, v in scores.items():
        change = v-scores["hold"]
        interaction = change[:, 0]-change[:, 1]
        results[k] = np.column_stack((change, interaction))/5
    return {k: v.sum(axis=0).tolist() for k, v in scores.items()}, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    lock = read_json(DOCS / "lock.json")
    new = read_json(DOCS / "submitted.json")
    early = read_json(EARLY / "submitted.json")["studies"]
    source = digest(Path(__file__).read_text(encoding="utf8"))
    batch = {"plans": {}, "code": source, "lock": digest(lock), "submitted": digest(new)}
    if new["lock"] != batch["lock"]:
        raise ValueError("different policy")
    path = DOCS / "paired_submission.json"
    if args.score:
        signed = read_json(path)
        before = read_json(EARLY / "scores.json")["hba"]["test"]["runs"]
        scores = read_json(DOCS / "scores.json")
        if set(signed["plans"]) != set(map(str, SEEDS)) or signed["code"] != source:
            raise ValueError("incomplete submission")
    all_groups, blocks, records = [], [], {}
    for seed in map(str, SEEDS):
        receipt, blind, old, current = matrices(seed, lock, new, early)
        batch["plans"][seed] = receipt
        print(seed, receipt, flush=True)
        if not args.score:
            continue
        if signed["plans"][seed] != receipt:
            raise ValueError("uncommitted comparison")
        rows = hba(BASE, int(seed), "test", blind=False)
        ref = scores["hba"]["runs"][seed]
        targets = digest([(r.cid, r.herbs) for r in rows])
        if plan(rows) != plan(blind) or targets != ref["targets"] or targets != before[seed]["labels"]:
            raise ValueError("changed reference")
        totals, data = tally(rows, old, current)
        if (totals["hold"][0] != round(before[seed]["scores"]["agent"]["p5"]*len(rows)*5)
                or any(pair[1] != round(ref["scores"][k]["p5"]*len(rows)*5) for k, pair in totals.items())):
            raise ValueError("different reader")
        records[seed] = totals
        all_groups.extend(text_key(r.text) for r in rows)
        blocks.append(data)
    freeze(path, batch)
    if args.score:
        # paired() subtracts each control from its reference. Reverse signs here to obtain arm minus hold.
        values = {k: -np.vstack([v[k] for v in blocks]) for k in ARMS}
        deltas = paired(all_groups, values, "hold", ("early", "current", "interaction"), lock["bootstrap"])
        freeze(DOCS / "paired.json", {"counts": records, "n": len(all_groups), "n_groups": len(set(all_groups)),
                                      "deltas": deltas, "submitted": digest(batch)})


if __name__ == "__main__":
    main()
