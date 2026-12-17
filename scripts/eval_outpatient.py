"""Evaluate the signed external cohorts in one pass. Publish aggregate counts only."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
from bench_outpatient import DOCS, ROOT, checked, m, o
from compare_case_skills import paired_ci
from lock_outpatient import key, mention

from tcm_evo.io import directory_lock


def paired(values, groups):
    comparators = [k for k in values if k != "agent"]
    deltas = np.stack([values["agent"]-values[k] for k in comparators], axis=1)
    ci = paired_ci(groups, deltas, repeats=10000, seed=42)
    return {k: {"delta": float(col.mean()), "ci": interval.tolist(),
                "wins": int((col > 0).sum()), "losses": int((col < 0).sum())}
            for k, col, interval in zip(comparators, deltas.T, ci, strict=True)}


def strata(rows, prefix, hits):
    known = {key(r) for r in prefix}
    words = o.vocabulary()
    short = np.array([len(m.normalize(r.hpi)) < 30 for r in rows])
    duplicate = np.array([key(r) in known for r in rows])
    explicit = np.array([mention(r, words) for r in rows])
    masks = {"short": short, "long": ~short, "novel_unmentioned": ~(duplicate | explicit)}
    record = {"n_overlap": int(duplicate.sum()), "n_mentioned": int(explicit.sum()), "groups": {}}
    for name, mask in masks.items():
        if mask.sum() < 100:
            continue
        record["groups"][name] = {"n": int(mask.sum()),
                                  "hits": {k: int(v[mask].sum()) for k, v in hits.items()}}
    return record


def recount(y, rankings):
    # Independent, unordered intersection at every cutoff, including the publisher's sets.
    targets = [set(row.nonzero()[0].tolist()) for row in y]
    sizes = y.sum(1)
    scores, top, sets = {}, {}, {}
    for name, ranks in rankings.items():
        values = {}
        eligible = (5, 10, 15, 20) if ranks.shape[1] == 20 else (15,)
        count = np.take_along_axis(y, ranks, axis=1).cumsum(axis=1)
        for k in eligible:
            v = count[:, k-1]
            oracle = [len(ref.intersection(row)) for ref, row in zip(targets, ranks[:, :k].tolist(), strict=True)]
            if not np.array_equal(v, oracle):
                raise ValueError("independent count mismatch")
            f = 2*v/(k+sizes)
            values[str(k)] = {"hits": int(v.sum()), "p": float(v.mean()/k), "r": float((v/sizes).mean()),
                              "f": float(f.mean()), "micro_f": float(2*v.sum()/(k*len(v)+sizes.sum()))}
            if k == 5:
                top[name] = v
            if k == 15:
                sets[name] = f
        scores[name] = values
    return scores, top, sets


def evaluate(prefix, folder, rows, receipt, public):
    o.patient_check(prefix, rows)
    y, ranks = o.reveal(folder, rows, receipt)
    if set(public).intersection(ranks):
        raise ValueError("name collision")
    scores, hits, sets = recount(y, ranks | public)
    groups = [r.patient for r in rows]
    patients, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    equal_patient = {k: float(np.mean(np.bincount(inv, weights=v)/counts)/5) for k, v in hits.items()}
    return {"n": len(rows), "patients": len(patients), "positives": int(y.sum()), "scores": scores,
            "patient_P5": equal_patient, "paired_P5": paired({k: v/5 for k, v in hits.items()}, groups),
            "paired_F15": paired(sets, groups), "sensitivity": strata(rows, prefix, hits)}


def main():
    stamp, cohorts = checked()
    prefix = o.load("train")
    result = {"submitted": stamp, "splits": {}}
    for split, parts in cohorts.items():
        result["splits"][split] = evaluate(prefix, *parts)
        print(split, result["splits"][split]["paired_P5"]["hidden"])
    o.freeze(DOCS / "scores.json", result)


if __name__ == "__main__":
    with directory_lock(ROOT / "held"):
        main()
