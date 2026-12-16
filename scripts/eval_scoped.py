"""Paired scoring of a complete set of committed rankings. No tuning or method selection."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import paired_ci
from hba_cases import cases
from learn_scoped import DOCS, EXP, STUDIES
from scoped_policy import SPLITS, build, cohort, submission, verify

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, metric_rows
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json, save_json

ROW = ("p5", "p10", "p20", "r5", "r10", "r20", "f5", "f10", "f20", "tail5")
MULTI = ("sdpr_p5", "sdpr_p20", "sdpr_r5", "sdpr_r20")


def row_scores(rows, rank, head):
    result = []
    for c in rows:
        names = rank[c.key]
        if len(names) > 20 or len(set(names)) != len(names):
            raise ValueError("invalid submitted list")
        y = set(c.herbs)
        item = []
        for k in (5, 10, 20):
            n = len(set(names[:k]) & y)
            item.extend([n/k, n/len(y), 2*n/(k+len(y))])
        item.append(len((set(names[:5]) & y) - head)/5)
        result.append(item)
    # Each K appends (P, R, F1). Consumers expect contiguous K columns for each metric.
    return np.asarray(result).reshape(-1, 10)[:, [0, 3, 6, 1, 4, 7, 2, 5, 8, 9]]


def local_effect(rows, forecasts, masks, values):
    """First = global foundation only. Local rules can fire on overlapping cases."""
    active = np.logical_or.reduce(masks, axis=0) if masks else np.zeros(len(rows), bool)
    if active.shape != (len(rows),):
        raise ValueError("misaligned activation masks")
    changed = np.array([forecasts["agent"][r.key] != forecasts["first"][r.key] for r in rows])
    set_change = np.array([set(forecasts["agent"][r.key][:5]) != set(forecasts["first"][r.key][:5]) for r in rows])
    if np.any(changed & ~active):
        raise ValueError("an inactive skill changed a prediction")
    result = {"n": len(rows), "active": int(active.sum()), "rule_counts": [int(sum(m)) for m in masks],
              "lists_changed": int(changed.sum()), "sets5_changed": int(set_change.sum()),
              "changed_outside": int((changed & ~active).sum())}
    for arm in ("agent", "always", "sham"):
        d = np.rint((values[arm][:, [0, 2]]-values["first"][:, [0, 2]])*[5, 20]).astype(np.int64)
        result[arm] = {key: {"delta_hits": d[m].sum(0).tolist(),
                             "better5": int((d[m, 0] > 0).sum()), "worse5": int((d[m, 0] < 0).sum())}
                       for key, m in (("inside", active), ("outside", ~active))}
    return result


def paired(groups, values, primary, keys, repeats):
    names = [k for k in values if k != primary]
    diff = np.hstack([values[primary]-values[k] for k in names])
    lohi = paired_ci(groups, diff, repeats=repeats)
    mean = diff.mean(0)
    return {k: {label: {"delta": float(mean[i*len(keys)+j]), "ci95": lohi[i*len(keys)+j].tolist()}
                for j, label in enumerate(keys)} for i, k in enumerate(names)}


def one(exp, study, which, lock, expected):
    train, blind, _, _ = cohort(exp, study, which)
    ranks, masks = verify(exp, study, which, blind, digest(lock))
    if submission(ranks, masks) != expected:
        raise ValueError("uncommitted data")
    sdpr = study == "sdpr"
    rows = load(DEFAULT_DATA, which, exp / "inputs") if sdpr else cases(
        exp / "hba", int(study), which, blind=False)
    if plan(rows) != plan(blind):
        raise ValueError("queries changed on reveal")
    head = {h for h, _ in Counter(h for r in train for h in r.herbs).most_common(20)}
    scores = {k: row_scores(rows, v, head) for k, v in ranks.items()}
    result = {"n": len(rows), "labels": digest([(r.cid, r.herbs) for r in rows]),
              "activation": local_effect(rows, ranks, masks, scores),
              "scores": {k: dict(zip(ROW, v.mean(0).tolist(), strict=True)) for k, v in scores.items()}}
    brief = {k: v[:, [0, 2, -1]] for k, v in scores.items()}
    if sdpr:
        other = {}
        for name, pred in ranks.items():
            record = metric_rows(rows, pred, ks=(5, 20))
            other[name] = np.asarray([[item[k] for k in MULTI] for item in record])
            result["scores"][name].update(dict(zip(MULTI, other[name].mean(0).tolist(), strict=True)))
        groups = [c.group for c in rows]
        result["row_deltas"] = paired(groups, brief, "agent", ("p5", "p20", "tail5"), lock["bootstrap"])
        result["multi_deltas"] = paired(groups, other, "agent_joint", MULTI, lock["bootstrap"])
    print(study, which, [round(result["scores"][k]["p5"]*100, 3) for k in ("agent", "first", "masked", "uniform")],
          result["activation"]["active"], flush=True)
    return result, [text_key(c.text) for c in rows], brief


def combined(runs, groups, slices, repeats):
    if len({x["n"] for x in runs.values()}) != 1:
        raise ValueError("expected equal fold sizes")
    scores = {}
    values = {k: np.concatenate([s[k] for s in slices]) for k in slices[0]}
    for name in values:
        metrics = {}
        for k in ROW:
            x = np.array([v["scores"][name][k] for v in runs.values()])
            primary = np.array([v["scores"]["agent"][k] for v in runs.values()])
            metrics[k] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                          "wins": int((primary > x).sum()), "ties": int((primary == x).sum())}
        scores[name] = metrics
    return {"n_groups": len(set(groups)), "n_exposures": len(groups), "scores": scores,
            "deltas": paired(groups, values, "agent", ("p5", "p20", "tail5"), repeats)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, default=EXP)
    p.add_argument("--docs", type=Path, default=DOCS)
    args = p.parse_args()
    lock = read_json(args.docs / "lock.json")
    frozen = read_json(args.docs / "submitted.json")
    if frozen["policy"] != digest(lock) or build(args.exp / "scoped") != lock:
        raise ValueError("policy drift")
    if set(frozen["studies"]) != {f"{s}_{split}" for s in STUDIES for split in SPLITS}:
        raise ValueError("all comparisons must be submitted before scoring")
    table = {"submitted": digest(frozen), "hba": {}, "sdpr": {}}
    for split in SPLITS:
        runs, groups, slices = {}, [], []
        for seed in STUDIES:
            rec, keys, values = one(args.exp, seed, split, lock, frozen["studies"][f"{seed}_{split}"])
            if seed == "sdpr":
                table["sdpr"][split] = rec
            else:
                runs[seed] = rec
                groups.extend(keys)
                slices.append(values)
        table["hba"][split] = {"runs": runs, **combined(runs, groups, slices, lock["bootstrap"])}
    save_json(args.docs / "scores.json", table)


if __name__ == "__main__":
    main()
