"""Paired diagnostics on sealed rankings. No parameter or prediction is changed."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import match, paired_ci

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, metric_rows
from tcm_evo.caseskills.unmapped import unmapped
from tcm_evo.io import digest, read_json, save_json


def decomposition(rows, ranks, scores, counts):
    refs = Counter(c.group for c in rows)
    active = scores["joint"] - scores["reader"]
    change = np.rint(active[:, :2]*5).astype(int)
    match5 = np.array([set(ranks["joint"][r.key][:5]) != set(ranks["reader"][r.key][:5]) for r in rows])
    table = {}
    for label, size in (("train", counts), ("references", refs)):
        table[label] = []
        for lo, hi in ((0, 1), (1, 2), (2, 10), (10, 40), (40, 200), (200, 10**8)):
            mask = np.array([lo <= size[r.group] < hi for r in rows])
            if not mask.any():
                continue
            delta = change[mask].sum(0)
            table[label].append({"min": lo, "n": int(mask.sum()), "sets_changed": int(match5[mask].sum()),
                                 "delta_row_hits": int(delta[0]), "delta_best_hits": int(delta[1])})
    table["all"] = {"n": len(rows), "sets_changed": int(match5.sum()),
                    "delta_row_hits": int(change[:, 0].sum()), "delta_best_hits": int(change[:, 1].sum()),
                    "row_loss_with_best_gain": int(((change[:, 0] < 0) & (change[:, 1] > 0)).sum()),
                    "both_improve": int(((change[:, 0] > 0) & (change[:, 1] > 0)).sum())}
    return table


def summarize(exp, report, domain):
    outside = domain == "unmapped"
    split = "unmapped" if outside else "test"
    folder = report / (domain+"_"+split)
    table = read_json(folder / "comparison.json")
    train = load(DEFAULT_DATA, "train", exp / "inputs")
    rows = unmapped(exp / "unmapped", train[0].vocabulary, "test") if outside else (
        load(DEFAULT_DATA, "test", exp / "inputs"))
    if digest([(c.cid, c.herbs) for c in rows]) != table["labels"]:
        raise ValueError("label drift")
    cycle = ("reader", "rotation2", "rotation4")
    hidden = ("masked", "rotation2_masked", "rotation4_masked")
    arms = [*cycle, *hidden, "uniform", "start", "first_adopted"]
    if not outside:
        arms += ["joint", "joint_hidden", "joint_first"]
    ranks, scores = {}, {}
    keys = ["row_p5", "sdpr_p5", "row_p20", "sdpr_p20"] if not outside else ["row_p5", "row_p20"]
    for arm in arms:
        pred = match(exp / "readings" / domain / split / arm / "predictions.json", rows)
        if digest(pred) != table["rankings"][arm]:
            raise ValueError("forecast drift")
        ranks[arm] = pred
        scores[arm] = np.array([[v[k] for k in keys] for v in metric_rows(rows, pred)])
        known = [table["metrics"][arm]["all"][k] for k in keys]
        np.testing.assert_allclose(scores[arm].mean(0), known, rtol=0, atol=1e-11)
    shown = np.mean([scores[k] for k in cycle], axis=0)
    masked = np.mean([scores[k] for k in hidden], axis=0)
    summary = {"n": len(rows), "policy": table["policy"],
               "hits": {arm: {k: round(float(value)*int(k.split("_p")[1])) for k, value in
                              zip(keys, a.sum(0), strict=True)} for arm, a in scores.items()},
               "means": {name: dict(zip(keys, s.mean(0).tolist(), strict=True))
                         for name, s in (("three_orders", shown), ("three_masked", masked))}}
    differences = {"three_orders_minus_masked": shown-masked,
                   "three_orders_minus_uniform": shown-scores["uniform"],
                   "three_orders_minus_start": shown-scores["start"]}
    if not outside:
        summary["group_effect"] = decomposition(rows, ranks, scores, Counter(c.group for c in train))
        differences.update({"joint_minus_first": scores["joint"]-scores["joint_first"],
                            "joint_minus_hidden": scores["joint"]-scores["joint_hidden"]})
    ci = paired_ci([r.group for r in rows], np.hstack(list(differences.values())), repeats=10000)
    summary["paired"] = {name: {k: {"delta": float(change[:, j].mean()), "ci95": ci[i*len(keys)+j].tolist()}
                               for j, k in enumerate(keys)} for i, (name, change) in enumerate(differences.items())}
    save_json(folder / "diagnostic.json", summary)
    print(domain, summary["paired"]["three_orders_minus_masked"]["row_p5"],
          summary.get("group_effect", {}).get("all"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--out", type=Path, default=Path("docs/case_skills/readings"))
    p.add_argument("--domain", choices=["original", "extended", "unmapped"], required=True)
    args = p.parse_args()
    summarize(args.exp, args.out, args.domain)


if __name__ == "__main__":
    main()
