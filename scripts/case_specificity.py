"""Match or shuffle signed text predictions within identical ID groups. Offline diagnostics only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_renewal import collect
from compare_case_skills import paired_ci
from eval_motifs import labels
from hba_cases import SEEDS
from renewal_inputs import DOCS, ROOT, freeze, test_inputs

from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json

TASKS = [*map(str, SEEDS), "sdpr"]
BINS = ("1", "2-9", "10-99", "100+")
CUTS = (5, 20)


def allocation(rows, predictions, repeat):
    """Each prediction appears once per row in each permutation, including fixed points."""
    bins = defaultdict(list)
    for i, r in enumerate(rows):
        if r.split != "test" or r.target or not r.cues:
            raise ValueError("unblinded or invalid inputs")
        bins[r.cues].append(i)
    views = {"all": bins, "novel": {}}
    for key, indices in bins.items():
        unseen = [j for j in indices if not repeat[j]]
        if unseen:
            views["novel"][key] = unseen
        name = BINS[sum(len(indices) >= size for size in (2, 10, 100))]
        views.setdefault(name, {})[key] = indices
    result = {}
    for name, groups in views.items():
        items = []
        for cue, indices in groups.items():
            ranks = [predictions[rows[j].key] for j in indices]
            if any(len(p) != len(set(p)) or len(p) > 20 for p in ranks):
                raise ValueError("invalid ranking")
            counts = [dict(Counter(h for p in ranks for h in p[:k])) for k in CUTS]
            items.append({"cue": digest(cue), "ix": indices, "counts": counts, "rankings": ranks,
                          "inputs": [rows[j].key for j in indices]})
        if items:
            result[name] = items
    return result


def analyze(group, rows, k):
    ix = group["ix"]
    ys = [rows[j].herbs for j in ix]
    if not ix or len(ys) != len(group["rankings"]):
        raise ValueError("inconsistent group")
    matched = np.array([len(set(p[:k]).intersection(y)) for p, y in zip(group["rankings"], ys, strict=True)])
    count = group["counts"][CUTS.index(k)]
    # Exact mean under a uniform permutation of row assignments, not a stochastic draw.
    shuffled = np.array([sum(count.get(h, 0) for h in y)/len(ix) for y in ys])
    # Oracle is a count, never a prediction. Every tied input must share the same top k.
    def maximum(idx):
        return sum(sorted(Counter(h for i in idx for h in ys[i]).values(), reverse=True)[:k])

    subsets = defaultdict(list)
    for i, key in enumerate(group["inputs"]):
        subsets[key].append(i)
    limit = maximum(range(len(ix)))
    rich = sum(maximum(indices) for indices in subsets.values())
    if limit+1.e-8 < shuffled.sum() or rich < max(matched.sum(), limit):
        raise ValueError("invalid empirical ceiling")
    return np.column_stack((matched, shuffled, np.full(len(ix), limit/len(ix)), np.full(len(ix), rich/len(ix))))


def aggregate(entries):
    totals = {}
    for name in ("all", "novel", *BINS):
        parts = [(g, rows) for groups, rows in entries for g in groups.get(name, ())]
        if not parts:
            continue
        ids = [g["cue"] for g, _ in parts for _ in g["ix"]]
        detail = {"n": len(ids), "sets": len(parts), "clusters": len(set(ids)),
                  "inputs": sum(len(set(g["inputs"])) for g, _ in parts)}
        for k in CUTS:
            counts = np.vstack([analyze(g, rows, k) for g, rows in parts])
            metrics = dict(zip(("matched", "shuffle", "id_bound", "text_bound"), (counts.mean(0)/k).tolist(),
                               strict=True))
            effects = (counts[:, :1]-counts[:, 1:3])/k
            ci = paired_ci(ids, effects)
            for j, key in enumerate(("over_shuffle", "over_id_bound")):
                metrics[key] = {"delta": float(effects[:, j].mean()), "ci95": ci[j].tolist()}
            detail[f"p{k}"] = metrics
        totals[name] = detail
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    signed = read_json(DOCS / "submitted.json")
    lock = read_json(DOCS / "lock.json")
    signature = {"code": digest(Path(__file__).read_text(encoding="utf8")), "source": digest(signed), "studies": {}}
    prepared = {}
    for s in TASKS:
        _, blind, _, repeat = test_inputs(s)
        ranks, proof = collect(s, blind, lock)
        if proof != signed["studies"][s] or digest(lock) != signed["lock"]:
            raise ValueError("unsigned policy")
        data = allocation(blind, ranks["agent"], repeat)
        signature["studies"][s] = digest(data)
        if not args.score:
            freeze(ROOT / s / "test/control.json", data)
        if digest(read_json(ROOT / s / "test/control.json")) != signature["studies"][s]:
            raise ValueError("changed shuffle")
        prepared[s] = data
    path = DOCS / "matched.json"
    if not args.score:
        freeze(path, signature)
        return
    if read_json(path) != signature:
        raise ValueError("missing shuffle lock")
    results = read_json(DOCS / "scores.json")
    if results["submitted"] != signature["source"]:
        raise ValueError("different labels")
    output = {"submitted": digest(signature), "studies": {}}
    pooled = []
    for s, groups in prepared.items():
        rows = labels(s)
        ref = results["hba"]["runs"][s] if s.isdigit() else results[s]
        if (digest(plan(rows)) != signed["studies"][s]["plan"]
                or digest([(r.cid, r.herbs) for r in rows]) != ref["targets"]):
            raise ValueError("different cases")
        segment = (groups, rows)
        output["studies"][s] = aggregate([segment])
        if s.isdigit():
            pooled.append(segment)
        for k in CUTS:
            key = f"p{k}"
            if abs(output["studies"][s]["all"][key]["matched"]-ref["scores"]["agent"][key]) > 1.e-9:
                raise ValueError("mismatched ranking")
    output["hba"] = aggregate(pooled)
    freeze(DOCS / "specificity.json", output)
    print(output["hba"]["all"])


if __name__ == "__main__":
    main()
