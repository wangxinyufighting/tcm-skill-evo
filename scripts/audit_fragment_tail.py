"""Break down submitted hits by training frequency and by auxiliary vocabulary coverage."""
from __future__ import annotations

from collections import Counter
from statistics import mean, stdev

import _bootstrap  # noqa: F401
from compare_case_skills import match
from fragment_inputs import DOCS, PREV, ROOT, STUDIES, cases, freeze
from hba_cases import BASE
from hba_cases import cases as hba_cases

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, mapping
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.io import digest, read_json

LEVELS = ("head", "other_over_1000", "101_1000", "11_100", "1_10", "zero")
ARMS = ("agent", "parent", "base", "hidden", "grid", "pilot")


def partition(history, vocabulary, shared):
    verify_split(history, [])
    counts = Counter(h for c in history for h in c.herbs)
    head = {h for h, _ in counts.most_common(20)}
    if not shared < set(vocabulary) or not set(counts) <= set(vocabulary):
        raise ValueError("invalid vocabulary")

    def level(h):
        n = counts[h]
        if h in head:
            return "head"
        if n > 1000:
            return "other_over_1000"
        if n > 100:
            return "101_1000"
        if n > 10:
            return "11_100"
        return "1_10" if n else "zero"

    bands = {k: {h for h in vocabulary if level(h) == k} for k in LEVELS}
    if head & {h for h in vocabulary if counts[h] <= 10}:
        raise ValueError("small data require different bins")
    return dict(bands, rare=bands["1_10"] | bands["zero"], absent=set(vocabulary)-shared, shared=shared)


def tally(truth, predictions, band):
    gold = [s & band for s in truth]
    stats = {"gold": sum(map(len, gold)), "in_rows": sum(bool(v) for v in gold)}
    for arm, items in predictions.items():
        for k in (5, 20):
            cand = [set(names[:k]) & band for names in items]
            stats[arm+"_n"+str(k)] = sum(map(len, cand))
            stats[arm+"_h"+str(k)] = sum(len(s & t) for s, t in zip(gold, cand, strict=True))
    return stats


def one(s, report, signed, shared):
    train, blind, _, _ = cases(s, "test")
    verify_split(train, blind)
    if any(v.target for v in blind):
        raise ValueError("unsealed query")
    bands = partition(train, blind[0].vocabulary, shared)
    predicted = {}
    for k in ARMS:
        folder, name = (PREV, "agent") if k == "parent" else (ROOT, k)
        item = match(folder / s / "test" / name / "predictions.json", blind)
        if digest(item) != signed["rankings"][k]:
            raise ValueError("changed submission")
        predicted[k] = [item[v.key] for v in blind]
    rows = hba_cases(BASE, int(s), "test", blind=False)
    if digest([(v.cid, v.herbs) for v in rows]) != report["targets"] or plan(blind) != plan(rows):
        raise ValueError("different evaluation")
    truth = [set(v.herbs) for v in rows]
    view = {k: tally(truth, predicted, labels) for k, labels in bands.items()}
    for arm in predicted:
        for k in (5, 20):
            metric = arm+"_h"+str(k)
            total = sum(view[a][metric] for a in LEVELS)
            if (total != round(report["scores"][arm]["p"+str(k)]*len(rows)*k)
                    or total != view["shared"][metric]+view["absent"][metric]
                    or (k == 5 and total-view["head"][metric] !=
                        round(report["scores"][arm]["tail5"]*len(rows)*k))):
                raise ValueError("changed hit count")
    return {"n": len(rows), "total_gold": sum(map(len, truth)), "bands": view,
            "sizes": {k: len(v) for k, v in bands.items()}}


def main():
    scores, signed = (read_json(DOCS / f"{name}.json") for name in ("scores", "submitted"))
    if scores["submitted"] != digest(signed):
        raise ValueError("wrong predictions")
    shared = set(mapping(DEFAULT_DATA / "herb_mapping.txt"))
    data = {s: one(s, scores["hba"]["runs"][s], signed["studies"][s], shared)
            for s in STUDIES if s.isdigit()}
    sizes = [d["sizes"]["rare"] for d in data.values()]
    rates = [d["bands"]["rare"]["in_rows"]/d["n"] for d in data.values()]
    bands = data["42"]["bands"]
    total = {k: {a: sum(d["bands"][k][a] for d in data.values()) for a in v} for k, v in bands.items()}
    rare = {"names": mean(sizes), "sd_names": stdev(sizes), "rows": mean(rates), "sd_rows": stdev(rates)}
    print(rare)
    for k, v in total.items():
        print(k, *(v[m] for m in ("gold", "in_rows", "agent_n5", "agent_h5", "parent_h5", "grid_h5", "agent_h20")))
    freeze(DOCS / "frequency.json", {"scores": digest(scores), "runs": data, "rare": rare, "total": total})


if __name__ == "__main__":
    main()
