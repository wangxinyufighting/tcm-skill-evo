"""Post-hoc analysis on committed rankings. These functions never change or select a policy."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_readings import comparison_files
from compare_case_skills import match, paired_ci

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, metric_rows
from tcm_evo.caseskills.evolve import stream_order
from tcm_evo.caseskills.reading_stream import advantage
from tcm_evo.caseskills.transfer import outside_partition
from tcm_evo.caseskills.unmapped import unmapped
from tcm_evo.io import digest, read_json, save_json


def ambiguity(rows):
    """Ex-post bounds only. The predictor gets a single list per identical observation."""
    buckets = {"same_input": defaultdict(Counter)}
    if all(c.cues for c in rows):
        buckets["same_ordered_ids"] = defaultdict(Counter)
    counts = []
    for c in rows:
        labels = c.herbs
        counts.append(len(labels))
        buckets["same_input"][c.key].update(labels)
        if "same_ordered_ids" in buckets:
            buckets["same_ordered_ids"][c.group].update(labels)
    out = {"rows": len(rows), "mean_labels": sum(counts)/len(counts),
           "under_five": sum(n < 5 for n in counts), "inputs": len(buckets["same_input"])}
    for k in (5, 20):
        maximum = {"individual": sum(min(n, k) for n in counts)}
        for key, hist in buckets.items():
            maximum[key] = sum(n for cnt in hist.values() for _, n in cnt.most_common(k))
        out[f"max_row_p{k}"] = {key: n/(k*len(rows)) for key, n in maximum.items()}
    return out


def transitions(state, domain):
    """Only count windows after proposal, up to and including the promotion decision."""
    ledger, changes = [], []
    for i, window in enumerate(state["history"], 1):
        ledger.append(window)
        active, chosen = window["active"], window["selected"]
        if active == chosen:
            continue
        paired = []
        for j, record in enumerate(ledger, 1):
            totals = record["totals"]
            if {active, chosen} <= totals.keys():
                new, old = totals[chosen], totals[active]
                paired.append({"window": j, "rows": record["n"], "delta_hits5": new[0]-old[0],
                               "delta_hits20": new[1]-old[1], "delta_group_hits5": new[2]-old[2]
                               if domain != "unmapped" else None,
                               "utility_numerator": advantage(new, old, domain)})
        if len(paired) < 2 or sum(p["utility_numerator"] > 0 for p in paired) < 2:
            raise ValueError("not supported by two prospective trials")
        future = state["history"][i:]
        # Compare exactly the same two versions, regardless of later deployment changes.
        future_deltas = [[h["totals"][chosen][j]-h["totals"][active][j] for j in range(2)]
                         for h in future]
        changes.append({"after": i, "from": active, "to": chosen, "paired": paired,
                        "future_delta_hits5_20": future_deltas})
    return changes


def promotion_audit(exp, lock, domain):
    """Exposure after each actual decision, never counting the acceptance sample twice."""
    summary = {}
    for rotation in ("", "rotation2", "rotation4"):
        for hidden in (False, True):
            name = (rotation+("_masked" if hidden else "")) if rotation else ("hidden" if hidden else "shown")
            folder = exp / "readings" / rotation / (domain+("_masked" if hidden else ""))
            state = read_json(folder / "state.json")
            if digest(state) != lock["states"][domain][name]:
                raise ValueError("changed promotion history")
            summary[name] = transitions(state, domain)
    return summary


def slot_changes(rows, old, new, head):
    """Account for gains, losses, reranking and new entries without changing either ranking."""
    result = defaultdict(Counter)
    for row in rows:
        a, b = old[row.key], new[row.key]
        a5, b5, truth = set(a[:5]), set(b[:5]), set(row.herbs)
        losses, wins = (a5-b5) & truth, (b5-a5) & truth
        delta = len(wins)-len(losses)
        size = "short" if len(row.text) < 9 else ("long" if len(row.text) >= 40 else "middle")
        for name in ("all", size):
            s = result[name]
            s.update(rows=1, changed=int(a5 != b5), better=int(delta > 0), worse=int(delta < 0),
                     gained=len(wins), lost=len(losses), net=delta, net_head=len(wins & head)-len(losses & head),
                     net_tail=len(wins-head)-len(losses-head), dropped_to_6_20=len(losses & set(b[5:20])),
                     rose_from_6_20=len(wins & set(a[5:20])),
                     net20=len(set(b[:20]) & truth)-len(set(a[:20]) & truth))
    return {key: dict(counts) for key, counts in result.items()}


def load_table(report, rows, domain):
    scope = "unmapped" if domain == "unmapped" else "sdpr"
    split = scope if domain == "unmapped" else "test"
    table = read_json(report / f"{domain}_{split}" / "comparison.json")
    lock = read_json(report / f"lock_{scope}.json")
    if (domain != table["domain"] or digest(lock) != table["policy"]
            or digest([(r.cid, r.herbs) for r in rows]) != table["labels"]):
        raise ValueError("changed policy or reference set")
    return lock, table


def rankings(exp, rows, table, name):
    domain = table["domain"]
    split = "unmapped" if domain == "unmapped" else "test"
    root = exp / "readings" / domain / split
    file = comparison_files(exp, domain, split).get(name, root / name / "predictions.json")
    rank = match(file, rows)
    if digest(rank) != table["rankings"][name]:
        raise ValueError(f"changed ranking for {name}")
    return rank


def updates(exp, report, rows, train, domain):
    lock, table = load_table(report, rows, domain)
    promotions = promotion_audit(exp, lock, domain)
    if len(train) != table["n_train"] or any(c.split != "train" for c in train):
        raise ValueError("different training corpus")
    head = {h for h, _ in Counter(h for row in train for h in row.herbs).most_common(20)}
    arms = {k: rankings(exp, rows, table, k) for k in ("reader", "first_adopted", "masked", "uniform", "start")}
    diffs = {}
    for name, rank in arms.items():
        if name == "reader":
            continue
        changes = slot_changes(rows, rank, arms["reader"], head)
        for k in (5, 20):
            expected = round(table["differences"][name][f"row_p{k}"]["delta"]*k*len(rows))
            if changes["all"]["net" if k == 5 else "net20"] != expected:
                raise ValueError("inconsistent rank changes")
        diffs[name] = changes
    summary = {"policy": table["policy"], "ambiguity": ambiguity(rows),
               "promotions": promotions, "reader_minus": diffs}
    dest = report / (domain + ("_unmapped" if domain == "unmapped" else "_test"))
    save_json(dest / "updates.json", summary)
    print(domain, summary["ambiguity"], promotions["shown"], flush=True)


def expansion(exp, report, rows):
    """The same test rows and metric. Only methods with a paired comparison are included."""
    _, old = load_table(report, rows, "original")
    _, new = load_table(report, rows, "extended")
    if old["policy"] != new["policy"] or old["rankings"]["start"] != new["rankings"]["start"]:
        raise ValueError("the pre-registered baseline changed")
    endpoints = ("row_p5", "row_p20", "sdpr_p5", "sdpr_p20")

    def scored(obj, key):
        scores = metric_rows(rows, rankings(exp, rows, obj, key), ks=(5, 20))
        values = np.array([[row[k] for k in endpoints] for row in scores])
        np.testing.assert_allclose(values.mean(0), [obj["metrics"][key]["all"][k] for k in endpoints],
                                   rtol=0, atol=1e-11)
        return values

    changes = {}
    for name in ("reader", "joint", "masked", "uniform", "two_views", "LR", "RAG", "MLkNN", "kNN50"):
        plus = name+"_plus" if name in ("LR", "RAG", "MLkNN", "kNN50") else name
        changes[name] = scored(new, plus)-scored(old, name)
    ci = paired_ci([c.group for c in rows], np.hstack(list(changes.values())), repeats=10000)
    diff = {name: {k: {"delta": float(x[:, j].mean()), "ci95": ci[i*len(endpoints)+j].tolist()}
                   for j, k in enumerate(endpoints)} for i, (name, x) in enumerate(changes.items())}
    save_json(report / "extended_test/expansion.json",
              {"policy": old["policy"], "labels": old["labels"], "n": len(rows), "bootstrap": 10000,
               "train": [old["n_train"], new["n_train"]], "extended_minus_original": diff})
    print({k: round(100*v["row_p5"]["delta"], 3) for k, v in diff.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, default=Path("runs/exp"))
    parser.add_argument("--out", type=Path, default=Path("docs/case_skills/readings"))
    parser.add_argument("--domain", required=True, choices=["original", "extended", "unmapped"])
    args = parser.parse_args()
    exp, domain = args.exp, args.domain
    groups = stream_order(load(DEFAULT_DATA, "train", exp / "inputs"), 42)
    base = [r for group in groups for r in group]
    lock = read_json(args.out / ("lock_unmapped.json" if domain == "unmapped" else "lock_sdpr.json"))
    if digest([(c.cid, c.key, c.herbs) for c in base]) != lock["original"]:
        raise ValueError("changed source records")
    train = base
    if domain != "original":
        past, practice = outside_partition(unmapped(exp / "unmapped", base[0].vocabulary, "train"))
        if digest([(c.cid, c.key, c.herbs) for c in past+practice]) != lock["outside"]:
            raise ValueError("changed additional records")
        train = past+practice+base
    rows = (unmapped(exp / "unmapped", base[0].vocabulary, "test") if domain == "unmapped"
            else load(DEFAULT_DATA, "test", exp / "inputs"))
    updates(exp, args.out, rows, train, domain)
    if domain == "extended":
        expansion(exp, args.out, rows)


if __name__ == "__main__":
    main()
