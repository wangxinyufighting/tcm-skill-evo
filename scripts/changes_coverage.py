"""Count both successful promotions and displaced correct labels on already scored PTM cases."""
from __future__ import annotations

from collections import Counter

import _bootstrap  # noqa: F401
from bench_coverage import DIRECTORY, REPORTS, TASKS, freeze
from compare_case_skills import match
from composition_cases import PRIMARY, fresh
from coverage_inputs import cases
from eval_motifs import labels

from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json


def changes(rows, anchor, variant, missing, depth):
    counts = Counter({k: 0 for k in ("entered", "changed", "added", "removed", "extra_added", "extra_removed",
                                     "net", "wins", "losses")})
    for row in rows:
        a, b = set(anchor[row.key][:depth]), set(variant[row.key][:depth])
        if a == b:
            continue
        truth = set(row.herbs)
        add, remove = (b-a) & truth, (a-b) & truth
        counts.update(changed=1, entered=len(b-a), added=len(add), removed=len(remove),
                      extra_added=len(add & missing), extra_removed=len(remove & missing),
                      wins=int(len(add) > len(remove)), losses=int(len(add) < len(remove)),
                      net=len(add)-len(remove))
    return dict(counts)


def nested_counts(rows, anchor, variant, missing, depth):
    """Sensitivity only. No refilling removed positions or modification of rankings."""
    totals = Counter({k: 0 for k in ("short_gold", "short_added", "short_removed", "other_net",
                                      "short_added_extra", "paired_added_extra", "paired_removed")})
    for r in rows:
        truth = set(r.herbs)
        short = {v for v in truth if any(v != w and v in w for w in truth)}
        a = set(anchor[r.key][:depth]) & truth
        b = set(variant[r.key][:depth]) & truth
        added, removed = b-a, a-b
        pair = {v for v in truth if any(v != w and (v in w or w in v) for w in truth)}
        totals.update(short_gold=len(short), short_added=len(added & short), short_removed=len(removed & short),
                      other_net=len(added-short)-len(removed-short), short_added_extra=len(added & short & missing),
                      paired_added_extra=len(added & pair & missing), paired_removed=len(removed & pair))
    return dict(totals)


def main():
    lock, submitted, scores = (read_json(REPORTS / f"{k}.json") for k in ("lock", "submitted", "scores"))
    if digest(submitted) != scores["submitted"] or digest(lock) != submitted["lock"]:
        raise ValueError("unsigned results")
    extra = set(read_json(REPORTS / "matrix.json")["config"]["columns"][1:])
    runs, nested = {}, {}
    for s in TASKS:
        _, blind, _, _ = cases(s, "test")
        arms = {}
        for name in ("base", "full", "agent", "hidden", "grid", "inside", "closed"):
            pred = match(DIRECTORY / s / "test" / name / "predictions.json", blind)
            if digest(pred) != submitted["studies"][s]["rankings"][name]:
                raise ValueError("different submissions")
            arms[name] = pred
        entry = scores["hba"]["runs"][s] if s.isdigit() else scores[s]
        rows = fresh("test", blind=False) if s == PRIMARY else labels(s)
        if plan(rows) != plan(blind) or digest([(c.cid, c.herbs) for c in rows]) != entry["targets"]:
            raise ValueError("different truth set")
        runs[s] = {}
        nested[s] = {}
        for name, pred in arms.items():
            if name == "base":
                continue
            out = {}
            nested[s][name] = {}
            for k in (5, 20):
                stats = changes(rows, arms["base"], pred, extra, k)
                frequency = entry["frequency"]["absent"]
                total = entry["scores"][name][f"p{k}"]-entry["scores"]["base"][f"p{k}"]
                if (stats["net"] != round(total*len(rows)*k) or stats["extra_added"]-stats["extra_removed"] !=
                        frequency[f"{name}_h{k}"]-frequency[f"base_h{k}"]):
                    raise ValueError("inconsistent changes")
                out[str(k)] = stats
                detail = nested_counts(rows, arms["base"], pred, extra, k)
                if detail["short_added"]-detail["short_removed"]+detail["other_net"] != stats["net"]:
                    raise ValueError("invalid substring count")
                nested[s][name][str(k)] = detail
            runs[s][name] = out
        print(s, runs[s]["agent"]["5"]["net"], runs[s]["agent"]["20"]["net"], flush=True)
    freeze(REPORTS / "changes.json", {"scores": digest(scores), "studies": runs})
    freeze(REPORTS / "nested.json", {"scores": digest(scores), "studies": nested})


if __name__ == "__main__":
    main()
