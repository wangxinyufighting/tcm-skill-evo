"""Evaluate submitted rankings and disaggregate coverage and rarity."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import bench_coverage
import numpy as np
from audit_fragment_tail import partition, tally
from audit_scoped import recount
from bench_coverage import DOCS, REPORTS, TASKS, collect, freeze
from composition_cases import PRIMARY, fresh
from coverage_inputs import cases
from eval_motifs import labels
from eval_scoped import ROW, combined, paired, row_scores

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, mapping
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

KEYS = ("p5", "p20", "tail5")
COMPARISONS = ("base", "full", "hidden", "grid")


def one(s, lock, signed, previous):
    past, blind, _, _ = cases(s, "test")
    predicted, proof = collect(s, blind, lock)
    if signed != proof or any(c.target for c in blind):
        raise ValueError("changed predictions")
    rows = fresh("test", blind=False) if s == PRIMARY else labels(s)
    if plan(rows) != plan(blind) or digest([(r.cid, r.herbs) for r in rows]) != previous["targets"]:
        raise ValueError("different labels")
    keys = [(r.key, set(r.herbs)) for r in rows]
    head = {h for h, _ in Counter(h for c in past for h in c.herbs).most_common(20)}
    groups = [text_key(r.text) for r in rows]
    scores, errs, brief = {}, [], {}
    for k, pred in predicted.items():
        tab = row_scores(rows, pred, head)
        scores[k] = dict(zip(ROW, tab.mean(0).tolist(), strict=True))
        brief[k] = tab[:, [0, 2, -1]]
        rec, _ = recount(pred, keys, head)
        errs.extend(abs(v-scores[k][m]) for m, v in rec.items())
    if scores["base"] != previous["scores"]["agent"] or not max(errs) < 1e-10:
        raise ValueError("mismatched scores")
    bands = partition(past, rows[0].vocabulary, set(mapping(DEFAULT_DATA / "herb_mapping.txt")))
    lists = {k: [v[r.key] for r in rows] for k, v in predicted.items()}
    freq = {k: tally([v for _, v in keys], lists, bands[k]) for k in ("absent", "1_10", "zero")}
    details = {"n": len(rows), "n_groups": len(set(groups)), "targets": previous["targets"], "scores": scores,
               "audit": {"checked": len(errs), "max_error": max(errs)}, "frequency": freq}
    if not s.isdigit():
        details["deltas"] = paired(groups, brief, "agent", KEYS, 10000)
    print(s, {k: round(scores[k]["p5"]*100, 3) for k in ("agent", *COMPARISONS)}, flush=True)
    return details, groups, brief


def main():
    lock, signed = (read_json(REPORTS / f"{x}.json") for x in ("lock", "submitted"))
    parent = read_json(DOCS / "scores.json")
    if (digest(lock) != signed["lock"] or lock["parent"] != parent["submitted"] or set(signed["studies"]) != set(TASKS)
            or signed["code"] != digest(Path(bench_coverage.__file__).read_text(encoding="utf8"))):
        raise ValueError("unsubmitted policy")
    runs, all_groups, slices = {}, [], []
    result = {"submitted": digest(signed)}
    for s in TASKS:
        previous = parent["hba"]["runs"][s] if s.isdigit() else parent[s]
        report, groups, values = one(s, lock, signed["studies"][s], previous)
        if s.isdigit():
            runs[s] = report
            all_groups.extend(groups)
            slices.append(values)
        else:
            result[s] = report
    total = combined(runs, all_groups, slices, 10000)
    pooled = {k: np.vstack([v[k] for v in slices]) for k in slices[0]}
    total["full_vs_base"] = paired(all_groups, {k: pooled[k] for k in ("full", "base")}, "full", KEYS, 10000)["base"]
    total["passed"] = {k: total["deltas"][k]["p5"]["ci95"][0] > 0 for k in COMPARISONS}
    result["hba"] = {**total, "runs": runs}
    freeze(REPORTS / "scores.json", result)


if __name__ == "__main__":
    main()
