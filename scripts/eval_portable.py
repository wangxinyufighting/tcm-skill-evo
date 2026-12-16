"""Score signed out-of-vocabulary transfers, holding drafts, vocabulary and row weights fixed."""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from audit_scoped import recount
from bench_portable import DOCS, EXP, REFERENCE, collect, exercise, load_bank, policy
from eval_motifs import edit_effect
from eval_scoped import ROW, paired, row_scores
from hba_cases import freeze

from tcm_evo.caseskills import moment_rules
from tcm_evo.caseskills.transfer import plan
from tcm_evo.caseskills.unmapped import unmapped
from tcm_evo.io import digest, read_json

PRIMARY = "pooled_agent"
KEYS = ("p5", "p20", "tail5")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=DOCS)
    a = p.parse_args()
    lock = read_json(a.docs / "lock.json")
    orig, extra, blind = exercise()
    if lock != policy():
        raise ValueError("program or evidence changed")
    forecasts, signed = collect(blind, lock)
    if signed != read_json(a.docs / "submitted.json"):
        raise ValueError("uncommitted forecast")
    bands = {s: moment_rules.bands(load_bank(blind, s, lock)) for s in ("original", "pooled")}
    rows = unmapped(EXP / "unmapped", orig[0].vocabulary, "test")
    old = read_json(REFERENCE)
    if plan(rows) != plan(blind) or digest([(c.cid, c.herbs) for c in rows]) != old["labels"]:
        raise ValueError("changed target or input")
    # The frequency cutoff is common to both books, otherwise a given hit could change categories.
    head = {h for h, _ in Counter(h for c in orig+extra for h in c.herbs).most_common(20)}
    keys = [(r.key, set(r.herbs)) for r in rows]
    groups = [r.group for r in rows]
    counts = Counter(groups)
    pattern = re.compile("|".join(re.escape(h) for h in orig[0].vocabulary if len(h) >= 2))
    masks = {"no_mention": np.array([not pattern.search(r.text) for r in rows]),
             "single": np.array([counts[g] == 1 for g in groups]),
             "multiple": np.array([counts[g] > 1 for g in groups]), **bands["pooled"]}
    scores, values, errors = {}, {}, []
    for name, pred in forecasts.items():
        matrix = row_scores(rows, pred, head)
        metrics = dict(zip(ROW, matrix.mean(0).tolist(), strict=True))
        scores[name] = metrics
        check, _ = recount(pred, keys, head)
        errors.extend(abs(metrics[k]-check[k]) for k in ROW)
        if name in old["metrics"]:
            errors.extend(abs(metrics[k]-old["metrics"][name]["all"]["row_"+k]) for k in ("p5", "p20"))
        values[name] = matrix[:, [0, 2, -1]]
    if max(errors) > 1.e-10:
        raise ValueError("independent check failed")
    controls = ("reader", "pooled_grid", "pooled_first", "pooled_table", "pooled_hidden", "original_agent",
                "LR_plus", "RAG", "DeepSeek")
    changes = {k: edit_effect(rows, forecasts[k], forecasts[PRIMARY]) for k in controls}
    subset = {k: {"n": int(m.sum()), "p5": {n: float(v[m, 0].mean()) for n, v in values.items()}}
              for k, m in masks.items() if m.any()}
    summary = {"submitted": digest(signed), "n": len(rows), "groups": len(set(groups)), "scores": scores,
               "audit": {"checks": len(errors), "max_error": max(errors)}, "changes": changes, "strata": subset,
               "bands": {k: {j: int(m.sum()) for j, m in v.items()} for k, v in bands.items()},
               "effects": paired(groups, values, PRIMARY, KEYS, lock["bootstrap"]),
               "original": paired(groups, {k: v for k, v in values.items() if k.startswith("original_")},
                                  "original_agent", KEYS, lock["bootstrap"])}
    freeze(a.docs / "scores.json", summary)
    print({k: round(v["p5"]*100, 3) for k, v in scores.items()})


if __name__ == "__main__":
    main()
