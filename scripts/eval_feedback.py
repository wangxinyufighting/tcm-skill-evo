"""Measure the marginal contribution of examples and outcome tables, without selecting a new policy."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from audit_scoped import recount
from bench_feedback import ARMS, BASELINES, DOCS, ROOT, STUDIES, collect, parent, policy
from compare_case_skills import paired_ci
from composition_cases import PRIMARY, fresh
from eval_motifs import edit_effect, labels
from eval_scoped import ROW, row_scores
from hba_cases import freeze

from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

PAIRS = {"with_examples": ("agent", "table"), "with_table": ("agent", "examples"),
         "table_alone": ("table", "hidden"), "examples_alone": ("examples", "hidden"),
         "both": ("agent", "hidden"), "table_vs_grid": ("table", "grid"), "examples_vs_grid": ("examples", "grid"),
         "full_vs_grid": ("agent", "grid")}
KEYS = ("p5", "p20", "tail5")


def effects(values, groups, repeats):
    diffs = {k: values[a]-values[b] for k, (a, b) in PAIRS.items()}
    matrix = np.hstack(list(diffs.values()))
    intervals = paired_ci(groups, matrix, repeats=repeats)
    return {name: {key: {"delta": float(d[:, j].mean()),
                         "ci95": intervals[i*len(KEYS)+j].tolist(),
                         "hits": round(float(d[:, j].sum())*(20 if key == "p20" else 5))}
                   for j, key in enumerate(KEYS)} for i, (name, d) in enumerate(diffs.items())}


def study_result(study, ranks, blind, past):
    rows = fresh("test", blind=False) if study == PRIMARY else labels(study)
    previous = read_json(parent.DOCS / "scores.json")
    ref = previous["hba"]["runs"][study] if study.isdigit() else previous[study]
    if plan(blind) != plan(rows) or digest([(c.cid, c.herbs) for c in rows]) != ref["targets"]:
        raise ValueError("unexpected targets")
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    groups = [c.group if study == "sdpr" else text_key(c.text) for c in rows]
    keys = [(c.key, set(c.herbs)) for c in rows]
    means, values, errors = {}, {}, []
    for k in ARMS:
        matrix = row_scores(rows, ranks[k], head)
        values[k] = matrix[:, [0, 2, -1]]
        means[k] = dict(zip(ROW, matrix.mean(0).tolist(), strict=True))
        other, _ = recount(ranks[k], keys, head)
        errors.extend(abs(means[k][t]-other[t]) for t in ROW)
        if k in BASELINES and any(means[k][t] != ref["scores"][k][t] for t in ROW):
            raise ValueError("reference mismatch")
    if max(errors) > 1.e-10:
        raise ValueError("independent recount failed")
    report = {"scores": means, "audit": {"n": len(errors), "max_error": max(errors)},
              "n": len(rows), "groups": len(set(groups)), "targets": ref["targets"],
              "edits": {name: edit_effect(rows, ranks[b], ranks[a]) for name, (a, b) in PAIRS.items()}}
    print(study, {k: round(v["p5"]*100, 3) for k, v in means.items()}, flush=True)
    return report, values, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=DOCS)
    a = p.parse_args()
    lock, signed = (read_json(a.docs / (k+".json")) for k in ("lock", "submitted"))
    if policy(ROOT) != lock or signed["lock"] != digest(lock) or set(signed["studies"]) != set(STUDIES):
        raise ValueError("changed or incomplete submissions")
    result = {"submitted": digest(signed)}
    runs, keys, blocks = {}, [], []
    for study in STUDIES:
        past, blind, _, _ = parent.source(study, "test")
        ranks, ids = collect(study, blind, lock)
        if any(c.target for c in blind) or signed["studies"][study] != ids:
            raise ValueError("unverified forecasts")
        report, values, groups = study_result(study, ranks, blind, past)
        if study.isdigit():
            runs[study] = report
            keys.extend(groups)
            blocks.append(values)
        else:
            result[study] = {**report, "effects": effects(values, groups, lock["bootstrap"])}
    pool = {k: np.vstack([v[k] for v in blocks]) for k in ARMS}
    if len({r["n"] for r in runs.values()}) != 1:
        raise ValueError("expected equal folds")
    avg = {k: {key: float(np.mean([r["scores"][k][key] for r in runs.values()])) for key in ROW} for k in ARMS}
    result["hba"] = {"runs": runs, "n": len(keys), "groups": len(set(keys)),
                     "scores": avg, "effects": effects(pool, keys, lock["bootstrap"])}
    freeze(a.docs / "scores.json", result)


if __name__ == "__main__":
    main()
