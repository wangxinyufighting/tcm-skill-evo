"""Paired native PTM comparisons and a separate SDPR original-rule recount."""
from __future__ import annotations

from collections import Counter

import _bootstrap  # noqa: F401
import numpy as np
from audit_scoped import author, recount
from bench_competition import (
    DOCS,
    PRIOR,
    ROOT,
    STUDIES,
    code,
    collect,
    freeze,
    test_inputs,
)
from check_sdpr_metrics import original_metrics, references
from eval_motifs import labels
from eval_renewal import edits
from eval_scoped import MULTI, ROW, combined, paired, row_scores

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, metric_rows
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json


def count(rows, past, ranks):
    order = Counter(h for r in past for h in r.herbs)
    head = {h for h, _ in order.most_common(20)}
    first = {h for h, _ in order.most_common(100)}
    bins = {"first20": head, "next80": first-head}
    keys = [(r.key, set(r.herbs)) for r in rows]
    totals = {}
    for name, outputs in ranks.items():
        if name.endswith("_joint"):
            continue
        values = {k: [0, 0] for k in (*bins, "rest")}
        for key, target in keys:
            for h in outputs[key][:5]:
                tag = "first20" if h in head else ("next80" if h in first else "rest")
                values[tag][0] += 1
                values[tag][1] += int(h in target)
        totals[name] = values
    return keys, head, totals


def evaluate(study, signed, lock):
    past, blind, _, repeated = test_inputs(study)
    ranks, receipt = collect(study, blind, lock)
    if (receipt != signed or read_json(ROOT / study / "test/submission.json")
            != {"lock": digest(lock), "plan": plan(blind), "receipt": receipt}):
        raise ValueError("unsubmitted predictions")
    rows = labels(study)
    previous = read_json(PRIOR / "scores.json")
    ref = previous["hba"]["runs"][study] if study.isdigit() else previous[study]
    targets = digest([(r.cid, r.herbs) for r in rows])
    if plan(blind) != plan(rows) or targets != ref["targets"]:
        raise ValueError("changed labels")
    groups = [r.group if study == "sdpr" else text_key(r.text) for r in rows]
    keys, head, bands = count(rows, past, ranks)
    scores, values, checks, multi, changed = {}, {}, [], {}, {}
    for k, pred in ranks.items():
        table = row_scores(rows, pred, head)
        scores[k] = dict(zip(ROW, table.mean(0).tolist(), strict=True))
        values[k] = table[:, [0, 2, -1]]
        other, _ = recount(pred, keys, head)
        checks.extend(abs(scores[k][key]-v) for key, v in other.items())
        if study == "sdpr":
            records = metric_rows(rows, pred, ks=(5, 20))
            multi[k] = np.asarray([[item[z] for z in MULTI] for item in records])
            scores[k].update(dict(zip(MULTI, multi[k].mean(0).tolist(), strict=True)))
        if not k.endswith("_joint"):
            changed[k] = edits(pred, ranks["prior"], keys, repeated)
            if sum(v[1] for v in bands[k].values()) != round(5*len(rows)*scores[k]["p5"]):
                raise ValueError("frequency mismatch")
    if scores["prior"] != ref["scores"]["agent"] or not max(checks) < 1e-10:
        raise ValueError("different comparator or score")
    record = {"targets": targets, "n": len(rows), "n_groups": len(set(groups)), "repeat": int(repeated.sum()),
              "scores": scores, "changes": changed, "bands": bands,
              "audit": {"checked": len(checks), "max_error": max(checks)}}
    if study == "sdpr":
        record["deltas"] = paired(groups, values, "agent", ("p5", "p20", "tail5"), 10000)
        record["multi"] = paired(groups, multi, "agent_joint", MULTI, 10000)
        fn = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
        refs = references(DEFAULT_DATA / "test_id.txt")
        record["author"] = {k: author(rows, ranks[k], scores[k], fn, refs)
                            for k in ("agent", "agent_joint", "grid_joint")}
    print(study, {k: changed[k]["net"] for k in ("agent", "grid", "pilot", "hidden")}, flush=True)
    return record, groups, values


def main():
    book, signed = (read_json(DOCS / (name+".json")) for name in ("lock", "submitted"))
    if signed["lock"] != digest(book) or set(signed["studies"]) != set(STUDIES) or signed["code"] != code():
        raise ValueError("different submission")
    result = {"submitted": digest(signed)}
    runs, groups, slices = {}, [], []
    for study in STUDIES:
        report, g, table = evaluate(study, signed["studies"][study], book)
        if study.isdigit():
            runs[study] = report
            groups.extend(g)
            slices.append(table)
        else:
            result[study] = report
    pooled = combined(runs, groups, slices, 10000)
    pooled["changes"] = {k: {z: sum(v["changes"][k][z] for v in runs.values()) for z in item}
                         for k, item in next(iter(runs.values()))["changes"].items()}
    pooled["bands"] = {k: {z: np.sum([v["bands"][k][z] for v in runs.values()], 0).tolist() for z in item}
                       for k, item in next(iter(runs.values()))["bands"].items()}
    equal = {k: np.vstack([part[k] for part in slices]) for k in ("matched", "hidden_matched")}
    pooled["equal"] = paired(groups, equal, "matched", ("p5", "p20", "tail5"), 10000)
    pooled["passes"] = all(pooled["deltas"][k]["p5"]["ci95"][0] > 0 for k in ("prior", "hidden"))
    result["hba"] = {**pooled, "runs": runs}
    freeze(DOCS / "scores.json", result)


if __name__ == "__main__":
    main()
