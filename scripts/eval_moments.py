"""Paired tests, uniform-branch interventions and fidelity to the SDPR evaluator."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from audit_scoped import author, recount
from bench_moments import REPORT, STUDIES, collect, policy, source
from check_sdpr_metrics import original_metrics, references
from composition_cases import PRIMARY, fresh
from eval_motifs import edit_effect, labels, pool_audit
from eval_scoped import MULTI, ROW, combined, paired, row_scores
from hba_cases import freeze

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, metric_rows
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

SINGLE = (PRIMARY, "grouped", "sdpr")
CONTRASTS = ("base", "first", "second", "hidden", "grid", "pilot", "earlier_agent", "long3",
             "all_weak", "all_mid", "all_rich", "vote")


def evaluate(study, signed, lock):
    past, blind, _, _ = source(study, "test")
    ranks, actual, pool, masks = collect(study, blind, lock)
    if actual != signed or any(c.target for c in blind):
        raise ValueError("incorrect submissions")
    rows = fresh("test", blind=False) if study == PRIMARY else labels(study)
    if plan(rows) != plan(blind):
        raise ValueError("changed cases")
    groups = [r.group if study == "sdpr" else text_key(r.text) for r in rows]
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    audit = pool_audit(rows, past, pool, ranks["agent"])
    if study in (PRIMARY, "grouped") and audit["seen_text"]:
        raise ValueError("overlapping indications")
    report = {"n": len(rows), "n_groups": len(set(groups)), "targets": digest([(r.cid, r.herbs) for r in rows]),
              "pool": audit, "scores": {}, "edits": {}}
    brief, multi, errors = {}, {}, []
    keys = [(r.key, set(r.herbs)) for r in rows]
    for name, pred in ranks.items():
        scores = row_scores(rows, pred, head)
        brief[name] = scores[:, [0, 2, -1]]
        mean = dict(zip(ROW, scores.mean(0).tolist(), strict=True))
        check, _ = recount(pred, keys, head)
        errors.extend(abs(mean[k]-check[k]) for k in check)
        if study == "sdpr":
            rec = metric_rows(rows, pred, ks=(5, 20))
            multi[name] = np.asarray([[r[k] for k in MULTI] for r in rec])
            mean.update(dict(zip(MULTI, multi[name].mean(0).tolist(), strict=True)))
        report["scores"][name] = mean
    if not max(errors) < 1e-10:
        raise ValueError("metric disagreement")
    report["audit"] = {"checked": len(errors), "max_error": max(errors)}
    for k in CONTRASTS:
        table = edit_effect(rows, ranks[k], ranks["agent"])
        for depth in (5, 20):
            delta = report["scores"]["agent"][f"p{depth}"]-report["scores"][k][f"p{depth}"]
            if round(len(rows)*depth*delta) != table[str(depth)]["net"]:
                raise ValueError("hit tally mismatch")
        report["edits"][k] = table
    report["bands"] = {}
    for name, mask in masks.items():
        report["bands"][name] = {"n": int(mask.sum()), "net5_over_base": {
            k: round(5*(values[mask, 0]-brief["base"][mask, 0]).sum()) for k, values in brief.items()}}
    for arm in brief:
        observed = sum(item["net5_over_base"][arm] for item in report["bands"].values())
        if observed != round(5*len(rows)*(brief[arm][:, 0]-brief["base"][:, 0]).mean()):
            raise ValueError("inconsistent band scores")
    if study in SINGLE:
        report["deltas"] = paired(groups, brief, "agent", ("p5", "p20", "tail5"), lock["bootstrap"])
    if study == "sdpr":
        report["multi"] = paired(groups, multi, "agent_joint", MULTI, lock["bootstrap"])
        evaluator = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
        refs = references(DEFAULT_DATA / "test_id.txt")
        report["upstream"] = {k: author(rows, ranks[k], report["scores"][k], evaluator, refs)
                              for k in ("agent", "agent_joint", "SDPR")}
    print(study, {k: round(report["scores"][k]["p5"]*100, 3)
                  for k in ("first", "agent", "hidden", "earlier_agent", "grid", "pilot")}, flush=True)
    return report, groups, brief


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=REPORT)
    a = p.parse_args()
    lock, signed = (read_json(a.docs / f"{k}.json") for k in ("lock", "submitted"))
    if signed["lock"] != digest(lock) or lock != policy() or set(signed["studies"]) != set(STUDIES):
        raise ValueError("incomplete or changed study")
    result = {"submitted": digest(signed)}
    runs, keys, values = {}, [], []
    for study in STUDIES:
        outcome, groups, matrix = evaluate(study, signed["studies"][study], lock)
        if study in SINGLE:
            result[study] = outcome
        else:
            runs[study] = outcome
            keys.extend(groups)
            values.append(matrix)
    result["hba"] = {"runs": runs, **combined(runs, keys, values, lock["bootstrap"])}
    freeze(a.docs / "scores.json", result)


if __name__ == "__main__":
    main()
