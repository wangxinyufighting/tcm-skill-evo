"""Paired evaluation of locked ranking edits and an audit against the original SDPR evaluator."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from audit_scoped import author, recount
from bench_motifs import ALL, DOCS, EXP, ROOT, policy, source, verified
from check_sdpr_metrics import original_metrics, references
from eval_scoped import MULTI, ROW, combined, paired, row_scores
from hba_cases import BASE, cases, freeze
from motif_cases import grouped

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, metric_rows
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json


def edit_effect(rows, old, new):
    """Separate added and lost truths, including multi-hit changes on a single row."""
    result = {}
    for depth in (5, 20):
        count = Counter(dict.fromkeys(("changed", "won", "lost", "added", "removed", "net"), 0))
        for row in rows:
            ref = set(row.herbs)
            before, after = (set(v[row.key][:depth]) for v in (old, new))
            added, lost = len((after-before) & ref), len((before-after) & ref)
            count.update(changed=int(before != after), won=int(added > lost), lost=int(added < lost),
                         added=added, removed=lost, net=added-lost)
        result[str(depth)] = dict(count)
    return result


def pool_audit(rows, past, pool, ranks):
    if pool.shape != (len(rows), min(48, len(rows[0].vocabulary))):
        raise ValueError("wrong shortlist")
    support = {text_key(c.text) for c in past}
    stats = Counter(dict.fromkeys(("seen_text", "seen_labels", "all_labels", "invalid"), 0))
    limits = {str(k): 0 for k in (5, 20)}
    for r, ids in zip(rows, pool, strict=True):
        candidates = {r.vocabulary[j] for j in ids}
        if len(candidates) != len(ids) or not set(ranks[r.key]).issubset(candidates):
            raise ValueError("edit escapes shortlist")
        n = len(candidates.intersection(r.herbs))
        stats.update(seen_text=int(text_key(r.text) in support), seen_labels=n,
                     all_labels=len(r.herbs), invalid=int(not ranks[r.key]))
        for k in limits:
            if ranks[r.key]:
                limits[k] += min(int(k), n)
    return {**dict(stats), "oracle_precision": {k: v/(len(rows)*int(k)) for k, v in limits.items()}}


def labels(study):
    if study == "grouped":
        return grouped("test", blind=False)
    if study == "sdpr":
        return load(DEFAULT_DATA, "test", EXP / "inputs")
    return cases(BASE, int(study), "test", blind=False)


def evaluate(study, signed, lock):
    past, blind, _, _ = source(study, "test")
    ranks, actual, pool = verified(study, blind, digest(lock))
    if actual != signed:
        raise ValueError("incorrect submissions")
    rows = labels(study)
    if plan(rows) != plan(blind):
        raise ValueError("changed queries")
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    report = {"n": len(rows), "targets": digest([(r.cid, r.herbs) for r in rows]),
              "pool": pool_audit(rows, past, pool, ranks["agent"]), "scores": {}, "edits": {}}
    if study == "grouped" and report["pool"]["seen_text"]:
        raise ValueError("group straddles the split")
    keys = [(c.key, set(c.herbs)) for c in rows]
    brief, multi = {}, {}
    diffs = []
    for arm, pred in ranks.items():
        values = row_scores(rows, pred, head)
        mean = dict(zip(ROW, values.mean(0).tolist(), strict=True))
        check, _ = recount(pred, keys, head)
        diffs.extend(abs(mean[k]-check[k]) for k in check)
        brief[arm] = values[:, [0, 2, -1]]
        if study == "sdpr":
            rec = metric_rows(rows, pred, ks=(5, 20))
            multi[arm] = np.asarray([[r[k] for k in MULTI] for r in rec])
            mean.update(dict(zip(MULTI, multi[arm].mean(0).tolist(), strict=True)))
        report["scores"][arm] = mean
    report["audit"] = {"checked": len(diffs), "max_error": max(diffs)}
    if not max(diffs) < 1e-10:
        raise ValueError("row metrics disagree")
    for a, b in (("base", "first"), ("first", "second"), ("second", "agent"), ("first", "agent"),
                 ("base", "agent"), ("best_fixed", "agent")):
        delta = edit_effect(rows, ranks[a], ranks[b])
        for k in (5, 20):
            diff = report["scores"][b][f"p{k}"]-report["scores"][a][f"p{k}"]
            if round(len(rows)*k*diff) != delta[str(k)]["net"]:
                raise ValueError("hit tally mismatch")
        report["edits"][f"{a}_to_{b}"] = delta
    groups = [r.group if study == "sdpr" else text_key(r.text) for r in rows]
    report["n_groups"] = len(set(groups))
    if study in ("sdpr", "grouped"):
        report["deltas"] = paired(groups, brief, "agent", ("p5", "p20", "tail5"), lock["bootstrap"])
    if study == "sdpr":
        report["multi"] = paired(groups, multi, "agent_joint", MULTI, lock["bootstrap"])
        evaluate_original = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
        refs = references(DEFAULT_DATA / "test_id.txt")
        report["upstream"] = {k: author(rows, ranks[k], report["scores"][k], evaluate_original, refs)
                              for k in ("agent", "agent_joint")}
    print(study, [round(report["scores"][k]["p5"]*100, 3) for k in ("base", "first", "agent", "best_fixed")],
          flush=True)
    return report, groups, brief


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=DOCS)
    a = parser.parse_args()
    locked, submitted = (read_json(a.docs / f"{k}.json") for k in ("lock", "submitted"))
    if (policy(ROOT) != locked or submitted["lock"] != digest(locked) or
            set(submitted["studies"]) != set(ALL)):
        raise ValueError("incomplete study or changed program")
    output = {"submitted": digest(submitted)}
    runs, keys, contrasts = {}, [], []
    for study in ALL:
        result, groups, values = evaluate(study, submitted["studies"][study], locked)
        if study in ("sdpr", "grouped"):
            output[study] = result
        else:
            runs[study] = result
            keys.extend(groups)
            contrasts.append(values)
    output["hba"] = {"runs": runs, **combined(runs, keys, contrasts, locked["bootstrap"])}
    freeze(a.docs / "scores.json", output)


if __name__ == "__main__":
    main()
