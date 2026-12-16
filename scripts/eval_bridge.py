"""Verify incremental gains from conditional borrowing using the signed, complete submission."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from audit_scoped import author, recount
from bench_bridge import DOCS, PARENT, STUDIES, collect, policy, source
from check_sdpr_metrics import original_metrics, references
from composition_cases import PRIMARY, fresh
from eval_motifs import edit_effect, labels
from eval_scoped import MULTI, ROW, combined, paired, row_scores
from hba_cases import freeze

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, metric_rows
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

CONTRASTS = ("keep", "previous_grid", "hidden", "grid", "uniform", "no_repeat", "no_read", "first",
             "partition", "rotated", "pilot", "LR_plus")
KEYS = ("p5", "p20", "tail5")


def affected(groups, brief, mask, repeats):
    ids = [g for g, used in zip(groups, mask, strict=True) if used]
    part = {k: v[mask] for k, v in brief.items()}
    return {"n": len(ids), "groups": len(set(ids)),
            "means": {k: dict(zip(KEYS, v.mean(0).tolist(), strict=True)) for k, v in part.items()},
            "deltas": paired(ids, part, "agent", KEYS, repeats)}


def evaluate(study, signed, lock):
    past, blind, _, _ = source(study, "test")
    ranks, actual, mask = collect(study, past, blind, lock)
    if actual != signed or any(c.target for c in blind):
        raise ValueError("changed submissions")
    known = {text_key(r.text) for r in past}
    if mask.tolist() != [text_key(c.text) in known for c in blind]:
        raise ValueError("changed routing")
    rows = fresh("test", blind=False) if study == PRIMARY else labels(study)
    previous = read_json(PARENT / "scores.json")
    prior = previous["hba"]["runs"][study] if study.isdigit() else previous[study]
    targets = digest([(c.cid, c.herbs) for c in rows])
    if plan(rows) != plan(blind) or targets != prior["targets"]:
        raise ValueError("different evaluation set")
    groups = [r.group if study == "sdpr" else text_key(r.text) for r in rows]
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    report = {"n": len(rows), "targets": targets, "n_groups": len(set(groups)), "n_repeated": int(mask.sum()),
              "scores": {}, "edits": {}}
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
    if not max(errors) < 1e-10 or report["scores"]["keep"] != prior["scores"]["agent"]:
        raise ValueError("metric mismatch")
    report["audit"] = {"checked": len(errors), "max_error": max(errors)}
    report["edits"] = {k: edit_effect(rows, ranks[k], ranks["agent"]) for k in CONTRASTS}
    if not study.isdigit():
        report["deltas"] = paired(groups, brief, "agent", KEYS, lock["bootstrap"])
    if study == "sdpr":
        report["affected"] = affected(groups, brief, mask, lock["bootstrap"])
        report["joint_deltas"] = paired(groups, brief, "agent_joint", KEYS, lock["bootstrap"])
        report["multi"] = paired(groups, multi, "agent_joint", MULTI, lock["bootstrap"])
        fn = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
        refs = references(DEFAULT_DATA / "test_id.txt")
        report["author"] = {k: author(rows, ranks[k], report["scores"][k], fn, refs)
                            for k in ("agent", "agent_joint", "SDPR", "grid_joint", "RAG_plus")}
    print(study, {k: round(report["scores"][k]["p5"]*100, 3)
                  for k in ("keep", "agent", "hidden", "grid", "partition", "pilot", "LR_plus")}, flush=True)
    return report, groups, brief, mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=DOCS)
    a = p.parse_args()
    lock, signed = (read_json(a.docs / f"{k}.json") for k in ("lock", "submitted"))
    if signed["lock"] != digest(lock) or lock != policy() or set(signed["studies"]) != set(STUDIES):
        raise ValueError("incomplete or changed study")
    result = {"submitted": digest(signed)}
    runs, keys, values, masks = {}, [], [], []
    for study in STUDIES:
        outcome, groups, matrix, mask = evaluate(study, signed["studies"][study], lock)
        if not study.isdigit():
            result[study] = outcome
        else:
            runs[study] = outcome
            keys.extend(groups)
            values.append(matrix)
            masks.append(mask)
    pooled = {k: np.vstack([v[k] for v in values]) for k in values[0]}
    result["hba"] = {"runs": runs, **combined(runs, keys, values, lock["bootstrap"]),
                     "affected": affected(keys, pooled, np.concatenate(masks), lock["bootstrap"])}
    result["hba"]["novel"] = affected(keys, pooled, ~np.concatenate(masks), lock["bootstrap"])
    freeze(a.docs / "scores.json", result)


if __name__ == "__main__":
    main()
