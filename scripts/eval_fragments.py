"""Paired tests of within-set edits. Only the unmodified submitted list goes into scoring."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import bench_fragments
import numpy as np
from audit_scoped import author, recount
from bench_fragments import (
    BEFORE,
    DOCS,
    PRIMARY,
    STUDIES,
    cases,
    collect,
    freeze,
    policy,
    programs,
)
from check_sdpr_metrics import original_metrics, references
from composition_cases import PRIMARY as FRESH
from composition_cases import fresh
from eval_bridge import KEYS, affected
from eval_motifs import edit_effect, labels
from eval_scoped import MULTI, ROW, combined, paired, row_scores
from subset_bridge import subsets

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, metric_rows
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json


def evaluate(study, signed, lock):
    past, blind, _, _ = cases(study, "test")
    ranks, actual, repeat = collect(study, past, blind, lock)
    if actual != signed or any(c.target for c in blind):
        raise ValueError("unsubmitted forecasts")
    rows = fresh("test", blind=False) if study == FRESH else labels(study)
    prior = read_json(BEFORE / "scores.json")
    previous = prior["hba"]["runs"][study] if study.isdigit() else prior[study]
    targets = digest([(c.cid, c.herbs) for c in rows])
    if plan(rows) != plan(blind) or targets != previous["targets"]:
        raise ValueError("changed reference labels")
    groups = [r.group if study == "sdpr" else text_key(r.text) for r in rows]
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    scores, brief, multi, errors = {}, {}, {}, []
    keys = [(r.key, set(r.herbs)) for r in rows]
    for name, pred in ranks.items():
        values = row_scores(rows, pred, head)
        brief[name] = values[:, [0, 2, -1]]
        means = dict(zip(ROW, values.mean(0).tolist(), strict=True))
        check, _ = recount(pred, keys, head)
        errors.extend(abs(means[k]-check[k]) for k in check)
        if study == "sdpr":
            rec = metric_rows(rows, pred, ks=(5, 20))
            multi[name] = np.asarray([[r[k] for k in MULTI] for r in rec])
            means.update(dict(zip(MULTI, multi[name].mean(0).tolist(), strict=True)))
        scores[name] = means
    if not max(errors) < 1e-10 or scores["parent"] != previous["scores"]["agent"]:
        raise ValueError("different scores")
    for k in programs(lock["studies"][study]):
        if not np.array_equal(brief[k][:, 1], brief["parent"][:, 1]):
            raise ValueError("changed P@20")
    report = {"n": len(rows), "targets": targets, "n_repeated": int(repeat.sum()), "scores": scores,
              "n_groups": len(set(groups)), "audit": {"checked": len(errors), "max_error": max(errors)},
              "edits": {k: edit_effect(rows, v, ranks["agent"]) for k, v in ranks.items() if k != "agent"}}
    repeats = lock["bootstrap"]
    if not study.isdigit():
        report["deltas"] = paired(groups, brief, "agent", KEYS, repeats)
    if study == "sdpr":
        report["multi"] = paired(groups, multi, "agent_joint", MULTI, repeats)
        report["joint_deltas"] = paired(groups, brief, "agent_joint", KEYS, repeats)
        fn = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
        refs = references(DEFAULT_DATA / "test_id.txt")
        report["author"] = {k: author(rows, ranks[k], scores[k], fn, refs)
                            for k in ("agent", "agent_joint", "SDPR", "grid_joint", "RAG_plus")}
        valid = subsets(past, blind)["clean_novel"]
        spec = read_json(BEFORE.parent / "bridge/subsets.json")["sets"]["clean_novel"]
        if spec["members"] != digest([r.cid for r, m in zip(blind, valid, strict=True) if m]):
            raise ValueError("different subset")
        report["clean"] = affected(groups, brief, valid, repeats)
    print(study, {k: round(scores[k]["p5"]*100, 3) for k in ("agent", *PRIMARY, "repeat")}, flush=True)
    return report, groups, brief, repeat


def main():
    lock, signed = (read_json(DOCS / f"{k}.json") for k in ("lock", "submitted"))
    if (signed["lock"] != digest(lock) or lock != policy() or set(signed["studies"]) != set(STUDIES)
            or signed["code"] != digest(Path(bench_fragments.__file__).read_text(encoding="utf8"))):
        raise ValueError("incomplete or changed submission")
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
    hba = combined(runs, keys, values, lock["bootstrap"])
    result["hba"] = {**hba, "runs": runs, "novel": affected(keys, pooled, ~np.concatenate(masks), lock["bootstrap"]),
                     "passed": {k: hba["deltas"][k]["p5"]["ci95"][0] > 0 for k in PRIMARY},
                     "tail_passed": {k: hba["deltas"][k]["tail5"]["ci95"][0] > 0 for k in ("base", "parent")}}
    freeze(DOCS / "scores.json", result)


if __name__ == "__main__":
    main()
