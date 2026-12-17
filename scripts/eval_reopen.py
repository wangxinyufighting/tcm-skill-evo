"""Score the sealed 64-candidate forecasts, including paired same-rule closed-pool comparisons."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import bench_reopen
import numpy as np
from audit_scoped import author, recount
from bench_reopen import (
    DOCS,
    PARENT,
    PRIMARY,
    STUDIES,
    build,
    cases,
    collect,
    freeze,
    policy,
    reopen,
)
from check_sdpr_metrics import original_metrics, references
from composition_cases import PRIMARY as FRESH
from composition_cases import fresh
from eval_bridge import KEYS, affected
from eval_motifs import edit_effect, labels
from eval_scoped import MULTI, ROW, combined, paired, row_scores

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, metric_rows
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json


def coverage(rows, bank, rankings):
    """Count oracle coverage and direct displacement on novel inputs only."""
    count = Counter(dict.fromkeys(("n", "targets", "old", "extra", "invalid"), 0))
    for i, row in enumerate(rows):
        if bank["repeat"][i]:
            continue
        opts = [row.vocabulary[j] for j in bank["id"][i]]
        old, extra = set(opts[:reopen.WIDTH]), set(opts[reopen.WIDTH:])
        ref = set(row.herbs)
        count.update(n=1, targets=len(ref), old=len(old & ref), extra=len(extra & ref), invalid=int(bank["invalid"][i]))
        before, after = (rankings[k][row.key] for k in ("closed", "agent"))
        if old & extra or not set(before) <= old or not set(after) <= old | extra:
            raise ValueError("escaped candidate set")
        for k in (5, 20):
            entering = set(after[:k])-set(before[:k])
            leaving = set(before[:k])-set(after[:k])
            if not entering <= extra or len(entering) != len(leaving):
                raise ValueError("unexpected change to old candidates")
            for key, val in (("swaps", entering), ("correct", entering & ref), ("removed", leaving & ref)):
                count[key+str(k)] += len(val)
    return dict(count)


def evaluate(study, signed, lock):
    past, blind, _, _ = cases(study, "test")
    ranks, actual, repeat = collect(study, past, blind, lock)
    queries, bank = build(study, "test")
    if actual != signed or plan(queries) != plan(blind) or not np.array_equal(repeat, bank["repeat"]):
        raise ValueError("changed inputs or forecasts")
    rows = fresh("test", blind=False) if study == FRESH else labels(study)
    previous = read_json(PARENT / "scores.json")
    prior = previous["hba"]["runs"][study] if study.isdigit() else previous[study]
    targets = digest([(r.cid, r.herbs) for r in rows])
    if plan(rows) != plan(blind) or targets != prior["targets"]:
        raise ValueError("mismatched labels")
    groups = [r.group if study == "sdpr" else text_key(r.text) for r in rows]
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    report = {"n": len(rows), "n_groups": len(set(groups)), "targets": targets, "n_repeated": int(repeat.sum()),
              "scores": {}, "pool": coverage(rows, bank, ranks)}
    brief, multi, errors = {}, {}, []
    keys = [(r.key, set(r.herbs)) for r in rows]
    for name, pred in ranks.items():
        scores = row_scores(rows, pred, head)
        brief[name] = scores[:, [0, 2, -1]]
        means = dict(zip(ROW, scores.mean(0).tolist(), strict=True))
        check, _ = recount(pred, keys, head)
        errors.extend(abs(means[k]-check[k]) for k in check)
        if study == "sdpr":
            rec = metric_rows(rows, pred, ks=(5, 20))
            multi[name] = np.asarray([[r[k] for k in MULTI] for r in rec])
            means.update(dict(zip(MULTI, multi[name].mean(0).tolist(), strict=True)))
        report["scores"][name] = means
    if not max(errors) < 1e-10 or report["scores"]["base"] != prior["scores"]["all_context"]:
        raise ValueError("metric mismatch")
    report["audit"] = {"checked": len(errors), "max_error": max(errors)}
    report["edits"] = {k: edit_effect(rows, ranks[k], ranks["agent"]) for k in ranks if k != "agent"}
    for k in ("5", "20"):
        swap = report["edits"]["closed"][k]
        if swap["added"] != report["pool"]["correct"+k] or swap["removed"] != report["pool"]["removed"+k]:
            raise ValueError("mismatched displacement")
    n = lock["bootstrap"]
    if not study.isdigit():
        report["deltas"] = paired(groups, brief, "agent", KEYS, n)
    if study == "sdpr":
        report["joint_deltas"] = paired(groups, brief, "agent_joint", KEYS, n)
        report["multi"] = paired(groups, multi, "agent_joint", MULTI, n)
        fn = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
        refs = references(DEFAULT_DATA / "test_id.txt")
        report["author"] = {k: author(rows, ranks[k], report["scores"][k], fn, refs)
                            for k in ("agent", "agent_joint", "SDPR", "grid_joint", "pilot_joint", "RAG_plus")}
    print(study, {k: round(report["scores"][k]["p5"]*100, 3) for k in ("agent", *PRIMARY, "closed")}, flush=True)
    return report, groups, brief, repeat


def main():
    lock, signed = (read_json(DOCS / f"{k}.json") for k in ("lock", "submitted"))
    if (signed["lock"] != digest(lock) or lock != policy() or set(signed["studies"]) != set(STUDIES)
            or signed["code"] != digest(Path(bench_reopen.__file__).read_text(encoding="utf8"))):
        raise ValueError("incomplete or modified submission")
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
                     "passed": {k: hba["deltas"][k]["p5"]["ci95"][0] > 0 for k in PRIMARY}}
    freeze(DOCS / "scores.json", result)


if __name__ == "__main__":
    main()
