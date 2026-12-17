"""Grade the frozen conflict-handling skills, including native validation transfer."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import bench_disagreement
import numpy as np
from audit_scoped import author, recount
from bench_disagreement import CONTROLS, collect
from check_sdpr_metrics import original_metrics, references
from composition_cases import PRIMARY, fresh
from disagreement_inputs import (
    BASE,
    DOCS,
    EARLY,
    PARENT,
    ROOT,
    TASKS,
    VALID,
    freeze,
    hba,
    load,
)
from eval_bridge import KEYS
from eval_motifs import labels
from eval_scoped import MULTI, ROW, combined, paired, row_scores

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, metric_rows
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json


def contrast(groups, scores, repeats):
    def delta(ref, other):
        return paired(groups, {k: scores[k] for k in [ref, other]}, ref, KEYS, repeats)[other]

    return {ref: {other: delta(ref, other)} for ref, other in
            (("matched", "hidden_matched"), ("prior_agree", "prior"), ("strict_agree", "strict"))}


def forecast(study, lock, signed):
    past, blind, _, proof = load(study)
    preds, evidence = collect(study, blind, proof, lock)
    if (evidence != signed or read_json(ROOT / study / "test/submission.json") !=
            {"lock": digest(lock), "plan": plan(blind), "info": evidence}):
        raise ValueError("invalid forecast")
    seed = study.split("_")[0]
    if study in VALID:
        rows = hba(BASE, int(seed), "valid", blind=False)
        ref = read_json(EARLY / "scores.json")["hba"]["valid"]["runs"][seed]
    else:
        rows = fresh("test", blind=False) if study == PRIMARY else labels(study)
        prior = read_json(PARENT / "scores.json")
        ref = prior["hba"]["runs"][study] if study.isdigit() else prior[study]
    targets = digest([(c.cid, c.herbs) for c in rows])
    if targets != ref["labels" if study in VALID else "targets"] or plan(blind) != plan(rows):
        raise ValueError("changed references")
    groups = [c.group if study == "sdpr" else text_key(c.text) for c in rows]
    keys = [(c.key, set(c.herbs)) for c in rows]
    head = {h for h, _ in Counter(h for c in past for h in c.herbs).most_common(20)}
    scores, values, multi, edits, errors = {}, {}, {}, {}, []
    for arm, pred in preds.items():
        table = row_scores(rows, pred, head)
        scores[arm] = dict(zip(ROW, table.mean(0).tolist(), strict=True))
        values[arm] = table[:, [0, 2, -1]]
        check, _ = recount(pred, keys, head)
        errors.extend(abs(scores[arm][k]-v) for k, v in check.items())
        if study == "sdpr":
            records = metric_rows(rows, pred, ks=(5, 20))
            multi[arm] = np.array([[r[k] for k in MULTI] for r in records])
            scores[arm].update(dict(zip(MULTI, multi[arm].mean(0).tolist(), strict=True)))
    counter = "hold" if study in VALID else "prior"
    if scores[counter] != ref["scores"]["agent"] or not max(errors) < 1e-10:
        raise ValueError("changed comparator")
    for k, tab in values.items():
        if k.endswith("_joint"):
            continue
        if not np.array_equal(tab[:, 1], values["hold"][:, 1]):
            raise ValueError("unexpected top twenty change")
        diff = np.rint(5*(tab[:, 0]-values["hold"][:, 0]))
        changed = sum(preds[k][key][:5] != preds["hold"][key][:5] for key, _ in keys)
        edits[k] = {"n": changed, "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()),
                    "net": int(diff.sum())}
    result = {"n": len(rows), "targets": targets, "scores": scores, "edits": edits, "n_groups": len(set(groups)),
              "audit": {"checked": len(errors), "max_error": max(errors)}}
    repeats = lock["bootstrap"]
    if not seed.isdigit():
        result["deltas"] = paired(groups, values, "agent", KEYS, repeats)
        result["contrasts"] = contrast(groups, values, repeats)
    if study == "sdpr":
        result["multi"] = paired(groups, multi, "agent_joint", MULTI, repeats)
        fn = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
        refs = references(DEFAULT_DATA / "test_id.txt")
        result["author"] = {k: author(rows, preds[k], scores[k], fn, refs)
                            for k in ("agent", "agent_joint", "grid_joint")}
    print(study, edits["agent"], flush=True)
    return result, groups, values


def combine(parts, repeats):
    runs = {name: rec for name, (rec, _, _) in parts.items()}
    groups = [x for _, g, _ in parts.values() for x in g]
    slices = [a for _, _, a in parts.values()]
    result = combined(runs, groups, slices, repeats)
    pooled = {k: np.vstack([a[k] for a in slices]) for k in slices[0]}
    result["contrasts"] = contrast(groups, pooled, repeats)
    result["edits"] = {k: {key: sum(r["edits"][k][key] for r in runs.values()) for key in record}
                       for k, record in next(iter(runs.values()))["edits"].items()}
    result["passed"] = {k: result["deltas"][k]["p5"]["ci95"][0] > 0 for k in CONTROLS}
    return {**result, "runs": runs}


def main():
    lock, signed = (read_json(DOCS / f"{k}.json") for k in ("lock", "submitted"))
    if (digest(lock) != signed["lock"] or set(signed["studies"]) != set(TASKS)
            or digest(Path(bench_disagreement.__file__).read_text(encoding="utf8")) != signed["code"]):
        raise ValueError("incomplete forecast")
    result = {"submitted": digest(signed)}
    parts = {"hba": {}, "transfer": {}}
    for study in TASKS:
        data = forecast(study, lock, signed["studies"][study])
        if study in VALID or study.isdigit():
            parts["transfer" if study in VALID else "hba"][study.split("_")[0]] = data
        else:
            result[study] = data[0]
    for family, values in parts.items():
        result[family] = combine(values, lock["bootstrap"])
    freeze(DOCS / "scores.json", result)


if __name__ == "__main__":
    main()
